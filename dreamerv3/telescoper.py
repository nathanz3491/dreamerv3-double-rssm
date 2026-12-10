"""The Telescoper: a stack of L levels (docs/design-telescoper.md).

Level 1 is DreamerV3: RSSM1 and the actor (AC1). Every level i >= 2 adds

  RSSM_i   a deterministic GRU that ticks every ratio^(i-1) env steps (or
           tele.periods[i-2] when given) on the
           level below (RSSM1's projected state for i = 2, RSSM_(i-1)'s state
           above that): the last value, the window's mean and the window's
           action frequencies. Trained to predict the level below `ahead` of
           its own ticks and to recall it `back` ticks (slim targets, design
           section 4). Gradients stop on the way in and on the way out.
  AC_i     a manager that hands AC_(i-1) a goal: a code from a codebook
           learned over changes in RSSM_(i-1)'s state (goalcodes.py, as v2).
           It decides when its goal is reached, when the goal has been held
           hold_ticks of its own ticks, or when AC_(i+1) changes the goal it
           was given (the cascade). It reads RSSM1 and RSSM_i, plus its own
           goal from above.

One critic judges every level: a game head for all, and a goal-k head (the
progress on AC_k's goal) that only AC_(k-1) reads. AC1 learns from game + goal2
in imagined rollouts; each manager scores every code under the critic and
follows the exact gradient over all codes (v1.2's manager, per level).

All levels learn in one RSSM1 dream; the slow levels tick on the dreamed
latents (as agent.mapmodel.imag_tick does for one slow level). The acting step
(policy), the training scan (loss) and the dream share _slow_step, so all
three see the same states.

Choices the design leaves open, made here:
  * a manager scores codes with the lower goals as they are in the dream (the
    critic never sees an "unset" goal, so an unset token would be
    extrapolation);
  * goal step counts reach the actor and critic as 16 buckets of the hold;
  * level k's codebook learns from changes over code_window * ratio^(k-2)
    steps, capped by the batch length.
"""

import elements
import embodied.jax
import embodied.jax.nets as nn
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np

from . import agent as agentlib
from . import craftax_known
from . import goalcodes

f32 = jnp.float32
i32 = jnp.int32
sg = agentlib.sg
concat = agentlib.concat
prefix = agentlib.prefix
PHASES = 16     # buckets of a goal's hold that the actor and critic see


def known_progress(now, start, goal):
  """Known goals (craftax_known): (..., 16) quantities now and when the goal
  was set, (...) goals -> (progress, reached). A goal is reached when its own
  quantity has risen by one unit; progress is that rise clipped to [0, 1].
  Real play feeds whole-unit observed values; dreams feed the head's
  predictions, so reached means a predicted rise of at least half a unit.
  """
  rise = jnp.take_along_axis(
      f32(now) - f32(start), goal[..., None].astype(i32), -1)[..., 0]
  return jnp.clip(rise, 0.0, 1.0), rise >= 0.5


class SlowLevel(nj.Module):
  """RSSM_i: a deterministic GRU over windows of the level below."""

  deter: int = 1024
  hidden: int = 512
  layers: int = 2
  proj: int = 0
  act: str = 'silu'
  norm: str = 'rms'

  def __init__(self):
    pass

  def project(self, x):
    """Level 2 only: RSSM1's (stop-gradient) state to `proj` values."""
    if not self.proj:
      return f32(x)
    return f32(self.sub('proj', nn.Linear, self.proj)(nn.cast(x)))

  def tick(self, deter, x):
    x = nn.cast(jnp.concatenate([nn.cast(deter), nn.cast(x)], -1))
    for i in range(self.layers):
      x = self.sub(f'hid{i}', nn.Linear, self.hidden)(x)
      x = nn.act(self.act)(self.sub(f'hid{i}norm', nn.Norm, self.norm)(x))
    x = f32(self.sub('gru', nn.Linear, 3 * self.deter)(x))
    reset, cand, update = jnp.split(x, 3, -1)
    reset = jax.nn.sigmoid(reset)
    cand = jnp.tanh(reset * cand)
    update = jax.nn.sigmoid(update - 1)
    return update * cand + (1 - update) * f32(deter)


class Telescoper(agentlib.Agent):

  def __init__(self, obs_space, act_space, config):
    assert not config.mapmodel.enabled, 'the Telescoper has its own slow levels'
    assert not config.manager.enabled, 'the Telescoper has its own managers'
    assert not config.curiosity.enabled, 'curiosity is not part of the design'
    assert not config.valid.mask, 'the rule mask counts as cheating'
    super().__init__(obs_space, act_space, config)
    self.scales.update({
        k: float(config.loss_scales[k]) for k in ('tmem', 'tvq', 'tmgr')})
    if self._known:
      assert 'known' in obs_space, 'known goals need env.craftax.known_obs True'
      self.scales['tknown'] = float(config.loss_scales['tknown'])

  # --- construction --------------------------------------------------------

  def _extra_modules(self):
    """Called by Agent.__init__ just before the optimizer is built."""
    c = self.config
    tc = c.tele
    self._L = int(tc.levels)
    assert self._L >= 2, self._L
    self._levels = list(range(2, self._L + 1))
    r = c.dyn[c.dyn.typ]
    self._stoch_dim = int(r.stoch) * int(r.classes)
    self._feat1_dim = int(r.deter) + self._stoch_dim
    assert c.enc.typ == 'simple' and not self.enc.imgkeys, 'vector obs only'
    self._tok_dim = int(c.enc[c.enc.typ].units)
    self._ratio = int(tc.ratio)
    self._D = int(tc.deter)
    self._period = {i: self._ratio ** (i - 1) for i in self._levels}
    periods = [int(p) for p in tc.periods if int(p) > 0]   # [0]: the default
    if periods:
      # Explicit tick periods for levels 2..L. Each must be a whole number of
      # the lower level's ticks, so an upper level ticks only when the one
      # below just ticked (_slow_step).
      assert len(periods) == len(self._levels), (tc.periods, self._L)
      self._period = {i: p for i, p in zip(self._levels, periods)}
      low = 1
      for i in self._levels:
        assert self._period[i] > low and self._period[i] % low == 0, (
            'each period must be a multiple of the one below', tc.periods)
        low = self._period[i]
    self._cap = {i: int(tc.hold_ticks) * self._period[i] for i in self._levels}
    self._codes = int(tc.codes)
    self._ahead = [int(h) for h in tc.ahead]
    self._back = [int(h) for h in tc.back]
    self._code_reach = float(tc.code_reach)
    self._code_beta = float(tc.code_beta)
    self._goal_reward = float(tc.goal_reward)
    self._reach_bonus = float(tc.reach_bonus)
    self._goal_weight = float(tc.goal_weight)
    self._mgr_actent = float(tc.actent)
    self._mgr_stride = int(tc.mgr_stride)
    T = int(c.batch_length)
    # Level k's codes are changes of RSSM_(k-1), so its window scales with
    # that level's period (RSSM1's is 1); at the default periods this is
    # code_window * ratio^(k-2).
    lowper = lambda k: 1 if k == 2 else self._period[k - 1]
    self._window = {
        k: min(int(tc.code_window) * lowper(k), T - 1) for k in self._levels}
    # The two gates (docs/design-gated-goals.md §2). Gate 1: only clips with
    # more achievements than the running rate move the codes. Gate 2: no goal
    # counts as reached before min_hold ticks of what it is measured on
    # (level 2: steps; level k: RSSM_(k-1)'s ticks), in real play and dreams.
    # Known goals (docs/design-known-goals.md): level 2 picks one of 16 goals
    # with plain-word meanings (craftax_known) instead of a learned code, to
    # test the manager on a menu whose options are known to differ.
    assert str(tc.goals) in ('learned', 'known'), tc.goals
    self._known = str(tc.goals) == 'known'
    if self._known:
      assert self._L == 2, 'known goals replace level 2 codes: levels 2 only'
      assert self._codes == craftax_known.N, (self._codes, craftax_known.N)
    self._code_gate = str(tc.code_gate)
    assert self._code_gate in ('none', 'rate'), tc.code_gate
    self._hold = {k: int(tc.min_hold) * lowper(k) for k in self._levels}
    for k in self._levels:
      assert self._hold[k] < self._cap[k], (
          f'level {k}: a {self._hold[k]}-step hold leaves no room before the '
          f'{self._cap[k]}-step cap')
    for i in self._levels:
      assert T % self._period[i] == 0 or self._period[i] > T, (
          'every tick period must divide batch_length or exceed it')
      # Step counts live in the bf16 carry, exact only up to 256: a longer
      # window would never close.
      assert self._period[i] <= 256, 'at ratio 4, at most 5 levels'
      # A level trains on pairs of its own ticks in one replay row (the slim
      # targets below); with no pair it would never learn.
      assert self._period[i] * min(self._ahead) < T, (
          f'level {i} ticks every {self._period[i]} steps: batch_length {T} '
          'holds no ahead/recall pair, so it would never train')

    vec = lambda n: elements.Space(np.float32, (n,))
    self.slow, self.shead, self.gnet, self.gbook, self.mgr = {}, {}, {}, {}, {}
    self.gnorms = {}
    for i in self._levels:
      self.slow[i] = SlowLevel(
          deter=self._D, hidden=int(tc.hidden), layers=int(tc.layers),
          proj=int(tc.proj) if i == 2 else 0, name=f'slow{i}')
      adim = self._stoch_dim if i == 2 else self._D
      bdim = self._tok_dim if i == 2 else self._D
      spaces = {**{f'a{h}': vec(adim) for h in self._ahead},
                **{f'b{h}': vec(bdim) for h in self._back}}
      self.shead[i] = embodied.jax.MLPHead(
          spaces, {k: 'mse' for k in spaces}, **c.memhead, name=f'shead{i}')
      if not self._known_at(i):
        self.gnet[i] = goalcodes.GoalNet(
            self._lowdim(i), dim=int(tc.code_dim), name=f'gnet{i}')
        self.gbook[i] = goalcodes.GoalBook(
            codes=self._codes, dim=int(tc.code_dim),
            decay=float(tc.code_decay), name=f'gbook{i}')
      self.mgr[i] = embodied.jax.MLPHead(
          elements.Space(np.int32, (), 0, self._codes), 'categorical',
          **c.policy, name=f'mgr{i}')
      self.gnorms[i] = (
          embodied.jax.Normalize(**c.retnorm, name=f'gretnorm{i}'),
          embodied.jax.Normalize(**c.valnorm, name=f'gvalnorm{i}'),
          embodied.jax.Normalize(**c.advnorm, name=f'gadvnorm{i}'))
    # Built only with the gate, so ungated checkpoints keep their layout.
    if self._code_gate == 'rate':
      self.arate = goalcodes.AchievementRate(name='arate')
    if self._known:
      # Known goals in dreams: the 16 quantities predicted from RSSM1's
      # (stop-gradient) state, trained on the observed ones, like the v1
      # manager's goal-progress head.
      self.khead = embodied.jax.MLPHead(
          vec(craftax_known.N), **c.gphihead, name='khead')

    scalar = elements.Space(np.float32, ())
    vkw = dict(c.value)
    vout = vkw.pop('output')
    vspace = {'game': scalar, **{f'goal{k}': scalar for k in self._levels}}
    vouts = {k: vout for k in vspace}
    self.tval = embodied.jax.MLPHead(vspace, vouts, **vkw, name='tval')
    self.tslowval = embodied.jax.SlowModel(
        embodied.jax.MLPHead(vspace, vouts, **vkw, name='tslowval'),
        source=self.tval, **c.slowvalue)

    # The stock single-head critic is replaced by tval; never called, so it
    # never gets parameters. The codebooks move by moving average, like v2's.
    self.modules.remove(self.val)
    mods = [self.tval]
    for i in self._levels:
      mods += [self.slow[i], self.shead[i], self.mgr[i]]
      if i in self.gnet:
        mods.append(self.gnet[i])
    if self._known:
      mods.append(self.khead)
    return mods

  def _known_at(self, i):
    return self._known and i == 2

  def _lowdim(self, i):
    """Width of what goal i is measured on: RSSM_(i-1)'s state, or the 16
    known quantities."""
    if self._known_at(i):
      return craftax_known.N
    return self._feat1_dim if i == 2 else self._D

  @property
  def policy_keys(self):
    keys = ['enc', 'dyn', 'dec', 'pol']
    for i in self._levels:
      keys += [f'slow{i}', f'mgr{i}', f'gnet{i}', f'gbook{i}']
    return '^(' + '|'.join(keys) + ')/'

  @property
  def ext_space(self):
    spaces = {}
    spaces['consec'] = elements.Space(np.int32)
    spaces['stepid'] = elements.Space(np.uint8, 20)
    for i in self._levels:
      # The goal AC_i handed down at each step and the steps since it was
      # set: dreams resume them, and the replay value loss reads them.
      spaces[f'goal{i}'] = elements.Space(np.int32, (), 0, self._codes)
      spaces[f'gphase{i}'] = elements.Space(np.int32, (), 0, self._cap[i])
    if self.config.replay_context:
      entries = dict(
          enc=self.enc.entry_space,
          dyn=self.dyn.entry_space,
          dec=self.dec.entry_space,
          tele=self._tele_entry_space())
      spaces.update(elements.tree.flatdict(entries))
    return spaces

  def _tele_entry_space(self):
    # float32, 4 KB a step per level. float16 would halve it, but XLA on the
    # 5090 (jax 0.4.33) cannot compile the bf16 -> f16 conversion.
    out = {}
    for i in self._levels:
      out[f'deter{i}'] = elements.Space(np.float32, (self._D,))
      out[f'count{i}'] = elements.Space(np.float32, (1,))
    return out

  # --- carries -------------------------------------------------------------

  def _slow_keys(self):
    return tuple(f'{k}{i}' for i in self._levels
                 for k in ('deter', 'xsum', 'm', 'asum', 'count', 'n'))

  def _indim(self, i):
    if i > 2:
      return self._D
    return int(self.config.tele.proj) or self._feat1_dim

  def _tele_initial(self, B):
    z = lambda *s: jnp.zeros((B, *s), f32)
    c = {}
    for i in self._levels:
      c[f'deter{i}'] = z(self._D)
      c[f'xsum{i}'] = z(self._indim(i))
      c[f'm{i}'] = z(1)
      c[f'asum{i}'] = z(self._n_act)
      c[f'count{i}'] = z(1)
      c[f'n{i}'] = z(1)
      c[f'gstart{i}'] = z(self._lowdim(i))
      c[f'goal{i}'] = jnp.zeros((B,), i32)
      c[f'gphase{i}'] = jnp.zeros((B,), i32)
    return nn.cast(c)

  def init_policy(self, batch_size):
    zeros = lambda x: jnp.zeros((batch_size, *x.shape), x.dtype)
    return (
        self.enc.initial(batch_size),
        self.dyn.initial(batch_size),
        self.dec.initial(batch_size),
        self._tele_initial(batch_size),
        jax.tree.map(zeros, self.act_space))

  def _tele_truncate(self, entries, carry):
    """Resume the slow levels from the replay context.

    Each level's state and its step within the window come back exactly; the
    window sums are not stored, so the first window of a resumed chunk averages
    the steps it has (as RSSM-2 does in agent.py).
    """
    out = dict(carry)
    for i in self._levels:
      out[f'deter{i}'] = nn.cast(f32(entries[f'deter{i}'][:, -1]))
      out[f'count{i}'] = nn.cast(f32(entries[f'count{i}'][:, -1]))
      for k in ('xsum', 'm', 'asum', 'n'):
        out[f'{k}{i}'] = jnp.zeros_like(carry[f'{k}{i}'])
    return out

  # --- the shared step -----------------------------------------------------

  def _slow_step(self, c, feat1, act1h, reset):
    """One env step of every slow level, bottom-up.

    feat1 (B, F) is RSSM1's state after this step's update (stop-gradient),
    act1h (B, A) the one-hot action that led to it, reset (B,) the episode
    start. Level i accumulates its input and, when its window of
    period[i] steps (counted from the episode start) is in, ticks once; the
    state every step reads is the last closed window, possibly including the
    step itself. Level i+1 takes level i's state right after that update, so
    whenever level i+1 ticks every level below has just ticked too. Returns
    the new carry (slow keys only) and which levels closed a window.
    """
    keep = f32(~reset)[:, None]
    x = self.slow[2].project(sg(f32(feat1)))
    add = jnp.ones_like(keep)           # level 2: RSSM1 is new every step
    out, closed = {}, {}
    for i in self._levels:
      per = float(self._period[i])
      prev = jnp.where(reset[:, None], 0.0, f32(c[f'deter{i}']))
      # The window mean is over the lower level's states, one term per lower
      # tick (4 at ratio 4): a held state is not counted again every step, and
      # the bf16 sum stays short (a 256-step sum would round small inputs
      # away).
      xsum = f32(c[f'xsum{i}']) * keep + x * add
      m = f32(c[f'm{i}']) * keep + add
      # On a reset step the action is the previous episode's last one.
      asum = (f32(c[f'asum{i}']) + f32(act1h)) * keep
      count = f32(c[f'count{i}']) * keep + 1.0
      n = f32(c[f'n{i}']) * keep + 1.0
      inp = jnp.concatenate(
          [x, xsum / jnp.maximum(m, 1.0), asum / n], -1)
      new = self.slow[i].tick(prev, inp)
      cl = count[:, 0] >= per
      deter = jnp.where(cl[:, None], new, prev)
      zero = lambda v: jnp.where(cl[:, None], jnp.zeros_like(v), v)
      out.update(nn.cast({
          f'deter{i}': deter, f'xsum{i}': zero(xsum), f'm{i}': zero(m),
          f'asum{i}': zero(asum), f'count{i}': zero(count), f'n{i}': zero(n)}))
      closed[i] = cl
      x = sg(deter)
      add = f32(cl)[:, None]
    return out, closed

  def _low(self, i, feat1, sc):
    """What goal i is measured on, at one step: RSSM_(i-1)'s state."""
    return f32(feat1) if i == 2 else f32(sc[f'deter{i - 1}'])

  def _moved(self, i, closed):
    """Whether what goal i is measured on can have changed this step.

    RSSM1 changes every step; RSSM_(i-1) only when it ticks. Between its
    ticks the change since a goal was set can be exactly zero, and a zero
    change still encodes to some unit vector that may sit nearest a code:
    without this a goal could count as reached with nothing happening.
    """
    if i == 2:
      return True
    return closed[i - 1]

  def _progress(self, i, low, gstart, goal):
    if self._known_at(i):
      return known_progress(low, gstart, goal)
    return goalcodes.progress(
        self.gnet[i], self.gbook[i], f32(low) - f32(gstart), goal,
        self._code_reach)

  def _gfeat(self, k, goal, phase):
    """Goal k (handed down by AC_k) and how far into its hold it is."""
    bucket = jnp.minimum(phase * PHASES // self._cap[k], PHASES - 1)
    return nn.cast(jnp.concatenate([
        jax.nn.one_hot(goal, self._codes),
        jax.nn.one_hot(bucket, PHASES)], -1))

  def _act_in(self, ft, goal2, phase2):
    return jnp.concatenate([nn.cast(ft), self._gfeat(2, goal2, phase2)], -1)

  def _mgr_in(self, i, ft, deter_i, goal_up, phase_up):
    """AC_i reads RSSM1, its own RSSM_i, and the goal AC_(i+1) gave it."""
    parts = [nn.cast(ft), nn.cast(sg(f32(deter_i)))]
    if i < self._L:
      parts.append(self._gfeat(i + 1, goal_up, phase_up))
    return jnp.concatenate(parts, -1)

  def _critic_in(self, ft, dts, goals, phases):
    """The union of what the actors see: RSSM1, every RSSM_i, every goal."""
    parts = [nn.cast(ft)]
    parts += [nn.cast(sg(f32(dts[i]))) for i in self._levels]
    parts += [self._gfeat(k, goals[k], phases[k]) for k in self._levels]
    return jnp.concatenate(parts, -1)

  # --- acting --------------------------------------------------------------

  def policy(self, carry, obs, mode='train'):
    self._greedy = (mode == 'greedy')
    (enc_carry, dyn_carry, dec_carry, tc, prevact) = carry
    kw = dict(training=False, single=True)
    reset = obs['is_first']
    enc_carry, enc_entry, tokens = self.enc(enc_carry, obs, reset, **kw)
    dyn_carry, dyn_entry, feat = self.dyn.observe(
        dyn_carry, tokens, prevact, reset, **kw)
    dec_entry = {}
    if dec_carry:
      dec_carry, dec_entry, recons = self.dec(dec_carry, feat, reset, **kw)
    ft = self.feat2tensor(feat)
    feat1 = sg(f32(ft))
    act1h = jax.nn.one_hot(prevact['action'], self._n_act)
    sc, closed = self._slow_step(tc, feat1, act1h, reset)
    new = {**tc, **sc}
    goals, phases, upper = {}, {}, None
    seen = {}
    for i in reversed(self._levels):      # top-down: the cascade
      # Known goals are judged on the observed quantities in real play.
      low = (f32(obs['known']) if self._known_at(i)
             else self._low(i, feat1, sc))
      prog, hit = self._progress(i, low, tc[f'gstart{i}'], tc[f'goal{i}'])
      hit = hit & (tc[f'gphase{i}'] > 0) & self._moved(i, closed)
      if self._hold[i]:   # gphase here is the steps since the goal was set
        hit = hit & (tc[f'gphase{i}'] >= self._hold[i])
      seen[i] = (low, prog, hit, jnp.linalg.norm(
          low - f32(tc[f'gstart{i}']), axis=-1))
      decide = reset | hit | (tc[f'gphase{i}'] >= self._cap[i])
      if upper is not None:
        decide = decide | upper
      x = self._mgr_in(i, ft, sc[f'deter{i}'], goals.get(i + 1),
                       phases.get(i + 1))
      pick = self._choose(self.mgr[i](x, 1))
      goal = jnp.where(decide, pick, tc[f'goal{i}'])
      phase = jnp.where(decide, 0, tc[f'gphase{i}'])
      gstart = jnp.where(decide[:, None], low, f32(tc[f'gstart{i}']))
      new.update({f'goal{i}': goal, f'gphase{i}': phase + 1,
                  f'gstart{i}': nn.cast(gstart)})
      goals[i], phases[i], upper = goal, phase, decide
    policy = self.pol(self._act_in(ft, goals[2], phases[2]), bdims=1)
    act = jax.tree.map(self._choose, policy)
    out = {}
    out['finite'] = elements.tree.flatdict(jax.tree.map(
        lambda x: jnp.isfinite(x).all(range(1, x.ndim)),
        dict(obs=obs, carry=carry, tokens=tokens, feat=feat, act=act)))
    if mode == 'probe':
      out['policy_prob'] = jax.nn.softmax(policy['action'].logits, -1)
      # What each level's reach test saw (tools/gate_probe.py): the state it
      # measures, the cosine to the held goal, the hit, and how far the state
      # had moved since the goal was set.
      for i, (low, prog, hit, size) in seen.items():
        out[f'low{i}'], out[f'gprog{i}'] = low, prog
        out[f'ghit{i}'], out[f'gsize{i}'] = f32(hit), size
    for i in self._levels:
      out[f'goal{i}'] = goals[i]
      out[f'gphase{i}'] = phases[i]
    carry = (enc_carry, dyn_carry, dec_carry, new, act)
    if self.config.replay_context:
      entries = dict(enc=enc_entry, dyn=dyn_entry, dec=dec_entry,
                     tele=self._tele_entries(new))
      out.update(elements.tree.flatdict(entries))
    return carry, act, out

  def _tele_entries(self, c):
    out = {}
    for i in self._levels:
      out[f'deter{i}'] = f32(c[f'deter{i}'])
      out[f'count{i}'] = f32(c[f'count{i}'])
    return out

  # --- training ------------------------------------------------------------

  def train(self, carry, data):
    carry, obs, prevact, stepid = self._apply_replay_context(carry, data)
    metrics, (carry, entries, outs, mets) = self.opt(
        self.loss, carry, obs, prevact, training=True, has_aux=True)
    metrics.update(mets)
    self.tslowval.update()
    outs = {}
    if self.config.replay_context:
      updates = elements.tree.flatdict(dict(
          stepid=stepid, enc=entries[0], dyn=entries[1], dec=entries[2],
          tele=entries[3]))
      B, T = obs['is_first'].shape
      assert all(x.shape[:2] == (B, T) for x in updates.values()), (
          (B, T), {k: v.shape for k, v in updates.items()})
      outs['replay'] = updates
    carry = (*carry, {k: data[k][:, -1] for k in self.act_space})
    return carry, outs, metrics

  def _apply_replay_context(self, carry, data):
    (enc_carry, dyn_carry, dec_carry, tc, prevact) = carry
    carry = (enc_carry, dyn_carry, dec_carry, tc)
    stepid = data['stepid']
    keys = list(self.obs_space)
    keys += [f'{k}{i}' for i in self._levels for k in ('goal', 'gphase')]
    obs = {k: data[k] for k in keys}
    prepend = lambda x, y: jnp.concatenate([x[:, None], y[:, :-1]], 1)
    prevact = {k: prepend(prevact[k], data[k]) for k in self.act_space}
    if not self.config.replay_context:
      return carry, obs, prevact, stepid
    K = self.config.replay_context
    nested = elements.tree.nestdict(data)
    entries = [nested.get(k, {}) for k in ('enc', 'dyn', 'dec', 'tele')]
    lhs = lambda xs: jax.tree.map(lambda x: x[:, :K], xs)
    rhs = lambda xs: jax.tree.map(lambda x: x[:, K:], xs)
    rep_carry = (
        self.enc.truncate(lhs(entries[0]), enc_carry),
        self.dyn.truncate(lhs(entries[1]), dyn_carry),
        self.dec.truncate(lhs(entries[2]), dec_carry),
        self._tele_truncate(lhs(entries[3]), tc))
    rep_obs = {k: rhs(data[k]) for k in keys}
    rep_prevact = {k: data[k][:, K - 1: -1] for k in self.act_space}
    rep_stepid = rhs(stepid)
    first_chunk = (data['consec'][:, 0] == 0)
    carry, obs, prevact, stepid = jax.tree.map(
        lambda normal, replay: nn.where(first_chunk, replay, normal),
        (carry, rhs(obs), rhs(prevact), rhs(stepid)),
        (rep_carry, rep_obs, rep_prevact, rep_stepid))
    return carry, obs, prevact, stepid

  def loss(self, carry, obs, prevact, training):
    enc_carry, dyn_carry, dec_carry, tc = carry
    reset = obs['is_first']
    B, T = reset.shape
    losses, metrics = {}, {}

    # World model: exactly the stock agent's.
    enc_carry, enc_entries, tokens = self.enc(
        enc_carry, obs, reset, training)
    dyn_carry, dyn_entries, los, repfeat, mets = self.dyn.loss(
        dyn_carry, tokens, prevact, reset, training)
    losses.update(los)
    metrics.update(mets)
    dec_carry, dec_entries, recons = self.dec(
        dec_carry, repfeat, reset, training)
    inp = sg(self.feat2tensor(repfeat), skip=self.config.reward_grad)
    losses['rew'] = self.rew(inp, 2).loss(obs['reward'])
    con = f32(~obs['is_terminal'])
    if self.config.contdisc:
      con *= 1 - 1 / self.config.horizon
    losses['con'] = self.con(self.feat2tensor(repfeat), 2).loss(con)
    for key, recon in recons.items():
      space, value = self.obs_space[key], obs[key]
      assert value.dtype == space.dtype, (key, space, value.dtype)
      target = f32(value) / 255 if agentlib.isimage(space) else value
      losses[key] = recon.loss(sg(target))

    # The slow levels, scanned over the chunk with the acting step.
    feat1 = f32(sg(self.feat2tensor(repfeat)))
    act1h = jax.nn.one_hot(prevact['action'], self._n_act)
    skeys = self._slow_keys()
    sc = nn.cast({k: tc[k] for k in skeys})

    def slowstep(c, xs):
      c, closed = self._slow_step(c, *xs)
      return c, (c, closed)

    sc, (seq, closed) = nj.scan(slowstep, sc, (feat1, act1h, reset), axis=1)
    tc = {**tc, **sc}
    deters = {i: f32(seq[f'deter{i}']) for i in self._levels}
    tele_entries = {}
    for i in self._levels:
      tele_entries[f'deter{i}'] = deters[i]
      tele_entries[f'count{i}'] = f32(seq[f'count{i}'])

    # Slow-level targets: level 2 predicts RSSM1's stochastic state (as
    # probabilities) and recalls the encoder embedding; levels 3+ predict and
    # recall the state of the level below. Graded from window closes, within
    # one episode; closes h ticks apart are exactly h * period steps apart.
    cs = jnp.cumsum(f32(reset), 1)
    probs1 = sg(f32(jax.nn.softmax(f32(repfeat['logit']), -1))).reshape(
        (B, T, -1))
    tok = sg(f32(tokens)).reshape((B, T, -1))
    tmem = 0.0
    for i in self._levels:
      per = self._period[i]
      wc = f32(closed[i])
      heads = self.shead[i](nn.cast(seq[f'deter{i}']), 2)
      atgt = probs1 if i == 2 else sg(deters[i - 1])
      btgt = tok if i == 2 else sg(deters[i - 1])
      fl, fn, rl, rn = 0.0, 0.0, 0.0, 0.0
      for h in self._ahead:
        d = h * per
        if d >= T:
          continue
        ok = wc[:, :-d] * wc[:, d:] * f32(cs[:, d:] == cs[:, :-d])
        lh = heads[f'a{h}'].loss(
            jnp.concatenate([atgt[:, d:], atgt[:, -d:]], 1))
        fl = fl + (lh[:, :-d] * ok).sum()
        fn = fn + ok.sum()
      for h in self._back:
        d = h * per
        if d >= T:
          continue
        ok = wc[:, d:] * wc[:, :-d] * f32(cs[:, d:] == cs[:, :-d])
        lh = heads[f'b{h}'].loss(
            jnp.concatenate([btgt[:, :d], btgt[:, :-d]], 1))
        rl = rl + (lh[:, d:] * ok).sum()
        rn = rn + ok.sum()
      ahead, back = fl / jnp.maximum(fn, 1.0), rl / jnp.maximum(rn, 1.0)
      tmem = tmem + ahead + back
      metrics[f'tele/l{i}_ahead'] = ahead
      metrics[f'tele/l{i}_back'] = back
      metrics[f'tele/l{i}_pairs'] = fn + rn
      metrics[f'tele/l{i}_absdeter'] = jnp.abs(deters[i]).mean()
    losses['tmem'] = jnp.full((B, T), tmem, f32)

    # Goal codebooks: level k's codes are change-types of RSSM_(k-1)'s state.
    tvq = jnp.zeros((B, T), f32)
    rbar = self.arate.read() if self._code_gate == 'rate' else None
    for k in self._levels:
      if self._known_at(k):
        continue                          # no codes to learn at this level
      low = feat1 if k == 2 else sg(deters[k - 1])
      w = min(self._window[k], T - 1)     # report batches are shorter
      delta = (low[:, w:] - low[:, :-w]).reshape((-1, low.shape[-1]))
      valid = f32((cs[:, w:] - cs[:, :-w]) == 0).reshape(-1)
      gated = None
      if rbar is not None:
        # Gate 1: more achievements in the clip than the running rate
        # expects over w steps. At rbar 0 (the start) any achievement passes.
        n = goalcodes.clip_achievements(obs['reward'], w).reshape(-1)
        gated = valid * f32(n > rbar * w)
      vq, vmets = goalcodes.vq_loss(
          self.gnet[k], self.gbook[k], delta, valid, self._code_beta,
          update=training, gated=gated)
      tvq = tvq + jnp.concatenate(
          [vq.reshape((B, T - w)), jnp.zeros((B, w), f32)], 1)
      metrics.update(prefix(vmets, f'tele/codes{k}'))
    if rbar is not None:
      metrics['tele/ach_rate'] = rbar
      if training:
        self.arate.update(obs['reward'])
    losses['tvq'] = tvq

    kpred = None
    if self._known:
      # The known quantities from RSSM1's state: the dreams' reach test.
      kdist = self.khead(nn.cast(feat1), 2)
      ktrue = f32(obs['known'])
      losses['tknown'] = kdist.loss(ktrue)
      kpred = sg(f32(kdist.pred()))
      metrics['tele/known_abserr'] = jnp.abs(kpred - ktrue).mean()

    shapes = {k: v.shape for k, v in losses.items()}
    assert all(x == (B, T) for x in shapes.values()), ((B, T), shapes)

    # Imagination: one RSSM1 dream; every level resumes its replay state.
    K = min(self.config.imag_last or T, T)
    H = self.config.imag_length
    N = B * K
    starts = self.dyn.starts(dyn_entries, dyn_carry, K)
    flat = lambda x: x[:, -K:].reshape((N, *x.shape[2:]))
    first = jax.tree.map(
        lambda x: x[:, -K:].reshape((N, 1, *x.shape[2:])), repfeat)
    sstart = {k: flat(seq[k]) for k in skeys}
    tpos = jnp.arange(T - K, T)[None, :]
    goal0, phase0, gstart0, gprog0 = {}, {}, {}, {}
    feat1_0 = flat(feat1)
    for i in self._levels:
      # A goal set before this chunk began has no start state in it: progress
      # is then measured from the chunk's first step. Its step count stays the
      # true one, so the hold runs out when it did while acting and the actor
      # and critic see the bucket they saw. (Goal 2's 16-step hold always fits
      # in the chunk before the dream starts; goals 4 and 5 often do not.)
      src, _ = agentlib.goal_start(tpos, obs[f'gphase{i}'][:, -K:])
      if self._known_at(i):
        # Dreams judge known goals on the head's predictions throughout, so
        # the start is the prediction too, not the observed value.
        low = kpred
      else:
        low = feat1 if i == 2 else sg(deters[i - 1])
      gstart0[i] = jnp.take_along_axis(low, src[..., None], 1).reshape(
          (N, -1))
      goal0[i] = flat(obs[f'goal{i}'])
      phase0[i] = flat(obs[f'gphase{i}'])
      now0 = (flat(kpred) if self._known_at(i)
              else self._low(i, feat1_0, sstart))
      gprog0[i] = sg(self._progress(i, now0, gstart0[i], goal0[i])[0])

    def act1(dc, goal2, phase2):
      ft = self.feat2tensor(dc)
      return agentlib.sample(self.pol(self._act_in(ft, goal2, phase2), 1))

    noreset = jnp.zeros((N,), bool)

    def dream(carry, _):
      dc = {k: carry[k] for k in ('deter', 'stoch')}
      action = act1(sg(dc), carry['goal2'], carry['gphase2'])
      dc, (feat, action) = self.dyn.imagine(
          dc, action, 1, training, single=True)
      ft = self.feat2tensor(sg(feat))
      f1 = f32(sg(ft))
      a1h = jax.nn.one_hot(action['action'], self._n_act)
      sc, closed = self._slow_step(
          {k: carry[k] for k in skeys}, f1, a1h, noreset)
      new = {**carry, **dc, **sc}
      grew, hits, upper = {}, {}, None
      for i in reversed(self._levels):
        if self._known_at(i):
          low = f32(sg(self.khead(nn.cast(f1), 1).pred()))
        else:
          low = self._low(i, f1, sc)
        prog, hit = self._progress(
            i, low, carry[f'gstart{i}'], carry[f'goal{i}'])
        hit = hit & self._moved(i, closed)
        since = carry[f'gphase{i}'] + 1     # steps since the goal was set
        if self._hold[i]:
          hit = hit & (since >= self._hold[i])
        grew[i] = (self._goal_reward * (prog - carry[f'gprog{i}'])
                   + self._reach_bonus * f32(hit))
        hits[i] = f32(hit)
        decide = hit | (since >= self._cap[i])
        if upper is not None:
          decide = decide | upper
        x = self._mgr_in(i, ft, sc[f'deter{i}'], new.get(f'goal{i + 1}'),
                         new.get(f'gphase{i + 1}'))
        pick = self.mgr[i](x, 1).sample(nj.seed())
        new[f'goal{i}'] = jnp.where(decide, pick, carry[f'goal{i}'])
        new[f'gphase{i}'] = jnp.where(decide, 0, since)
        new[f'gstart{i}'] = jnp.where(
            decide[:, None], low, carry[f'gstart{i}'])
        # A new goal's progress starts at what a zero change scores against
        # its code, so the next step pays only the change actually made.
        prog0 = self._progress(i, low, low, new[f'goal{i}'])[0]
        new[f'gprog{i}'] = jnp.where(decide, prog0, prog)
        upper = decide
      goals = {i: new[f'goal{i}'] for i in self._levels}
      phases = {i: new[f'gphase{i}'] for i in self._levels}
      dts = {i: f32(sc[f'deter{i}']) for i in self._levels}
      return new, (feat, action, goals, phases, grew, hits, dts)

    carry0 = {**nn.cast(starts), **sstart}
    for i in self._levels:
      carry0.update({f'goal{i}': goal0[i], f'gphase{i}': phase0[i],
                     f'gstart{i}': f32(gstart0[i]), f'gprog{i}': gprog0[i]})
    end, outs = nj.scan(dream, carry0, (), H, axis=1)
    feat, action, goals, phases, grew, hits, dts = outs
    imgfeat = concat([sg(first, skip=self.config.ac_grads), sg(feat)], 1)
    head = lambda x0, xs: jnp.concatenate([x0[:, None], xs], 1)
    goals = {i: head(goal0[i], goals[i]) for i in self._levels}
    phases = {i: head(phase0[i], phases[i]) for i in self._levels}
    grew = {i: head(jnp.zeros_like(grew[i][:, 0]), sg(grew[i]))
            for i in self._levels}
    hits = {i: head(jnp.zeros_like(hits[i][:, 0]), hits[i])
            for i in self._levels}
    dts = {i: head(f32(sstart[f'deter{i}']), dts[i]) for i in self._levels}
    last = act1(jax.tree.map(lambda x: x[:, -1], imgfeat),
                goals[2][:, -1], phases[2][:, -1])
    imgact = concat([action, jax.tree.map(lambda x: x[:, None], last)], 1)
    assert all(x.shape[:2] == (N, H + 1) for x in jax.tree.leaves(imgfeat))
    assert all(x.shape[:2] == (N, H + 1) for x in jax.tree.leaves(imgact))

    inp = self.feat2tensor(imgfeat)
    rew = self.rew(inp, 2).pred()
    con = self.con(inp, 2).prob(1)
    cinp = self._critic_in(inp, dts, goals, phases)
    value, slow = self.tval(cinp, 2), self.tslowval(cinp, 2)
    streams = {'game': (rew, value['game'], slow['game'], self.retnorm,
                        self.valnorm, self.advnorm, 1.0)}
    for k in self._levels:
      # Only AC1 acts here: it follows game + goal 2. The other goal heads
      # learn their values on the same dream (weight 0) for the managers.
      rn, vn, an = self.gnorms[k]
      streams[f'goal{k}'] = (
          grew[k], value[f'goal{k}'], slow[f'goal{k}'], rn, vn, an,
          self._goal_weight if k == 2 else 0.0)
    los, imgout, mets = agentlib.imag_loss_streams(
        imgact, con, self.pol(self._act_in(inp, goals[2], phases[2]), 2),
        streams,
        update=training,
        contdisc=self.config.contdisc,
        horizon=self.config.horizon,
        **self.config.imag_loss)
    losses.update({k: v.mean(1).reshape((B, K)) for k, v in los.items()})
    metrics.update(mets)
    for k in self._levels:
      metrics[f'tele/reach{k}'] = hits[k].sum(1).mean()
      metrics[f'tele/goal_rew{k}'] = grew[k].mean()
    # Only tools/mg_measure.py sets _mg_capture; training never does.
    mg = None
    if getattr(self, '_mg_capture', False):
      mg = self._mg_terms(
          inp, goals, phases, imgact, imgout, con, value, grew, hits)

    # Managers: at every mgr_stride-th dreamed state, AC_i scores each code c
    # as if set now: Q_i(c) = V_game(g_i = c) + w * V_goal(i+1)(g_i = c),
    # each in units of its own return spread, and follows the exact gradient
    # sum_c pi(c) A(c). The goal it hands down never pays it.
    idx = list(range(0, H, self._mgr_stride))
    pick = lambda x: x[:, idx]
    ftI = pick(inp)
    dtsI = {i: pick(dts[i]) for i in self._levels}
    goalsI = {i: pick(goals[i]) for i in self._levels}
    phasesI = {i: pick(phases[i]) for i in self._levels}
    weight = sg(pick(imgout['weight']))
    G = self._codes
    I = len(idx)
    btile = lambda x: jnp.broadcast_to(
        x[..., None, :], (*x.shape[:-1], G, x.shape[-1]))
    gtile = lambda x: jnp.broadcast_to(x[..., None], (*x.shape, G))
    voff, vscale = self.valnorm.stats()
    tmgr = 0.0
    for i in self._levels:
      gl = {k: gtile(goalsI[k]) for k in self._levels}
      pl = {k: gtile(phasesI[k]) for k in self._levels}
      gl[i] = jnp.broadcast_to(jnp.arange(G, dtype=i32), (N, I, G))
      pl[i] = jnp.zeros((N, I, G), i32)
      heads = self.tval(self._critic_in(
          btile(ftI), {k: btile(dtsI[k]) for k in self._levels}, gl, pl), 3)
      q = (f32(heads['game'].pred()) * vscale + voff) / imgout['rscale/game']
      if i < self._L:
        goff, gscale = self.gnorms[i + 1][1].stats()
        q = q + self._goal_weight * (
            f32(heads[f'goal{i + 1}'].pred()) * gscale + goff
        ) / imgout[f'rscale/goal{i + 1}']
      dist = self.mgr[i](self._mgr_in(
          i, ftI, dtsI[i], goalsI.get(i + 1), phasesI.get(i + 1)), 2)
      probs = jax.nn.softmax(f32(dist.logits), -1)
      adv = sg(q - (probs * q).sum(-1, keepdims=True))
      ent = dist.entropy()
      tmgr = tmgr + (weight * -(
          (probs * adv).sum(-1) + self._mgr_actent * ent)).mean(1)
      metrics[f'tele/mgr{i}_ent'] = ent.mean()
      metrics[f'tele/mgr{i}_qspread'] = q.std(-1).mean()
      decided = (phases[i] == 0)[:, 1:]
      use = (jax.nn.one_hot(goals[i][:, 1:], G) * decided[..., None]).sum(
          (0, 1))
      use = use / jnp.maximum(use.sum(), 1.0)
      metrics[f'tele/mgr{i}_pickppl'] = jnp.exp(
          -(use * jnp.log(use + 1e-8)).sum())
    losses['tmgr'] = tmgr.reshape((B, K))

    # Replay: the game head on real steps, with the goals the agent had.
    feat = sg(repfeat, skip=self.config.repval_grad)
    last, term, rew = [obs[k] for k in ('is_last', 'is_terminal', 'reward')]
    boot = imgout['ret/game'][:, 0].reshape(B, K)
    feat, last, term, rew = jax.tree.map(
        lambda x: x[:, -K:], (feat, last, term, rew))
    rinp = self._critic_in(
        self.feat2tensor(feat), {i: deters[i][:, -K:] for i in self._levels},
        {i: obs[f'goal{i}'][:, -K:] for i in self._levels},
        {i: obs[f'gphase{i}'][:, -K:] for i in self._levels})
    los, _, mets = agentlib.repl_loss(
        last, term, rew, boot,
        self.tval(rinp, 2)['game'],
        self.tslowval(rinp, 2)['game'],
        self.valnorm,
        update=training,
        horizon=self.config.horizon,
        **self.config.repl_loss)
    losses.update(los)
    metrics.update(prefix(mets, 'reploss'))

    assert set(losses.keys()) == set(self.scales.keys()), (
        sorted(losses.keys()), sorted(self.scales.keys()))
    metrics.update({f'loss/{k}': v.mean() for k, v in losses.items()})
    loss = sum([v.mean() * self.scales[k] for k, v in losses.items()])
    carry = (enc_carry, dyn_carry, dec_carry, tc)
    entries = (enc_entries, dyn_entries, dec_entries, tele_entries)
    outs = {'tokens': tokens, 'repfeat': repfeat, 'losses': losses}
    if mg is not None:
      outs['mg'] = mg
    return loss, (carry, entries, outs, metrics)

  def _mg_terms(self, inp, goals, phases, imgact, imgout, con, value, grew,
                hits):
    """The worker's dreamed advantage split by reward, for measurement M-G.

    docs/design-gated-goals.md, Lemma S. The actor loss weighs log pi by
    c_game + c_free + c_rest: c_free is the goal stream's share from reach
    bonuses on hits one step after the goal was set (what the minimum hold
    removes), c_rest the rest of the goal stream. The lambda-return is linear
    in the rewards, so the split is exact. The stored normalisers are read,
    not updated.
    """
    disc = 1 if self.config.contdisc else 1 - 1 / self.config.horizon
    lam = self.config.imag_loss.lam
    con = f32(con)
    last, term = jnp.zeros_like(con), 1 - con
    lret = lambda r, v: agentlib.lambda_return(last, term, r, v, v, disc, lam)
    rn, vn, _ = self.gnorms[2]
    voff, vscale = vn.stats()
    val = f32(value['goal2'].pred()) * vscale + voff
    fresh = jnp.concatenate([
        jnp.zeros_like(hits[2][:, :1]), f32(phases[2][:, :-1] == 0)], 1)
    free = self._reach_bonus * f32(hits[2]) * fresh
    r_all = lret(f32(grew[2]), val)
    r_rest = lret(f32(grew[2]) - free, val)
    r_free = lret(free, jnp.zeros_like(val))
    _, scale = rn(r_all, False)
    w = self._goal_weight
    gvoff, gvscale = self.valnorm.stats()
    gval = f32(value['game'].pred()) * gvscale + gvoff
    return dict(
        x=self._act_in(inp, goals[2], phases[2]), act=imgact,
        weight=imgout['weight'],
        c_game=(imgout['ret/game'] - gval[:, :-1]) / imgout['rscale/game'],
        c_free=w * r_free / scale, c_rest=w * (r_rest - val[:, :-1]) / scale,
        r_all=r_all, r_rest=r_rest, free=free.sum(1), hits=f32(hits[2]).sum(1))
