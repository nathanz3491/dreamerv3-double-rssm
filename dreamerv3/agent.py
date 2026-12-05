import re

import chex
import elements
import embodied.jax
import embodied.jax.nets as nn
import jax
import jax.numpy as jnp
import ninjax as nj
import numpy as np
import optax

from . import afford as afflib
from . import mapmodel as mapmod
from . import rssm
from . import craftax_valid as cvalid
from . import craftax_goals as cgoals
from . import market as mktlib
from . import taste
from embodied.jax import outs as jouts

f32 = jnp.float32
i32 = jnp.int32
sg = lambda xs, skip=False: xs if skip else jax.lax.stop_gradient(xs)
sample = lambda xs: jax.tree.map(lambda x: x.sample(nj.seed()), xs)
prefix = lambda xs, p: {f'{p}/{k}': v for k, v in xs.items()}
concat = lambda xs, a: jax.tree.map(lambda *x: jnp.concatenate(x, a), *xs)
isimage = lambda s: s.dtype == np.uint8 and len(s.shape) == 3


class Counter(nj.Module):
  """A train-step counter kept with the parameters, so acting can read it too."""

  def __init__(self):
    self.n = nj.Variable(jnp.zeros, (), i32, name='n')

  def read(self):
    return self.n.read()

  def inc(self):
    self.n.write(self.n.read() + 1)


class Rarity(nj.Module):
  """How often each dimension of the observation changed, counted over the
  warm-up and then left alone (afford.rarity_weights turns the counts into the
  label's per-dimension weights).

  Freezing matters: if the weights kept following the data, an action the agent
  starts using would make its own dimension look less rare, its effect would
  shrink toward the drift level, and the gate would start suppressing the very
  action that had just become useful.
  """

  def __init__(self, size):
    self.changed = nj.Variable(jnp.zeros, (size,), f32, name='changed')
    self.steps = nj.Variable(jnp.zeros, (), f32, name='steps')

  def observe(self, delta, keep, eps):
    """delta (B, T, D) observation changes, keep (B, T) which are real
    transitions inside one episode."""
    hit = (jnp.abs(f32(delta)) > eps).astype(f32) * f32(keep)[..., None]
    self.changed.write(self.changed.read() + hit.sum((0, 1)))
    self.steps.write(self.steps.read() + f32(keep).sum())

  def weights(self, floor):
    return afflib.rarity_weights(self.changed.read(), self.steps.read(), floor,
                                 jnp)


class Agent(embodied.jax.Agent):

  banner = [
      r"---  ___                           __   ______ ---",
      r"--- |   \ _ _ ___ __ _ _ __  ___ _ \ \ / /__ / ---",
      r"--- | |) | '_/ -_) _` | '  \/ -_) '/\ V / |_ \ ---",
      r"--- |___/|_| \___\__,_|_|_|_\___|_|  \_/ |___/ ---",
  ]

  def __init__(self, obs_space, act_space, config):
    self.obs_space = obs_space
    self.act_space = act_space
    self.config = config

    # Never reach the encoder or the decoder:
    #   'ach'        achievements unlocked this step, kept in replay for the
    #                scoring tools;
    #   'goalphi'    the goal-progress head's training target;
    #   'goalreach'  read by the manager alone;
    #   'valid'      the rule flags (env.craftax.valid_obs): the label of the
    #                mask head when valid.mask is on, otherwise unused;
    #   'shape'      the potential shaping (env.craftax.survival potential):
    #                the `shp` head's target, a reward term like 'reward'.
    exclude = ('is_first', 'is_last', 'is_terminal', 'reward', 'ach',
               'goalphi', 'goalreach', 'valid', 'shape')
    enc_space = {k: v for k, v in obs_space.items() if k not in exclude}
    dec_space = {k: v for k, v in obs_space.items() if k not in exclude}
    self.enc = {
        'simple': rssm.Encoder,
    }[config.enc.typ](enc_space, **config.enc[config.enc.typ], name='enc')
    self.dyn = {
        'rssm': rssm.RSSM,
    }[config.dyn.typ](act_space, **config.dyn[config.dyn.typ], name='dyn')
    self.dec = {
        'simple': rssm.Decoder,
    }[config.dec.typ](dec_space, **config.dec[config.dec.typ], name='dec')

    self.feat2tensor = lambda x: jnp.concatenate([
        nn.cast(x['deter']),
        nn.cast(x['stoch'].reshape((*x['stoch'].shape[:-2], -1)))], -1)

    # --- RSSM-2 as a memory -----------------------------------------------
    # A second, slower recurrent model that ticks once per `tick` env steps
    # on the window's mean RSSM-1 latent and the raw actions taken. It is
    # trained with no game labels: from its state it predicts RSSM-1's latent
    # `ahead` ticks on (memfut) and recalls the observation `back` ticks ago
    # (memrec). The actor, the critic and the manager read its state.
    # (The map target, which trains RSSM-2 on hand-built map labels instead,
    # lives on family/rssm2.)
    assert config.mapmodel.target == 'memory', (
        'only the memory target is on this branch', config.mapmodel.target)
    self._use_map = bool(config.mapmodel.enabled)
    self._n_act = int(act_space['action'].high)
    if self._use_map:
      mm = config.mapmodel
      self._map_tick = int(mm.tick)
      self._map_to_actor = bool(mm.to_actor)
      r = config.dyn[config.dyn.typ]
      self._feat1_dim = int(r.deter) + int(r.stoch) * int(r.classes)
      self.mapmodel = mapmod.MapModel(
          deter=int(mm.deter), hidden=int(mm.hidden), layers=int(mm.layers),
          name='mapmodel')
      assert 'vector' in obs_space, 'memory recall reconstructs obs vector'
      self._mem_ahead = [int(h) for h in mm.ahead]
      self._mem_back = [int(h) for h in mm.back]
      fspace = elements.Space(np.float32, (self._feat1_dim,))
      vspace = elements.Space(np.float32, obs_space['vector'].shape)
      self.memfut = embodied.jax.MLPHead(
          {f'h{h}': fspace for h in self._mem_ahead},
          {f'h{h}': 'mse' for h in self._mem_ahead},
          **config.memhead, name='memfut')
      self.memrec = embodied.jax.MLPHead(
          {f'h{h}': vspace for h in self._mem_back},
          {f'h{h}': 'mse' for h in self._mem_back},
          **config.memhead, name='memrec')

    def actor2tensor(x, mapfeat=None):
      # Actor-only path. mapfeat deliberately does NOT go through feat2tensor:
      # that tensor also feeds 'rew' and 'con', and RSSM-2 must not be able to
      # change what the world model predicts as reward.
      base = self.feat2tensor(x)
      if mapfeat is None:
        return base
      mapfeat = nn.cast(mapfeat)
      if mapfeat.ndim == base.ndim - 1:       # one feature shared across the axis
        mapfeat = jnp.repeat(mapfeat[:, None], base.shape[-2], -2)
      return jnp.concatenate([base, mapfeat], -1)
    self.actor2tensor = actor2tensor

    def mapfeat(deter2):
      """(N, D2) -> (N, 1, D2): RSSM-2's state as the actor reads it.

      sg on the way out, mirroring the sg on feat1 going in: policy gradients
      must never reach RSSM-2, or its state stops being a memory of the world
      and becomes whatever raises return this batch. Only the scalar gate,
      outside the sg, learns from the actor.
      """
      return nn.cast(sg(f32(deter2))[:, None] * self.mapmodel.gate())
    self.mapfeat = mapfeat

    # --- the rule mask (B2), default off -----------------------------------
    # Counted as cheating: it reads the game's action rules. Kept so the
    # masked runs (next_notaste, next_lam0) still run with their own flags.
    # With valid.mask an impossible action gets zero probability and so zero
    # gradient: acting reads obs['valid'] (craftax_valid.valid_actions, exact
    # against the game); imagination reads a head ('feas') trained on those
    # flags, since a dream has no observation.
    self._valid_mask = 'valid' in obs_space and bool(config.valid.mask)
    if self._valid_mask:
      n = int(act_space['action'].high)
      assert n == cvalid.N_ACTIONS, (n, cvalid.N_ACTIONS)
      self.feas = embodied.jax.MLPHead(
          elements.Space(bool, (n,), 0, 2), **config.validhead, name='feas')
      self._valid_threshold = float(config.valid.threshold)

    # Taste on the manager (taste.py): an internal reward on the manager's
    # choice of goal, learned from the real return after each choice
    # (_mgr_loss_shared, _taste_mgr_evidence). The runs on this branch use
    # lam_mgr 0, where it adds exactly nothing; taste itself is studied on
    # family/taste, which also holds taste over actions.
    self._taste = bool(config.taste.enabled)
    if self._taste:
      assert config.taste.target == 'manager', (
          'taste over actions lives on family/taste', config.taste.target)

    scalar = elements.Space(np.float32, ())
    binary = elements.Space(bool, (), 0, 2)

    # --- the manager over named tech-tree goals (v1.2) ---------------------
    # docs/design-manager.md. A second actor picks one of cgoals.GOALS from
    # RSSM-1's state plus RSSM-2's state and holds it until the observation
    # shows it reached, or for `hold` steps. The bottom actor sees the goal
    # and how long it has held it, and follows two reward streams judged by
    # one two-headed critic: the game reward ('game') and the change in its
    # goal's predicted progress plus a reach bonus ('goal'). The manager is
    # judged by the game head alone, so it learns which goal to set, not how
    # to collect the goal reward.
    self._use_mgr = bool(config.manager.enabled)
    if self._use_mgr:
      assert self._use_map and self._map_to_actor, (
          'the manager reads RSSM-2: needs mapmodel.enabled and to_actor')
      assert config.manager.goals == 'named', (
          'learned goals live on family/v and family/taste',
          config.manager.goals)
      assert config.manager.critic == 'shared', (
          'the separate-critic manager (v1/v1.1) lives on family/v',
          config.manager.critic)
      assert 'goalreach' in obs_space, 'needs env.craftax.goals_obs True'
      # 13 tech goals, or 15 with the v1.3 survival goals
      # (env.craftax.goals_survival): whatever the env emits progress for.
      self._goals = int(obs_space['goalphi'].shape[0])
      self._goal_names = cgoals.names(self._goals > cgoals.N_GOALS)
      assert len(self._goal_names) == self._goals, self._goals
      self._hold = int(config.manager.hold)
      assert self._hold > 0, 'goals are held until reached or `hold` steps'
      self._phases = self._hold
      self._goal_weight = float(config.manager.goal_weight)
      self._goal_reward = float(config.manager.goal_reward)
      self._reach_bonus = float(config.manager.reach_bonus)
      self._reach_threshold = float(config.manager.reach_threshold)
      self.mgr = embodied.jax.MLPHead(
          elements.Space(np.int32, (), 0, self._goals), 'categorical',
          **config.policy, name='mgr')
      # The goal stream's own return statistics: normalising it separately
      # is what lets goal_weight mean what it says.
      self.gretnorm = embodied.jax.Normalize(
          **config.retnorm, name='gretnorm')
      self.gvalnorm = embodied.jax.Normalize(
          **config.valnorm, name='gvalnorm')
      self.gadvnorm = embodied.jax.Normalize(
          **config.advnorm, name='gadvnorm')
      self.gphi = embodied.jax.MLPHead(
          elements.Space(np.float32, (self._goals,)), **config.gphihead,
          name='gphi')

    # --- curiosity -----------------------------------------------------------
    # An ensemble of small networks predicts the next latent from (latent,
    # action); where they disagree the world model does not understand the
    # game yet, and the disagreement is paid as reward (Plan2Explore). It is a
    # third reward stream with its own critic head and normalisation; the
    # bottom actor and the manager both see it.
    self._curio = bool(config.curiosity.enabled)
    if self._curio:
      assert self._use_mgr, 'curiosity uses the shared critic of the manager'
      cc = config.curiosity
      r = config.dyn[config.dyn.typ]
      self._curio_dim = int(r.stoch) * int(r.classes)
      tspace = elements.Space(np.float32, (self._curio_dim,))
      self.curio = [
          embodied.jax.MLPHead(tspace, 'mse', layers=int(cc.layers),
                               units=int(cc.units), name=f'curio{i}')
          for i in range(int(cc.members))]
      self._curio_weight = float(cc.weight)
      self._curio_mgr = float(cc.mgr_weight)
      self.eretnorm = embodied.jax.Normalize(
          **config.retnorm, name='eretnorm')
      self.evalnorm = embodied.jax.Normalize(**config.valnorm, name='evalnorm')
      self.eadvnorm = embodied.jax.Normalize(**config.advnorm, name='eadvnorm')

    self._repval = bool(config.repval_loss)
    assert self._repval or not self._taste, (
        'taste reads its evidence from the replay value loss')
    if self._taste:
      assert self._use_mgr, 'manager taste needs the manager'
      kw = {k: v for k, v in config.taste.items() if k != 'enabled'}
      # One slot per goal; NONE (goal 0) is never given a taste.
      self.taste = taste.Taste(
          n_act=self._goals, basic=(0,), **kw, name='taste')

    self.rew = embodied.jax.MLPHead(scalar, **config.rewhead, name='rew')
    self.con = embodied.jax.MLPHead(binary, **config.conhead, name='con')
    # The potential shaping (env.craftax.survival potential) comes as its own
    # key and gets its own head, built like 'rew'. In imagination it is added
    # to what the critic and the manager see, but never to the score the
    # market's Q-head learns: that stays the game reward plus the quota.
    self._shape = 'shape' in obs_space
    if self._shape:
      self.shp = embodied.jax.MLPHead(scalar, **config.rewhead, name='shp')
    # The learned potential (agent.lphi): the hand-written tech-tree potential
    # replaced by one learned from the agent's own unlocks. A head reads the
    # world-model feature and predicts, per achievement, whether it unlocks
    # within the next `horizon` steps; Phi(s) = ceil * the sum of those
    # probabilities. The shaping gamma*Phi(s') - Phi(s) is added like the
    # env's ('shape'), with Phi handed back at a death.
    self._lphi = bool(config.lphi.enabled)
    if self._lphi:
      assert not self._shape, (
          'the learned potential replaces the env one: survival none')
      n_ach = obs_space['ach'].shape[-1]
      self.rdy = embodied.jax.MLPHead(
          elements.Space(bool, (n_ach,), 0, 2), **config.lphihead, name='rdy')

    d1, d2 = config.policy_dist_disc, config.policy_dist_cont
    outs = {k: d1 if v.discrete else d2 for k, v in act_space.items()}
    self.pol = embodied.jax.MLPHead(
        act_space, outs, **config.policy, name='pol')

    if self._use_mgr:
      # One critic body, two heads: 'game' judges both actors; 'goal' only
      # the bottom actor. One scalar could not do both: holding the goal
      # reward, it would pay the manager for its own goals; without it,
      # nothing would tie the bottom actor to the goal.
      vkw = dict(config.value)
      vout = vkw.pop('output')
      vspace = {'game': scalar, 'goal': scalar}
      if self._curio:
        vspace['explore'] = scalar      # curiosity's own value head
      vouts = {k: vout for k in vspace}
      self.val = embodied.jax.MLPHead(vspace, vouts, **vkw, name='val')
      self.slowval = embodied.jax.SlowModel(
          embodied.jax.MLPHead(vspace, vouts, **vkw, name='slowval'),
          source=self.val, **config.slowvalue)
    else:
      self.val = embodied.jax.MLPHead(scalar, **config.value, name='val')
      self.slowval = embodied.jax.SlowModel(
          embodied.jax.MLPHead(scalar, **config.value, name='slowval'),
          source=self.val, **config.slowvalue)

    self.retnorm = embodied.jax.Normalize(**config.retnorm, name='retnorm')
    self.valnorm = embodied.jax.Normalize(**config.valnorm, name='valnorm')
    self.advnorm = embodied.jax.Normalize(**config.advnorm, name='advnorm')

    # --- the market agent (docs/design-market.md), default off ---------------
    # Two per-action Q-heads, Q_score(s, a) and Q_life(s, a): scalar outputs,
    # one per action. They are one small MLP of their own on the actor's input
    # (stop-gradient), not the critic's trunk: the critic reads their economic
    # profit as an input, and sharing a body would let it copy them. Trained on
    # the imagined lambda-returns of the action actually taken (_q_loss), each
    # against its own running return scale.
    self._market = bool(config.market.enabled)
    self._shift = self._market and bool(config.market.shift)
    assert self._market or not config.market.shift, 'shift needs market.enabled'
    if self._market:
      mk = config.market
      assert not self._valid_mask, 'the rule mask counts as cheating'
      assert self._use_map and self._map_to_actor, (
          'the consumers read log P* through the RSSM-2 slot of the actor '
          'input: needs mapmodel.enabled and to_actor')
      self._price0 = float(mk.price0)
      qspace = elements.Space(np.float32, (self._n_act,))
      self.qhead = embodied.jax.MLPHead(
          {'score': qspace, 'life': qspace}, {'score': 'mse', 'life': 'mse'},
          **config.qhead, name='qhead')
      self.qsnorm = embodied.jax.Normalize(**config.retnorm, name='qsnorm')
      self.qlnorm = embodied.jax.Normalize(**config.retnorm, name='qlnorm')
    # The moving price (market.py, design §3). A small net reads how the
    # observation changed over the last k steps and outputs the mean of a
    # Gaussian over two curve shifts. It acts (policy_keys), so it runs on the
    # policy device; the draw, its input and the price are written to replay,
    # and it learns from the stored draws (_market_loss): its own loss, its own
    # parameters, no gradient from anywhere else.
    if self._shift:
      assert self._use_map, 'the observation history rides in the RSSM-2 carry'
      assert obs_space['vector'].shape == (mktlib.M.OBS_LEN,), obs_space
      self._mk = mk
      self.mkt = embodied.jax.MLPHead(
          elements.Space(np.float32, (2,)), 'mse', layers=int(mk.layers),
          units=int(mk.hidden), act='silu', norm='rms', outscale=0.0,
          winit='trunc_normal_in', name='mkt')
      # The REINFORCE baseline: a running mean of the window return.
      self.mbase = embodied.jax.Normalize(
          impl='meanstd', rate=float(mk.brate), limit=1e-8, debias=True,
          name='mbase')

    # --- the affordance model (docs/design-afford.md), default off -----------
    # An ensemble of small heads on the world-model feature predicts, for all
    # 43 actions at once, how much the observation would change if that action
    # were taken here -- trained on the real change the action actually taken
    # caused (afford.effect_label). The gate turns "the members agree this
    # action does nothing" into a soft logit prior, and the probe presses the
    # actions the members disagree about. It reads no game rules: no
    # obs['valid'], no action indices, no observation layout, no achievement
    # flags. It is the honest replacement for the rule mask that family/masked
    # names as the open idea ("block an action only when a world-model ensemble
    # agrees it does nothing, so an effect not yet learned stays pressable").
    self._use_afford = bool(config.afford.enabled)
    if self._use_afford:
      assert not self._valid_mask, 'the rule mask counts as cheating'
      assert 'vector' in obs_space, 'the effect label reads obs vector'
      af = config.afford
      assert int(af.members) > 1, 'the gate needs members that can disagree'
      self._af = af
      self._af_warmup = int(af.warmup)
      self._af_eps = float(af.eps)
      self._af_dim = int(obs_space['vector'].shape[0])
      # outscale stays at 1.0 on purpose. A zero-initialised head would have
      # every member predict the same thing from the first step, so the
      # ensemble would look confident about everything and the gate would
      # suppress every action it had not seen yet.
      self.afford = [
          embodied.jax.MLPHead(
              elements.Space(np.float32, (self._n_act,)), 'mse',
              layers=int(af.layers), units=int(af.units), act='silu',
              norm='rms', outscale=1.0, winit='trunc_normal_in',
              name=f'afford{i}') for i in range(int(af.members))]
      self.affclock = Counter(name='affclock')
      self.affrar = Rarity(self._af_dim, name='affrar')

    self.modules = [
        self.dyn, self.enc, self.dec, self.rew, self.con, self.pol, self.val]
    if self._use_afford:
      self.modules += self.afford
    if self._market:
      self.modules.append(self.qhead)
    if self._shape:
      self.modules.append(self.shp)
    if self._lphi:
      self.modules.append(self.rdy)
    if self._shift:
      self.modules.append(self.mkt)
    if self._valid_mask:
      self.modules.append(self.feas)
    if self._use_map:
      self.modules += [self.mapmodel, self.memfut, self.memrec]
    if self._use_mgr:
      self.modules += [self.mgr, self.gphi]
    if self._curio:
      self.modules += self.curio
    self.opt = embodied.jax.Optimizer(
        self.modules, self._make_opt(**config.opt), summary_depth=1,
        name='opt')

    scales = self.config.loss_scales.copy()
    rec = scales.pop('rec')
    scales.update({k: rec for k in dec_space})
    if not self._use_map:
      scales.pop('memfut', None)    # keep losses/scales keys in sync
      scales.pop('memrec', None)
    if not self._curio:
      scales.pop('curio', None)
    if not self._valid_mask:
      scales.pop('feas', None)
    if not self._market:
      scales.pop('qhead', None)
    if not self._shape:
      scales.pop('shp', None)
    if not self._lphi:
      scales.pop('rdy', None)
    if not self._shift:
      scales.pop('mkt', None)
    if not self._use_afford:
      scales.pop('afford', None)
    if not self._use_mgr:
      scales.pop('gphi', None)
      scales.pop('mpolicy', None)
    if not self._repval:
      scales.pop('repval', None)
    self.scales = scales

  @property
  def policy_keys(self):
    keys = ['enc', 'dyn', 'dec', 'pol']
    if self._use_map and self._map_to_actor:
      # The actor reads RSSM-2 while acting, so its weights have to ship to
      # the policy device alongside the actor's.
      keys.append('mapmodel')
    if self._use_mgr:
      keys.append('mgr')            # the manager picks goals while acting
    if self._shift:
      keys.append('mkt')            # and the market sets the price
    if self._use_afford:
      # The ensemble acts: it gates the actor's logits and the probe reads its
      # disagreement. The clock decides whether the warm-up is over.
      keys += [r'afford\d*', 'affclock']
    return '^(' + '|'.join(keys) + ')/'

  @property
  def ext_space(self):
    spaces = {}
    spaces['consec'] = elements.Space(np.int32)
    spaces['stepid'] = elements.Space(np.uint8, 20)
    if self._use_mgr:
      # The goal the actor was pursuing at each step and how long it had held
      # it: imagination and the replay value loss resume from them.
      spaces['goal'] = elements.Space(np.int32, (), 0, self._goals)
      spaces['gphase'] = elements.Space(np.int32, (), 0, self._hold)
    if self._shift:
      # The price when the step was acted, the market net's draw behind it and
      # its input: value and replay losses read the price, the net's own loss
      # reads the draw.
      spaces['pstar'] = elements.Space(np.float32)
      spaces['mshift'] = elements.Space(np.float32, (2,))
      spaces['mfeat'] = elements.Space(np.float32, (mktlib.N_FEAT,))
      spaces['mdraw'] = elements.Space(np.float32)   # 1 where a draw was made
    if self._use_afford:
      # 1 on the steps where the probe, not the actor, chose the action. Only
      # a metric; the losses read nothing from it.
      spaces['probe'] = elements.Space(np.float32)
    if self.config.replay_context:
      entries = dict(
          enc=self.enc.entry_space,
          dyn=self.dyn.entry_space,
          dec=self.dec.entry_space)
      if self._use_map:
        # Without this RSSM-2 restarts from zeros every batch and never sees
        # more than batch_length/tick = 8 ticks.
        entries['map'] = self.mapmodel.entry_space
      spaces.update(elements.tree.flatdict(entries))
    return spaces

  def init_policy(self, batch_size):
    zeros = lambda x: jnp.zeros((batch_size, *x.shape), x.dtype)
    return (
        self.enc.initial(batch_size),
        self.dyn.initial(batch_size),
        self.dec.initial(batch_size),
        self._map_initial(batch_size),
        jax.tree.map(zeros, self.act_space))

  def _map_truncate(self, entries, carry):
    """Resume RSSM-2 from the replay context at a mid-episode chunk boundary.

    deter2 and the window step (count) come back exactly, so the first window
    closes on the same step it did while acting. The partial feature and move
    sums of that window are not stored, so _map_step averages the steps it
    does have and rescales the move sum -- an approximation confined to the
    first window of each chunk.
    """
    if not self._use_map:
      return {}
    out = {**carry, 'deter2': nn.cast(entries['deter2'][:, -1])}
    if 'count' in entries:
      out['count'] = nn.cast(entries['count'][:, -1])
    for key in ('featsum', 'movesum', 'n'):
      out[key] = jnp.zeros_like(out[key])
    return out

  def _map_initial(self, batch_size):
    """RSSM-2 carry plus the accumulators the single-step acting path needs.

    Training scans whole windows; policy() sees one step at a time, so it
    sums features and actions until a window closes and then ticks.
    """
    if not self._use_map:
      return {}
    carry = dict(self.mapmodel.initial(batch_size))
    carry['featsum'] = jnp.zeros((batch_size, self._feat1_dim), f32)
    carry['movesum'] = jnp.zeros((batch_size, self._n_act), f32)
    carry['count'] = jnp.zeros((batch_size, 1), f32)   # step within window
    carry['n'] = jnp.zeros((batch_size, 1), f32)       # steps summed so far
    if self._use_mgr:
      # The manager's current goal and the steps since it was set. They ride
      # in the RSSM-2 carry because the manager reads RSSM-2.
      carry['goal'] = jnp.zeros((batch_size,), i32)
      carry['gphase'] = jnp.zeros((batch_size,), i32)
    carry = nn.cast(carry)
    if self._shift:
      # The last k observations, oldest first, kept in f32: the market reads
      # their differences.
      carry['mhist'] = jnp.zeros(
          (batch_size, int(self._mk.k), mktlib.M.OBS_LEN), f32)
      # The draw in force and the steps it still has to run (market.hold):
      # 0 left means the next step draws afresh.
      carry['mz'] = jnp.zeros((batch_size, 2), f32)
      carry['mleft'] = jnp.zeros((batch_size,), i32)
    return carry

  def init_train(self, batch_size):
    return self.init_policy(batch_size)

  def init_report(self, batch_size):
    return self.init_policy(batch_size)

  def policy(self, carry, obs, mode='train'):
    # mode is static (traced once per value). 'greedy' takes the most likely
    # action and goal everywhere the agent acts; every other mode samples.
    # 'collect' is the training driver's mode: it samples like 'train' and is
    # the only mode in which the affordance probe may replace the action, so a
    # scored run (tools/death_eval.py uses 'train') measures the policy the
    # actor was trained under, with the gate and without the exploration.
    self._greedy = (mode == 'greedy')
    self._collect = (mode == 'collect')
    (enc_carry, dyn_carry, dec_carry, map_carry, prevact) = carry
    kw = dict(training=False, single=True)
    reset = obs['is_first']
    enc_carry, enc_entry, tokens = self.enc(enc_carry, obs, reset, **kw)
    dyn_carry, dyn_entry, feat = self.dyn.observe(
        dyn_carry, tokens, prevact, reset, **kw)
    dec_entry = {}
    if dec_carry:
      dec_carry, dec_entry, recons = self.dec(dec_carry, feat, reset, **kw)
    mapfeat = None
    if self._use_map:
      prev_map = map_carry
      map_carry, mapfeat = self._map_act(map_carry, feat, prevact, reset)
    if self._market:
      # The consumers condition on the price in force at this step: the
      # market's draw on the real observation, or the fixed price0 (a
      # constant input).
      price = jnp.full(reset.shape, self._price0, f32)
      if self._shift:
        map_carry, mout = self._market_act(map_carry, obs, reset)
        price = mout['pstar']
      mapfeat = self._with_price(mapfeat, price)
    ainp = self.actor2tensor(feat, mapfeat)
    if self._use_mgr:
      goal, phase, map_carry = self._mgr_act(prev_map, map_carry, ainp, reset,
                                             obs)
      ainp = jnp.concatenate([ainp, self._goalfeat(goal, phase)], -1)
    policy = self.pol(ainp, bdims=1)
    if self._valid_mask:
      policy = self._masked(policy, obs['valid'] > 0.5)
    else:
      policy = self._masked(policy, None)
    if self._use_afford:
      policy = self._afford(policy, self.feat2tensor(feat), 1)
    act = jax.tree.map(self._choose, policy)
    probe = jnp.zeros(reset.shape, f32)
    if self._use_afford and self._collect and float(self._af.probe) > 0:
      act, probe = self._afford_probe(feat, act)
    out = {}
    if self._use_afford:
      out['probe'] = probe
    out['finite'] = elements.tree.flatdict(jax.tree.map(
        lambda x: jnp.isfinite(x).all(range(1, x.ndim)),
        dict(obs=obs, carry=carry, tokens=tokens, feat=feat, act=act)))
    if mode == 'probe':
      # Inspection only (tools/watch_agent.py): the action distribution the
      # actor actually produced. Gated on 'probe' because every other caller
      # feeds policy outputs into a replay buffer that asserts the key set.
      out['policy_prob'] = jax.nn.softmax(policy['action'].logits, -1)
    if self._use_mgr:
      out['goal'] = goal
      out['gphase'] = phase
    if self._shift:
      out.update(mout)
    carry = (enc_carry, dyn_carry, dec_carry, map_carry, act)
    if self.config.replay_context:
      entries = dict(enc=enc_entry, dyn=dyn_entry, dec=dec_entry)
      if self._use_map:
        entries['map'] = dict(deter2=map_carry['deter2'],
                              count=map_carry['count'])
      out.update(elements.tree.flatdict(entries))
    return carry, act, out

  def _choose(self, dist):
    """An acting-time draw: the argmax under policy(mode='greedy')."""
    if getattr(self, '_greedy', False):
      return dist.pred()
    return dist.sample(nj.seed())

  def _masked(self, policy, valid):
    """Policy with impossible actions removed: zero probability, no gradient.

    The basic actions (NOOP, moves, DO) are always allowed. The mask is added
    after the categorical's unimix, so no uniform floor leaks back onto a
    masked action. valid None (no mask) returns the policy unchanged.
    """
    if valid is None:
      return policy
    basic = jnp.zeros(valid.shape[-1], bool).at[
        jnp.asarray(cvalid.BASIC)].set(True)
    allowed = valid | basic
    logits = policy['action'].logits + jnp.where(allowed, 0.0, -1e4)
    return {**policy, 'action': jouts.Categorical(logits)}

  def _dream_valid(self, x, bdims):
    """Validity inside imagination, from the latent -- or None if unmasked."""
    if not self._valid_mask:
      return None
    logit = f32(self.feas(x, bdims).output.logit)
    # A low threshold errs toward allowing: a false "impossible" blocks an
    # action in every dream, a false "possible" merely costs a no-op.
    return sg(jax.nn.sigmoid(logit)) > self._valid_threshold

  # --- the affordance model (docs/design-afford.md) ---------------------------
  def _afford_preds(self, x, bdims):
    """(..., D) world-model features -> (E, ..., A): every member's predicted
    log1p(effect) of every action.

    Stop-gradient on the way in, as on the way out: the ensemble is a model of
    what the actions do, and neither the actor's nor the critic's loss may
    reshape it into whatever raises return.
    """
    return jnp.stack([f32(m(sg(x), bdims).pred()) for m in self.afford], 0)

  def _afford_live(self):
    """1 once the warm-up is over, 0 before it. A traced value, so the gate
    fades in with a multiplication rather than a Python branch."""
    return f32(self.affclock.read() >= self._af_warmup)

  def _afford(self, policy, x, bdims, stats=False):
    """The actor's policy with the affordance gate and the exploration floor.

    Called in the same three places the rule mask was -- while acting, inside
    the imagined rollouts, and where the losses re-read the policy -- so the
    policy the actor is trained under is the policy it acts with. With
    afford.enabled False it returns the policy untouched; through the warm-up it
    returns the same distribution the actor produced.

    With ``stats`` it also returns rule-free diagnostics of the gate.
    """
    if not self._use_afford:
      return (policy, {}) if stats else policy
    live = self._afford_live()
    mu, sd = afflib.ensemble_stats(self._afford_preds(x, bdims), jnp)
    af = self._af
    bias, info = afflib.gate(
        mu, sd, float(af.tau_rel), float(af.tau_sd), float(af.s_rel),
        float(af.s_sd), float(af.beta), float(af.gamma), jnp)
    bias = sg(bias) * live
    logits = f32(policy['action'].logits)
    raw = jax.nn.softmax(logits, -1)
    gated = bias if bool(af.gate) else jnp.zeros_like(bias)
    floor = float(af.floor) * live
    if float(af.floor) > 0:
      uniform = 1.0 if af.floor_dist == 'uniform' else float(af.floor_uniform)
      out = afflib.mix_floor(logits, gated, floor, uniform, jnp)
    else:
      out = logits + gated
    policy = {**policy, 'action': jouts.Categorical(out)}
    if not stats:
      return policy
    after = jax.nn.softmax(out, -1)
    mets = {
        'live': live,
        'inert_frac': info['inert'].mean(-1).mean(),
        'unknown_frac': info['unknown'].mean(-1).mean(),
        # How much of the actor's probability sits on actions the ensemble
        # confidently calls inert, before and after the gate. This is the
        # rule-free analogue of experiment A's "valid-action mass".
        'mass_inert_raw': (raw * info['inert']).sum(-1).mean(),
        'mass_inert': (after * info['inert']).sum(-1).mean(),
        'sd': sd.mean(),
        'sd_max': sd.max(),
        'ref_sd': info['ref_sd'].mean(),
        'mu_spread': mu.std(-1).mean(),
    }
    return policy, mets

  def _afford_probe(self, feat, act):
    """The acting-time probe: on a small share of the steps the action comes
    from the ensemble's disagreement instead of the actor (docs/design-afford.md
    §4). Only while collecting training data -- scoring runs the policy as
    trained, with the gate and without the probe."""
    af = self._af
    live = self._afford_live()
    sd = afflib.ensemble_stats(
        self._afford_preds(self.feat2tensor(feat), 1), jnp)[1]
    q = afflib.probe_probs(
        sd, float(af.probe_temp), float(af.probe_uniform), jnp)
    pick = jax.random.categorical(nj.seed(), jnp.log(q), -1).astype(i32)
    do = jax.random.bernoulli(
        nj.seed(), float(af.probe) * live, act['action'].shape)
    act = {**act, 'action': jnp.where(do, pick, act['action'])}
    return act, f32(do)

  def _goalfeat(self, goal, phase):
    """What the actor and its critic see of the manager: goal and its age.

    The age matters to the critic: the same state is worth more with many
    steps left to reach the goal than with one.
    """
    return nn.cast(jnp.concatenate([
        jax.nn.one_hot(goal, self._goals),
        jax.nn.one_hot(phase, self._phases)], -1))

  # --- the market (docs/design-market.md) ------------------------------------
  def _price(self, obs):
    """(B, T) P* at each step of a batch: the price stored when the step was
    acted (the market's), or price0 where it is fixed."""
    if self._shift:
      return f32(obs['pstar'])
    return jnp.full(obs['is_first'].shape, self._price0, f32)

  def _with_price(self, mapfeat, price):
    """Append log(P*/price0) to the actor's RSSM-2 slot, so the actor, the
    critic (and its slow copy) and the manager all read the price they are
    valued at: zero at the baseline, and a constant zero under a fixed price.
    mapfeat (..., D2), price (...). Stop-gradient."""
    lp = jnp.log(jnp.maximum(f32(price), 1e-8) / self._price0)
    return jnp.concatenate([mapfeat, nn.cast(sg(lp))[..., None]], -1)

  def _market_mean(self, x, bdims):
    """The market net's mean draw (..., 2) from Delta-env features (..., F).
    The change is symlog-squashed: some scalars move by tenths, others by whole
    units. The mean is soft-capped at +-mu_bound (identity near 0), so it stays
    where the draw's noise still moves the price: past about 2 the shifts'
    tanh is flat and every draw gives the same price."""
    raw = f32(self.mkt(nn.cast(nn.symlog(f32(x))), bdims).pred())
    cap = float(getattr(self._mk, 'mu_bound', 0.0))
    return cap * jnp.tanh(raw / cap) if cap > 0 else raw

  def _market_price(self, z):
    """(..., 2) draws -> (log P*, log Q*, shifts)."""
    mk = self._mk
    sh = mktlib.shifts(f32(z), float(mk.bound), float(mk.dead), jnp)
    logp, logq = mktlib.equilibrium(
        sh[..., 0], sh[..., 1], float(mk.price0), float(mk.eps_s),
        float(mk.eps_d), float(mk.a_s), float(mk.a_d), jnp)
    return logp, logq, sh

  def _market_act(self, carry, obs, reset):
    """One acting step of the market. Delta-env is this observation against
    the one k steps ago (a new episode has no past: it compares with itself,
    so the change is zero and the price sits at its baseline); the net's mean
    plus Gaussian noise is the draw; the draw sets the shifts and the price.

    A draw is held for `hold` steps (a new episode always draws afresh), so
    the price stays put long enough for its effect to show in the window the
    loss credits it with. hold 1 draws every step. `mdraw` marks the steps
    that drew; only they carry the REINFORCE loss, against the features they
    drew from (stored as `mfeat` on that step).
    Returns the carry with the history pushed, and what replay stores."""
    vec = f32(obs['vector'])
    hist = f32(carry['mhist'])
    old = jnp.where(reset[:, None], vec, hist[:, 0])
    x = mktlib.delta_env(vec, old, jnp)
    mu = self._market_mean(x, 1)
    z = mu
    if not self._greedy:
      z = mu + float(self._mk.sigma) * jax.random.normal(nj.seed(), mu.shape)
    hold = int(getattr(self._mk, 'hold', 1))
    draw = reset | (carry['mleft'] <= 0)
    z = jnp.where(draw[:, None], z, f32(carry['mz']))
    left = jnp.where(draw, hold - 1, carry['mleft'] - 1).astype(i32)
    logp, _, _ = self._market_price(z)
    pushed = jnp.concatenate([hist[:, 1:], vec[:, None]], 1)
    fresh = jnp.broadcast_to(vec[:, None], pushed.shape)
    carry = {**carry, 'mhist': jnp.where(reset[:, None, None], fresh, pushed),
             'mz': z, 'mleft': left}
    return carry, {'pstar': jnp.exp(logp), 'mshift': z, 'mfeat': x,
                   'mdraw': f32(draw)}

  def _market_loss(self, obs, update):
    """Advantage-weighted regression on the stored draws:
    w * 0.5 ||(z - mu(x)) / sigma||^2, w = min(exp((R - b) / awr_temp),
    awr_wmax), R the achievements in the next `window` steps (within the
    sequence and the episode), b a running mean of R. Every draw pulls the
    mean toward itself, the better ones harder; steps without a full window
    carry no loss. Also logs the price and the quantity the curves cross at.
    (B, T) loss.

    Why not REINFORCE, -(R - b) log pi(z | x): the draws come from replay,
    made by older nets. A draw that did worse than b pushes mu away from it,
    and the push grows as mu leaves it, with nothing on the other side to
    stop it. market12_full's first run (2026-11-13) ran away this way: by
    165k env steps log pi of the stored draws was -1e7 and both shifts sat
    at the tanh bound, cancelling, so the price was frozen near price0.
    Here no draw pushes, so mu stays among the draws."""
    mk = self._mk
    z, x = f32(obs['mshift']), f32(obs['mfeat'])
    mu = self._market_mean(x, 2)
    sigma = float(mk.sigma)
    logpi = mktlib.gauss_logp(z, mu, sigma, jnp)
    ach = f32(obs['ach']).sum(-1)
    # A report batch is shorter than a training one: clamp the window to it.
    window = min(int(mk.window), ach.shape[1] - 1)
    ret, ok = mktlib.window_returns(ach, obs['is_first'], window, jnp)
    # Held steps repeat their draw; only the step that drew is scored.
    ok = f32(ok) * f32(obs['mdraw'])
    base = self.mbase.stats()[0]
    n = ok.sum()
    mean = jnp.where(n > 0, (ret * ok).sum() / jnp.maximum(n, 1.0), base)
    if update:
      self.mbase.update(mean)
    temp = float(getattr(mk, 'awr_temp', 1.0))
    wmax = float(getattr(mk, 'awr_wmax', 20.0))
    weight = sg(jnp.minimum(jnp.exp(jnp.clip(
        (ret - base) / temp, -20.0, jnp.log(wmax))), wmax))
    loss = weight * 0.5 * jnp.square((z - mu) / sigma).sum(-1) * ok
    logp, logq, sh = self._market_price(z)
    mets = {'ret': mean, 'baseline': base,
            'logpi': (logpi * ok).sum() / jnp.maximum(n, 1.0),
            'weight': (weight * ok).sum() / jnp.maximum(n, 1.0),
            'mu_abs': jnp.abs(mu).mean(),
            'logp': logp.mean(), 'logp_std': logp.std(), 'logq': logq.mean(),
            'shift_s': jnp.abs(sh[..., 0]).mean(),
            'shift_d': jnp.abs(sh[..., 1]).mean(),
            'valid_frac': ok.mean(),
            'draw_frac': f32(obs['mdraw']).mean()}
    return loss, mets

  def _phi(self, inp, bdims):
    """The learned potential at world-model features: ceil x the summed
    probabilities that each achievement unlocks within `horizon` steps.
    Stop-gradient: shaping must not train the head. (...) from (..., D)."""
    logit = self._rdy_logit(inp, bdims)
    return sg(float(self.config.lphi.ceil) * jax.nn.sigmoid(logit).sum(-1))

  def _rdy_logit(self, inp, bdims):
    """The readiness head's logits plus a fixed prior offset (lphi.bias0):
    unlocks are rare, and at an untrained head's 50% the potential of 67
    achievements would start near 8, swamping the reward. At -4.6 every
    achievement starts at 1%."""
    return f32(self.rdy(inp, bdims).output.logit) + float(
        self.config.lphi.bias0)

  def _alive(self, con):
    """The survival reward at imagined states: 1 while alive, cut by the
    continue head. con is trained to (1 - 1/horizon) on live steps when
    contdisc, so it is rescaled to 1."""
    top = 1 - 1 / self.config.horizon if self.config.contdisc else 1.0
    return jnp.clip(f32(con) / top, 0.0, 1.0)

  def _qheads(self, qinp, bdims):
    """Q_score and Q_life of every action at the actor's input: two (..., 43)
    arrays in the heads' own (normalised) units. The input is stop-gradient:
    the Q loss trains the heads only."""
    out = self.qhead(sg(qinp), bdims)
    return f32(out['score'].pred()), f32(out['life'].pred())

  def _profit(self, qs, ql, price):
    """Economic profit of each action, Q(a) - max over b != a of Q(b), at
    Q = Q_score + P* Q_life in return units. Positive only for the best
    action (0 for tied best actions). (..., 43), stop-gradient, divided by
    the game return scale so the critic reads it at order 1. price is P*, its
    shape the leading dims of qs."""
    p = price.reshape(price.shape + (1,) * (qs.ndim - price.ndim))
    q = sg(qs) * self.qsnorm.stats()[1] + p * sg(ql) * self.qlnorm.stats()[1]
    top = jax.lax.top_k(q, 2)[0]
    other = jnp.where(q >= top[..., :1], top[..., 1:], top[..., :1])
    return nn.cast(sg(q - other) / self.retnorm.stats()[1])

  def _q_loss(self, qs, ql, act, rew, alive, con, price, update):
    """Q_score(s_t, a_t) and Q_life(s_t, a_t) on the imagined lambda-returns
    of the action taken. Each bootstraps on its own head at the next state
    and its next sampled action (SARSA: the dream's own policy), with the
    score reward and the survival reward as the two reward streams. Targets
    are in units of the head's running return scale. Returns the loss
    (N, H) and metrics."""
    cfg = self.config
    disc = 1 if cfg.contdisc else 1 - 1 / cfg.horizon
    weight = sg(jnp.cumprod(disc * con, 1) / disc)[:, :-1]
    last, term = jnp.zeros_like(con), 1 - con
    a = act['action'][..., None]
    take = lambda q: jnp.take_along_axis(q, a, -1)[..., 0]
    loss, mets = 0.0, {}
    for name, q, r, norm in (('score', qs, rew, self.qsnorm),
                             ('life', ql, alive, self.qlnorm)):
      scale = norm.stats()[1]
      pred = take(q)
      boot = sg(pred) * scale
      ret = lambda_return(
          last, term, f32(r), boot, boot, disc, cfg.imag_loss.lam)
      norm(ret, update)
      loss = loss + weight * jnp.square(pred[:, :-1] - sg(ret) / scale)
      mets[f'q{name}'] = boot.mean()
      mets[f'q{name}_scale'] = scale
    profit = self._profit(qs, ql, price[:, None])
    mets['price'] = price.mean()
    mets['alive'] = alive.mean()
    mets['profit_best'] = profit.max(-1).mean()
    mets['profit_spread'] = profit.std(-1).mean()
    return loss, mets

  def _mgr_input(self, ainp, deter2, flags):
    """Manager input: the actor's view, RSSM-2's state, goals reached so far.

    sg on deter2 for the same reason mapfeat stops gradients: the manager's
    objective must not reshape RSSM-2 into whatever raises its return. The
    flags say which goals were already reached this episode.
    """
    deter2 = nn.cast(sg(deter2))
    if deter2.ndim == ainp.ndim - 1:
      deter2 = jnp.repeat(deter2[:, None], ainp.shape[-2], -2)
    return jnp.concatenate([ainp, deter2, nn.cast(f32(flags))], -1)

  def _mgr_dist(self, x, bdims, reached):
    """The manager's choice, with goals already reached right now ruled out.

    Proposing a goal that already holds would teach the actor nothing. NONE
    is always allowed.
    """
    logits = self.mgr(x, bdims).logits
    blocked = reached & (jnp.arange(self._goals) > 0)
    return jouts.Categorical(logits + jnp.where(blocked, -1e4, 0.0))

  def _reached(self, feat, bdims):
    """Which goals hold in an imagined state, from the progress head."""
    phi = f32(sg(self.gphi(self.feat2tensor(feat), bdims).pred()))
    return (phi > self._reach_threshold) & (jnp.arange(self._goals) > 0)

  def _mgr_act(self, prev, carry, ainp, reset, obs):
    """One acting step of the manager.

    Holds the goal until the observation shows it reached, or for `hold`
    steps; gphase counts steps since it was set. Branchless like _map_act:
    the manager runs every step and its pick is kept only on a decision
    step. Flags and the mask come from the observation itself.
    """
    flags = obs['goalreach'] > 0.5
    reached = (obs['goalphi'] >= 1.0 - 1e-3) & (jnp.arange(self._goals) > 0)
    x = self._mgr_input(ainp, carry['deter2'], flags)
    pick = self._choose(self._mgr_dist(x, 1, reached))
    hit = jnp.take_along_axis(reached, prev['goal'][:, None], -1)[:, 0]
    decide = reset | hit | (prev['gphase'] >= self._hold)
    phase = jnp.where(decide, 0, prev['gphase'])
    goal = jnp.where(decide, pick, prev['goal'])
    carry = {**carry, 'goal': goal, 'gphase': phase + 1}
    return goal, phase, carry

  def _imagine_hold(self, starts, first, frozen, deter2, flags0, goal0, phase0,
                    H, training):
    """Imagination with the manager in the loop; goals held until reached.

    Each rollout resumes the goal and segment step the agent actually had at
    that replay state, so the critic sees every segment step the acting agent
    does (up to hold - 1) and the replay value loss is consistent. A new goal
    is drawn after the state where the held goal is reached, or when the hold
    runs out -- the same rule _mgr_act applies to real observations. Inside a
    dream "reached" is read from the progress head.
    """
    actor = lambda feat: self.actor2tensor(feat, frozen)

    def mgr(feat, flags, reached):
      x = self._mgr_input(actor(feat), deter2, flags)
      return self._mgr_dist(x, 1, reached).sample(nj.seed())

    def act(feat, goal, phase):
      x = jnp.concatenate([actor(feat), self._goalfeat(goal, phase)], -1)
      ft = self.feat2tensor(feat)
      return sample(self._afford(
          self._masked(self.pol(x, 1), self._dream_valid(ft, 1)), ft, 1))

    def step(carry, _):
      dc = {k: carry[k] for k in ('deter', 'stoch')}
      action = act(sg(dc), carry['goal'], carry['gphase'])
      dc, (feat, action) = self.dyn.imagine(
          dc, action, 1, training, single=True)
      reached = self._reached(sg(feat), 1)
      flags = carry['flags'] | reached
      hit = jnp.take_along_axis(reached, carry['goal'][:, None], -1)[:, 0]
      since = carry['gphase'] + 1
      decide = hit | (since >= self._hold)
      goal = jnp.where(decide, mgr(sg(feat), flags, reached), carry['goal'])
      phase = jnp.where(decide, 0, since)
      carry = {**dc, 'goal': goal, 'gphase': phase, 'flags': flags}
      return carry, (feat, action, goal, phase, flags, reached)

    first1 = jax.tree.map(lambda x: x[:, 0], first)
    reached0 = self._reached(sg(first1), 1)
    flags0 = flags0 | reached0
    carry = {**nn.cast(starts), 'goal': goal0, 'gphase': phase0,
             'flags': flags0}
    _, (feat, action, goals, phases, flags, reached) = nj.scan(
        step, carry, (), H, axis=1)
    imgfeat = concat([sg(first, skip=self.config.ac_grads), sg(feat)], 1)
    head = lambda x0, xs: jnp.concatenate([x0[:, None], xs], 1)
    goals, phases = head(goal0, goals), head(phase0, phases)
    flags, reached = head(flags0, flags), head(reached0, reached)
    last = act(jax.tree.map(lambda x: x[:, -1], imgfeat),
               goals[:, -1], phases[:, -1])
    imgact = concat([action, jax.tree.map(lambda x: x[:, None], last)], 1)
    return imgfeat, imgact, goals, phases, flags, reached

  def _curiosity(self, feat, action):
    """(..., F), (...) -> (...): disagreement of the ensemble's predictions."""
    x = jnp.concatenate([nn.cast(sg(feat)), nn.cast(
        jax.nn.one_hot(action, self._n_act))], -1)
    bd = x.ndim - 1
    preds = jnp.stack([f32(m(x, bd).pred()) for m in self.curio], 0)
    return sg(preds.var(0).mean(-1))

  def _goal_stream(self, inp, goals, reached):
    """The bottom actor's goal reward for each step s_{t-1} -> s_t.

    goal_reward x the change in the held goal's predicted progress, plus
    reach_bonus when it becomes reached. The goal is replaced right after the
    state where it is reached, so the bonus fires once per goal held.
    """
    phi = jnp.clip(f32(sg(self.gphi(inp, 2).pred())), 0.0, 1.0)
    held = goals[:, :-1]
    pick = lambda p: jnp.take_along_axis(p, held[..., None], -1)[..., 0]
    prog = jnp.where(held == 0, 0.0, pick(phi[:, 1:]) - pick(phi[:, :-1]))
    event = f32(pick(reached[:, 1:]) & ~pick(reached[:, :-1]) & (held > 0))
    grew = self._goal_reward * prog + self._reach_bonus * event
    grew = jnp.concatenate([jnp.zeros_like(grew[:, :1]), grew], 1)
    return grew, event

  def _all_goals_input(self, base, deter2, flags, price=None):
    """The shared critic's input with every goal set at segment step 0.

    base (..., D) is the actor's view, deter2 (..., D2) RSSM-2's state and
    flags (..., G) the goals reached so far, all at the same states. Returns
    (..., G, D'): the same layout as the critic input on replay. With the
    market, price (...) is P* at those states and each goal's critic input
    ends with the economic profit of the Q-heads read under that goal.
    """
    G = self._goals
    allg = self._goalfeat(jnp.arange(G), jnp.zeros(G, i32))  # (G, G + P)
    lead = base.shape[:-1]
    tile = lambda x: jnp.broadcast_to(
        x[..., None, :], (*lead, G, x.shape[-1]))
    allg = jnp.broadcast_to(allg, (*lead, G, allg.shape[-1]))
    parts = [tile(base), allg, tile(nn.cast(sg(deter2))),
             tile(nn.cast(f32(flags)))]
    if price is not None:
      qinp = jnp.concatenate([parts[0], allg], -1)
      qs, ql = self._qheads(qinp, len(lead) + 1)
      parts.append(self._profit(qs, ql, price))
    return jnp.concatenate(parts, -1)

  def _taste_mgr_evidence(self, base, deter2, obs, ret, last, K, price=None):
    """Taste's evidence on the manager: what each real goal choice was worth.

    At every real step where the manager chose a goal (gphase 0), the
    lambda-return that really followed minus the manager's expected value of
    its own choice there, sum_g pi(g|s) Q(s, g), from the game head alone:
    taste is judged by external reward only, so curiosity and the goal stream
    stay out. Q comes from the fast critic, the one the manager's loss uses
    and the one that bootstraps `ret` (repl_loss slowtar False). Filed under
    the goal chosen. taste.center then compares each goal with the fold's
    average choice.

    ret[:, t] is the return after the action at step t, so every array is
    cut to the same K-1 steps. Only the decision rows (about 3%) are scored:
    the first `taste.rows` of them per batch, the rest dropped and counted.
    """
    N = ret.shape[0] * ret.shape[1]
    cut = lambda x: x[:, -K:][:, :-1].reshape((N, *x.shape[2:]))
    chose = cut(obs['gphase'] == 0) & cut(~last[:, -K:])
    M = min(N, int(self.taste.rows))
    # Decisions first, in step order: a unique key per row keeps it stable.
    key = jnp.where(chose, 0, N) + jnp.arange(N)
    rows = jnp.argsort(key)[:M]
    take = lambda x: x[rows]
    flags = take(cut(obs['goalreach'] > 0.5))
    reached = (take(cut(obs['goalphi'] >= 1.0 - 1e-3))
               & (jnp.arange(self._goals) > 0))
    base, deter2 = take(cut(base)), take(cut(deter2))
    if price is not None:
      price = take(cut(price))
    cinp = self._all_goals_input(base, deter2, flags, price)   # (M, G, D')
    voffset, vscale = self.valnorm.stats()
    q = f32(self.val(cinp, 2)['game'].pred()) * vscale + voffset
    dist = self._mgr_dist(self._mgr_input(base, deter2, flags), 1, reached)
    probs = jax.nn.softmax(f32(dist.logits), -1)
    expect = (probs * q).sum(-1)                               # (M,)
    adv = sg(take(ret.reshape(N)) - expect)
    mets = self.taste.observe(
        adv[None], take(cut(obs['goal']))[None], f32(take(chose))[None],
        steps=f32(cut(~last[:, -K:])).sum())
    mets['choices'] = f32(chose).sum()
    mets['choices_dropped'] = jnp.maximum(f32(chose).sum() - M, 0.0)
    return mets

  def _mgr_loss_shared(self, imgfeat, goals, phases, flags, reached, weight,
                       frozen, deter2, rscale, price=None):
    """The manager actor, judged by the shared critic's game head.

    At imagined states 0, 8, ... the game head scores every goal as if set
    right now, Q(s, g) = V_game(s, g, step 0), and the manager's gradient is
    the exact expectation over all 13 goals, sum_g pi(g|s) A(s, g), with
    A = Q - sum_g pi Q. No sampled choice and no critic of its own. Goal-
    stream value never enters, so the manager cannot pay itself through the
    bottom actor's bonuses.
    """
    T = imgfeat['deter'].shape[1]
    idx = list(range(0, T - 1, 8))
    feat = jax.tree.map(lambda x: x[:, idx], imgfeat)
    base = self.actor2tensor(feat, frozen)                   # (N, I, D)
    I = base.shape[1]
    G = self._goals
    cinp = self._all_goals_input(
        base, jnp.repeat(deter2[:, None], I, 1), flags[:, idx],
        None if price is None else jnp.repeat(price[:, None], I, 1))
    voffset, vscale = self.valnorm.stats()
    heads = self.val(cinp, 3)
    q = f32(heads['game'].pred()) * vscale + voffset   # (N, I, G)
    if self._curio:
      # The manager also values where a goal leads somewhere new.
      eoff, escale = self.evalnorm.stats()
      qe = f32(heads['explore'].pred()) * escale + eoff
      q = q + self._curio_mgr * qe
    # The manager's own Q spread, before any taste, so a run can tell the two
    # apart.
    mets = {'q_spread': q.std(-1).mean()}
    if self._taste:
      # Taste: an internal reward for choosing goal g, lam_mgr x its taste
      # relative to the other goals, in units of rscale (the floored game
      # retnorm scale; q is divided by it below). At lam_mgr 0 it adds
      # exactly zero.
      rel = sg(self.taste.relative())
      q = q + self.taste.lam_mgr * rscale * rel
      mets['q_spread_taste'] = q.std(-1).mean()
      for i, name in enumerate(self._goal_names):
        mets[f'taste/{name.lower()}'] = rel[i]
    dist = self._mgr_dist(self._mgr_input(base, deter2, flags[:, idx]), 2,
                          reached[:, idx])
    probs = jax.nn.softmax(f32(dist.logits), -1)
    adv = sg((q - (probs * q).sum(-1, keepdims=True)) / rscale)
    ent = dist.entropy()
    actent = float(self.config.manager.actent)
    loss = sg(weight[:, idx]) * -((probs * adv).sum(-1) + actent * ent)
    mets.update({'ent/goal': ent.mean(),
                 'q_best_minus_mean': (q.max(-1) - (probs * q).sum(-1)).mean()})
    decided = (phases == 0)[:, 1:]
    picks = (jax.nn.one_hot(goals[:, 1:], G) * decided[..., None]).sum((0, 1))
    picks = picks / jnp.maximum(picks.sum(), 1)
    for i, name in enumerate(self._goal_names):
      mets[f'pick/{name.lower()}'] = picks[i]
    return loss, mets

  def _map_step(self, carry, feat1, move, reset):
    """One env step of RSSM-2, shared by acting and training.

    Accumulate this step's features and actions; when the window's `tick`
    steps are in, run the GRU once. Windows count from the episode start. The
    state a step sees is the last CLOSED window -- possibly including the step
    itself, never a later one. Training scans this same function over the
    batch, so it learns on exactly the states the actor reads online
    (docs/rssm2-step-alignment.md).

    Branchless on purpose: the GRU runs every step and its result is kept only
    where a window closes. Returns (carry, closed, tick input).
    """
    tick = self._map_tick
    keep = f32(~reset)[:, None]
    # A new episode starts from an empty state at once, not when its first
    # window closes -- otherwise the old episode's state is read for up to
    # tick-1 steps and then fed into the new episode's first update.
    prev = jnp.where(reset[:, None], 0.0, f32(carry['deter2']))
    featsum = f32(carry['featsum']) * keep + f32(feat1)
    # On a reset step the action is the previous episode's last one: it moved
    # the old agent, not this one, so it stays out of the new window.
    movesum = (f32(carry['movesum']) + f32(move)) * keep
    count = f32(carry['count']) * keep + 1.0
    n = f32(carry['n']) * keep + 1.0
    # n < count only in the first window of a resumed chunk (_map_truncate).
    inp = jnp.concatenate(
        [featsum / n, movesum * (count / n), jnp.full_like(count, tick)], -1)
    new = f32(self.mapmodel.tick(nn.cast(prev), nn.cast(inp)))
    closed = count[:, 0] >= tick
    deter2 = jnp.where(closed[:, None], new, prev)
    zero = lambda x: jnp.where(closed[:, None], jnp.zeros_like(x), x)
    # The framework compiles the policy carry in the compute dtype (bf16);
    # counts up to `tick` are exact there.
    carry = {**carry, **nn.cast(dict(
        deter2=deter2, featsum=zero(featsum), movesum=zero(movesum),
        count=zero(count), n=zero(n)))}
    return carry, closed, inp

  def _map_act(self, carry, feat, prevact, reset):
    """One acting step of RSSM-2, then the actor's view of it."""
    feat1 = sg(self.feat2tensor(feat))
    move = jax.nn.one_hot(prevact['action'], self._n_act)
    carry, _, _ = self._map_step(carry, feat1, move, reset)
    if not self._map_to_actor:
      return carry, None
    return carry, self.mapfeat(carry['deter2'])[:, 0]

  def train(self, carry, data):
    carry, obs, prevact, stepid = self._apply_replay_context(carry, data)
    metrics, (carry, entries, outs, mets) = self.opt(
        self.loss, carry, obs, prevact, training=True, has_aux=True)
    metrics.update(mets)
    self.slowval.update()
    if self._use_afford:
      # The warm-up clock: the gate and the probe switch on after afford.warmup
      # train updates, and the rarity counts freeze at the same point. Kept
      # with the parameters so acting can read it.
      self.affclock.inc()
    outs = {}
    if self.config.replay_context:
      names = dict(stepid=stepid, enc=entries[0], dyn=entries[1],
                   dec=entries[2])
      if self._use_map:
        names['map'] = entries[3]
      updates = elements.tree.flatdict(names)
      B, T = obs['is_first'].shape
      assert all(x.shape[:2] == (B, T) for x in updates.values()), (
          (B, T), {k: v.shape for k, v in updates.items()})
      outs['replay'] = updates
    # if self.config.replay.fracs.priority > 0:
    #   outs['replay']['priority'] = losses['model']
    carry = (*carry, {k: data[k][:, -1] for k in self.act_space})
    return carry, outs, metrics

  def loss(self, carry, obs, prevact, training):
    enc_carry, dyn_carry, dec_carry, map_carry = carry
    reset = obs['is_first']
    B, T = reset.shape
    losses = {}
    metrics = {}
    map_entries = {}
    deter2_step = None

    # World model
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
    if self._shape:
      losses['shp'] = self.shp(inp, 2).loss(obs['shape'])
    if self._lphi:
      y, ok = readiness_labels(
          obs['ach'], reset, int(self.config.lphi.horizon))
      logit = self._rdy_logit(inp, 2)
      losses['rdy'] = optax.sigmoid_binary_cross_entropy(logit, y).sum(-1) * ok
      metrics['lphi/label_rate'] = (y.sum(-1) * ok).sum() / jnp.maximum(
          ok.sum(), 1.0)
    if self._use_mgr:
      # Goal progress from the latent, so the actor's goal reward exists inside
      # imagination. Trained like 'rew': from the world-model feature, never
      # the actor's, so the goal cannot leak into what the model believes.
      losses['gphi'] = self.gphi(inp, 2).loss(sg(f32(obs['goalphi'])))
    if self._valid_mask:
      # Named 'feas', not 'valid', after the head.
      losses['feas'] = self.feas(inp, 2).loss(sg(f32(obs['valid'] > 0.5)))
      target = f32(obs['valid'] > 0.5)
      pred = self._dream_valid(inp, 2)
      special = jnp.arange(target.shape[-1]) >= len(cvalid.BASIC)
      pos = (target > 0) & special
      # Recall on the actions that are actually possible is the number that
      # matters: a missed one is an action the dreaming agent cannot press.
      metrics['valid/recall'] = (pred & pos).sum() / jnp.maximum(pos.sum(), 1)
      metrics['valid/false_pos'] = (pred & ~(target > 0) & special).mean()
    con = f32(~obs['is_terminal'])
    if self.config.contdisc:
      con *= 1 - 1 / self.config.horizon
    losses['con'] = self.con(self.feat2tensor(repfeat), 2).loss(con)
    for key, recon in recons.items():
      space, value = self.obs_space[key], obs[key]
      assert value.dtype == space.dtype, (key, space, value.dtype)
      target = f32(value) / 255 if isimage(space) else value
      losses[key] = recon.loss(sg(target))

    if self._curio:
      # Each ensemble member predicts the next posterior stoch (as
      # probabilities) from (latent, action taken); the disagreement of the
      # trained members is the curiosity reward in imagination.
      f1 = sg(self.feat2tensor(repfeat))[:, :-1]
      a = prevact['action'][:, 1:]
      x = jnp.concatenate([nn.cast(f1), nn.cast(
          jax.nn.one_hot(a, self._n_act))], -1)
      tgt = sg(f32(jax.nn.softmax(f32(repfeat['logit'][:, 1:]), -1)))
      tgt = tgt.reshape((*tgt.shape[:2], -1))
      keep = f32(~reset[:, 1:])
      closs = sum(m(x, 2).loss(tgt) for m in self.curio) * keep
      losses['curio'] = jnp.concatenate([closs, jnp.zeros((B, 1), f32)], 1)
    if self._use_afford:
      # --- the effect label and the ensemble's loss -------------------------
      # The label is how much the observation changed from this step to the
      # next -- the action actually taken, weighted by how rare each
      # dimension's changes are (afford.rarity_weights). It reads the agent's
      # own observations and actions and nothing else: no rules, no action
      # indices, no observation layout, no achievement flags.
      vec = f32(obs['vector'])
      delta = vec[:, 1:] - vec[:, :-1]
      keep = f32(~reset[:, 1:])              # the next step is in this episode
      # The counts are gathered over the warm-up and then frozen, so an action
      # the agent starts using cannot shrink its own effect.
      warm = f32(self.affclock.read() < self._af_warmup)
      self.affrar.observe(delta, keep * warm * f32(training), self._af_eps)
      weights = self.affrar.weights(float(self._af.rarity_floor))
      label = jnp.log1p(
          afflib.effect_label(delta, weights, self._af_eps, jnp))
      taken = prevact['action'][:, 1:]       # the action that caused the change
      x = sg(self.feat2tensor(repfeat))[:, :-1]
      preds = self._afford_preds(x, 2)       # (E, B, T-1, A)
      pick = lambda p: jnp.take_along_axis(p, taken[..., None], -1)[..., 0]
      # Bootstrap masks: each member sees an independent half of the batch, so a
      # rare state-action pair stays something the members disagree about for as
      # long as it is rare (docs/design-afford.md §2). 1/p keeps the loss scale.
      boot = float(self._af.bootstrap)
      if boot > 0:
        masks = f32(jax.random.bernoulli(nj.seed(), boot, (len(preds), *keep.shape)))
      else:
        masks = jnp.ones((len(preds), *keep.shape), f32)
      loss = afflib.ensemble_loss(
          preds, taken, sg(label), masks, boot if boot > 0 else 1.0, jnp)
      losses['afford'] = jnp.concatenate(
          [loss * keep, jnp.zeros((B, 1), f32)], 1)
      mu, sd = afflib.ensemble_stats(preds, jnp)
      n = jnp.maximum(keep.sum(), 1.0)
      metrics.update({
          'afford/label': (label * keep).sum() / n,
          'afford/pred': (pick(mu) * keep).sum() / n,
          'afford/sd': sd.mean(),
          'afford/sd_taken': (pick(sd) * keep).sum() / n,
          'afford/probe_frac': f32(obs['probe']).mean(),
          'afford/warm': warm,
      })
    if self._use_map:
      tick = self._map_tick
      # sg on the way IN: RSSM-2's loss must never reach RSSM-1.
      feat1 = sg(self.feat2tensor(repfeat))
      moves = jax.nn.one_hot(prevact['action'], self._n_act)
      # The acting step, scanned over the batch: each step carries the state
      # of the last closed window, exactly as the actor saw it online.
      keys = ('deter2', 'featsum', 'movesum', 'count', 'n')
      mc = nn.cast({k: map_carry[k] for k in keys})   # as _map_step returns

      def mapstep(c, xs):
        c, closed, inp = self._map_step(c, *xs)
        return c, (c['deter2'], c['count'], closed, inp)

      mc, (deter2_step, count_step, closed, tickin) = nj.scan(
          mapstep, mc, (feat1, moves, reset), axis=1)
      map_carry = {**map_carry, **mc}
      map_entries = dict(deter2=deter2_step, count=count_step)
      wclose = f32(closed)                                    # (B, T)
      # From RSSM-2's state where a window closes, predict RSSM-1's mean
      # latent over the window h ticks later (what is coming) and reconstruct
      # the observation at the close h ticks earlier (what was seen), within
      # one episode. Windows count from the episode start, so the close h
      # ticks away is exactly h*tick steps away.
      featw = f32(tickin[..., :self._feat1_dim])              # window means
      vec = f32(obs['vector'])
      cs = jnp.cumsum(f32(reset), 1)
      futs, recs = self.memfut(deter2_step, 2), self.memrec(deter2_step, 2)
      fl, fn, rl, rn = 0.0, 0.0, 0.0, 0.0
      for h in self._mem_ahead:
        d = h * tick
        if d >= T:
          continue
        ok = wclose[:, :-d] * wclose[:, d:] * f32(cs[:, d:] == cs[:, :-d])
        lh = futs[f'h{h}'].loss(
            sg(jnp.concatenate([featw[:, d:], featw[:, -d:]], 1)))
        fl = fl + (lh[:, :-d] * ok).sum()
        fn = fn + ok.sum()
      for h in self._mem_back:
        d = h * tick
        if d >= T:
          continue
        ok = wclose[:, d:] * wclose[:, :-d] * f32(cs[:, d:] == cs[:, :-d])
        lh = recs[f'h{h}'].loss(
            sg(jnp.concatenate([vec[:, :d], vec[:, :-d]], 1)))
        rl = rl + (lh[:, d:] * ok).sum()
        rn = rn + ok.sum()
      fut = fl / jnp.maximum(fn, 1.0)
      rec = rl / jnp.maximum(rn, 1.0)
      losses['memfut'] = jnp.full((B, T), fut, f32)
      losses['memrec'] = jnp.full((B, T), rec, f32)
      metrics['memory/future'] = fut
      metrics['memory/recall'] = rec
      metrics['memory/gate'] = self.mapmodel.gate()

    if self._shift:
      mloss, mmets = self._market_loss(obs, training)
      losses['mkt'] = mloss
      metrics.update(prefix(mmets, 'market'))

    B, T = reset.shape
    shapes = {k: v.shape for k, v in losses.items()}
    assert all(x == (B, T) for x in shapes.values()), ((B, T), shapes)

    # Imagination
    K = min(self.config.imag_last or T, T)
    H = self.config.imag_length
    starts = self.dyn.starts(dyn_entries, dyn_carry, K)
    # RSSM-2 does not tick inside a dream: the actor reads the state it had at
    # the imagination start throughout the rollout, in both the rollout and
    # the loss, so the loss scores actions from the policy that drew them.
    frozen = None
    if self._use_map and self._map_to_actor:
      start2 = deter2_step[:, -K:].reshape((B * K, -1))
      frozen = self.mapfeat(start2)[:, 0]
      if self._market:
        # One price per rollout: the one at its starting state, held through
        # the dream. The actor, critic and manager read it as an input.
        price = self._price(obs)[:, -K:].reshape((B * K,))
        frozen = self._with_price(frozen, price)
    first = jax.tree.map(
        lambda x: x[:, -K:].reshape((B * K, 1, *x.shape[2:])), repfeat)
    if self._use_mgr:
      flags0 = obs['goalreach'][:, -K:].reshape((B * K, -1)) > 0.5
      goal0 = obs['goal'][:, -K:].reshape((B * K,))
      phase0 = obs['gphase'][:, -K:].reshape((B * K,))
      imgfeat, imgact, goals, phases, flags, reached = self._imagine_hold(
          starts, first, frozen, start2, flags0, goal0, phase0, H, training)
    else:
      def policyfn(feat):
        ft = self.feat2tensor(feat)
        return sample(self._afford(
            self._masked(self.pol(self.actor2tensor(feat, frozen), 1),
                         self._dream_valid(ft, 1)), ft, 1))
      _, imgfeat, imgprevact = self.dyn.imagine(starts, policyfn, H, training)
      imgfeat = concat([sg(first, skip=self.config.ac_grads), sg(imgfeat)], 1)
      lastact = policyfn(jax.tree.map(lambda x: x[:, -1], imgfeat))
      lastact = jax.tree.map(lambda x: x[:, None], lastact)
      imgact = concat([imgprevact, lastact], 1)
    assert all(x.shape[:2] == (B * K, H + 1) for x in jax.tree.leaves(imgfeat))
    assert all(x.shape[:2] == (B * K, H + 1) for x in jax.tree.leaves(imgact))
    inp = self.feat2tensor(imgfeat)
    # rew/con keep the stock tensor: RSSM-2 must never be able to fabricate
    # imagined reward. Only pol/val/slowval see it, and slowval must see
    # exactly what val does or the value target drifts from the estimate.
    ainp = inp
    if self._use_map and self._map_to_actor:
      imgmapfeat = jnp.repeat(frozen[:, None], imgfeat['deter'].shape[1], 1)
      ainp = self.actor2tensor(imgfeat, imgmapfeat)
    rew = self.rew(inp, 2).pred()
    con = self.con(inp, 2).prob(1)
    rew_score = rew                  # the score: game reward plus the quota
    if self._shape:
      rew = rew + self.shp(inp, 2).pred()
    if self._lphi:
      # Paid on arrival like the reward; a predicted death hands Phi back.
      phi = self._phi(inp, 2)
      shaping = potential_shaping(
          phi, self._alive(con), float(self.config.lphi.gamma))
      rew = rew + shaping
      metrics['lphi/phi'] = phi.mean()
      metrics['lphi/shaping'] = shaping.mean()
    if self._market:
      # Valued at P*: the reward the actor-critic and the manager see is the
      # score (plus the shaping) plus P* per step alive, at the rollout's held
      # price. The score Q-head learns from rew_score alone.
      alive = self._alive(con)
      rew = rew + price[:, None] * alive
    if self._use_mgr:
      ainp = jnp.concatenate([ainp, self._goalfeat(goals, phases)], -1)
      cinp = self._mgr_input(ainp, start2, flags)
      if self._market:
        qs, ql = self._qheads(ainp, 2)
        profit = self._profit(qs, ql, price[:, None])
        cinp = jnp.concatenate([cinp, profit], -1)
      grew, event = self._goal_stream(inp, goals, reached)
      value, slow = self.val(cinp, 2), self.slowval(cinp, 2)
      streams = {
          'game': (rew, value['game'], slow['game'], self.retnorm,
                   self.valnorm, self.advnorm, 1.0),
          'goal': (grew, value['goal'], slow['goal'], self.gretnorm,
                   self.gvalnorm, self.gadvnorm, self._goal_weight)}
      if self._curio:
        # Curiosity for s_t -> s_{t+1}, paid on arrival like the reward.
        cur = self._curiosity(inp[:, :-1], imgact['action'][:, :-1])
        cur = jnp.concatenate([jnp.zeros_like(cur[:, :1]), cur], 1)
        streams['explore'] = (cur, value['explore'], slow['explore'],
                              self.eretnorm, self.evalnorm, self.eadvnorm,
                              self._curio_weight)
        metrics['curiosity/reward'] = cur.mean()
      pol, amets = self._afford(
          self._masked(self.pol(ainp, 2), self._dream_valid(inp, 2)),
          inp, 2, stats=True)
      los, imgloss_out, mets = imag_loss_streams(
          imgact, con, pol, streams,
          update=training,
          contdisc=self.config.contdisc,
          horizon=self.config.horizon,
          **self.config.imag_loss)
      losses.update({k: v.mean(1).reshape((B, K)) for k, v in los.items()})
      metrics.update(mets)
      metrics.update(prefix(amets, 'afford'))
      imgloss_out['ret'] = imgloss_out['ret/game']
      metrics['manager/reach_rate'] = event.sum(1).mean()
      metrics['manager/goal_rew'] = grew.mean()
      mloss, mmets = self._mgr_loss_shared(
          imgfeat, goals, phases, flags, reached, imgloss_out['weight'],
          frozen, start2, imgloss_out['rscale/game'],
          price=price if self._market else None)
      losses['mpolicy'] = mloss.mean(1).reshape((B, K))
      metrics.update(prefix(mmets, 'manager'))
    else:
      cinp = ainp
      if self._market:
        qs, ql = self._qheads(ainp, 2)
        profit = self._profit(qs, ql, price[:, None])
        cinp = jnp.concatenate([ainp, profit], -1)
      pol, amets = self._afford(
          self._masked(self.pol(ainp, 2), self._dream_valid(inp, 2)),
          inp, 2, stats=True)
      los, imgloss_out, mets = imag_loss(
          imgact,
          rew,
          con,
          pol,
          self.val(cinp, 2),
          self.slowval(cinp, 2),
          self.retnorm, self.valnorm, self.advnorm,
          update=training,
          contdisc=self.config.contdisc,
          horizon=self.config.horizon,
          **self.config.imag_loss)
      losses.update({k: v.mean(1).reshape((B, K)) for k, v in los.items()})
      metrics.update(mets)
      metrics.update(prefix(amets, 'afford'))
    if self._market:
      qloss, qmets = self._q_loss(
          qs, ql, imgact, rew_score, alive, con, price, training)
      losses['qhead'] = qloss.mean(1).reshape((B, K))
      metrics.update(prefix(qmets, 'market'))

    # Replay
    if self._repval:
      feat = sg(repfeat, skip=self.config.repval_grad)
      last, term, rew = [obs[k] for k in ('is_last', 'is_terminal', 'reward')]
      boot = imgloss_out['ret'][:, 0].reshape(B, K)
      if self._shape:
        rew = rew + obs['shape']     # what the critic learns in imagination
      if self._lphi:
        # The same shaping on real steps; none across an episode start.
        rew = rew + potential_shaping(
            self._phi(self.feat2tensor(feat), 2), 1.0 - f32(term),
            float(self.config.lphi.gamma), first=reset)
      feat, last, term, rew, boot = jax.tree.map(
          lambda x: x[:, -K:], (feat, last, term, rew, boot))
      if self._market:
        # The same valuation on the real reward: P* per step alive.
        rprice = self._price(obs)[:, -K:]
        rew = rew + rprice * f32(~term)
      inp = self.feat2tensor(feat)
      if self._use_map and self._map_to_actor:
        d2 = deter2_step[:, -K:].reshape((B * K, -1))
        mf = self.mapfeat(d2).reshape((B, K, -1))
        if self._market:
          mf = self._with_price(mf, rprice)
        inp = self.actor2tensor(feat, mf)
      value, slow = self.val, self.slowval
      base = inp                     # the actor's view, before the goal
      if self._use_mgr:
        # The game head on replay, with the goal and segment step the agent
        # really had there -- the same input the imagined rollouts resume.
        inp = jnp.concatenate([inp, self._goalfeat(
            obs['goal'][:, -K:], obs['gphase'][:, -K:])], -1)
        rflags = obs['goalreach'][:, -K:] > 0.5
        qinp = inp
        inp = self._mgr_input(inp, deter2_step[:, -K:], rflags)
        value = lambda x, b: self.val(x, b)['game']
        slow = lambda x, b: self.slowval(x, b)['game']
      else:
        qinp = inp
      if self._market:
        qs, ql = self._qheads(qinp, 2)
        inp = jnp.concatenate([inp, self._profit(qs, ql, rprice)], -1)
      los, reploss_out, mets = repl_loss(
          last, term, rew, boot,
          value(inp, 2),
          slow(inp, 2),
          self.valnorm,
          update=training,
          horizon=self.config.horizon,
          **self.config.repl_loss)
      losses.update(los)
      metrics.update(prefix(mets, 'reploss'))
      if self._taste and training:
        metrics.update(prefix(self._taste_mgr_evidence(
            base, deter2_step[:, -K:], obs, reploss_out['ret'], last, K,
            price=self._price(obs) if self._market else None),
            'taste'))

    assert set(losses.keys()) == set(self.scales.keys()), (
        sorted(losses.keys()), sorted(self.scales.keys()))
    metrics.update({f'loss/{k}': v.mean() for k, v in losses.items()})
    loss = sum([v.mean() * self.scales[k] for k, v in losses.items()])

    carry = (enc_carry, dyn_carry, dec_carry, map_carry)
    entries = (enc_entries, dyn_entries, dec_entries, map_entries)
    outs = {'tokens': tokens, 'repfeat': repfeat, 'losses': losses}
    return loss, (carry, entries, outs, metrics)

  def report(self, carry, data):
    if not self.config.report:
      return carry, {}

    carry, obs, prevact, _ = self._apply_replay_context(carry, data)
    (enc_carry, dyn_carry, dec_carry, map_carry) = carry
    B, T = obs['is_first'].shape
    RB = min(6, B)
    metrics = {}

    # Train metrics
    _, (new_carry, entries, outs, mets) = self.loss(
        carry, obs, prevact, training=False)
    metrics.update(mets)

    # Grad norms
    if self.config.report_gradnorms:
      for key in self.scales:
        try:
          lossfn = lambda data, carry: self.loss(
              carry, obs, prevact, training=False)[1][2]['losses'][key].mean()
          grad = nj.grad(lossfn, self.modules)(data, carry)[-1]
          metrics[f'gradnorm/{key}'] = optax.global_norm(grad)
        except KeyError:
          print(f'Skipping gradnorm summary for missing loss: {key}')

    # Open loop
    firsthalf = lambda xs: jax.tree.map(lambda x: x[:RB, :T // 2], xs)
    secondhalf = lambda xs: jax.tree.map(lambda x: x[:RB, T // 2:], xs)
    dyn_carry = jax.tree.map(lambda x: x[:RB], dyn_carry)
    dec_carry = jax.tree.map(lambda x: x[:RB], dec_carry)
    dyn_carry, _, obsfeat = self.dyn.observe(
        dyn_carry, firsthalf(outs['tokens']), firsthalf(prevact),
        firsthalf(obs['is_first']), training=False)
    _, imgfeat, _ = self.dyn.imagine(
        dyn_carry, secondhalf(prevact), length=T - T // 2, training=False)
    dec_carry, _, obsrecons = self.dec(
        dec_carry, obsfeat, firsthalf(obs['is_first']), training=False)
    dec_carry, _, imgrecons = self.dec(
        dec_carry, imgfeat, jnp.zeros_like(secondhalf(obs['is_first'])),
        training=False)

    # Video preds
    for key in self.dec.imgkeys:
      assert obs[key].dtype == jnp.uint8
      true = obs[key][:RB]
      pred = jnp.concatenate([obsrecons[key].pred(), imgrecons[key].pred()], 1)
      pred = jnp.clip(pred * 255, 0, 255).astype(jnp.uint8)
      error = ((i32(pred) - i32(true) + 255) / 2).astype(np.uint8)
      video = jnp.concatenate([true, pred, error], 2)

      video = jnp.pad(video, [[0, 0], [0, 0], [2, 2], [2, 2], [0, 0]])
      mask = jnp.zeros(video.shape, bool).at[:, :, 2:-2, 2:-2, :].set(True)
      border = jnp.full((T, 3), jnp.array([0, 255, 0]), jnp.uint8)
      border = border.at[T // 2:].set(jnp.array([255, 0, 0], jnp.uint8))
      video = jnp.where(mask, video, border[None, :, None, None, :])
      video = jnp.concatenate([video, 0 * video[:, :10]], 1)

      B, T, H, W, C = video.shape
      grid = video.transpose((1, 2, 0, 3, 4)).reshape((T, H, B * W, C))
      metrics[f'openloop/{key}'] = grid

    carry = (*new_carry, {k: data[k][:, -1] for k in self.act_space})
    return carry, metrics

  def _apply_replay_context(self, carry, data):
    (enc_carry, dyn_carry, dec_carry, map_carry, prevact) = carry
    carry = (enc_carry, dyn_carry, dec_carry, map_carry)
    stepid = data['stepid']
    keys = list(self.obs_space)
    if self._use_mgr:
      keys += ['goal', 'gphase']      # what the agent pursued at each step
    if self._shift:
      keys += ['pstar', 'mshift', 'mfeat', 'mdraw']   # the market at each step
    if self._use_afford:
      keys += ['probe']               # where the probe chose the action
    obs = {k: data[k] for k in keys}
    prepend = lambda x, y: jnp.concatenate([x[:, None], y[:, :-1]], 1)
    prevact = {k: prepend(prevact[k], data[k]) for k in self.act_space}
    if not self.config.replay_context:
      return carry, obs, prevact, stepid

    K = self.config.replay_context
    nested = elements.tree.nestdict(data)
    entries = [nested.get(k, {}) for k in ('enc', 'dyn', 'dec', 'map')]
    lhs = lambda xs: jax.tree.map(lambda x: x[:, :K], xs)
    rhs = lambda xs: jax.tree.map(lambda x: x[:, K:], xs)
    rep_carry = (
        self.enc.truncate(lhs(entries[0]), enc_carry),
        self.dyn.truncate(lhs(entries[1]), dyn_carry),
        self.dec.truncate(lhs(entries[2]), dec_carry),
        self._map_truncate(lhs(entries[3]), map_carry))
    rep_obs = {k: rhs(data[k]) for k in keys}
    rep_prevact = {k: data[k][:, K - 1: -1] for k in self.act_space}
    rep_stepid = rhs(stepid)

    first_chunk = (data['consec'][:, 0] == 0)
    carry, obs, prevact, stepid = jax.tree.map(
        lambda normal, replay: nn.where(first_chunk, replay, normal),
        (carry, rhs(obs), rhs(prevact), rhs(stepid)),
        (rep_carry, rep_obs, rep_prevact, rep_stepid))
    return carry, obs, prevact, stepid

  def _make_opt(
      self,
      lr: float = 4e-5,
      agc: float = 0.3,
      eps: float = 1e-20,
      beta1: float = 0.9,
      beta2: float = 0.999,
      momentum: bool = True,
      nesterov: bool = False,
      wd: float = 0.0,
      wdregex: str = r'/kernel$',
      schedule: str = 'const',
      warmup: int = 1000,
      anneal: int = 0,
  ):
    chain = []
    chain.append(embodied.jax.opt.clip_by_agc(agc))
    chain.append(embodied.jax.opt.scale_by_rms(beta2, eps))
    chain.append(embodied.jax.opt.scale_by_momentum(beta1, nesterov))
    if wd:
      assert not wdregex[0].isnumeric(), wdregex
      pattern = re.compile(wdregex)
      wdmask = lambda params: {k: bool(pattern.search(k)) for k in params}
      chain.append(optax.add_decayed_weights(wd, wdmask))
    assert anneal > 0 or schedule == 'const'
    if schedule == 'const':
      sched = optax.constant_schedule(lr)
    elif schedule == 'linear':
      sched = optax.linear_schedule(lr, 0.1 * lr, anneal - warmup)
    elif schedule == 'cosine':
      sched = optax.cosine_decay_schedule(lr, anneal - warmup, 0.1 * lr)
    else:
      raise NotImplementedError(schedule)
    if warmup:
      ramp = optax.linear_schedule(0.0, lr, warmup)
      sched = optax.join_schedules([ramp, sched], [warmup])
    chain.append(optax.scale_by_learning_rate(sched))
    return optax.chain(*chain)


def readiness_labels(ach, first, horizon):
  """What the learned potential's head predicts, from replay in hindsight.

  ach (B, T, A) the achievements unlocked at each step, first (B, T) episode
  starts. Returns y (B, T, A): whether achievement k unlocks at one of steps
  t+1 .. t+horizon of the same episode, and ok (B, T): whether that whole
  window lies inside the sequence (an episode that ends inside it is complete,
  so it counts). Since an achievement unlocks once per episode, a done one
  labels 0: the potential of a finished achievement falls to 0 as its reward
  is paid, which is the hand-written potential's ramp (prerequisites up to
  ceil, the unlock the rest).
  """
  B, T, A = ach.shape
  horizon = int(min(horizon, T - 1))
  ep = jnp.cumsum(f32(first), 1)
  hit = jnp.zeros((B, T, A), bool)
  for j in range(1, horizon + 1):
    nxt = jnp.pad(ach[:, j:] > 0, ((0, 0), (0, j), (0, 0)))
    later = jnp.pad(ep[:, j:], ((0, 0), (0, j)), constant_values=-1.0)
    hit = hit | (nxt & (later == ep)[..., None])
  ok = jnp.broadcast_to(jnp.arange(T) < T - horizon, (B, T))
  return f32(hit), f32(ok)


def potential_shaping(phi, live, gamma, first=None):
  """F_t = gamma * live_t * phi_t - phi_{t-1}, paid on arrival at step t
  (index 0 gets 0). live_t is 0 at a death, so Phi is handed back. Where
  `first` marks an episode start, F_t = 0: the previous state belongs to the
  last episode. phi, live, first (B, T) -> (B, T)."""
  live = jnp.broadcast_to(f32(live), phi.shape)
  shaping = gamma * live[:, 1:] * phi[:, 1:] - phi[:, :-1]
  if first is not None:
    shaping = shaping * (1.0 - f32(first[:, 1:]))
  return jnp.concatenate([jnp.zeros_like(shaping[:, :1]), shaping], 1)


def imag_loss(
    act, rew, con,
    policy, value, slowvalue,
    retnorm, valnorm, advnorm,
    update,
    contdisc=True,
    slowtar=True,
    horizon=333,
    lam=0.95,
    actent=3e-4,
    slowreg=1.0,
):
  losses = {}
  metrics = {}

  voffset, vscale = valnorm.stats()
  val = value.pred() * vscale + voffset
  slowval = slowvalue.pred() * vscale + voffset
  tarval = slowval if slowtar else val
  disc = 1 if contdisc else 1 - 1 / horizon
  weight = jnp.cumprod(disc * con, 1) / disc
  last = jnp.zeros_like(con)
  term = 1 - con
  ret = lambda_return(last, term, rew, tarval, tarval, disc, lam)

  roffset, rscale = retnorm(ret, update)
  adv = (ret - tarval[:, :-1]) / rscale
  aoffset, ascale = advnorm(adv, update)
  adv_normed = (adv - aoffset) / ascale
  logpi = sum([v.logp(sg(act[k]))[:, :-1] for k, v in policy.items()])
  ents = {k: v.entropy()[:, :-1] for k, v in policy.items()}
  policy_loss = sg(weight[:, :-1]) * -(
      logpi * sg(adv_normed) + actent * sum(ents.values()))
  losses['policy'] = policy_loss

  voffset, vscale = valnorm(ret, update)
  tar_normed = (ret - voffset) / vscale
  tar_padded = jnp.concatenate([tar_normed, 0 * tar_normed[:, -1:]], 1)
  losses['value'] = sg(weight[:, :-1]) * (
      value.loss(sg(tar_padded)) +
      slowreg * value.loss(sg(slowvalue.pred())))[:, :-1]

  ret_normed = (ret - roffset) / rscale
  metrics['adv'] = adv.mean()
  metrics['adv_std'] = adv.std()
  metrics['adv_mag'] = jnp.abs(adv).mean()
  metrics['rew'] = rew.mean()
  metrics['con'] = con.mean()
  metrics['ret'] = ret_normed.mean()
  metrics['val'] = val.mean()
  metrics['tar'] = tar_normed.mean()
  metrics['weight'] = weight.mean()
  metrics['slowval'] = slowval.mean()
  metrics['ret_min'] = ret_normed.min()
  metrics['ret_max'] = ret_normed.max()
  metrics['ret_rate'] = (jnp.abs(ret_normed) >= 1.0).mean()
  for k in act:
    metrics[f'ent/{k}'] = ents[k].mean()
    if hasattr(policy[k], 'minent'):
      lo, hi = policy[k].minent, policy[k].maxent
      metrics[f'rand/{k}'] = (ents[k].mean() - lo) / (hi - lo)

  outs = {}
  outs['ret'] = ret
  return losses, outs, metrics


def imag_loss_streams(
    act, con, policy, streams,
    update,
    contdisc=True,
    slowtar=True,
    horizon=333,
    lam=0.95,
    actent=3e-4,
    slowreg=1.0,
):
  """imag_loss with several reward streams, one value head per stream.

  ``streams`` maps a name to (rew, value, slowvalue, retnorm, valnorm, advnorm,
  weight). Each stream gets its own lambda-return, its own value loss and its
  own return normalisation; the policy follows sum_k weight_k * adv_k of the
  NORMALISED advantages. So each stream counts by its weight, not by its raw
  scale -- the fix for manager v1.1, where the goal bonuses and the game
  reward were summed into one return at sizes nobody had chosen on purpose.
  """
  losses, metrics, outs = {}, {}, {}
  disc = 1 if contdisc else 1 - 1 / horizon
  weight = jnp.cumprod(disc * con, 1) / disc
  last = jnp.zeros_like(con)
  term = 1 - con
  total_adv = 0.0
  value_loss = 0.0
  for name, (rew, value, slowvalue, retnorm, valnorm, advnorm, w) in (
      streams.items()):
    voffset, vscale = valnorm.stats()
    val = value.pred() * vscale + voffset
    slowval = slowvalue.pred() * vscale + voffset
    tarval = slowval if slowtar else val
    ret = lambda_return(last, term, rew, tarval, tarval, disc, lam)
    roffset, rscale = retnorm(ret, update)
    adv = (ret - tarval[:, :-1]) / rscale
    aoffset, ascale = advnorm(adv, update)
    total_adv = total_adv + w * (adv - aoffset) / ascale
    voffset, vscale = valnorm(ret, update)
    tar_normed = (ret - voffset) / vscale
    tar_padded = jnp.concatenate([tar_normed, 0 * tar_normed[:, -1:]], 1)
    value_loss = value_loss + sg(weight[:, :-1]) * (
        value.loss(sg(tar_padded)) +
        slowreg * value.loss(sg(slowvalue.pred())))[:, :-1]
    outs[f'ret/{name}'] = ret
    outs[f'rscale/{name}'] = rscale
    metrics[f'{name}/adv_mag'] = jnp.abs(adv).mean()
    metrics[f'{name}/rew'] = rew.mean()
    metrics[f'{name}/ret'] = ((ret - roffset) / rscale).mean()
    metrics[f'{name}/val'] = val.mean()
    metrics[f'{name}/rscale'] = rscale
  logpi = sum([v.logp(sg(act[k]))[:, :-1] for k, v in policy.items()])
  ents = {k: v.entropy()[:, :-1] for k, v in policy.items()}
  losses['policy'] = sg(weight[:, :-1]) * -(
      logpi * sg(total_adv) + actent * sum(ents.values()))
  losses['value'] = value_loss
  metrics['con'] = con.mean()
  metrics['weight'] = weight.mean()
  for k in act:
    metrics[f'ent/{k}'] = ents[k].mean()
    if hasattr(policy[k], 'minent'):
      lo, hi = policy[k].minent, policy[k].maxent
      metrics[f'rand/{k}'] = (ents[k].mean() - lo) / (hi - lo)
  outs['weight'] = weight
  return losses, outs, metrics


def repl_loss(
    last, term, rew, boot,
    value, slowvalue, valnorm,
    update=True,
    slowreg=1.0,
    slowtar=True,
    horizon=333,
    lam=0.95,
):
  losses = {}

  voffset, vscale = valnorm.stats()
  val = value.pred() * vscale + voffset
  slowval = slowvalue.pred() * vscale + voffset
  tarval = slowval if slowtar else val
  disc = 1 - 1 / horizon
  weight = f32(~last)
  ret = lambda_return(last, term, rew, tarval, boot, disc, lam)

  voffset, vscale = valnorm(ret, update)
  ret_normed = (ret - voffset) / vscale
  ret_padded = jnp.concatenate([ret_normed, 0 * ret_normed[:, -1:]], 1)
  losses['repval'] = weight[:, :-1] * (
      value.loss(sg(ret_padded)) +
      slowreg * value.loss(sg(slowvalue.pred())))[:, :-1]

  outs = {}
  outs['ret'] = ret
  metrics = {}

  return losses, outs, metrics


def lambda_return(last, term, rew, val, boot, disc, lam):
  chex.assert_equal_shape((last, term, rew, val, boot))
  rets = [boot[:, -1]]
  live = (1 - f32(term))[:, 1:] * disc
  cont = (1 - f32(last))[:, 1:] * lam
  interm = rew[:, 1:] + (1 - cont) * live * boot[:, 1:]
  for t in reversed(range(live.shape[1])):
    rets.append(interm[:, t] + live[:, t] * cont[:, t] * rets[-1])
  return jnp.stack(list(reversed(rets))[:-1], 1)
