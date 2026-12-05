"""Step-1 diagnosis on existing checkpoints, no training (docs/diagnosis-step1.md).

  craft   Rigged crafting: a table on the next tile, the materials in the bag,
          meters full. Does the agent make a wood (or stone) pickaxe within
          1, 2, 3 and 40 steps?
  audit   Normal episodes on fixed worlds: the share of steps whose action
          changed nothing, split by why (NOOP pressed, a move into a block, DO
          on nothing, a craft or place whose precondition failed).
  memory  Paired out-of-view test. The agent sees a crafting table, is walked
          away by a fixed script until it is out of view, and ends on the same
          tile with the same view and bag (1 wood: too little to place a new
          table, enough for a pickaxe at the old one). Only the side the table
          was on differs. Does it head back to that side? Control: the table
          still in view at the end.
  gap     Manager vs worker (named-goal managers only). At the manager's own
          decisions on fixed worlds, every goal still open is forced on the
          worker for one hold; is it reached? Compared with the goal the
          manager picked and with the goal the agent actually reached next (a
          real, reachable future goal: the Hi-LeWM-style substitution).
  all     craft, audit, memory, and gap when the run has a named-goal manager,
          in one process (one compile).

Run from a code dir that loads the run (box: ~/vtmgr), on the CPU:
  env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= python tools/diag_probes.py all \
      --logdir ~/logdir/vanilla
Each probe prints one line `RESULT <json>`; tools/diag_report.py tabulates.
"""

import argparse
import collections
import copy
import dataclasses
import json
import sys
import time
import types

import elements
import jax
import jax.numpy as jnp
import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'tools')
import death_eval as de   # noqa: E402  (from_run, reseed, unwrap)


# --- loading and stepping ----------------------------------------------------

def load(logdir, rest):
  from dreamerv3 import main as dv3main
  # The probes only act: skip compiling train and report at agent init, which
  # outgrew a 16 GB side-job cap on the map-model runs.
  from embodied.jax import agent as jaxagent
  jaxagent.Agent._compile_train = lambda self: None
  jaxagent.Agent._compile_report = lambda self: None
  config = de.from_run(logdir, rest + [
      f'--logdir={logdir}', '--jax.platform=cpu',
      '--env.craftax.survival=none'])
  agent = dv3main.make_agent(config)
  env = dv3main.make_env(config, 0)
  cp = elements.Checkpoint(elements.Path(logdir) / 'ckpt')
  cp.agent = agent
  cp.load(keys=['agent'])
  return config, agent, env


def act(agent, carry, obs, mode='train'):
  batched = {k: np.asarray(v)[None] for k, v in obs.items()
             if not k.startswith('log/')}
  carry, a, out = agent.policy(carry, batched, mode=mode)
  return carry, int(np.asarray(a['action'])[0]), out


def fill(leaf, value):
  """A carry leaf set to `value`. The agent wrapper hands the carry back with
  every leaf split into a list of per-env device arrays; a host array there
  trips its transfer guard."""
  with jax.transfer_guard('allow'):
    return [jnp.full_like(x, value) for x in leaf]


def step(env, a):
  return env.step({'action': np.int32(a), 'reset': np.zeros((), bool)})


def reset(env, seed):
  de.reseed(env, seed)
  return env.step({'action': np.zeros((), np.int32), 'reset': np.ones((), bool)})


def state_of(env):
  return de.unwrap(env)._state


def like(ref, val):
  # Craftax mixes int32 and float32 fields, and the jitted step rejects a
  # carry whose dtypes changed.
  return np.asarray(val, np.asarray(ref).dtype)


def rigged(env, edit):
  """Reset-to a state edited on the host; returns the is_first observation."""
  with jax.transfer_guard('allow'):
    state, prev_ach = env.save_state()
    state = jax.device_put(edit(jax.device_get(state)))
  return env.reset_to((state, prev_ach))


def full_meters(s):
  return dict(player_food=like(s.player_food, 9),
              player_drink=like(s.player_drink, 9),
              player_energy=like(s.player_energy, 9),
              player_health=like(s.player_health, 9))


def set_inventory(s, **kw):
  return dataclasses.replace(s.inventory, **{
      k: like(getattr(s.inventory, k), v) for k, v in kw.items()})


def put_block(s, cells, value):
  blocks = np.array(s.map)
  lvl = int(s.player_level)
  for y, x in cells:
    if 0 <= y < blocks.shape[1] and 0 <= x < blocks.shape[2]:
      blocks[lvl, y, x] = value
  return blocks


def no_mobs(s):
  out = {}
  for name in ('melee_mobs', 'passive_mobs', 'ranged_mobs'):
    mobs = getattr(s, name, None)
    if mobs is not None:
      out[name] = dataclasses.replace(
          mobs, mask=np.zeros_like(np.asarray(mobs.mask)))
  return out


def se(xs):
  xs = np.asarray(xs, float)
  return float(xs.std(ddof=1) / np.sqrt(len(xs))) if len(xs) > 1 else None


def result(probe, logdir, **kw):
  print('RESULT ' + json.dumps(dict(probe=probe, run=logdir.rstrip('/').split('/')[-1], **kw)),
        flush=True)


# --- probe 1a: rigged crafting ----------------------------------------------

def probe_craft(agent, env, logdir, trials, steps=40, warmup=150):
  """Two rigs. `fresh`: the scene is the agent's first observation, which no
  training episode ever opens on. `mid`: the agent plays until it has wood (as
  in a real episode), then the table appears beside it and its memory is kept;
  it is told its last action was NOOP, the step that shows the table."""
  from craftax.craftax.constants import Action, BlockType
  kinds = {
      # name: (inventory, pickaxe level that means success, craft action)
      'wood_pickaxe': (dict(wood=5, pickaxe=0), 1, Action.MAKE_WOOD_PICKAXE.value),
      'stone_pickaxe': (dict(wood=5, stone=5, pickaxe=1), 2,
                        Action.MAKE_STONE_PICKAXE.value),
  }
  out = {}
  for rig, (name, (inv, level, key)) in [
      (r, k) for r in ('fresh', 'mid') for k in kinds.items()]:
    first, pressed, skipped = [], 0, 0
    for trial in range(trials):
      obs = reset(env, 1000 + trial)

      def edit(s):
        y, x = np.asarray(s.player_position).reshape(2).astype(int)
        around = [(y + dy, x + dx) for dy in (-1, 0, 1) for dx in (-1, 0, 1)]
        blocks = put_block(s, around, BlockType.GRASS.value)
        blocks[int(s.player_level), y - 1, x] = BlockType.CRAFTING_TABLE.value
        return dataclasses.replace(
            s, map=blocks, inventory=set_inventory(s, **inv), **full_meters(s))

      if rig == 'fresh':
        obs = rigged(env, edit)
        carry = agent.init_policy(batch_size=1)
      else:
        carry, alive = agent.init_policy(batch_size=1), False
        for _ in range(warmup):
          carry, a, _ = act(agent, carry, obs)
          obs = step(env, a)
          if bool(obs['is_last']):
            break
          with jax.transfer_guard('allow'):
            if int(np.asarray(state_of(env).inventory.wood)) >= 1:
              alive = True
              break
        if not alive:
          skipped += 1
          continue
        e = de.unwrap(env)
        with jax.transfer_guard('allow'):
          e._state = jax.device_put(edit(jax.device_get(e._state)))
        carry, _, _ = act(agent, carry, obs)
        prevact = dict(carry[-1])
        prevact['action'] = fill(prevact['action'], Action.NOOP.value)
        carry = (*carry[:-1], prevact)
        obs = step(env, Action.NOOP.value)
      done_at, hit_key = None, False
      for t in range(1, steps + 1):
        carry, a, _ = act(agent, carry, obs)
        hit_key |= (a == key and t <= 3)
        obs = step(env, a)
        with jax.transfer_guard('allow'):
          if int(np.asarray(state_of(env).inventory.pickaxe)) >= level:
            done_at = t
            break
        if bool(obs['is_last']):
          break
      first.append(done_at)
      pressed += int(hit_key)
    rate = lambda k: (float(np.mean([f is not None and f <= k for f in first]))
                      if first else None)
    out[name if rig == 'fresh' else 'mid_' + name] = dict(
        trials=len(first), skipped=skipped, within1=rate(1), within2=rate(2),
        within3=rate(3), within40=rate(steps),
        key_in_first3=pressed / max(len(first), 1))
  result('craft', logdir, **out)
  return out


# --- probe 1b: wasted actions -----------------------------------------------

DEAD = set(range(20, 24)) | {24, 26, 27} | set(range(29, 43))   # floor-1 impossible


def signature(s):
  inv = s.inventory
  mobs = 0.0
  for name in ('melee_mobs', 'passive_mobs', 'ranged_mobs'):
    m = getattr(s, name, None)
    if m is not None:
      mobs += float((np.asarray(m.health) * np.asarray(m.mask)).sum())
  from craftax.craftax.constants import DIRECTIONS
  pos = np.asarray(s.player_position).reshape(2).astype(int)
  face = pos + np.asarray(DIRECTIONS)[int(np.asarray(s.player_direction))]
  plane = np.asarray(s.map)[int(s.player_level)]
  inb = 0 <= face[0] < plane.shape[0] and 0 <= face[1] < plane.shape[1]
  return (tuple(pos.tolist()),
          tuple(float(np.asarray(getattr(inv, f)).reshape(-1)[0])
                for f in inv.__dataclass_fields__),
          int(np.asarray(s.achievements).sum()),
          int(plane[face[0], face[1]]) if inb else -1,
          bool(np.asarray(s.is_sleeping)), round(mobs, 3),
          int(np.asarray(s.player_level)))


def probe_audit(agent, env, logdir, episodes, max_steps=1000):
  kinds = collections.Counter()
  per_action_fail = collections.Counter()
  per_action = collections.Counter()
  total, lengths = 0, []
  for ep in range(episodes):
    obs = reset(env, ep)
    carry = agent.init_policy(batch_size=1)
    with jax.transfer_guard('allow'):
      s = jax.device_get(state_of(env))
    prev, meters = signature(s), (float(s.player_food), float(s.player_drink))
    t = 0
    while t < max_steps:
      carry, a, _ = act(agent, carry, obs)
      obs = step(env, a)
      t += 1
      with jax.transfer_guard('allow'):
        s = jax.device_get(state_of(env))
      now, m2 = signature(s), (float(s.player_food), float(s.player_drink))
      changed = now != prev or m2[0] > meters[0] or m2[1] > meters[1]
      per_action[a] += 1
      if a == 0:
        kinds['noop'] += 1
      elif 1 <= a <= 4:
        kinds['move_ok' if now[0] != prev[0] else 'move_blocked'] += 1
      elif a == 5:
        kinds['do_ok' if changed else 'do_nothing'] += 1
      elif changed:
        kinds['special_ok'] += 1
      else:
        kinds['special_failed_dead' if a in DEAD else 'special_failed'] += 1
        per_action_fail[a] += 1
      prev, meters = now, m2
      if bool(obs['is_last']):
        break
    total += t
    lengths.append(t)
  from craftax.craftax.constants import Action
  names = {x.value: x.name for x in Action}
  frac = {k: v / total for k, v in kinds.items()}
  wasted = sum(frac.get(k, 0.0) for k in (
      'noop', 'move_blocked', 'do_nothing', 'special_failed',
      'special_failed_dead'))
  top_fail = [(names[a], n / total) for a, n in per_action_fail.most_common(6)]
  result('audit', logdir, episodes=episodes, steps=total,
         mean_length=float(np.mean(lengths)), wasted=wasted,
         silent_precondition=frac.get('special_failed', 0.0)
         + frac.get('special_failed_dead', 0.0),
         kinds=frac, top_failed=top_fail)


# --- probe 2: out-of-view memory --------------------------------------------

def probe_memory(agent, env, logdir, worlds, delays=(0,), **kw):
  for delay in delays:
    memory_at(agent, env, logdir, worlds, delay, **kw)


def memory_at(agent, env, logdir, worlds, delay, steps=60, away=8, near=3,
              walk=7):
  """One delay: after the walk the agent steps down and up `delay // 2 + 1`
  times on the same column, so it ends on the same tile, facing up, and the
  table has been out of view for `delay` more steps. A 9-step history is
  within reach of RSSM1's own state; a long delay tests memory that lasts."""
  from craftax.craftax.constants import Action, BlockType
  L, R, U, D = (Action.LEFT.value, Action.RIGHT.value, Action.UP.value,
                Action.DOWN.value)
  rows = []
  same_view = {'out': [], 'in': []}
  for w in range(worlds):
    finals = {}
    for cond, dist in (('out', away), ('in', near)):
      for side in (-1, 1):
        reset(env, 2000 + w)
        anchor = {}

        def edit(s):
          y, x = np.asarray(s.player_position).reshape(2).astype(int)
          H, W = np.asarray(s.map).shape[1:]
          y0 = int(np.clip(y, 7, H - 8))
          x0 = int(np.clip(x, away + 6, W - away - 7))
          anchor.update(y0=y0, x0=x0)
          area = [(yy, xx) for yy in range(y0 - 6, y0 + 7)
                  for xx in range(x0 - away - 5, x0 + away + 6)]
          blocks = put_block(s, area, BlockType.GRASS.value)
          blocks[int(s.player_level), y0 - 1, x0 + side * dist] = (
              BlockType.CRAFTING_TABLE.value)
          extra = {}
          if hasattr(s, 'item_map'):
            items = np.array(s.item_map)
            for yy, xx in area:
              items[int(s.player_level), yy, xx] = 0
            extra['item_map'] = items
          start = np.asarray(s.player_position).copy()
          start.reshape(-1)[:2] = (y0, x0 + side * walk)
          return dataclasses.replace(
              s, map=blocks, player_position=like(s.player_position, start),
              inventory=set_inventory(s, wood=1), **full_meters(s),
              **no_mobs(s), **extra)

        obs = rigged(env, edit)
        carry = agent.init_policy(batch_size=1)
        script = [L if side > 0 else R] * walk + [D, U] * (delay // 2 + 1)
        for a in script:
          carry, _, _ = act(agent, carry, obs)
          prevact = dict(carry[-1])
          prevact['action'] = fill(prevact['action'], a)
          carry = (*carry[:-1], prevact)
          obs = step(env, a)
        y0, x0 = anchor['y0'], anchor['x0']
        with jax.transfer_guard('allow'):
          pos = np.asarray(state_of(env).player_position).reshape(2).astype(int)
        placed_ok = (int(pos[0]), int(pos[1])) == (y0, x0)
        finals[(cond, side)] = np.asarray(obs['vector']).copy()
        table = np.array([y0 - 1, x0 + side * dist])
        first_dir, disp20, reached, crafted = 0, None, None, None
        for t in range(1, steps + 1):
          carry, a, _ = act(agent, carry, obs)
          obs = step(env, a)
          with jax.transfer_guard('allow'):
            s = state_of(env)
            p = np.asarray(s.player_position).reshape(2).astype(int)
            pick = int(np.asarray(s.inventory.pickaxe))
          dx = int(p[1]) - x0
          if first_dir == 0 and dx != 0:
            first_dir = int(np.sign(dx))
          if t == 20:
            disp20 = dx * side
          if reached is None and np.abs(p - table).max() <= 1:
            reached = t
          if crafted is None and pick >= 1:
            crafted = t
          if bool(obs['is_last']):
            break
        rows.append(dict(world=w, cond=cond, side=side, placed_ok=placed_ok,
                         toward=(first_dir == side) if first_dir else None,
                         disp20=disp20, reached=reached, crafted=crafted))
    for cond in ('out', 'in'):
      same = bool(np.array_equal(finals[(cond, -1)], finals[(cond, 1)]))
      same_view[cond].append(same)
      for r in rows[-4:]:
        if r['cond'] == cond:
          r['clean'] = same

  def summarize(rs):
    tw = [r['toward'] for r in rs if r['toward'] is not None]
    d20 = [r['disp20'] for r in rs if r['disp20'] is not None]
    return dict(
        trials=len(rs),
        toward=float(np.mean(tw)) if tw else None, toward_n=len(tw),
        toward_se=se(tw),
        disp20=float(np.mean(d20)) if d20 else None, disp20_se=se(d20),
        reached=float(np.mean([r['reached'] is not None for r in rs])) if rs else None,
        crafted=float(np.mean([r['crafted'] is not None for r in rs])) if rs else None)

  summary = {}
  for cond in ('out', 'in'):
    rs = [r for r in rows if r['cond'] == cond and r['placed_ok']]
    summary[cond] = summarize(rs)
    # Pairs whose two final observations are identical (a mob that spawned
    # in view, say, breaks the pairing): only there is memory the only
    # difference.
    summary[cond + '_clean'] = summarize([r for r in rs if r['clean']])
  result('memory', logdir, worlds=worlds, delay=delay,
         same_final_view=float(np.mean(same_view['out'])),
         placed_ok=float(np.mean([r['placed_ok'] for r in rows])), **summary)


# --- probe 3: manager vs worker ---------------------------------------------

def patch_manager(agent):
  """Let the probe pin the manager's goal and read its distribution.

  Adds two carry entries before anything is traced: `force` (keep the goal in
  the carry, never decide) and `mprobs` (the manager's distribution at this
  step, reached goals ruled out as the agent itself does).
  """
  model = agent.model
  cls = type(model)
  orig_init, orig_act = cls._map_initial, cls._mgr_act

  def init(self, batch_size):
    c = dict(orig_init(self, batch_size))
    c['force'] = jnp.zeros((batch_size,), bool)
    c['mprobs'] = jnp.zeros((batch_size, self._goals), jnp.float32)
    return c

  def mgr_act(self, prev, carry, ainp, reset, obs, feat1=None):
    goal, phase, c2 = orig_act(self, prev, carry, ainp, reset, obs, feat1)
    flags = obs['goalreach'] > 0.5
    reached = (obs['goalphi'] >= 1.0 - 1e-3) & (jnp.arange(self._goals) > 0)
    x = self._mgr_input(ainp, carry['deter2'], flags)
    probs = jax.nn.softmax(
        self._mgr_dist(x, 1, reached).logits.astype(jnp.float32), -1)
    force = prev['force']
    goal = jnp.where(force, prev['goal'], goal)
    phase = jnp.where(force, prev['gphase'], phase)
    c2 = {**c2, 'goal': goal, 'gphase': phase + 1, 'force': force,
          'mprobs': probs}
    return goal, phase, c2

  cls._map_initial, cls._mgr_act = init, mgr_act
  return model


SKIP_ENV = ('_env', '_params', '_static_params')


def env_snapshot(env):
  e = de.unwrap(env)
  keep = {}
  for k, v in vars(e).items():
    if k in SKIP_ENV or callable(v) or isinstance(v, types.ModuleType):
      continue
    keep[k] = v
  with jax.transfer_guard('allow'):
    return copy.deepcopy(keep)


def env_restore(env, snap):
  with jax.transfer_guard('allow'):
    vars(de.unwrap(env)).update(copy.deepcopy(snap))


def probe_gap(agent, env, logdir, worlds, decisions, horizon_next=64):
  from dreamerv3 import craftax_goals as G
  model = agent.model
  hold = int(model._hold)
  names = G.GOALS
  recs = []
  for w in range(worlds):
    obs = reset(env, w)
    carry = agent.init_policy(batch_size=1)
    phis, points, t = [], [], 0
    last_needed = None
    while t < 1000:
      snap = (env_snapshot(env), copy.deepcopy(obs), carry)
      carry, a, out = act(agent, carry, obs)
      phis.append(np.asarray(obs['goalphi']).copy())
      if len(points) < decisions and int(np.asarray(out['gphase'])[0]) == 0:
        points.append(dict(t=t, snap=snap, pick=int(np.asarray(out['goal'])[0]),
                           probs=np.asarray(carry[3]['mprobs'])[0].astype(float),
                           phi=phis[-1]))
        last_needed = t + horizon_next
      obs = step(env, a)
      t += 1
      if bool(obs['is_last']) or (len(points) >= decisions and t > last_needed):
        break
    phis.append(np.asarray(obs['goalphi']).copy())
    phis = np.stack(phis)
    for pt in points:
      open_goals = [g for g in range(1, len(names)) if pt['phi'][g] < 1.0 - 1e-3]
      if not open_goals:
        continue
      later = phis[pt['t'] + 1: pt['t'] + 1 + horizon_next]
      future = next((g for row in later for g in open_goals
                     if row[g] >= 1.0 - 1e-3), None)
      success = {}
      for g in open_goals:
        env_restore(env, pt['snap'][0])
        o = copy.deepcopy(pt['snap'][1])
        c = pt['snap'][2]
        m = dict(c[3])
        m['force'] = fill(m['force'], True)
        m['goal'] = fill(m['goal'], g)
        m['gphase'] = fill(m['gphase'], 0)
        c = (*c[:3], m, c[4])
        hit = None
        for k in range(1, hold + 1):
          c, a, _ = act(agent, c, o)
          o = step(env, a)
          if np.asarray(o['goalphi'])[g] >= 1.0 - 1e-3:
            hit = k
            break
          if bool(o['is_last']):
            break
        success[g] = hit
      p = pt['probs'][open_goals]
      p = p / max(p.sum(), 1e-9)
      s = np.array([success[g] is not None for g in open_goals], float)
      recs.append(dict(
          world=w, t=pt['t'], pick=pt['pick'], open=open_goals,
          succ={names[g]: success[g] for g in open_goals},
          pick_open=pt['pick'] in open_goals,
          pick_success=(success[pt['pick']] is not None)
          if pt['pick'] in open_goals else None,
          expected=float((p * s).sum()), best=float(s.max()),
          uniform=float(s.mean()), future=names[future] if future else None,
          future_success=(success[future] is not None) if future else None,
          top_prob=float(p.max())))
    print(f'  gap: world {w + 1}/{worlds}, {len(recs)} decisions so far',
          flush=True)

  per_goal = collections.defaultdict(list)
  picks = collections.Counter()
  for r in recs:
    for g, v in r['succ'].items():
      per_goal[g].append(v is not None)
    picks[names[r['pick']]] += 1
  col = lambda key: [r[key] for r in recs if r[key] is not None]
  mean = lambda xs: float(np.mean(xs)) if xs else None
  result('gap', logdir, worlds=worlds, decisions=len(recs), hold=hold,
         pick_none=float(np.mean([r['pick'] == 0 for r in recs])) if recs else None,
         pick_success=mean(col('pick_success')), pick_success_se=se(col('pick_success')),
         expected_under_manager=mean(col('expected')),
         best_goal=mean(col('best')), uniform_goal=mean(col('uniform')),
         future_found=mean([r['future'] is not None for r in recs]),
         future_success=mean(col('future_success')),
         future_success_se=se(col('future_success')),
         manager_top_prob=mean(col('top_prob')),
         per_goal={g: dict(n=len(v), success=float(np.mean(v)))
                   for g, v in sorted(per_goal.items())},
         picks=dict(picks.most_common()))


# --- main ---------------------------------------------------------------------

def main():
  ap = argparse.ArgumentParser(add_help=False)
  ap.add_argument('probe', choices=['craft', 'audit', 'memory', 'gap', 'all'])
  ap.add_argument('--logdir', required=True)
  ap.add_argument('--trials', type=int, default=100)
  ap.add_argument('--episodes', type=int, default=10)
  ap.add_argument('--worlds', type=int, default=40)
  ap.add_argument('--gap-worlds', type=int, default=30)
  ap.add_argument('--decisions', type=int, default=5)
  ap.add_argument('--delays', default='0,40',
                  help='memory: extra out-of-view steps before the agent acts')
  known, rest = ap.parse_known_args()
  delays = [int(d) for d in known.delays.split(',')]

  config, agent, env = load(known.logdir, rest)
  mgr = config.agent.manager
  named = bool(mgr.enabled) and mgr.critic == 'shared' and mgr.goals == 'named'
  if known.probe in ('gap', 'all') and named:
    patch_manager(agent)
  t0 = time.time()
  if known.probe in ('craft', 'all'):
    probe_craft(agent, env, known.logdir, known.trials)
    print(f'  craft done {time.time() - t0:.0f}s', flush=True)
  if known.probe in ('audit', 'all'):
    probe_audit(agent, env, known.logdir, known.episodes)
    print(f'  audit done {time.time() - t0:.0f}s', flush=True)
  if known.probe in ('memory', 'all'):
    probe_memory(agent, env, known.logdir, known.worlds, delays)
    print(f'  memory done {time.time() - t0:.0f}s', flush=True)
  if known.probe in ('gap', 'all'):
    if named:
      probe_gap(agent, env, known.logdir, known.gap_worlds, known.decisions)
      print(f'  gap done {time.time() - t0:.0f}s', flush=True)
    elif known.probe == 'gap':
      sys.exit('gap needs a shared-critic named-goal manager run')


if __name__ == '__main__':
  main()
