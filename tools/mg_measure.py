"""Measurement M-G (docs/design-gated-goals.md §7) for a Telescoper checkpoint.

Does the worker's credit for free hits (reach bonuses one step after a goal
was set, which the minimum hold removes) point along the game gradient?

1. Dreams. On replay batches of the run, the loss runs in measurement mode
   (`_mg_capture`, which training never sets) and returns the worker's dreamed
   advantage split three ways (Lemma S): c_game, c_free, c_rest. For each, the
   actor gradient G_X = grad mean(weight * log pi * c_X), w.r.t. the actor's
   parameters only, summed over batches (two halves kept to check stability).
   It also records the P95-P5 spread of the goal lambda-returns with and
   without the free bonuses: kappa = spread(all) / spread(without).
2. Adam's preconditioner P = 1 / sqrt(nu), read from the checkpoint's
   optimizer state, gives the directions v_X = P * G_X a step would take.
3. The game gradient, independently: REINFORCE on real lives played by the
   same checkpoint with its training-time sampling. Per life l,
   g_l = grad sum_t (G_t - V(s_t)) log pi(a_t | x_t), where G_t is the
   unshaped reward still to come in that life and V the critic's game value
   (a baseline that does not depend on the action). a_X = sum_l <g_l, v_X> /
   steps, with a standard error clustered by life. Lives come either from a
   tools/gate_probe.py npz (`--probe`) or are played here, many games at once,
   each scored as soon as it ends (`--play STEPS --envs K`), so nothing large
   is stored.

Prints a_game (a sanity check: the game stream should point uphill), a_free,
a_rest, kappa, and Theorem G's (kappa - 1) a_rest - a_free.

On the box's GPU (post `announce` first), from a code dir with this branch's
telescoper.py:
  ~/safe_job.sh -m 16 env XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
      ~/envs/dv3b/bin/python tools/mg_measure.py --platform cuda \
      --logdir ~/logdir/tele_L2 --play 1200000 --envs 64 --batches 512
`--replay` reads rows from another run's replay (a _650k copy has none) and
`--max-step` keeps rows from before that step.
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'tools')

CH = 512        # steps per chunk when scoring a life


def replay_rows(replay, length, max_step, rng):
  """Rows (file, offset) of `length` steps inside the run's replay chunks."""
  files = sorted(pathlib.Path(replay).glob('*.npz'))
  rows, pos = [], 0
  for f in files:
    n = int(f.stem.split('-')[-1])
    if max_step and pos + n > max_step:
      break
    rows += [(f, o) for o in range(0, n - length + 1, 16)]
    pos += n
  rng.shuffle(rows)
  return rows


def make_batch(rows, spaces, B, T):
  data, cache = {}, {}
  for b, (f, o) in enumerate(rows):
    if f not in cache:
      cache[f] = np.load(f)
    for k, space in spaces.items():
      if k not in data:
        data[k] = np.zeros((B, T, *space.shape), space.dtype)
      if k in cache[f].files:
        data[k][b] = cache[f][k][o:o + T]
  data['consec'][:] = 1      # start from a zero state, as a non-first chunk
  return data


def arr(v):
  if isinstance(v, (list, tuple)):
    return np.concatenate([np.asarray(x) for x in v])
  return np.asarray(v)


def load_agent(logdir, platform):
  import elements
  import death_eval as de
  from dreamerv3 import main as dv3main
  from embodied.jax import agent as jaxagent
  # Only acting and this tool's own functions run: skip compiling train and
  # report at agent init.
  jaxagent.Agent._compile_train = lambda self: None
  jaxagent.Agent._compile_report = lambda self: None
  config = de.from_run(logdir, [
      f'--logdir={logdir}', f'--jax.platform={platform}',
      '--jax.prealloc=False', '--env.craftax.survival=none'])
  agent = dv3main.make_agent(config)
  cp = elements.Checkpoint(elements.Path(logdir) / 'ckpt')
  cp.agent = agent
  cp.load(keys=['agent'])
  return config, agent


def lives_from_npz(path, levels):
  """Complete lives of a gate_probe npz (the last, cut-off one is dropped)."""
  rec = dict(np.load(path))
  starts = list(np.flatnonzero(rec['is_first'])) + [len(rec['reward'])]
  for a, b in zip(starts[:-2], starts[1:-1]):
    yield {
        'ft': rec['low2'][a:b].astype(np.float32),
        'goal': {i: rec[f'goal{i}'][a:b] for i in levels},
        'phase': {i: rec[f'gphase{i}'][a:b] for i in levels},
        'deter': {i: rec[f'deter{i}'][a:b].astype(np.float32) for i in levels},
        'action': rec['action'][a:b], 'reward': rec['reward'][a:b]}


def make_envs(config, K):
  import death_eval as de
  from dreamerv3 import main as dv3main
  envs = [dv3main.make_env(config, i) for i in range(K)]
  # Each Craftax adapter jits its own pure reset/step (closures over the same
  # env and params), so K envs would compile K times: share the first's.
  base = de.unwrap(envs[0])
  for env in envs[1:]:
    inner = de.unwrap(env)
    for fn in ('_reset_fn', '_step_fn', '_get_obs_fn'):
      setattr(inner, fn, getattr(base, fn))
  return envs


def lives_from_play(config, agent, levels, steps, K, seed0):
  """Play K games at once with the checkpoint; yield each life as it ends."""
  import death_eval as de
  envs = make_envs(config, K)
  seed = [seed0]

  def reset(env):
    de.reseed(env, seed[0])
    seed[0] += 1
    return env.step({'action': np.zeros((), np.int32),
                     'reset': np.ones((), bool)})

  new = lambda: {'ft': [], 'goal': {i: [] for i in levels},
                 'phase': {i: [] for i in levels},
                 'deter': {i: [] for i in levels}, 'action': [], 'reward': []}
  obs = [reset(e) for e in envs]
  bufs = [new() for _ in envs]
  carry = agent.init_policy(batch_size=K)
  total = 0
  while total < steps:
    batched = {k: np.stack([np.asarray(o[k]) for o in obs])
               for k in obs[0] if not k.startswith('log/')}
    carry, act, out = agent.policy(carry, batched, mode='probe')
    a = arr(act['action'])
    ft = arr(out['low2'])
    goal = {i: arr(out[f'goal{i}']) for i in levels}
    phase = {i: arr(out[f'gphase{i}']) for i in levels}
    deter = {i: arr(out[f'tele/deter{i}']) for i in levels}
    for e, env in enumerate(envs):
      buf = bufs[e]
      buf['ft'].append(ft[e])
      for i in levels:
        buf['goal'][i].append(goal[i][e])
        buf['phase'][i].append(phase[i][e])
        buf['deter'][i].append(deter[i][e])
      buf['action'].append(a[e])
      buf['reward'].append(float(obs[e]['reward']))
      total += 1
      if bool(obs[e]['is_last']):
        yield {
            'ft': np.stack(buf['ft']).astype(np.float32),
            'goal': {i: np.array(buf['goal'][i]) for i in levels},
            'phase': {i: np.array(buf['phase'][i]) for i in levels},
            'deter': {i: np.stack(buf['deter'][i]).astype(np.float32)
                      for i in levels},
            'action': np.array(buf['action']),
            'reward': np.array(buf['reward'])}
        bufs[e] = new()
        obs[e] = reset(env)
      else:
        obs[e] = env.step({'action': np.int32(a[e]),
                           'reset': np.zeros((), bool)})


def dream_directions(config, agent, logdir, replay, max_step, batches):
  """Steps 1-2: the worker's dreamed actor gradient per reward stream, G_X,
  and the direction an Adam step along it takes, V_X = P * G_X."""
  import jax
  import jax.numpy as jnp
  import ninjax as nj

  sg = jax.lax.stop_gradient
  model = agent.model
  model._mg_capture = True
  params = agent.params
  levels = list(model._levels)
  B, T = int(config.batch_size), int(config.batch_length)
  K = int(config.replay_context)
  spaces = {**model.obs_space, **model.act_space, **model.ext_space}
  polkeys = sorted(k for k in params if k.startswith('pol/'))
  print(f'{len(polkeys)} actor tensors, batch {B} x {T}+{K}, levels {levels}')

  # --- 1. dreamed gradients, split by reward ------------------------------
  def dream_grads(data):
    carry = model.init_train(B)
    carry, obs, prevact, _ = model._apply_replay_context(carry, data)
    _, (_, _, outs, _) = model.loss(carry, obs, prevact, training=False)
    m = jax.tree.map(sg, outs['mg'])

    def grad_of(c):
      def objective():
        pol = model.pol(m['x'], 2)
        logpi = sum(v.logp(m['act'][k])[:, :-1] for k, v in pol.items())
        return (m['weight'][:, :-1] * logpi * c).mean(), {}
      _, _, grads, _ = nj.grad(objective, [model.pol], has_aux=True)()
      return grads

    spread = lambda r: jnp.maximum(
        1.0, jnp.percentile(r, 95) - jnp.percentile(r, 5))
    return dict(
        game=grad_of(m['c_game']), free=grad_of(m['c_free']),
        rest=grad_of(m['c_rest']),
        spread_all=spread(m['r_all']), spread_rest=spread(m['r_rest']),
        free_hits=m['free'].mean(), hits=m['hits'].mean())

  pure = nj.pure(dream_grads)
  pure_dream = jax.jit(lambda p, d, seed: pure(p, d, seed=seed)[1])
  rng = np.random.default_rng(0)
  rows = replay_rows(replay or pathlib.Path(logdir) / 'replay',
                     T + K, max_step, rng)
  print(f'{len(rows)} candidate rows; {batches} batches')
  sums = {h: {x: None for x in ('game', 'free', 'rest')} for h in (0, 1)}
  stats = {k: [] for k in ('spread_all', 'spread_rest', 'free_hits', 'hits')}
  t0 = time.time()
  for i in range(batches):
    data = make_batch(rows[i * B:(i + 1) * B], spaces, B, T + K)
    out = jax.device_get(pure_dream(params, data, np.array([i, 7], np.uint32)))
    for x in ('game', 'free', 'rest'):
      prev = sums[i % 2][x]
      sums[i % 2][x] = out[x] if prev is None else {
          k: prev[k] + out[x][k] for k in prev}
    for k in stats:
      stats[k].append(float(out[k]))
    if (i + 1) % 32 == 0 or i == 0:
      print(f'  dream batch {i + 1}/{batches} ({time.time() - t0:.0f} s)',
            flush=True)
  G = {x: {k: (sums[0][x][k] + sums[1][x][k]) / batches
           for k in sums[0][x]} for x in ('game', 'free', 'rest')}
  cos_half = {}
  for x in G:
    a = np.concatenate([np.ravel(sums[0][x][k]) for k in polkeys])
    b = np.concatenate([np.ravel(sums[1][x][k]) for k in polkeys])
    cos_half[x] = float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-30))
  kappa = float(np.mean(stats['spread_all']) / np.mean(stats['spread_rest']))

  # --- 2. Adam's preconditioner ------------------------------------------
  step = float(np.asarray(params['opt/state/1/0']))
  corr = 1 - 0.999 ** max(step, 1.0)
  P = {k: 1 / (np.sqrt(np.asarray(params[f'opt/state/1/1/{k}'], np.float64)
                       / corr) + 1e-20) for k in polkeys}
  V = {x: {k: jnp.asarray(P[k] * np.asarray(G[x][k], np.float64),
                          jnp.float32) for k in polkeys} for x in G}
  return dict(V=V, polkeys=polkeys, kappa=kappa, cos_half=cos_half,
              free_hits=float(np.mean(stats['free_hits'])),
              hits=float(np.mean(stats['hits'])))


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--logdir', required=True)
  p.add_argument('--probe', help='a gate_probe npz of real lives')
  p.add_argument('--play', type=int, default=0, help='real steps to play')
  p.add_argument('--envs', type=int, default=64)
  p.add_argument('--seed', type=int, default=100000)
  p.add_argument('--platform', default='cpu')
  p.add_argument('--replay')
  p.add_argument('--max-step', type=int, default=0)
  p.add_argument('--batches', type=int, default=32)
  p.add_argument('--out')
  args = p.parse_args()
  assert bool(args.probe) != bool(args.play), 'give --probe or --play'

  import jax
  import jax.numpy as jnp
  import ninjax as nj

  config, agent = load_agent(args.logdir, args.platform)
  # The agent wrapper forbids implicit host-to-device copies; this tool feeds
  # numpy batches straight into its own jitted functions.
  jax.config.update('jax_transfer_guard', 'allow')
  dirs = dream_directions(config, agent, args.logdir, args.replay,
                          args.max_step, args.batches)
  V, polkeys, kappa = dirs['V'], dirs['polkeys'], dirs['kappa']
  model, params = agent.model, agent.params
  levels = list(model._levels)

  # --- 3. the game gradient from real lives -------------------------------
  def value_fn(ft, dts, goals, phases):
    cinp = model._critic_in(ft, dts, goals, phases)
    voff, vscale = model.valnorm.stats()
    return model.tval(cinp, 1)['game'].pred() * vscale + voff

  def logp_fn(ft, goal, phase, act):
    pol = model.pol(model._act_in(ft, goal, phase), 1)
    return pol['action'].logp(act)

  pure_value, pure_logp = nj.pure(value_fn), nj.pure(logp_fn)
  value = jax.jit(lambda p, *a: pure_value(p, *a)[1])
  polp = {k: params[k] for k in polkeys}
  rest = {k: v for k, v in params.items() if not k.startswith('opt/')}

  # The heads use a custom VJP, so no forward mode: take the REINFORCE
  # gradient of a chunk (reverse mode) and project it on each v_X on device.
  @jax.jit
  def chunk_proj(rest, polp, V, w, ft, goal, phase, act):
    f = lambda pp: (w * pure_logp({**rest, **pp}, ft, goal, phase, act)[1]).sum()
    g = jax.grad(f)(polp)
    return {x: sum(jnp.vdot(g[k], V[x][k]) for k in g) for x in V}

  def pad(x, n):
    return np.concatenate([x, np.repeat(x[-1:], n - len(x), 0)])

  def score(life):
    n = len(life['reward'])
    rew = life['reward'].astype(np.float64)
    togo = np.concatenate([np.cumsum(rew[::-1])[::-1][1:], [0.0]])
    s = {x: 0.0 for x in V}
    for a in range(0, n, CH):
      j = slice(a, min(a + CH, n))
      m = j.stop - j.start
      ft = jnp.asarray(pad(life['ft'][j], CH))
      goal = {i: jnp.asarray(pad(life['goal'][i][j].astype(np.int32), CH))
              for i in levels}
      phase = {i: jnp.asarray(pad(life['phase'][i][j].astype(np.int32), CH))
               for i in levels}
      dts = {i: jnp.asarray(pad(life['deter'][i][j], CH)) for i in levels}
      vg = np.asarray(value(rest, ft, dts, goal, phase), np.float64)[:m]
      w = np.zeros(CH, np.float32)
      w[:m] = togo[j] - vg
      proj = chunk_proj(rest, polp, V, jnp.asarray(w), ft, goal[2], phase[2],
                        jnp.asarray(pad(life['action'][j].astype(np.int32),
                                        CH)))
      for x in V:
        s[x] += float(proj[x])
    return s, n

  if args.probe:
    source = lives_from_npz(args.probe, levels)
  else:
    source = lives_from_play(config, agent, levels, args.play, args.envs,
                             args.seed)
  per_life = {x: [] for x in V}
  steps, achievements, t0 = 0, 0, time.time()
  for life in source:
    s, n = score(life)
    for x in V:
      per_life[x].append(s[x])
    steps += n
    achievements += int((life['reward'] >= 0.5).sum())
    L = len(per_life['game'])
    if L % 200 == 0:
      print(f'  {L} lives, {steps} steps ({time.time() - t0:.0f} s)',
            flush=True)
  per_life = {x: np.array(v) for x, v in per_life.items()}
  L = len(per_life['game'])

  def estimate(v):
    return float(v.sum() / steps), float(v.std(ddof=1) * np.sqrt(L) / steps)

  result = {'logdir': args.logdir,
            'real': args.probe or f'played {args.play} steps, {args.envs} '
                                  f'games at once, seeds from {args.seed}',
            'steps': steps, 'lives': L, 'achievements': achievements,
            'batches': args.batches, 'kappa': kappa,
            'free_hits_per_dream': dirs['free_hits'],
            'hits_per_dream': dirs['hits'],
            'grad_half_cosine': dirs['cos_half']}
  for x in V:
    result[f'a_{x}'], result[f'se_{x}'] = estimate(per_life[x])
  result['theorem_g'], result['se_theorem_g'] = estimate(
      (kappa - 1) * per_life['rest'] - per_life['free'])
  print(json.dumps(result, indent=1))
  if args.out:
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
  main()
