"""Nudge test (docs/design-gated-goals.md §7): does the worker's credit for
free hits raise or lower real score?

M-G projected each reward stream's dreamed direction on a REINFORCE estimate
of the game gradient, and its control failed. This test measures a
direction's effect on score directly. For a direction v_X = P G_X (steps 1-2
of tools/mg_measure.py: the worker's dreamed actor gradient for reward
stream X, through Adam's preconditioner), it plays real lives with the
worker's actor moved to theta + eps v_X and to theta - eps v_X, and compares
the return per life:

  dJ_X = J(theta + eps v_X) - J(theta - eps v_X) = 2 eps <grad J, v_X> + O(eps^3)

The pair is symmetric, so the second-order term cancels.

Both arms of a pair play the same worlds with the same random draws. Lives
are played in rounds of K at once: in round r, slot k's world comes from
seed (seed + r K + k) alone, and the policy's sampling keys follow the
round's step count. So the two arms take the same actions until the nudge
first changes one. `--kl 0` (no nudge) must give identical lives. At useful
push sizes the arms split within a few dozen steps (median 7-13 at KL 0.01
on tele_L2), so the pairing removes only part of the noise; the power comes
from the number of lives and the size of the push.

eps is set per direction so that the nudged policy is `--kl` nats from the
checkpoint's, on average over the states of a calibration round.

Reading: dJ_free <= 0 with its interval clear of positive values is A5 (the
minimum hold does not remove credit that raises score), and clear of 0 on
the other side means it does. The game pair is the control: it shows
whether the dreamed game direction raises real score (M-G's bias question)
and how large an effect this push can show.

On the box's GPU (post `announce` first), from a code dir with this branch's
telescoper.py:
  ~/safe_job.sh -m 16 env XLA_FLAGS=--xla_gpu_enable_triton_gemm=false \
      ~/envs/dv3b/bin/python tools/nudge_test.py --platform cuda \
      --logdir ~/logdir/tele_L2 --rounds 64 --envs 64 --batches 512
"""

import argparse
import json
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'tools')

import mg_measure as mg

STRIDE = 1 << 20     # policy-key counter per round, more than any life's steps


def play_round(agent, envs, r, seed, record=False):
  """One life in each of the K slots, all started together. Returns the
  return, achievements and actions per slot (and, if asked, the worker's
  inputs at every live step, for the KL calibration)."""
  import death_eval as de
  K = len(envs)
  obs = []
  for k, env in enumerate(envs):
    de.reseed(env, seed + r * K + k)
    obs.append(env.step({'action': np.zeros((), np.int32),
                         'reset': np.ones((), bool)}))
  carry = agent.init_policy(batch_size=K)
  with agent.n_actions.lock:
    agent.n_actions.value = r * STRIDE
  ret, ach = np.zeros(K), np.zeros(K, int)
  acts = [[] for _ in range(K)]
  live = np.ones(K, bool)
  rec = {'ft': [], 'goal': [], 'phase': []}
  while live.any():
    batched = {key: np.stack([np.asarray(o[key]) for o in obs])
               for key in obs[0] if not key.startswith('log/')}
    carry, act, out = agent.policy(carry, batched, mode='probe')
    a = mg.arr(act['action'])
    if record:
      rec['ft'].append(mg.arr(out['low2'])[live])
      rec['goal'].append(mg.arr(out['goal2'])[live])
      rec['phase'].append(mg.arr(out['gphase2'])[live])
    for k in np.flatnonzero(live):
      rew = float(obs[k]['reward'])
      ret[k] += rew
      ach[k] += rew >= 0.5
      if bool(obs[k]['is_last']):
        live[k] = False
        continue
      acts[k].append(a[k])
      obs[k] = envs[k].step({'action': np.int32(a[k]),
                             'reset': np.zeros((), bool)})
  acts = [np.array(x, np.uint8) for x in acts]
  if record:
    rec = {key: np.concatenate(v) for key, v in rec.items()}
  return ret, ach, acts, rec


def first_split(a, b):
  """Steps the two arms' lives shared before their actions first differed."""
  n = min(len(a), len(b))
  diff = np.flatnonzero(a[:n] != b[:n])
  return int(diff[0]) if len(diff) else n


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--logdir', required=True)
  p.add_argument('--dirs', default='game,free',
                 help='reward streams to nudge along: game, free, rest')
  p.add_argument('--kl', type=float, default=0.05,
                 help='mean KL (nats) of the nudged policy; 0 = no nudge')
  p.add_argument('--rounds', type=int, default=64)
  p.add_argument('--envs', type=int, default=64)
  p.add_argument('--seed', type=int, default=300000)
  p.add_argument('--platform', default='cpu')
  p.add_argument('--replay')
  p.add_argument('--max-step', type=int, default=0)
  p.add_argument('--batches', type=int, default=32)
  p.add_argument('--out')
  args = p.parse_args()

  import jax
  import jax.numpy as jnp
  import ninjax as nj

  config, agent = mg.load_agent(args.logdir, args.platform)
  jax.config.update('jax_transfer_guard', 'allow')
  model = agent.model
  dirs = args.dirs.split(',')
  info = mg.dream_directions(config, agent, args.logdir, args.replay,
                             args.max_step, args.batches)
  polkeys = info['polkeys']
  base = {k: agent.policy_params[k] for k in polkeys}
  V = {x: info['V'][x] for x in dirs}
  rest = {k: v for k, v in agent.params.items() if not k.startswith('opt/')}
  envs = mg.make_envs(config, args.envs)

  # --- eps per direction: the nudged policy is `kl` nats away on average ---
  def dist_fn(ft, goal, phase):
    return model.pol(model._act_in(ft, goal, phase), 1)['action']

  pure_dist = nj.pure(lambda *a: dist_fn(*a).logits)

  @jax.jit
  def mean_kl(rest, base, v, eps, ft, goal, phase):
    l0 = pure_dist({**rest, **base}, ft, goal, phase)[1]
    moved = {k: base[k] + eps * v[k] for k in base}
    l1 = pure_dist({**rest, **moved}, ft, goal, phase)[1]
    lp0, lp1 = jax.nn.log_softmax(l0, -1), jax.nn.log_softmax(l1, -1)
    return (jnp.exp(lp0) * (lp0 - lp1)).sum(-1).mean()

  eps = {x: 0.0 for x in dirs}
  kls = {x: 0.0 for x in dirs}
  if args.kl > 0:
    t0 = time.time()
    _, _, _, rec = play_round(agent, envs, args.rounds + 1000, args.seed,
                              record=True)
    n = min(len(rec['ft']), 8192)
    pick = np.random.default_rng(0).choice(len(rec['ft']), n, replace=False)
    st = [jnp.asarray(rec['ft'][pick]),
          jnp.asarray(rec['goal'][pick].astype(np.int32)),
          jnp.asarray(rec['phase'][pick].astype(np.int32))]
    print(f'calibration round: {len(rec["ft"])} states '
          f'({time.time() - t0:.0f} s); KL on {n}')
    for x in dirs:
      vnorm = np.sqrt(sum(float(jnp.vdot(V[x][k], V[x][k])) for k in polkeys))
      bnorm = np.sqrt(sum(float(jnp.vdot(base[k], base[k])) for k in polkeys))
      e = 1e-3 * bnorm / max(vnorm, 1e-30)
      for _ in range(6):      # KL ~ c eps^2 near 0: rescale until it fits
        kl = float(mean_kl(rest, base, V[x], e, *st))
        e *= float(np.clip(np.sqrt(args.kl / max(kl, 1e-12)), 0.1, 10.0))
      eps[x] = e
      kls[x] = float(mean_kl(rest, base, V[x], e, *st))
      print(f'  {x}: eps {e:.4g}, KL {kls[x]:.4g} nats')

  def set_actor(x, sign):
    moved = {k: base[k] if x is None else base[k] + sign * eps[x] * V[x][k]
             for k in polkeys}
    agent.policy_params = {**agent.policy_params, **{
        k: jax.device_put(v, base[k].sharding) for k, v in moved.items()}}

  lr = None
  try:
    lr = float(config.agent.opt.lr)
  except Exception:
    pass

  arms, t0 = {}, time.time()
  for x in dirs:
    for sign in (+1, -1):
      set_actor(x, sign)
      lives = {'ret': [], 'ach': [], 'acts': []}
      for r in range(args.rounds):
        ret, ach, acts, _ = play_round(agent, envs, r, args.seed)
        lives['ret'].append(ret)
        lives['ach'].append(ach)
        lives['acts'] += acts
        if (r + 1) % 8 == 0 or r == 0:
          print(f'  {x} {"+-"[sign < 0]}: round {r + 1}/{args.rounds}, '
                f'return {np.concatenate(lives["ret"]).mean():.3f} '
                f'({time.time() - t0:.0f} s)', flush=True)
      lives['ret'] = np.concatenate(lives['ret'])
      lives['ach'] = np.concatenate(lives['ach'])
      arms[x, sign] = lives
  set_actor(None, 0)

  result = {'logdir': args.logdir, 'kl_target': args.kl,
            'rounds': args.rounds, 'envs': args.envs, 'seed': args.seed,
            'batches': args.batches, 'lr': lr,
            'grad_half_cosine': info['cos_half'], 'dirs': {}}
  z = 1.96
  for x in dirs:
    hi, lo = arms[x, +1], arms[x, -1]
    L = len(hi['ret'])
    d = hi['ret'] - lo['ret']
    da = (hi['ach'] - lo['ach']).astype(float)
    split = np.array([first_split(a, b) for a, b in
                      zip(hi['acts'], lo['acts'])])
    steps = np.array([len(a) + 1 for a in hi['acts'] + lo['acts']])
    se = float(d.std(ddof=1) / np.sqrt(L))
    result['dirs'][x] = {
        'eps': eps[x], 'kl': kls[x],
        'updates_equiv': eps[x] / lr if lr else None,
        'lives_per_arm': L, 'mean_life_steps': float(steps.mean()),
        'return_plus': float(hi['ret'].mean()),
        'return_minus': float(lo['ret'].mean()),
        'dJ': float(d.mean()), 'se_dJ': se,
        'se_dJ_unpaired': float(np.sqrt(
            (hi['ret'].var(ddof=1) + lo['ret'].var(ddof=1)) / L)),
        'd_achievements': float(da.mean()),
        'se_d_achievements': float(da.std(ddof=1) / np.sqrt(L)),
        'identical_lives': float(np.mean(
            [len(a) == len(b) and first_split(a, b) == len(a)
             for a, b in zip(hi['acts'], lo['acts'])])),
        'median_shared_steps': float(np.median(split)),
        'slope': float(d.mean() / (2 * eps[x])) if eps[x] else None}
  res = result['dirs']
  if 'game' in res and res['game']['eps']:
    g = res['game']
    result['control_ok'] = g['dJ'] - z * g['se_dJ'] > 0
  if 'free' in res and res['free']['eps']:
    f = res['free']
    result['a5'] = ('holds' if f['dJ'] + z * f['se_dJ'] <= 0 else
                    'fails' if f['dJ'] - z * f['se_dJ'] > 0 else 'undecided')
  print(json.dumps(result, indent=1))
  if args.out:
    pathlib.Path(args.out).write_text(json.dumps(result, indent=1))


if __name__ == '__main__':
  main()
