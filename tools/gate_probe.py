"""How far the state moves when a Telescoper goal counts as reached.

For the size gate on the reach test (a goal counts only if the change since
it was set is big enough): plays fresh lives with a trained Telescoper
(mode 'probe', the training-time sampling) and records, per level and step,
the state the level's goals are measured on, the reach test's cosine and
hit, and the size of the change since the goal was set. Then it compares:

  idle hits     hits of the run's idle codes (a code is idle when at least
                80% of its picks are hits and its median hit comes within 2
                ticks of the level below: reached by doing nothing)
  other hits    every other hit
  ach hits      hits whose goal saw a reward >= 0.5 (an achievement)
  ach spans     every span of s steps in a life containing an achievement,
                the size a real achievement moves the state over s steps,
                against spans without one

and prints, for floors set at a low percentile of the achievement spans of
the same length, the share of each kind of hit the floor would block; the
same for a minimum hold (no hit before k steps); and, at level 2, the size
split into RSSM1's deterministic and resampled stochastic parts.

Run from a code dir with this branch's telescoper.py, on the box's CPU:
  ~/safe_job.sh -m 12 env JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES= \
      ~/envs/dv3b/bin/python tools/gate_probe.py --logdir ~/logdir/tele_L4 \
      --steps 30000 --out ~/logdir/gate_probe_tele_L4.npz
`--analyse FILE.npz` reprints the analysis of a saved run without playing.
"""

import argparse
import sys
import time

import numpy as np

sys.path.insert(0, '.')
sys.path.insert(0, 'tools')

PCTS = [5, 10, 20]


def arr(v):
  if isinstance(v, (list, tuple)):
    return np.concatenate([np.asarray(x) for x in v])
  return np.asarray(v)


def play(logdir, steps, seed0=5000):
  import jax
  import diag_probes as dp
  _, agent, env = dp.load(logdir, [])
  rec = {}
  t, ep, t0 = 0, 0, time.time()
  while t < steps:
    obs = dp.reset(env, seed0 + ep)
    carry = agent.init_policy(batch_size=1)
    while t < steps:
      with jax.transfer_guard('allow'):
        carry, a, out = dp.act(agent, carry, obs, mode='probe')
      row = {'reward': float(obs['reward']), 'is_first': bool(obs['is_first']),
             'action': a}
      if 'ach' in obs:   # for analysis only (tools/ach_clusters.py)
        row['ach'] = np.asarray(obs['ach']) > 0
      for k, v in out.items():
        if k.startswith(('low', 'gprog', 'ghit', 'gsize', 'goal', 'gphase',
                         'tele/deter')):
          x = arr(v)[0]
          k = k.replace('tele/', '')     # slow levels' states, for the critic
          row[k] = x.astype(np.float16) if k.startswith(('low', 'deter')) \
              else x
      for k, v in row.items():
        rec.setdefault(k, []).append(v)
      t += 1
      obs = dp.step(env, a)
      if bool(obs['is_last']):
        break
    ep += 1
    print(f'  {t} steps, {ep} lives, {time.time() - t0:.0f} s', flush=True)
  return {k: np.stack(v) for k, v in rec.items()}


def pct(x, q):
  return np.percentile(x, q) if len(x) else np.nan


def auc(a, b):
  """P(a random draw of b > one of a); 0.5 means size can't tell them apart."""
  if not len(a) or not len(b):
    return np.nan
  r = np.concatenate([a, b]).argsort().argsort() + 1
  return (r[len(a):].sum() - len(b) * (len(b) + 1) / 2) / (len(a) * len(b))


def analyse(rec):
  levels = sorted(int(k[3:]) for k in rec if k.startswith('low'))
  first = rec['is_first'].astype(bool)
  ev = rec['reward'] >= 0.5
  T = len(ev)
  life = np.cumsum(first)
  print(f'{T} steps, {first.sum()} lives, {ev.sum()} achievements')
  for i in levels:
    low = rec[f'low{i}'].astype(np.float32)
    goal, phase = rec[f'goal{i}'], rec[f'gphase{i}']
    hit = rec[f'ghit{i}'] > 0.5
    size = rec[f'gsize{i}']
    tick = 1 if i == 2 else 4 ** (i - 2)          # RSSM_(i-1)'s period
    cap = int(phase.max()) + 1
    # Achievement spans: size of the change over s steps, with/without one.
    spans = {}
    for s in sorted({1, 2, 4, 8, 16, 32, 64, 128} & set(range(tick, cap + 1))):
      a, b = np.arange(T - s), np.arange(s, T)
      ok = life[a] == life[b]
      d = np.linalg.norm(low[b[ok]] - low[a[ok]], axis=-1)
      c = np.cumsum(ev)
      has = (c[b[ok]] - c[a[ok]]) > 0
      spans[s] = (d[has], d[~has])
    # Hits: the goal held before the step (goal[t-1]); its span and segment.
    hs = np.flatnonzero(hit[1:]) + 1
    code = goal[hs - 1]
    span = phase[hs - 1] + 1
    cev = np.cumsum(ev)
    got = (cev[hs] - cev[np.maximum(hs - span, 0)]) > 0
    picks = np.flatnonzero(phase == 0)
    idle = []
    for c in np.unique(goal[picks]):
      n_pick = (goal[picks] == c).sum()
      mine = code == c
      if n_pick >= 20 and mine.sum() >= 0.8 * n_pick and \
          np.median(span[mine]) <= 2 * tick:
        idle.append(int(c))
    isidle = np.isin(code, idle)
    print(f'\n== level {i} (measured on {"RSSM1" if i == 2 else f"RSSM{i - 1}"},'
          f' ticks every {tick}, hold cap {cap}): {len(hs)} hits, idle codes '
          f'{idle or "none"}')
    print('  change size since the goal was set, at the hit (p10 / p50 / p90):')
    for name, m in [('idle hits', isidle), ('other hits', ~isidle),
                    ('ach hits', got & ~isidle)]:
      if m.any():
        print(f'    {name:11s} n={m.sum():5d}  {pct(size[hs[m]], 10):7.3f} '
              f'{pct(size[hs[m]], 50):7.3f} {pct(size[hs[m]], 90):7.3f}  '
              f'median span {np.median(span[m]):.0f}')
    print('  change size over s steps (p5 / p10 / p50), with vs without an '
          'achievement, and AUC (0.5: size does not mark the achievement):')
    for s, (w, wo) in spans.items():
      print(f'    s={s:3d}  with (n={len(w):5d}) {pct(w, 5):7.3f} '
            f'{pct(w, 10):7.3f} {pct(w, 50):7.3f}   without {pct(wo, 5):7.3f} '
            f'{pct(wo, 10):7.3f} {pct(wo, 50):7.3f}   AUC {auc(wo, w):.2f}')
    if i == 2:
      # RSSM1's feature is [deter, stoch]; stoch is resampled every step.
      dd = rec['low2'].shape[-1] - 32 * 24
      start = hs - span
      for part, sl in [('deter', slice(0, dd)), ('stoch', slice(dd, None))]:
        sz = np.linalg.norm(low[hs, sl] - low[start, sl], axis=-1)
        print(f'  {part} part at the hit, p50: ' + ', '.join(
            f'{name} {np.median(sz[m]):.2f}' for name, m in
            [('idle', isidle), ('other', ~isidle), ('ach', got & ~isidle)]
            if m.any()))
    # Floors at the q-th percentile of achievement spans of the hit's length.
    keys = np.array(sorted(spans))
    near = keys[np.abs(np.log(span[:, None]) - np.log(keys[None])).argmin(1)]
    print('  a floor at the q-th percentile of same-length achievement spans '
          'would block:')
    for q in PCTS:
      floor = np.array([pct(spans[k][0], q) for k in near])
      blocked = size[hs] < floor
      parts = [f'{name} {100 * blocked[m].mean():5.1f}%' for name, m in
               [('idle', isidle), ('other', ~isidle),
                ('ach', got & ~isidle)] if m.any()]
      print(f'    q={q:2d}: ' + ', '.join(parts))
    flat = {q: pct(spans[keys[min(len(keys) - 1, np.searchsorted(keys, 8 * tick))]][0], q)
            for q in PCTS}
    print('  one flat floor (q-th percentile of achievement spans of the '
          'code window) would block:')
    for q, f in flat.items():
      blocked = size[hs] < f
      parts = [f'{name} {100 * blocked[m].mean():5.1f}%' for name, m in
               [('idle', isidle), ('other', ~isidle),
                ('ach', got & ~isidle)] if m.any()]
      print(f'    q={q:2d} (floor {f:.3f}): ' + ', '.join(parts))
    print('  a minimum hold (a hit needs at least k steps) would block:')
    for k in [2 * tick, 3 * tick, 4 * tick]:
      blocked = span < k
      print(f'    k={k:3d}: ' + ', '.join(
          f'{name} {100 * blocked[m].mean():5.1f}%' for name, m in
          [('idle', isidle), ('other', ~isidle), ('ach', got & ~isidle)]
          if m.any()))


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--logdir')
  p.add_argument('--steps', type=int, default=30000)
  p.add_argument('--out')
  p.add_argument('--analyse')
  args = p.parse_args()
  if args.analyse:
    rec = dict(np.load(args.analyse))
  else:
    rec = play(args.logdir, args.steps)
    if args.out:
      np.savez_compressed(args.out, **rec)
  analyse(rec)


if __name__ == '__main__':
  main()
