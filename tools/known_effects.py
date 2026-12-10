"""How much reaching each known goal changes the rest of a life, in real play.

The check behind assumption (B) of docs/design-known-goals.md, and the
yardstick for its value-spread readout. The manager scores a goal by the
critic's game value of the rest of the life (horizon 333 steps) with that goal
set, in units of the game return's spread (P95 - P5, `train/game/rscale`).
A goal lasts at most 16 steps, so even a useful one may move that value only
a little: a flat spread can mean a faint signal, not a blind manager.

From a run's replay (one env, so the chunks in time order are one stream of
play), per start step t with at least 16 steps of life left: G_t, the
discounted game return still to come in the life (gamma = 1 - 1/333), and
L_t, the steps of life left. Per goal, it compares starts where the goal's
quantity rose within 16 steps with starts where it did not: the gap in G (in
return units and in spreads) and in L. The three meters are also compared
within their need state (meter 4 or less). Observational: starts where a goal
happens differ in other ways too (near water, near trees), so the gaps are
the size of the signal a critic could pick up, not causal effects. Errors
count lives, not steps.

Usage, on the box as a side job (numpy only):
  ~/safe_job.sh -m 8 ~/envs/dv3b/bin/python tools/known_effects.py tele_L2_gated --chunks 200
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dreamerv3 import craftax_known as K  # noqa: E402

HOLD = 16
METERS = {'drink': 'thirsty', 'eat': 'hungry', 'sleep': 'tired'}


def rscale(run):
  """Mean train/game/rscale over the last 100 metrics lines that have it."""
  vals = []
  with open(run / 'metrics.jsonl') as f:
    for line in f:
      try:
        v = json.loads(line).get('train/game/rscale')
      except ValueError:
        continue
      if v is not None:
        vals.append(v)
  return float(np.mean(vals[-100:]))


def gap(x, life, sel_a, sel_b):
  """Mean of x on sel_a minus on sel_b, with an error over lives."""
  out = []
  for sel in (sel_a, sel_b):
    ids, inv = np.unique(life[sel], return_inverse=True)
    per = np.bincount(inv, x[sel]) / np.bincount(inv)
    out.append((x[sel].mean(), per.var() / max(len(ids), 1)))
  return out[0][0] - out[1][0], np.sqrt(out[0][1] + out[1][1])


def stream(run, chunks, keys=()):
  """The last `chunks` replay chunks in time order as one stream of play
  (the runs use one env), with the known quantities computed per step."""
  files = sorted((run / 'replay').glob('*.npz'))[-chunks:]
  out = {k: [] for k in ('known', 'reward', 'is_first', *keys)}
  for f in files:
    with np.load(f) as d:
      out['known'].append(np.stack([K.features(v) for v in d['vector']]))
      for k in ('reward', 'is_first', *keys):
        out[k].append(d[k])
  out = {k: np.concatenate(v) for k, v in out.items()}
  out['is_first'] = out['is_first'].astype(bool)
  return out, len(files)


def to_go(rew, first, horizon=333):
  """Per step: the discounted game return still to come in the life
  (G_t = r_t+1 + gamma G_t+1, gamma = 1 - 1/horizon) and the steps left.
  The stream's last life is cut by the end of the data; `whole` marks the
  steps of the other lives."""
  T = len(rew)
  gamma = 1 - 1 / horizon
  G, L = np.zeros(T), np.zeros(T)
  for t in range(T - 2, -1, -1):
    if first[t + 1]:
      continue
    G[t] = rew[t + 1] + gamma * G[t + 1]
    L[t] = 1 + L[t + 1]
  life = np.cumsum(first)
  return G, L, life, life < life[-1]


def main():
  p = argparse.ArgumentParser()
  p.add_argument('run')
  p.add_argument('--chunks', type=int, default=200)
  p.add_argument('--horizon', type=float, default=333)
  args = p.parse_args()
  run = pathlib.Path.home() / 'logdir' / args.run
  d, nfiles = stream(run, args.chunks)
  feat, first = d['known'], d['is_first']
  T = len(first)
  G, L, life, whole = to_go(d['reward'].astype(np.float64), first, args.horizon)
  ok = whole & (L >= HOLD)
  starts = np.flatnonzero(ok)
  best = np.full((len(starts), K.N), -np.inf, np.float32)
  for d in range(1, HOLD + 1):
    best = np.maximum(best, feat[starts + d])
  event = best - feat[starts] >= 1 - 1e-3
  Gs, Ls, lv, at = G[starts], L[starts], life[starts], feat[starts]
  scale = rscale(run)
  print(f'{args.run}: {nfiles} chunks, {T} steps, {life[-1]} lives, '
        f'{len(starts)} start steps; game return spread (rscale) {scale:.2f}')
  print(f'  mean return still to come {Gs.mean():.2f}, life left {Ls.mean():.0f} steps')
  print(f'  {"goal":14s} {"happens":>8s}  {"gap in return":>18s}  {"in spreads":>16s}'
        f'  {"gap in life left":>18s}')

  def row(label, sel, e):
    a, b = sel & e, sel & ~e
    if a.sum() < 30 or b.sum() < 30:
      print(f'  {label:14s} {100 * e[sel].mean():7.2f}%  (too few)')
      return
    dg, sg = gap(Gs, lv, a, b)
    dl, sl = gap(Ls, lv, a, b)
    print(f'  {label:14s} {100 * e[sel].mean():7.2f}%  {dg:+8.3f} ± {sg:5.3f}  '
          f'{dg / scale:+7.4f} ± {sg / scale:6.4f}  {dl:+8.1f} ± {sl:5.1f}')

  every = np.ones(len(starts), bool)
  for k, name in enumerate(K.NAMES):
    row(name, every, event[:, k])
  print('  within need (meter 4 or less of 9):')
  for name, need in METERS.items():
    k = K.NAMES.index(name)
    row(f'{name} | {need}', at[:, k] <= 4, event[:, k])


if __name__ == '__main__':
  main()
