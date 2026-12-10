"""What the manager does with 16 known goals (docs/design-known-goals.md).

Reads a known-goal run's replay (goal2, gphase2, the observation vector,
reward, is_first; numpy only) and its metrics.jsonl, over the last quarter of
the run by default. The runs use one env, so the chunks in time order are one
stream of play (tools/known_effects.py).

1. Per goal, in plain words: the share of the manager's picks, how often a
   pick was reached before the 16-step cap, and the mean hold. For the three
   meters, how much more often the goal is picked when the meter is low (4 or
   less of 9): a manager that knows what goals are for picks "drink water"
   when thirsty. Then the share of picks on goals reached under 1% of the time.
2. What the picks led to: per goal, the discounted game return still to come
   in the life after picking it, minus after the other picks made in the same
   state (all picks; for the meters, picks made when the meter is low), in
   units of the game return's spread, which is the unit of the manager's
   values. This is the value signal the manager could have seen, to set
   against its own value spread (`train/tele/mgr2_qspread`): a flat value
   spread next to large outcome gaps is a manager that cannot see; small gaps
   are a faint signal. Observational, so state differences are mixed in.
3. The manager's training metrics per quarter of the run.

Usage, on the box as a side job:
  ~/safe_job.sh -m 8 ~/envs/dv3b/bin/python tools/known_readout.py tele_L2_known
"""
import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dreamerv3 import craftax_known as K  # noqa: E402
import known_effects as E  # noqa: E402

CAP = 16
METERS = {'drink': 'thirsty', 'eat': 'hungry', 'sleep': 'tired'}
RARE = 0.01        # a goal reached on under 1% of its picks counts as unreachable


def metric_quarters(run, total, want):
  bins = np.linspace(0, total, 5)
  sums = {k: np.zeros(4) for k in want}
  cnts = {k: np.zeros(4) for k in want}
  with open(run / 'metrics.jsonl') as f:
    for line in f:
      try:
        d = json.loads(line)
      except ValueError:
        continue
      q = min(int(np.searchsorted(bins, d.get('step', 0), 'right')) - 1, 3)
      for k in want:
        if k in d:
          sums[k][q] += d[k]
          cnts[k][q] += 1
  return {k: np.where(cnts[k] > 0, sums[k] / np.maximum(cnts[k], 1), np.nan)
          for k in want}


def main():
  p = argparse.ArgumentParser()
  p.add_argument('run')
  p.add_argument('--chunks', type=int, default=0,
                 help='only the last N replay chunks (default: the last quarter)')
  args = p.parse_args()
  run = pathlib.Path.home() / 'logdir' / args.run
  nall = len(list((run / 'replay').glob('*.npz')))
  d, nfiles = E.stream(run, args.chunks or max(1, nall // 4),
                       keys=('goal2', 'gphase2'))
  first = d['is_first']
  G, L, life, whole = E.to_go(d['reward'].astype(np.float64), first)
  dec = np.flatnonzero(d['gphase2'] == 0)
  ends, dec = dec[1:], dec[:-1]
  length = ends - dec
  hit = ~(first[ends] | (length >= CAP))
  goal, at = d['goal2'][dec], d['known'][dec]
  share = np.bincount(goal, minlength=K.N) / len(goal)
  ppl = np.exp(-(share * np.log(share + 1e-12)).sum())
  print(f'==== {args.run}: last {nfiles} replay chunks, {len(goal)} manager '
        f'picks, pick perplexity {ppl:.2f} of {K.N}')

  print('\n-- 1. what it picks')
  print(f'  {"goal":14s} {"in words":58s} picks  reached  len   '
        f'picked when low / not')
  rare = []
  for k, (name, words) in enumerate(K.GOALS):
    m = goal == k
    line = f'  {name:14s} {words:58s} {100 * share[k]:5.1f}%'
    if m.any():
      line += f'  {100 * hit[m].mean():5.1f}%  {length[m].mean():4.1f}'
      if hit[m].mean() < RARE:
        rare.append(k)
    else:
      line += '      -     -'
      rare.append(k)
    if name in METERS:
      low = at[:, k] <= 4
      if low.any() and (~low).any():
        a, b = (goal[low] == k).mean(), (goal[~low] == k).mean()
        line += (f'   {100 * a:5.1f}% / {100 * b:5.1f}%  '
                 f'(x{a / max(b, 1e-9):.1f}; low {100 * low.mean():.0f}% of picks)')
    print(line)
  print(f'  picks on goals reached under {100 * RARE:.0f}% of the time: '
        f'{100 * share[rare].sum():.1f}% ({", ".join(K.NAMES[k] for k in rare)})')

  scale = E.rscale(run)
  total = 0
  with open(run / 'metrics.jsonl') as f:
    for line in f:
      try:
        total = max(total, json.loads(line).get('step', 0))
      except ValueError:
        pass
  q = metric_quarters(run, total, [
      'train/tele/mgr2_qspread', 'train/tele/mgr2_ent',
      'train/tele/mgr2_pickppl', 'train/tele/reach2',
      'train/tele/known_abserr'])
  qspread = q['train/tele/mgr2_qspread'][-1]

  print(f'\n-- 2. what the picks led to: return still to come after a pick, minus '
        f'after the other picks in the same state, in spreads (game rscale '
        f'{scale:.2f})')
  keep = whole[dec]
  Gd, lv = G[dec], life[dec]
  gaps = []

  def row(label, sel, k):
    a, b = sel & keep & (goal == k), sel & keep & (goal != k)
    if a.sum() < 20 or b.sum() < 20:
      print(f'  {label:20s} (too few picks: {a.sum()})')
      return
    dg, se = E.gap(Gd, lv, a, b)
    gaps.append(abs(dg / scale))
    print(f'  {label:20s} {dg / scale:+7.4f} ± {se / scale:6.4f}   '
          f'({a.sum()} picks)')

  every = np.ones(len(dec), bool)
  for k, name in enumerate(K.NAMES):
    if k not in rare:
      row(name, every, k)
  for name, need in METERS.items():
    k = K.NAMES.index(name)
    row(f'{name} | {need}', at[:, k] <= 4, k)
  if gaps:
    print(f'  largest gap {max(gaps):.4f} spreads; the manager\'s own value '
          f'spread across goals, last quarter: {qspread:.4f} '
          f'({max(gaps) / qspread:.1f}x)')

  print('\n-- 3. training metrics, mean per quarter of the run')
  for k, v in q.items():
    print(f'    {k:28s} ' + ' '.join(
        '        -' if np.isnan(x) else f'{x:9.4f}' for x in v))


if __name__ == '__main__':
  main()
