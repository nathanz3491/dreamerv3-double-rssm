"""How often each known goal (dreamerv3/craftax_known.py) happens in a run's play.

The assumption check behind docs/design-known-goals.md: a goal set at a random
step of real play, held for the Telescoper's 16-step cap, is reached when its
quantity rises by 1 within the next 16 steps. Measured on the run's replay
(the behaviour of an agent that never had these goals), per goal: the share
of start steps from which it happens anyway, the same for starts where it is
possible at all (a flag not yet set), and for the three meters the share when
the meter is low (4 or less of 9), which a skilled manager should exploit.

Usage, on the box as a side job (numpy only):
  ~/safe_job.sh -m 8 ~/envs/dv3b/bin/python tools/known_rates.py tele_L2_gated --chunks 100
"""
import argparse
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from dreamerv3 import craftax_known as K  # noqa: E402

FLAGS = {'table', 'wood_pickaxe', 'wood_sword', 'furnace', 'stone_pickaxe',
         'stone_sword'}
METERS = {'drink', 'eat', 'sleep'}


def chunk_rates(feat, first, cap):
  """Per start step: which goals rise by 1 within cap steps, same life."""
  T = len(feat)
  life = np.cumsum(first)
  starts = np.arange(T - cap)
  ok = life[starts + cap] == life[starts]
  best = np.full((len(starts), K.N), -np.inf, np.float32)
  for d in range(1, cap + 1):
    best = np.maximum(best, feat[starts + d])
  rise = best - feat[starts]
  return rise[ok] >= 1 - 1e-3, feat[starts][ok]


def main():
  p = argparse.ArgumentParser()
  p.add_argument('run')
  p.add_argument('--chunks', type=int, default=100)
  p.add_argument('--cap', type=int, default=16)
  args = p.parse_args()
  files = sorted((pathlib.Path.home() / 'logdir' / args.run / 'replay').glob(
      '*.npz'))[-args.chunks:]
  hits, at = [], []
  for f in files:
    with np.load(f) as d:
      feat = np.stack([K.features(v) for v in d['vector']])
      h, a = chunk_rates(feat, d['is_first'].astype(bool), args.cap)
    hits.append(h)
    at.append(a)
  hits, at = np.concatenate(hits), np.concatenate(at)
  print(f'{args.run}: {len(files)} replay chunks, {len(hits)} start steps, '
        f'goal held up to {args.cap} steps')
  print(f'  {"goal":14s} {"in words":58s} reached  when possible  when low')
  for k, (name, words) in enumerate(K.GOALS):
    line = f'  {name:14s} {words:58s} {100 * hits[:, k].mean():6.2f}%'
    if name in FLAGS:
      can = at[:, k] < 0.5
      line += f'  {100 * hits[can, k].mean():6.2f}% of {100 * can.mean():.0f}%'
    if name in METERS:
      low = at[:, k] <= 4
      line += (f'  {"":17s}{100 * hits[low, k].mean():6.2f}% '
               f'of {100 * low.mean():.0f}%')
    print(line)


if __name__ == '__main__':
  main()
