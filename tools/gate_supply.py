"""How many codebook clips would pass the achievement gate, by training quarter.

Assumption check for docs/design-gated-goals.md (A2). Reads a run's replay
rewards (numpy only). A clip of w steps passes when its achievement count
(rewards >= 0.5) is above the average for a clip that long, taken over that
quarter's data (the design tracks the average as a running mean). Prints the
pass share and the expected gated clips per training batch (8 rows of 128
steps; a level with window w has 128 - w clips per row).

  python tools/gate_supply.py tele_L2 tele_L4      (runs under ~/logdir)
"""
import pathlib
import sys

import numpy as np

LOG = pathlib.Path.home() / 'logdir'
WINDOWS = {2: 8, 3: 32, 4: 127}
QUARTERS = [0, 275_000, 550_000, 825_000, 1_200_000]


def main(run):
  files = sorted((LOG / run / 'replay').glob('*.npz'))
  rew, first = [], []
  for f in files:
    d = np.load(f)
    rew.append(d['reward'])
    first.append(d['is_first'])
  ev = np.concatenate(rew) >= 0.5
  life = np.cumsum(np.concatenate(first))
  cev = np.concatenate([[0], np.cumsum(ev)])
  T = len(ev)
  print(f'== {run}: {T} steps, {ev.sum()} achievements')
  for lvl, w in WINDOWS.items():
    parts = []
    for q in range(4):
      a = np.arange(QUARTERS[q], min(QUARTERS[q + 1], T) - w)
      b = a + w
      ok = life[a] == life[b]
      n = cev[b[ok] + 1] - cev[a[ok] + 1]       # events in (a, b]
      bar = ev[QUARTERS[q]:QUARTERS[q + 1]].mean() * w
      share = (n > bar).mean()
      parts.append(f'{share:.2f} ({share * 8 * (128 - w):.0f}/batch, '
                   f'bar {bar:.2f})')
    print(f'  level {lvl} (w={w:3d}): ' + ' | '.join(parts))


if __name__ == '__main__':
  for r in sys.argv[1:]:
    main(r)
