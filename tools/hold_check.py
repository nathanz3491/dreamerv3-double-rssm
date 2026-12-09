"""End-to-end check of a gated Telescoper run (docs/design-gated-goals.md §2).

Gate 2, the minimum hold: from the run's replay (real play), every goal
segment that ended in a hit must have been held at least min_hold ticks of
the level below (level 2: min_hold steps; level k: min_hold * RSSM_(k-1)'s
period). Segments are read per replay chunk, as in tools/mgr_readout.py: a
segment runs from a step whose recorded gphase is 0 to the next such step,
and it ended in a hit unless the hold cap, the level above or a reset ended
it. Gate 1: metrics.jsonl must carry the gate's metrics.

Usage, on the box as a side job (numpy only):
  ~/safe_job.sh -m 4 ~/envs/dv3b/bin/python tools/hold_check.py ~/logdir/RUN
Exits 3 if a hit came too early or a gate metric is missing (a crash exits
1, so a caller can tell the two apart). `--hold N` checks against min_hold
N instead of the run's own (an ungated run with --hold 2 must fail: that is
how the check itself is tested).
"""
import argparse
import json
import pathlib
import sys

import numpy as np
import yaml


def settings(run, min_hold=None):
  cfg = yaml.safe_load((run / 'config.yaml').read_text())
  tc = cfg['agent']['tele']
  levels = list(range(2, int(tc['levels']) + 1))
  # Runs older than a setting lack its key; the defaults are configs.yaml's.
  periods = [int(p) for p in tc.get('periods', [0]) if int(p) > 0]
  period = (dict(zip(levels, periods)) if periods else
            {i: int(tc.get('ratio', 4)) ** (i - 1) for i in levels})
  low = {k: 1 if k == 2 else period[k - 1] for k in levels}
  mh = int(tc.get('min_hold', 0)) if min_hold is None else min_hold
  hold = {k: mh * low[k] for k in levels}
  cap = {k: int(tc.get('hold_ticks', 4)) * period[k] for k in levels}
  return levels, hold, cap, tc.get('code_gate', 'none')


def hit_lengths(d, levels, cap):
  """Lengths of the hit-ended goal segments in one replay chunk, per level."""
  first = d['is_first'].astype(bool)
  out = {}
  for i in levels:
    dec = np.flatnonzero(d[f'gphase{i}'] == 0)
    ends = dec[1:]                     # only segments that end in the chunk
    dec = dec[:-1]
    length = ends - dec
    upper = np.zeros(len(dec), bool)
    if i + 1 in levels:
      upper = d[f'gphase{i + 1}'][ends] == 0
    hit = ~(upper | first[ends] | (length >= cap[i]))
    out[i] = length[hit]
  return out


def main():
  p = argparse.ArgumentParser()
  p.add_argument('run')
  p.add_argument('--hold', type=int)
  # A check over no hits proves nothing: a 2-minute smoke run once saved no
  # replay at all (run.save_every counts seconds, not steps).
  p.add_argument('--min-hits', type=int, default=0,
                 help='fail if level 2 has fewer hits than this')
  args = p.parse_args()
  run = pathlib.Path(args.run).expanduser()
  levels, hold, cap, gate = settings(run, args.hold)
  lengths = {i: [] for i in levels}
  files = sorted((run / 'replay').glob('*.npz'))
  for f in files:
    with np.load(f) as d:
      for i, x in hit_lengths(d, levels, cap).items():
        lengths[i].append(x)
  ok = True
  print(f'{run.name}: {len(files)} replay chunks, levels {levels}, '
        f'hold {hold}, cap {cap}, code_gate {gate}')
  for i in levels:
    x = np.concatenate(lengths[i]) if lengths[i] else np.zeros(0, int)
    early = int((x < max(hold[i], 1)).sum())
    print(f'  level {i}: {len(x)} hits, shortest hold '
          f'{x.min() if len(x) else "-"}, held under {hold[i]}: {early}')
    ok &= early == 0
    if i == 2 and len(x) < args.min_hits:
      print(f'  level 2: fewer than {args.min_hits} hits, nothing checked')
      ok = False
  if gate == 'rate':
    need = {'train/tele/ach_rate'} | {
        f'train/tele/codes{i}/gated_frac' for i in levels}
    with open(run / 'metrics.jsonl') as f:   # streamed: a long run's is large
      for line in f:
        try:
          need -= set(json.loads(line))
        except ValueError:
          pass
        if not need:
          break
    print(f'  gate 1 metrics: '
          f'{"missing " + str(sorted(need)) if need else "present"}')
    ok &= not need
  print('OK' if ok else 'FAIL')
  return 0 if ok else 3


if __name__ == '__main__':
  sys.exit(main())
