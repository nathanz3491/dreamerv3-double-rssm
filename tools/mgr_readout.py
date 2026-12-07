"""Telescoper manager readout from real play (replay) and training metrics.

Usage, on the box as a side job:
  ~/safe_job.sh -m 8 env JAX_PLATFORMS=cpu ~/envs/dv3b/bin/python \
      tools/mgr_readout.py tele_L2 tele_L3 tele_L4

Reads each run's replay (goal{i}, gphase{i}, action, reward, ach; numpy only)
and metrics.jsonl under ~/logdir, in quarters of the 1.1M steps. A segment
is one goal, from the step a manager set it to the next decision; it ends by
a hit, the hold cap, the level above deciding, or a reset. Mutual
information is the plug-in estimate in bits, next to a shuffled-code null:
code vs state (achievements so far this life, capped at 10), code vs action
per step, code vs the segment's first achievement (longer segments see more,
so this one mixes in segment length), and code vs the goal above. The last
quarter adds achievements per 100 steps by how segments ended and by code.
"""
import json
import pathlib
import sys

import numpy as np

LOG = pathlib.Path.home() / 'logdir'
BINS = [0, 275_000, 550_000, 825_000, 1_200_000]
CAP = {2: 16, 3: 64, 4: 256}
RNG = np.random.default_rng(0)
try:
  from craftax.craftax.constants import Achievement
  NAMES = {a.value: a.name.lower() for a in Achievement}
except ImportError:
  NAMES = {}


def load(run):
  files = sorted((LOG / run / 'replay').glob('*.npz'))
  keys = ['reward', 'is_first', 'action', 'ach']
  out = {k: [] for k in keys}
  levels = []
  for f in files:
    d = np.load(f)
    if not levels:
      levels = sorted(int(k[4:]) for k in d.files if k.startswith('goal'))
      for i in levels:
        out[f'goal{i}'], out[f'gphase{i}'] = [], []
    for k in out:
      x = d[k]
      out[k].append((x > 0).astype(np.uint8) if k == 'ach' else x)
  return {k: np.concatenate(v) for k, v in out.items()}, levels


def ent(counts):
  p = counts[counts > 0] / counts.sum()
  return -(p * np.log2(p)).sum()


def mi(x, y):
  """Plug-in mutual information in bits between two int arrays."""
  if len(x) == 0:
    return 0.0
  _, xi = np.unique(x, return_inverse=True)
  _, yi = np.unique(y, return_inverse=True)
  joint = np.zeros((xi.max() + 1, yi.max() + 1))
  np.add.at(joint, (xi, yi), 1)
  return ent(joint.sum(1)) + ent(joint.sum(0)) - ent(joint.ravel())


def mi_null(x, y, n=5):
  return np.mean([mi(RNG.permutation(x), y) for _ in range(n)])


def unlocks(ach, first):
  """Per-step new achievements, whether `ach` is cumulative or per-step."""
  prev = np.vstack([np.zeros_like(ach[:1]), ach[:-1]])
  prev[first] = 0
  cumulative = (ach & prev).sum() > 0.5 * ach.sum()
  return (ach & ~prev) if cumulative else ach, cumulative


def metric_curves(run, levels):
  want = []
  for i in levels:
    want += [f'train/tele/mgr{i}_ent', f'train/tele/mgr{i}_qspread',
             f'train/tele/mgr{i}_pickppl', f'train/tele/reach{i}',
             f'train/goal{i}/adv_mag', f'train/tele/codes{i}/perplexity']
  want += ['train/game/adv_mag', 'train/adv_mag']
  sums = {k: np.zeros(len(BINS) - 1) for k in want}
  cnts = {k: np.zeros(len(BINS) - 1) for k in want}
  with open(LOG / run / 'metrics.jsonl') as f:
    for line in f:
      try:
        d = json.loads(line)
      except json.JSONDecodeError:
        continue
      b = np.searchsorted(BINS, d.get('step', 0), 'right') - 1
      for k in want:
        if k in d and 0 <= b < len(BINS) - 1:
          sums[k][b] += d[k]
          cnts[k][b] += 1
  print(f'\n-- {run}: training metrics, mean per quarter (0-275k .. 825k-1.1M)')
  for k in want:
    if cnts[k].sum():
      v = sums[k] / np.maximum(cnts[k], 1)
      print(f'  {k:34s}', ' '.join(f'{x:9.4f}' for x in v))


def analyse(run):
  d, levels = load(run)
  T = len(d['reward'])
  first = d['is_first'].astype(bool)
  new, cumulative = unlocks(d['ach'], first)
  rew = d['reward'] >= 0.5
  ep = np.cumsum(first)
  # Achievements so far in this episode (state context), bucketed.
  sofar = np.zeros(T, int)
  cnt = 0
  for t in range(T):
    if first[t]:
      cnt = 0
    sofar[t] = cnt
    cnt += int(rew[t])
  sofar = np.minimum(sofar, 10)
  step = np.arange(T)
  print(f'\n==== {run}: {T} steps, {first.sum()} episodes, levels {levels}, '
        f'ach {"cumulative" if cumulative else "per-step"}')
  metric_curves(run, levels)

  for i in levels:
    g, ph = d[f'goal{i}'], d[f'gphase{i}']
    dec = np.flatnonzero(ph == 0)
    ends = np.append(dec[1:], T)
    length = ends - dec
    nxt = np.minimum(ends, T - 1)
    upper = np.zeros(len(dec), bool)
    if i + 1 in levels:
      upper = d[f'gphase{i + 1}'][nxt] == 0
    reset = first[nxt]
    capped = length >= CAP[i]
    hit = ~(upper | reset | capped) & (ends < T)
    # Segment outcome: first achievement unlocked inside it (67 = none).
    seg_id = np.full(T, -1)
    seg_id[dec[0]:] = np.repeat(np.arange(len(dec)), length)
    first_ach = np.full(len(dec), 67)
    rows, cols = np.nonzero(new[:T])
    for r, c in zip(rows[::-1], cols[::-1]):
      s = seg_id[r]
      if s < 0:
        continue
      first_ach[s] = c
    print(f'\n-- {run} level {i} (cap {CAP[i]}): real-play segments by quarter')
    print('  quarter      segs  meanlen  hit%  cap%  upper%  reset%  pickppl '
          'top3%  repeat%  MI(code;state) MI(code;action)/step '
          'MI(code;outcome) MI(code;upper goal)')
    for b in range(len(BINS) - 1):
      m = (dec >= BINS[b]) & (dec < BINS[b + 1])
      if m.sum() < 50:
        continue
      codes = g[dec[m]]
      cnt_c = np.bincount(codes, minlength=16)
      ppl = 2 ** ent(cnt_c)
      top3 = np.sort(cnt_c)[-3:].sum() / cnt_c.sum()
      rep = (codes[1:] == codes[:-1]).mean()
      st = sofar[dec[m]]
      sm = (step >= BINS[b]) & (step < BINS[b + 1]) & (seg_id >= 0)
      gs, acts = g[sm], d['action'][sm]
      seg_m = seg_id[sm]
      # Null for action: shuffle codes across segments, keep segment layout.
      segs_here = np.unique(seg_m)
      shuffled = g[dec].copy()
      shuffled[segs_here] = RNG.permutation(shuffled[segs_here])
      gnull = shuffled[seg_m]
      outc = first_ach[m]
      row = [mi(codes, st), mi_null(codes, st),
             mi(gs, acts), mi(gnull, acts),
             mi(codes, outc), mi_null(codes, outc)]
      up = ''
      if i + 1 in levels:
        ug = d[f'goal{i + 1}'][dec[m]]
        up = f'{mi(codes, ug):.3f} (null {mi_null(codes, ug):.3f})'
      print(f'  {BINS[b] // 1000:4d}-{BINS[b + 1] // 1000:<5d} {m.sum():7d} '
            f'{length[m].mean():7.1f} {100 * hit[m].mean():5.1f} '
            f'{100 * capped[m].mean():5.1f} {100 * upper[m].mean():6.1f} '
            f'{100 * reset[m].mean():6.1f} {ppl:7.2f} {100 * top3:5.1f} '
            f'{100 * rep:7.1f}   '
            f'{row[0]:.3f} (null {row[1]:.3f})   {row[2]:.4f} (null {row[3]:.4f})'
            f'   {row[4]:.3f} (null {row[5]:.3f})   {up}')
    # Last quarter: do reached goals differ, and what does each code lead to?
    m = dec >= BINS[-2]
    codes = g[dec[m]]
    nseg = np.zeros(len(dec))
    np.add.at(nseg, seg_id[seg_id >= 0], new[seg_id >= 0].sum(1))
    rate = lambda s: 100 * nseg[s].sum() / max(length[s].sum(), 1)
    print(f'  last quarter: mean length hit {length[m & hit].mean():.1f}, '
          f'cap {length[m & capped].mean():.1f}; achievements per 100 steps: '
          f'all {rate(m):.2f}, hit-ended {rate(m & hit):.2f}, '
          f'cap-ended {rate(m & capped):.2f}')
    lines = []
    for c in np.argsort(-np.bincount(codes, minlength=16))[:6]:
      mc = np.zeros(len(dec), bool)
      mc[np.flatnonzero(m)[codes == c]] = True
      oc = first_ach[mc]
      top = np.bincount(oc[oc < 67], minlength=67)
      fav = NAMES.get(int(top.argmax()), '?') if top.sum() else '-'
      lines.append(f'code {c:2d}: {100 * mc.sum() / m.sum():4.1f}% of picks, '
                   f'hit {100 * hit[mc].mean():4.1f}%, len '
                   f'{length[mc].mean():5.1f}, ach/100 steps {rate(mc):5.2f}, '
                   f'top first ach {fav}')
    print('   ' + '\n   '.join(lines))


if __name__ == '__main__':
  for run in sys.argv[1:]:
    analyse(run)
