"""Check A2 of docs/design-borrowed-frontier.md on old replay (2026-12-06).

Run on the box: ~/envs/dv3b/bin/python tools/frontier_cover.py tele_L1 tele_L3 ...
(first run = the window source, the rest = stand-in learners; NumPy only).

For a learner run (its own replay, in time order) and tele_L1's replay (the
archive source), apply the frontier marker of family/frontier (frontier.py:
progress level = reward events >= 0.5 so far in the episode; a level is
frontier if >= the learner's best, or reached by <= 25% of its last 200
finished episodes) at every 50k learner steps, and count the tele_L1 windows
(first reach of each level in an episode) that would fill the 25% share.
"""
import glob, os, sys
import numpy as np

def stream(run):
  files = sorted(glob.glob(os.path.expanduser(f'~/logdir/{run}/replay/*.npz')))
  rew, first, last = [], [], []
  for f in files:
    with np.load(f) as d:
      rew.append(d['reward'].astype(np.float32).reshape(-1))
      first.append(d['is_first'].reshape(-1)); last.append(d['is_last'].reshape(-1))
  return np.concatenate(rew), np.concatenate(first), np.concatenate(last), len(files)

def episodes(rew, first, last):
  """Per finished episode: end step, max level, and (step, level) first reaches."""
  out, level, events = [], 0, []
  for t in range(len(rew)):
    if first[t]:
      level, events = 0, []
    elif rew[t] >= 0.5:
      level += 1; events.append((t, level))
    if last[t]:
      out.append((t, level, events))
  return out

src = sys.argv[1]; learners = sys.argv[2:]
r, f, l, n = stream(src)
big = r[r >= 0.5]; small = r[(r != 0) & (r < 0.5)]
print(f'{src}: {len(r)} steps in {n} chunks; reward>=0.5 values {np.unique(np.round(big, 2))[:8]}; '
      f'small |r| max {np.abs(small).max() if len(small) else 0:.2f}')
src_eps = episodes(r, f, l)
win = {}
for _, _, ev in src_eps:
  for t, L in ev:
    win[L] = win.get(L, 0) + 1
print(f'{src}: {len(src_eps)} episodes; windows per level', dict(sorted(win.items())))
for run in learners:
  rr, ff, ll, _ = stream(run)
  eps = episodes(rr, ff, ll)
  print(f'\n== learner {run} ({len(rr)} steps, {len(eps)} episodes)')
  print('  step   mean_lvl best  frontier_levels(with tele_L1 windows)   L1_windows  share_filled')
  j, best, hist = 0, 0, []
  for cut in range(50000, len(rr) + 1, 50000):
    while j < len(eps) and eps[j][0] < cut:
      hist.append(eps[j][1]); best = max(best, eps[j][1]); j += 1
    recent = np.asarray(hist[-200:]) if hist else np.zeros(1)
    reach = lambda L: (recent >= L).mean()
    fl = [L for L in sorted(win) if L >= 1 and (L >= best or reach(L) <= 0.25)]
    nwin = sum(win[L] for L in fl)
    print(f'  {cut:7d} {recent.mean():6.2f} {best:4d}  {str(fl):40s} {nwin:7d}  {"yes" if fl else "NO"}')
