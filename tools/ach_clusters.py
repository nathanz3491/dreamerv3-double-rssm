"""Do achievement clips cluster by achievement type in RSSM1's state?

Assumption check for docs/design-gated-goals.md (A3). Reads a
tools/gate_probe.py npz (which records `ach`, the per-step achievement
flags, for analysis only; the agent never sees them) and takes, for every
achievement event at step e, the 8-step change of RSSM1's deterministic
state around it, low2[e + 4] - low2[e - 4], within one life. Then, on unit
vectors:
  cos      mean cosine within a type against between types
  centroid nearest-type-centroid accuracy, centroids fit on even events and
           tested on odd ones, against always guessing the commonest type
  kmeans   spherical k-means with 16 clusters on all events: purity (share
           of events in their cluster's majority type)
  false    how often an 8-step change with no achievement lies nearest some
           type centroid with cosine above 0.3 (what the reach test would
           count), and how often an achievement change does for its own type
Raw state changes stand in for the learned goal encoder: if the raw changes
already separate by type, an encoder trained on them can keep that.

  python tools/ach_clusters.py ~/logdir/gate_probe_tele_L2.npz
"""
import sys

import numpy as np

W, HALF, K, FLOOR, MIN_N = 8, 4, 16, 0.3, 15
try:
  from craftax.craftax.constants import Achievement
  NAMES = {a.value: a.name.lower() for a in Achievement}
except ImportError:
  NAMES = {}


def unit(x):
  return x / (np.linalg.norm(x, axis=-1, keepdims=True) + 1e-8)


def kmeans(x, k, iters=50, seed=0):
  rng = np.random.default_rng(seed)
  c = x[rng.choice(len(x), k, replace=False)]
  for _ in range(iters):
    lab = (x @ c.T).argmax(1)
    for j in range(k):
      if (lab == j).any():
        c[j] = unit(x[lab == j].mean(0))
  return (x @ c.T).argmax(1)


def main(path):
  rec = dict(np.load(path))
  low = rec['low2'].astype(np.float32)
  low = low[:, :low.shape[1] - 32 * 24]            # deterministic part
  first = rec['is_first'].astype(bool)
  life = np.cumsum(first)
  ach = rec['ach'].astype(bool)
  T = len(low)
  ev_t, ev_k = np.nonzero(ach)
  ok = (ev_t - HALF >= 0) & (ev_t + HALF < T)
  ev_t, ev_k = ev_t[ok], ev_k[ok]
  ok = life[ev_t - HALF] == life[ev_t + HALF]
  ev_t, ev_k = ev_t[ok], ev_k[ok]
  types, counts = np.unique(ev_k, return_counts=True)
  keep = np.isin(ev_k, types[counts >= MIN_N])
  ev_t, ev_k = ev_t[keep], ev_k[keep]
  x = unit(low[ev_t + HALF] - low[ev_t - HALF])
  kinds = np.unique(ev_k)
  print(f'{len(ev_t)} achievement clips of {len(kinds)} types (>= {MIN_N} '
        'each): ' + ', '.join(f'{NAMES.get(k, k)} {(ev_k == k).sum()}'
                              for k in kinds))
  sim = x @ x.T
  same = ev_k[:, None] == ev_k[None]
  np.fill_diagonal(same, False)
  diff = ev_k[:, None] != ev_k[None]
  print(f'cos: within type {sim[same].mean():.3f}, between types '
        f'{sim[diff].mean():.3f}')
  tr = np.arange(len(ev_t)) % 2 == 0
  cent = unit(np.stack([x[tr & (ev_k == k)].mean(0) for k in kinds]))
  pred = kinds[(x[~tr] @ cent.T).argmax(1)]
  base = max((ev_k[~tr] == k).mean() for k in kinds)
  print(f'centroid: held-out accuracy {(pred == ev_k[~tr]).mean():.3f} '
        f'(commonest type {base:.3f})')
  for k in kinds:
    m = ev_k[~tr] == k
    print(f'   {NAMES.get(k, k):22s} n={m.sum():4d} recall '
          f'{(pred[m] == k).mean():.2f}')
  lab = kmeans(x, K)
  pur = sum(np.bincount(ev_k[lab == j]).max() for j in np.unique(lab))
  print(f'kmeans({K}): purity {pur / len(ev_k):.3f} (commonest type '
        f'{max((ev_k == k).mean() for k in kinds):.3f})')
  # The reach test with type centroids as codes.
  cent_all = unit(np.stack([x[ev_k == k].mean(0) for k in kinds]))
  own = (x * cent_all[np.searchsorted(kinds, ev_k)]).sum(1)
  near = kinds[(x @ cent_all.T).argmax(1)]
  hit_own = (near == ev_k) & (own > FLOOR)
  cev = np.cumsum(ach.any(1))
  a, b = np.arange(T - W), np.arange(W, T)
  quiet = (life[a] == life[b]) & (cev[b] == cev[a])
  y = unit(low[b[quiet]] - low[a[quiet]])
  best = (y @ cent_all.T).max(1)
  print(f'false: 8-step changes with no achievement that would count as '
        f'reaching some type: {(best > FLOOR).mean():.3f} '
        f'(n={quiet.sum()}); achievement changes that reach their own type: '
        f'{hit_own.mean():.3f}')


if __name__ == '__main__':
  main(sys.argv[1])
