"""Describe each Telescoper goal code by what happens while it is the goal.

Usage, on the box as a side job:
  ~/safe_job.sh -m 8 env JAX_PLATFORMS=cpu ~/envs/dv3b/bin/python \
      tools/code_words.py tele_L2 tele_L3 tele_L4

The codes are learned latent-change types, so they have no names. This puts
words to them from real play (the run's replay, last quarter of training):
for each level's most-picked codes it prints the situation when the manager
picks the code (vitals, sleep, night, what the player faces and stands next
to, what it carries), what changes over the goal (inventory, vitals), the
actions the worker takes against the level's average, and the achievements
per 100 steps. It decodes Craftax-Symbolic's 8268-dim vector (9x11 view x 83
channels, then inventory, potions, intrinsics, direction, armour, specials).
"""
import pathlib
import sys

import numpy as np

LOG = pathlib.Path.home() / 'logdir'
LAST = 825_000
TOP = 8
CAP = {2: 16, 3: 64, 4: 256}
ROWS, COLS, CH = 9, 11, 83
MAP = ROWS * COLS * CH
CENTER = (4, 5)
FACE = [(0, -1), (0, 1), (-1, 0), (1, 0)]   # left, right, up, down
BLOCK = {2: 'grass', 3: 'water', 4: 'stone', 5: 'tree', 7: 'path',
         8: 'coal', 9: 'iron', 11: 'table', 12: 'furnace', 13: 'sand',
         14: 'lava', 15: 'plant', 16: 'ripe plant'}
MOB = {'zombie': 37 + 5 + 0, 'cow': 37 + 5 + 8, 'skeleton': 37 + 5 + 16}
try:
  from craftax.craftax.constants import Achievement, Action
  ACH = {a.value: a.name.lower() for a in Achievement}
  ACT = {a.value: a.name.lower() for a in Action}
except ImportError:
  ACH, ACT = {}, {}

# Feature columns.
F = ['wood', 'stone', 'coal', 'iron', 'sapling', 'pickaxe', 'sword',
     'health', 'food', 'drink', 'energy', 'night', 'asleep',
     'adj_tree', 'adj_water', 'adj_stone', 'adj_cow', 'adj_table',
     'near_zombie', 'near_cow', 'face']
IX = {k: i for i, k in enumerate(F)}


def features(vec):
  """(T, 8268) Craftax-Symbolic vectors -> (T, len(F)) readable features."""
  T = len(vec)
  grid = vec[:, :MAP].reshape(T, ROWS, COLS, CH)
  tail = vec[:, MAP:]
  inv, intr, dirn, spec = tail[:, :16], tail[:, 22:31], tail[:, 31:35], tail[:, 43:51]
  out = np.zeros((T, len(F)), np.float32)
  for k, j in zip(['wood', 'stone', 'coal', 'iron', 'sapling'], [0, 1, 2, 3, 7]):
    out[:, IX[k]] = np.round((inv[:, j] * 10) ** 2)
  out[:, IX['pickaxe']] = np.round(inv[:, 11] * 4)
  out[:, IX['sword']] = np.round(inv[:, 12] * 4)
  for k, j in zip(['health', 'food', 'drink', 'energy'], range(4)):
    out[:, IX[k]] = intr[:, j] * 10
  out[:, IX['night']] = spec[:, 0] < 0.5
  out[:, IX['asleep']] = spec[:, 1]
  blocks = grid[..., :37].argmax(-1)
  blocks[grid[..., :37].sum(-1) == 0] = 18           # dark
  r, c = CENTER
  adj = np.stack([blocks[:, r + dr, c + dc] for dr, dc in FACE], 1)
  for k, b in [('adj_tree', 5), ('adj_water', 3), ('adj_stone', 4),
               ('adj_table', 11)]:
    out[:, IX[k]] = (adj == b).any(1)
  cow = grid[..., MOB['cow']]
  out[:, IX['adj_cow']] = np.stack(
      [cow[:, r + dr, c + dc] for dr, dc in FACE], 1).max(1)
  out[:, IX['near_cow']] = cow.reshape(T, -1).max(1)
  out[:, IX['near_zombie']] = grid[..., MOB['zombie']].reshape(T, -1).max(1)
  d = dirn.argmax(1)
  out[:, IX['face']] = adj[np.arange(T), d]
  return out


def load(run):
  files = sorted((LOG / run / 'replay').glob('*.npz'))
  small, feats, start, pos = {}, [], None, 0
  for f in files:
    d = np.load(f)
    if not small:
      small = {k: [] for k in d.files if k not in ('vector', 'stepid')}
    n = len(d['reward'])
    for k in small:
      small[k].append((d[k] > 0).astype(np.uint8) if k == 'ach' else d[k])
    if pos + n > LAST:
      if start is None:
        start = pos
      feats.append(features(d['vector']))
    pos += n
  return {k: np.concatenate(v) for k, v in small.items()}, np.concatenate(feats), start


def describe(run):
  d, feat, s0 = load(run)
  T = len(d['reward'])
  levels = sorted(int(k[4:]) for k in d if k.startswith('goal'))
  act = d['action']
  first = d['is_first'].astype(bool)
  print(f'\n==== {run}: last quarter from step {s0}, {T - s0} steps')
  for i in levels:
    g, ph = d[f'goal{i}'], d[f'gphase{i}']
    dec = np.flatnonzero(ph == 0)
    ends = np.append(dec[1:], T)
    keep = (dec >= s0) & (ends < T)
    dec, ends = dec[keep], ends[keep]
    length = ends - dec
    up = d[f'gphase{i + 1}'][ends] == 0 if i + 1 in levels else np.zeros(len(dec), bool)
    hit = ~(up | first[ends] | (length >= CAP[i]))
    codes = g[dec]
    seg = np.full(T, -1)
    for k, (a, b) in enumerate(zip(dec, ends)):
      seg[a:b] = k
    inseg = seg >= 0
    base_act = np.bincount(act[inseg], minlength=43) / inseg.sum()
    ctx_all = feat[dec - s0].mean(0)
    print(f'\n-- {run} level {i}: {len(dec)} goals; all picks: '
          + ctx_line(ctx_all))
    for c in np.argsort(-np.bincount(codes, minlength=16))[:TOP]:
      m = codes == c
      if m.sum() < 30:
        continue
      steps = np.isin(seg, np.flatnonzero(m))
      ctx = feat[dec[m] - s0].mean(0)
      delta = (feat[ends[m] - 1 - s0] - feat[dec[m] - s0]).mean(0)
      during = feat[np.flatnonzero(steps) - s0].mean(0)
      ah = np.bincount(act[steps], minlength=43) / steps.sum()
      lift = ah / np.maximum(base_act, 1e-4)
      top = [a for a in np.argsort(-ah)[:6] if ah[a] > 0.04]
      acts = ', '.join(f'{ACT.get(a, a)} {100 * ah[a]:.0f}% (x{lift[a]:.1f})'
                       for a in top)
      unl = d['ach'][steps].sum(0).astype(np.int64)
      achs = ', '.join(f'{ACH.get(a, a)} {100 * unl[a] / steps.sum():.2f}'
                       for a in np.argsort(-unl)[:3] if unl[a])
      print(f'  code {c:2d}: {100 * m.mean():4.1f}% picks, hit '
            f'{100 * hit[m].mean():3.0f}%, len {length[m].mean():5.1f}, asleep '
            f'during {during[IX["asleep"]]:.2f}')
      face = np.bincount(feat[dec[m] - s0, IX['face']].astype(int),
                         minlength=40) / m.sum()
      faces = ', '.join(f'{BLOCK.get(b, "dark" if b == 18 else b)} '
                        f'{100 * face[b]:.0f}%' for b in np.argsort(-face)[:3]
                        if face[b] >= 0.05)
      print('    picked when: ' + ctx_line(ctx, ctx_all) + f' | facing {faces}')
      print('    over the goal: ' + ', '.join(
          f'{k} {delta[IX[k]]:+.2f}' for k in
          ['wood', 'stone', 'sapling', 'coal', 'food', 'drink', 'energy',
           'health'] if abs(delta[IX[k]]) >= 0.05))
      print(f'    actions: {acts}')
      print(f'    achievements /100 steps: {achs or "-"}')


def ctx_line(ctx, ref=None):
  parts = [f'food {ctx[IX["food"]]:.1f} drink {ctx[IX["drink"]]:.1f} '
           f'energy {ctx[IX["energy"]]:.1f} health {ctx[IX["health"]]:.1f}',
           f'asleep {ctx[IX["asleep"]]:.2f} night {ctx[IX["night"]]:.2f}',
           f'wood {ctx[IX["wood"]]:.1f} stone {ctx[IX["stone"]]:.1f} '
           f'sapling {ctx[IX["sapling"]]:.1f} pickaxe {ctx[IX["pickaxe"]]:.2f}']
  nb = []
  for k in ['adj_tree', 'adj_water', 'adj_stone', 'adj_cow', 'adj_table',
            'near_cow', 'near_zombie']:
    if ref is None or abs(ctx[IX[k]] - ref[IX[k]]) >= 0.08:
      nb.append(f'{k} {ctx[IX[k]]:.2f}')
  parts.append(' '.join(nb))
  return ' | '.join(p for p in parts if p)


if __name__ == '__main__':
  for r in sys.argv[1:]:
    describe(r)
