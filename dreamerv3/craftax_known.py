"""Sixteen known goals for the manager experiment (docs/design-known-goals.md).

The Telescoper's level-2 goals are normally 16 learned codes that nobody can
name. To test the MANAGER on its own, the experiment swaps them for 16 goals
whose meaning is known and written in plain words: each is one quantity the
agent can read off its own observation vector (an inventory count, a vital
meter, a block next to it, a tool it holds), and the goal is reached when that
quantity has risen by one unit since the goal was set. This is game knowledge,
so a run with these goals is a diagnostic, not a contender.

``features(vec)`` is emitted by the env as ``obs['known']``. Real play judges
a goal on it directly; in dreams a head predicts it from RSSM1's state (the
same arrangement as craftax_goals' ``goalphi`` for the v1 manager).
"""

import numpy as np

from dreamerv3 import craftax_map as M
from dreamerv3 import craftax_potential as P
from dreamerv3 import craftax_valid as V

# (name, plain words). Order is the goal index.
GOALS = (
    ('wood', 'chop a tree for wood'),
    ('sapling', 'pick up a sapling'),
    ('plant', 'plant a sapling'),
    ('drink', 'drink water'),
    ('eat', 'eat (a cow or a plant)'),
    ('sleep', 'sleep to restore energy'),
    ('table', 'get next to a crafting table (place one or walk to one)'),
    ('wood_pickaxe', 'make a wood pickaxe'),
    ('wood_sword', 'make a wood sword'),
    ('stone', 'mine stone'),
    ('place_stone', 'place a stone block'),
    ('furnace', 'get next to a furnace (place one or walk to one)'),
    ('coal', 'mine coal'),
    ('iron', 'mine iron'),
    ('stone_pickaxe', 'make a stone pickaxe'),
    ('stone_sword', 'make a stone sword'),
)
N = len(GOALS)
NAMES = tuple(g[0] for g in GOALS)
WORDS = tuple(g[1] for g in GOALS)


def features(vec):
  """(16,) float32: one quantity per goal; a goal is a rise of 1 in its own.

  Counts are the inventory in game units, meters the vitals (0-9), and the
  rest 0/1 flags. Planting and placing stone use the negated count, so
  spending one is a rise of 1.
  """
  st = V.decode_stats(vec)
  blocks = M.decode_view(vec)['blocks']
  cy, cx = M.OBS_H // 2, M.OBS_W // 2
  near = {int(blocks[cy + dy, cx + dx]) for dy, dx in P.CLOSE}
  meter = lambda k: float(np.round(st[k]))   # whole units, as the game keeps
  return np.asarray([
      st['wood'], st['sapling'], -st['sapling'],
      meter('drink'), meter('food'), meter('energy'),
      float(P.CRAFTING_TABLE in near),
      float(st['pickaxe'] >= 1), float(st['sword'] >= 1),
      st['stone'], -st['stone'],
      float(P.FURNACE in near),
      st['coal'], st['iron'],
      float(st['pickaxe'] >= 2), float(st['sword'] >= 2),
  ], np.float32)
