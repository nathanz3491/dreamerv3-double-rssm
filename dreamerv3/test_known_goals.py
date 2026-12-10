"""The known-goal experiment (docs/design-known-goals.md): what each of the 16
goals reads off the observation, and when one counts as reached.

Run: python -m pytest dreamerv3/test_known_goals.py
"""

import jax.numpy as jnp
import numpy as np

from dreamerv3 import craftax_known as K
from dreamerv3 import craftax_map as M
from dreamerv3 import craftax_potential as P
from dreamerv3.telescoper import known_progress


def _vec(inv=None, vitals=None, tools=(0, 0), around=None):
  """An observation vector with the given inventory, vitals and blocks."""
  vec = np.zeros(M.OBS_LEN, np.float32)
  tiles = vec[:M.OBS_H * M.OBS_W * M.N_TILE].reshape(
      M.OBS_H, M.OBS_W, M.N_TILE)
  tiles[..., -1] = 1.0                          # every tile lit
  tiles[..., 2] = 1.0                           # grass everywhere
  cy, cx = M.OBS_H // 2, M.OBS_W // 2
  for (dy, dx), block in (around or {}).items():
    tiles[cy + dy, cx + dx, :M.N_BLOCK] = 0.0
    tiles[cy + dy, cx + dx, block] = 1.0
  s = vec[-51:]
  order = ('wood', 'stone', 'coal', 'iron', 'diamond', 'sapphire', 'ruby',
           'sapling')
  for name, n in (inv or {}).items():
    s[order.index(name)] = np.sqrt(n) / 10.0    # the renderer's scaling
  s[11], s[12] = tools[0] / 4.0, tools[1] / 4.0
  for j, name in enumerate(('health', 'food', 'drink', 'energy')):
    s[22 + j] = (vitals or {}).get(name, 9) / 10.0
  return vec


def test_names_and_words_line_up():
  assert K.N == 16 == len(K.NAMES) == len(K.WORDS) == len(set(K.NAMES))
  assert all(len(w) > 5 for w in K.WORDS)


def test_features_read_the_observation():
  f = dict(zip(K.NAMES, K.features(_vec(
      inv=dict(wood=3, sapling=2, stone=5, coal=1, iron=0),
      vitals=dict(food=4, drink=2, energy=7), tools=(2, 1),
      around={(0, 1): P.CRAFTING_TABLE}))))
  assert f['wood'] == 3 and f['sapling'] == 2 and f['plant'] == -2
  assert f['drink'] == 2 and f['eat'] == 4 and f['sleep'] == 7
  assert f['table'] == 1 and f['furnace'] == 0
  assert f['wood_pickaxe'] == 1 and f['stone_pickaxe'] == 1
  assert f['wood_sword'] == 1 and f['stone_sword'] == 0
  assert f['stone'] == 5 and f['place_stone'] == -5 and f['coal'] == 1


def test_a_goal_is_reached_by_a_rise_of_one_in_its_own_quantity():
  before = K.features(_vec(inv=dict(wood=1, sapling=1), vitals=dict(drink=3)))
  after = K.features(_vec(inv=dict(wood=2, sapling=0), vitals=dict(drink=3)))
  goals = jnp.arange(K.N)
  prog, hit = known_progress(
      jnp.broadcast_to(after, (K.N, K.N)), jnp.broadcast_to(before, (K.N, K.N)),
      goals)
  hit = dict(zip(K.NAMES, np.asarray(hit)))
  # Wood rose, the sapling was planted; nothing else changed.
  assert hit['wood'] and hit['plant']
  assert not any(v for k, v in hit.items() if k not in ('wood', 'plant'))
  assert float(prog[K.NAMES.index('sapling')]) == 0.0   # a fall clips to 0


def test_predicted_rises_count_from_half_a_unit():
  start = jnp.zeros((3, K.N))
  now = start.at[:, 0].set(jnp.array([0.4, 0.6, 1.7]))
  prog, hit = known_progress(now, start, jnp.zeros(3, jnp.int32))
  assert np.asarray(hit).tolist() == [False, True, True]
  np.testing.assert_allclose(np.asarray(prog), [0.4, 0.6, 1.0], rtol=1e-6)
