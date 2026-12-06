"""The Telescoper's slow-level step (Telescoper._slow_step): which inputs reach
which level, and when.

The GRUs are replaced by a fixed linear stand-in, so every property is exact.
Levels 2, 3, 4 tick every 4, 16 and 64 steps; one test adds a level 5 at 128
(tele.periods, as tele_L5).

Run: python -m pytest dreamerv3/test_telescoper_step.py
"""

import jax
import jax.numpy as jnp
import numpy as np
import pytest

from dreamerv3 import telescoper as tele
import embodied.jax.nets as nn

f32 = jnp.float32
D, A = 4, 3
LEVELS = (2, 3, 4)
PERIOD = {2: 4, 3: 16, 4: 64}


class _Level:

  @staticmethod
  def project(x):
    return f32(x)

  @staticmethod
  def tick(deter, inp):
    # The previous state, the window's last input and its mean: a leak of an
    # old episode or of a future step shows up exactly.
    return 0.5 * f32(deter) + f32(inp)[:, :D] + 0.25 * f32(inp)[:, D:2 * D]


class _Stub:
  _levels = list(LEVELS)
  _period = PERIOD
  slow = {i: _Level() for i in LEVELS}


def step(carry, feat, act, reset):
  return tele.Telescoper._slow_step(_Stub(), carry, feat, act, reset)


def initial(B):
  c = {}
  for i in LEVELS:
    c.update({f'deter{i}': jnp.zeros((B, D)), f'xsum{i}': jnp.zeros((B, D)),
              f'm{i}': jnp.zeros((B, 1)), f'asum{i}': jnp.zeros((B, A)),
              f'count{i}': jnp.zeros((B, 1)), f'n{i}': jnp.zeros((B, 1))})
  return nn.cast(c)


def online(carry, feats, acts, resets):
  states, closes = {i: [] for i in LEVELS}, {i: [] for i in LEVELS}
  for t in range(feats.shape[1]):
    carry, closed = step(carry, feats[:, t], acts[:, t], resets[:, t])
    for i in LEVELS:
      states[i].append(f32(carry[f'deter{i}']))
      closes[i].append(closed[i])
  return ({i: jnp.stack(states[i], 1) for i in LEVELS},
          {i: jnp.stack(closes[i], 1) for i in LEVELS})


def batch(carry, feats, acts, resets):
  def body(c, xs):
    c, closed = step(c, *xs)
    return c, ({i: f32(c[f'deter{i}']) for i in LEVELS}, closed)
  swap = lambda x: jnp.swapaxes(x, 0, 1)
  _, (states, closes) = jax.lax.scan(
      body, carry, (swap(feats), swap(acts), swap(resets)))
  return jax.tree.map(swap, states), jax.tree.map(swap, closes)


def trajectory(B=2, T=160, seed=0, resets_at=((0, 0), (1, 0), (1, 70))):
  rng = np.random.RandomState(seed)
  feats = jnp.asarray(rng.randn(B, T, D).astype(np.float32))
  acts = jax.nn.one_hot(rng.randint(0, A, (B, T)), A)
  resets = np.zeros((B, T), bool)
  for b, t in resets_at:
    resets[b, t] = True
  return feats, acts, jnp.asarray(resets)


def test_windows_close_every_period_from_the_episode_start():
  feats, acts, resets = trajectory()
  _, closes = online(initial(2), feats, acts, resets)
  for i in LEVELS:
    got = np.asarray(closes[i][0])
    want = (np.arange(160) + 1) % PERIOD[i] == 0
    np.testing.assert_array_equal(got, want)
    # Row 1 restarts at step 70: its windows count from there.
    got = np.asarray(closes[i][1, 70:])
    want = (np.arange(90) + 1) % PERIOD[i] == 0
    np.testing.assert_array_equal(got, want)


def test_batch_path_equals_online_path():
  feats, acts, resets = trajectory()
  s1, c1 = online(initial(2), feats, acts, resets)
  s2, c2 = batch(initial(2), feats, acts, resets)
  for i in LEVELS:
    np.testing.assert_allclose(s1[i], s2[i], atol=1e-2)
    np.testing.assert_array_equal(c1[i], c2[i])


@pytest.mark.parametrize('t0', [3, 17, 63, 100])
def test_no_level_sees_its_future(t0):
  feats, acts, resets = trajectory()
  base, _ = online(initial(2), feats, acts, resets)
  bumped, _ = online(initial(2), feats.at[:, t0].add(5.0), acts, resets)
  for i in LEVELS:
    np.testing.assert_array_equal(base[i][:, :t0], bumped[i][:, :t0])


def test_new_episode_does_not_depend_on_the_old_one():
  feats, acts, resets = trajectory()
  s1, _ = online(initial(2), feats, acts, resets)
  other = feats.at[1, :70].set(-3.0)
  s2, _ = online(initial(2), other, acts, resets)
  for i in LEVELS:
    np.testing.assert_array_equal(s1[i][1, 70:], s2[i][1, 70:])
    # And the old state is gone at once, not when the first window closes.
    np.testing.assert_array_equal(s1[i][1, 70], jnp.zeros(D))


def test_upper_level_ticks_on_the_lower_state_of_the_same_step():
  feats, acts, resets = trajectory()
  states, closes = online(initial(2), feats, acts, resets)
  # Level 3's first close (step 15) folds in level 2's state after level 2's
  # own close in that same step, and the mean of level 2's four ticks in the
  # window (steps 3, 7, 11, 15) -- one term per tick, not one per step.
  t = 15
  assert bool(closes[2][0, t]) and bool(closes[3][0, t])
  lower = states[2][0, t]
  window = states[2][0, jnp.array([3, 7, 11, 15])].mean(0)
  want = lower + 0.25 * window
  np.testing.assert_allclose(states[3][0, t], want, rtol=5e-2, atol=5e-2)


def test_level_four_mean_is_over_level_three_ticks():
  feats, acts, resets = trajectory()
  states, closes = online(initial(2), feats, acts, resets)
  t = 63
  assert bool(closes[4][0, t])
  ticks = jnp.array([15, 31, 47, 63])
  want = states[3][0, t] + 0.25 * states[3][0, ticks].mean(0)
  np.testing.assert_allclose(states[4][0, t], want, rtol=5e-2, atol=5e-2)


class _Stub5(_Stub):
  # tele_L5: level 5 ticks every 128 steps, two level-4 ticks (tele.periods).
  _levels = [2, 3, 4, 5]
  _period = {2: 4, 3: 16, 4: 64, 5: 128}
  slow = {i: _Level() for i in (2, 3, 4, 5)}


def test_level_five_at_128_closes_on_two_level_four_ticks():
  feats, acts, resets = trajectory(B=1, T=260, resets_at=((0, 0),))
  carry = initial(1)
  carry.update(nn.cast({
      'deter5': jnp.zeros((1, D)), 'xsum5': jnp.zeros((1, D)),
      'm5': jnp.zeros((1, 1)), 'asum5': jnp.zeros((1, A)),
      'count5': jnp.zeros((1, 1)), 'n5': jnp.zeros((1, 1))}))
  states, closes = {i: [] for i in (4, 5)}, {i: [] for i in (4, 5)}
  for t in range(260):
    carry, closed = tele.Telescoper._slow_step(
        _Stub5(), carry, feats[:, t], acts[:, t], resets[:, t])
    for i in (4, 5):
      states[i].append(f32(carry[f'deter{i}'])[0])
      closes[i].append(bool(closed[i][0]))
  want = (np.arange(260) + 1) % 128 == 0
  np.testing.assert_array_equal(np.array(closes[5]), want)
  # The window mean is over level 4's two ticks (steps 63 and 127).
  t = 127
  s4 = jnp.stack(states[4])
  expect = s4[t] + 0.25 * s4[jnp.array([63, 127])].mean(0)
  np.testing.assert_allclose(states[5][t], expect, rtol=5e-2, atol=5e-2)
