"""Gate 1 of docs/design-gated-goals.md: which clips move the goal codes.

Gate 2, the minimum hold, is two comparisons inside Telescoper.policy and the
dream scan; it is checked end to end on a run's replay instead (a goal whose
hold ended in a hit was held at least min_hold steps).

Run: python -m pytest dreamerv3/test_gated_goals.py
"""

import jax.numpy as jnp
import ninjax as nj
import numpy as np

from dreamerv3 import goalcodes

f32 = jnp.float32


def test_clip_counts_achievements_after_its_start():
  rng = np.random.default_rng(0)
  reward = rng.choice([0.0, 1.0, 0.1, -0.1], size=(3, 40), p=[.7, .1, .1, .1])
  for w in (1, 8, 32):
    n = np.asarray(goalcodes.clip_achievements(f32(reward), w))
    assert n.shape == (3, 40 - w)
    for b in range(3):
      for t in range(40 - w):
        # The change feat(t + w) - feat(t) earned the rewards at t+1 .. t+w;
        # health changes of +-0.1 are not achievements.
        assert n[b, t] == (reward[b, t + 1:t + w + 1] >= 0.5).sum()


def test_rate_is_a_running_mean_from_zero():
  def fn(reward):
    rate = goalcodes.AchievementRate(name='rate')
    seen = [rate.read()]
    for _ in range(2):
      rate.update(reward)
      seen.append(rate.read())
    return seen
  reward = f32([[1.0, 0.0, 0.1, 0.0], [0.0, 0.0, 1.0, 1.0]])   # 3 of 8 steps
  state = nj.init(fn)({}, reward, seed=0)
  _, seen = nj.pure(fn)(state, reward, seed=0)
  r1 = 0.01 * 3 / 8
  np.testing.assert_allclose(
      np.asarray(seen), [0.0, r1, 0.99 * r1 + 0.01 * 3 / 8], rtol=1e-6)


def _vq(delta, valid, gated):
  def fn(delta, valid, gated):
    net = goalcodes.GoalNet(5, dim=3, name='net')
    book = goalcodes.GoalBook(codes=4, dim=3, name='book')
    old, _ = goalcodes.vq_loss(net, book, delta, valid, 0.25, False)
    same, _ = goalcodes.vq_loss(net, book, delta, valid, 0.25, False, valid)
    before = (book.read(), book.share.read(), book.total.read())
    loss, mets = goalcodes.vq_loss(net, book, delta, valid, 0.25, True, gated)
    after = (book.read(), book.share.read(), book.total.read())
    return old, same, loss, mets, before, after
  state = nj.init(fn)({}, delta, valid, gated, seed=0)
  _, out = nj.pure(fn)(state, delta, valid, gated, seed=1)
  return out


def _changes(n=8):
  return f32(np.random.default_rng(2).normal(size=(n, 5)))


def test_ungated_loss_is_unchanged():
  valid = f32([1, 1, 0, 1, 1, 1, 0, 1])
  old, same, *_ = _vq(_changes(), valid, valid)
  np.testing.assert_array_equal(np.asarray(old), np.asarray(same))


def test_no_gated_clip_moves_no_code_but_the_encoder_still_learns():
  valid = f32([1, 1, 0, 1, 1, 1, 0, 1])
  old, _, loss, mets, before, after = _vq(_changes(), valid, jnp.zeros(8, f32))
  for x, y in zip(before, after):
    np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
  old, loss = np.asarray(old), np.asarray(loss)
  on = np.asarray(valid) > 0
  # Valid clips keep their reconstruction loss and lose only the commitment.
  assert (loss[on] > 0).all() and (loss[on] < old[on]).all()
  assert (loss[~on] == 0).all()
  assert float(mets['gated']) == 0 and float(mets['gated_frac']) == 0


def test_gated_clips_move_the_codes():
  valid = f32([1, 1, 0, 1, 1, 1, 0, 1])
  gated = f32([0, 1, 0, 0, 1, 0, 0, 0])
  old, _, loss, mets, before, after = _vq(_changes(), valid, gated)
  assert not np.array_equal(np.asarray(before[2]), np.asarray(after[2]))
  old, loss = np.asarray(old), np.asarray(loss)
  g = np.asarray(gated) > 0
  np.testing.assert_allclose(loss[g], old[g], rtol=1e-6)
  assert float(mets['gated']) == 2
  np.testing.assert_allclose(float(mets['gated_frac']), 2 / 6, rtol=1e-6)
