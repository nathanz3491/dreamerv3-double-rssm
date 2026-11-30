"""Tests for tools/probe_stats.py: numpy only, no GPU.

  python -m pytest tools/test_probe_stats.py
"""

import pathlib
import sys

import numpy as np
import pytest

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import probe_stats as P  # noqa: E402


def sigmoid(z):
  return 1.0 / (1.0 + np.exp(-z))


def test_age_bin_edges():
  ages = np.array([-1, 0, 1, 8, 9, 32, 33, 128, 129, 5000])
  assert P.age_bin(ages).tolist() == [-1, 0, 1, 1, 2, 2, 3, 3, 4, 4]


def test_bce_logits_matches_probabilities():
  rng = np.random.default_rng(0)
  z, y = rng.normal(0, 3, 100), rng.uniform(0, 1, 100)
  np.testing.assert_allclose(P.bce_logits(z, y), P.bce_prob(sigmoid(z), y),
                             rtol=1e-5, atol=1e-6)


def test_pca_whitens_training_rows():
  rng = np.random.default_rng(0)
  x = rng.normal(size=(500, 6)) * np.array([5, 4, 3, 1, 1, 1])
  z = P.pca_apply(P.pca_fit(x, 3), x)
  assert z.shape == (500, 3)
  np.testing.assert_allclose(z.std(0, ddof=1), 1.0, rtol=1e-3)


def test_untrained_probe_is_the_floor():
  rng = np.random.default_rng(0)
  y = rng.uniform(0, 1, (50, 4)).astype(np.float32)
  w = np.ones_like(y)
  floor = P.masked_mean(y, w)
  for hidden in (0, 8):
    probe = P.Probe(3, 4, hidden=hidden, init=floor)
    x = rng.normal(size=(50, 3)).astype(np.float32)
    want = P.bce_prob(floor[None], y).mean()
    assert probe.loss(x, y, w) == pytest.approx(want, rel=1e-5)


@pytest.mark.parametrize('hidden', [0, 5])
def test_gradients_match_finite_differences(hidden):
  rng = np.random.default_rng(1)
  x = rng.normal(size=(20, 4))
  y = rng.uniform(0, 1, (20, 3))
  w = (rng.uniform(size=(20, 3)) > 0.3).astype(np.float64)
  probe = P.Probe(4, 3, hidden=hidden, seed=2)
  probe.params = [rng.normal(0, 0.5, p.shape) for p in probe.params]
  grads = probe._grads(x, y, w)
  for i, p in enumerate(probe.params):
    num = np.zeros_like(p)
    for j in np.ndindex(p.shape):
      old = p[j]
      p[j] = old + 1e-5
      up = probe.loss(x, y, w)
      p[j] = old - 1e-5
      down = probe.loss(x, y, w)
      p[j] = old
      num[j] = (up - down) / 2e-5
    np.testing.assert_allclose(grads[i], num, rtol=1e-4, atol=1e-6)


def synthetic(where, n_eps=12, steps=80, seed=0, long_bin=True):
  """Rows of a fake agent. Outputs 0-3 are in view and depend on u, which h1
  always carries. Outputs 4-11 are long-remembered and depend on s, which is in
  h1 only when where == 'h1'; h2 always carries s."""
  rng = np.random.default_rng(seed)
  n = n_eps * steps
  episodes = np.repeat(np.arange(n_eps), steps)
  u, s = rng.normal(size=(n, 3)), rng.normal(size=(n, 3))
  a, b = rng.normal(0, 4, (3, 4)), rng.normal(0, 4, (3, 8))
  y = sigmoid(np.concatenate([u @ a, s @ b], 1)).astype(np.float32)
  w = (rng.uniform(size=y.shape) > 0.1).astype(np.float32)
  far = rng.integers(3, 5, (n, 8)) if long_bin else np.ones((n, 8), int)
  bins = np.concatenate([np.zeros((n, 4), int), far], 1).astype(np.int8)
  noise = lambda d: rng.normal(size=(n, d))
  if where == 'h1':
    h1 = np.concatenate([3 * u, 3 * s, noise(10)], 1)
  else:
    h1 = np.concatenate([3 * u, noise(13)], 1)
  h2 = np.concatenate([3 * s, noise(13)], 1)
  blocks = dict(h1=h1.astype(np.float32), h2=h2.astype(np.float32))
  return blocks, y, w, bins, episodes


SPECS = {'h1': [('h1', 12)], 'h2': [('h2', 6)], 'h1+h2': [('h1', 6), ('h2', 6)]}
FIT = dict(folds=4, epochs=60, batch=128, lr=1e-2)


def run(where, decoder=False, **kw):
  blocks, y, w, bins, episodes = synthetic(where, **kw)
  res = P.crossval(blocks, SPECS, y, w, bins, episodes,
                   decoder=y if decoder else None, **FIT)
  return P.verdict(P.summarize(res, nboot=500))


def test_memory_only_in_h2_is_yes():
  v, why = run('h2', decoder=True)
  assert v == 'YES', why


def test_memory_already_in_h1_is_no():
  v, why = run('h1')
  assert v == 'NO', why


def test_too_few_long_cells_is_void():
  v, _ = run('h2', long_bin=False)
  assert v == 'VOID'


def test_crossval_counts_every_kept_entry_once():
  blocks, y, w, bins, episodes = synthetic('h2', n_eps=6, steps=20)
  res = P.crossval(blocks, {'h1': [('h1', 4)]}, y, w, bins, episodes,
                   folds=3, epochs=2, batch=64)
  assert res['counts'].sum() == (w > 0).sum()
  assert set(res['names']) == {'floor', 'h1'}
