"""The numpy half of tools/map_probe.py: flatten and analyze on a fake run.

  python -m pytest tools/test_map_probe.py
"""

import json
import pathlib
import sys
import types

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
import map_probe  # noqa: E402


def fake_run(path, n_eps=12, steps=30, seed=0):
  rng = np.random.default_rng(seed)
  n = n_eps * steps
  s = rng.normal(size=(n, 3))
  tgt = 1 / (1 + np.exp(-(s @ rng.normal(0, 3, (3, 9 * 9 * 13)))))
  np.savez_compressed(
      path,
      h1=rng.normal(size=(n, 16)).astype(np.float16),
      h2=np.concatenate([3 * s, rng.normal(size=(n, 13))], 1).astype(np.float16),
      tgt=tgt.reshape(n, 9, 9, 13).astype(np.float16),
      known=rng.uniform(size=(n, 9, 9)) > 0.3,
      age=rng.integers(0, 300, (n, 9, 9)).astype(np.int16),
      ep=np.repeat(np.arange(n_eps), steps),
      step=np.tile(np.arange(steps), n_eps),
      meta=np.array(json.dumps(dict(logdir='fake', target='memory'))))


def test_flatten_layout(tmp_path):
  fake_run(tmp_path / 'run.npz')
  with np.load(tmp_path / 'run.npz') as f:
    data = {k: f[k] for k in f.files if k != 'meta'}
  blocks, y, w, bins, episodes, dec = map_probe.flatten(data)
  n = len(episodes)
  assert y.shape == w.shape == bins.shape == (n, 9 * 9 * 13)
  assert dec is None
  # Planes are innermost: one cell's 13 entries share its weight and age bin.
  cell = w.reshape(n, 81, 13)
  assert (cell == cell[..., :1]).all()
  assert ((bins == -1) == (w == 0)).all()
  np.testing.assert_allclose(y[3, 13:26], data['tgt'][3, 0, 1].astype(np.float32))


def test_analyze_writes_a_verdict(tmp_path):
  fake_run(tmp_path / 'run.npz')
  args = types.SimpleNamespace(data=str(tmp_path / 'run.npz'), k=4, hidden=0,
                               folds=3, epochs=3, batch=128, lr=1e-2, seed=0)
  map_probe.analyze(args)
  out = json.loads((tmp_path / 'run.linear.json').read_text())
  assert out['verdict'] in ('YES', 'NO', 'INCONCLUSIVE', 'VOID')
  assert out['probe'] == 'linear'
