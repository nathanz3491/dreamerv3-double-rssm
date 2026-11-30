"""Probes of map memory, and the paired statistics behind the verdict.

``tools/map_probe.py collect`` records, at every step of a trained agent's
episodes, RSSM-1's state h1, RSSM-2's state h2 and the egocentric map the
agent has seen so far. This module asks how well each state predicts that map,
cell by cell, split by how long ago the cell was last in view:

  floor     the per-output mean of the training rows: knows nothing
  h1        a probe on RSSM-1's state (2k PCA components)
  h2        a probe on RSSM-2's state (k components)
  h1+h2     a probe on both (k + k components: the same width as h1)
  decoder   RSSM-2's own trained map head, where the run has one

The quantity that matters is the paired gap G = loss(h1) - loss(h1+h2) on cells
out of view for 33 steps or more, and R = G / (loss(floor) - loss(h1+h2)), the
share of the pair's map knowledge that RSSM-1 alone lacks. The decision rule
is fixed in advance in docs/proofs-telescoper.md (§4).

Pure numpy: no JAX, no agent, so tools/test_probe_stats.py runs without a GPU.
"""

import numpy as np

# Steps since a cell was last in view. Bin 0 is the sanity check (the cell is in
# view now); 33+ is past RSSM-1's 64-step training window by half, which is where
# a slow model is supposed to earn its place.
AGE_BINS = ((0, 0), (1, 8), (9, 32), (33, 128), (129, None))
BIN_NAMES = ('in view', '1-8', '9-32', '33-128', '129+')
LONG = (3, 4)
LONG_NAME = 'age 33+'

EPS = 1e-6


def age_bin(age):
  """Integer ages -> bin index into AGE_BINS; -1 for negative ages."""
  age = np.asarray(age)
  out = np.full(age.shape, -1, np.int8)
  for i, (lo, hi) in enumerate(AGE_BINS):
    m = (age >= lo) if hi is None else ((age >= lo) & (age <= hi))
    out[m] = i
  return out


def bce_logits(z, y):
  """Elementwise binary cross-entropy of logits z against soft targets y."""
  return np.maximum(z, 0) - z * y + np.log1p(np.exp(-np.abs(z)))


def bce_prob(p, y):
  """Elementwise binary cross-entropy of probabilities p against soft targets."""
  p = np.clip(p, EPS, 1.0 - EPS)
  return -(y * np.log(p) + (1.0 - y) * np.log(1.0 - p))


def masked_mean(y, w):
  """Per-output mean of y over the rows w keeps; the overall mean where none."""
  w = np.asarray(w, np.float64)
  tot = w.sum(0)
  overall = (y * w).sum() / max(w.sum(), 1.0)
  mean = np.where(tot > 0, (y * w).sum(0) / np.maximum(tot, 1.0), overall)
  return np.clip(mean, EPS, 1.0 - EPS).astype(np.float32)


def pca_fit(x, k):
  """Top-k principal components of x's rows, for whitening.

  Returns (mean, components (k, d), scale (k,)). Fitted on the training rows
  only, so the test rows never shape the features they are scored with.
  """
  x = np.asarray(x, np.float32)
  mu = x.mean(0)
  xc = x - mu
  k = int(min(k, xc.shape[0] - 1, xc.shape[1]))
  cov = (xc.T @ xc).astype(np.float64) / max(len(xc) - 1, 1)
  val, vec = np.linalg.eigh(cov)                    # ascending
  val, vec = val[::-1][:k], vec[:, ::-1][:, :k]
  scale = np.sqrt(np.maximum(val, 1e-12))
  return mu, vec.T.astype(np.float32), np.maximum(scale, 1e-6).astype(np.float32)


def pca_apply(params, x):
  mu, comps, scale = params
  return ((np.asarray(x, np.float32) - mu) @ comps.T) / scale


class Probe:
  """Masked soft-target logistic probe, x (n, d) -> logits (n, m).

  hidden=0 is linear; hidden>0 adds one ReLU layer. The output bias starts at
  the logit of the floor, so the untrained probe IS the floor and training can
  only move it by what the features carry. Minibatch Adam, with the weights of
  the epoch that did best on held-out validation episodes kept.
  """

  def __init__(self, d, m, hidden=0, lr=1e-3, l2=0.0, seed=0, init=None):
    rng = np.random.default_rng(seed)
    b_out = np.zeros(m, np.float32)
    if init is not None:
      p = np.clip(np.asarray(init, np.float32), EPS, 1 - EPS)
      b_out = np.log(p / (1 - p)).astype(np.float32)
    if hidden:
      self.params = [
          (rng.standard_normal((d, hidden)) * np.sqrt(2.0 / d)).astype(np.float32),
          np.zeros(hidden, np.float32),
          np.zeros((hidden, m), np.float32),
          b_out]
    else:
      self.params = [np.zeros((d, m), np.float32), b_out]
    self.hidden, self.lr, self.l2 = hidden, lr, l2
    self._m = [np.zeros_like(p) for p in self.params]
    self._v = [np.zeros_like(p) for p in self.params]
    self._t = 0

  def logits(self, x):
    if self.hidden:
      w1, b1, w2, b2 = self.params
      return np.maximum(x @ w1 + b1, 0) @ w2 + b2
    w, b = self.params
    return x @ w + b

  def loss(self, x, y, w):
    """Mean BCE over the entries w keeps."""
    return float((bce_logits(self.logits(x), y) * w).sum() / max(w.sum(), 1.0))

  def _grads(self, x, y, w):
    n = max(float(w.sum()), 1.0)
    if self.hidden:
      w1, b1, w2, b2 = self.params
      a = x @ w1 + b1
      r = np.maximum(a, 0)
      z = r @ w2 + b2
      g = (1.0 / (1.0 + np.exp(-z)) - y) * w / n
      da = (g @ w2.T) * (a > 0)
      return [x.T @ da + self.l2 * w1, da.sum(0),
              r.T @ g + self.l2 * w2, g.sum(0)]
    wt, b = self.params
    z = x @ wt + b
    g = (1.0 / (1.0 + np.exp(-z)) - y) * w / n
    return [x.T @ g + self.l2 * wt, g.sum(0)]

  def _adam(self, grads, b1=0.9, b2=0.999):
    self._t += 1
    for i, g in enumerate(grads):
      self._m[i] = b1 * self._m[i] + (1 - b1) * g
      self._v[i] = b2 * self._v[i] + (1 - b2) * g * g
      mh = self._m[i] / (1 - b1 ** self._t)
      vh = self._v[i] / (1 - b2 ** self._t)
      self.params[i] = (self.params[i] - self.lr * mh / (np.sqrt(vh) + 1e-8)
                        ).astype(np.float32)

  def fit(self, x, y, w, xv, yv, wv, epochs=40, batch=1024, seed=0):
    rng = np.random.default_rng(seed)
    best, best_params = self.loss(xv, yv, wv), [p.copy() for p in self.params]
    for _ in range(epochs):
      order = rng.permutation(len(x))
      for i in range(0, len(x), batch):
        j = order[i:i + batch]
        self._adam(self._grads(x[j], y[j], w[j]))
      val = self.loss(xv, yv, wv)
      if val < best:
        best, best_params = val, [p.copy() for p in self.params]
    self.params = best_params
    return best


def crossval(blocks, specs, y, w, bins, episodes, *, folds=5, hidden=0,
             epochs=40, batch=1024, lr=1e-3, l2=0.0, seed=0, decoder=None,
             log=None):
  """Held-out losses per episode and age bin, for every feature set.

  blocks:   name -> (n, d) features, e.g. {'h1': ..., 'h2': ...}
  specs:    feature-set name -> [(block, k), ...]; each block is reduced to k
            PCA components fitted on the training rows, then concatenated
  y, w:     (n, m) soft targets and 0/1 weights (1 = the cell is known)
  bins:     (n, m) age bin of each entry (age_bin)
  episodes: (n,) episode id of each row. Folds split by episode, never inside
            one, so a test world is never seen in training.
  decoder:  optional (n, m) probabilities from the run's own trained map head

  Returns sums[name] and counts, both (E, B): loss summed over the test entries
  of episode e in bin b, and the number of those entries.
  """
  y = np.asarray(y, np.float32)
  w = np.asarray(w, np.float32)
  episodes = np.asarray(episodes)
  eps = np.unique(episodes)
  E, B = len(eps), len(AGE_BINS)
  if not 2 <= folds <= E:
    raise ValueError(f'need 2 <= folds <= episodes, got {folds} and {E}')
  order = np.random.default_rng(seed).permutation(eps)
  fold_of = {int(e): i % folds for i, e in enumerate(order)}
  efold = np.array([fold_of[int(e)] for e in episodes])
  eidx = np.searchsorted(eps, episodes)
  names = ['floor', *specs] + (['decoder'] if decoder is not None else [])
  sums = {n: np.zeros((E, B)) for n in names}
  counts = np.zeros((E, B))

  for f in range(folds):
    test = efold == f
    train_eps = [int(e) for e in order if fold_of[int(e)] != f]
    val_eps = train_eps[:max(1, len(train_eps) // 8)]
    val = ~test & np.isin(episodes, val_eps)
    fit = ~test & ~val
    floor = masked_mean(y[fit], w[fit])
    losses = {'floor': bce_prob(floor[None], y[test])}
    for name, spec in specs.items():
      parts = {'fit': [], 'val': [], 'test': []}
      for block, k in spec:
        params = pca_fit(blocks[block][fit], k)
        for part, rows in (('fit', fit), ('val', val), ('test', test)):
          parts[part].append(pca_apply(params, blocks[block][rows]))
      xf, xv, xt = (np.concatenate(parts[p], 1) for p in ('fit', 'val', 'test'))
      probe = Probe(xf.shape[1], y.shape[1], hidden, lr, l2, seed + f, floor)
      best = probe.fit(xf, y[fit], w[fit], xv, y[val], w[val], epochs, batch,
                       seed + f)
      losses[name] = bce_logits(probe.logits(xt), y[test])
      if log:
        log(f'  fold {f + 1}/{folds}  {name:<8} val loss {best:.4f}')
    if decoder is not None:
      losses['decoder'] = bce_prob(np.asarray(decoder, np.float32)[test],
                                   y[test])
    keep, bt, et = w[test] > 0, bins[test], eidx[test]
    for b in range(B):
      m = keep & (bt == b)
      counts[:, b] += np.bincount(et, weights=m.sum(1), minlength=E)
      for name in names:
        s = (losses[name] * m).sum(1)
        sums[name][:, b] += np.bincount(et, weights=s, minlength=E)
  return dict(names=names, sums=sums, counts=counts, episodes=eps)


def summarize(res, base='h1', joint='h1+h2', nboot=2000, seed=0):
  """Per bin and for the pooled long-memory group: mean per-entry loss of each
  feature set (mean over episodes), the paired gap G = base - joint and the
  ratio R = G / (floor - joint), each with a 95% bootstrap CI over episodes."""
  groups = [(name, (b,)) for b, name in enumerate(BIN_NAMES)]
  groups.append((LONG_NAME, LONG))
  rng = np.random.default_rng(seed)
  out = {}
  for gname, bs in groups:
    cnt = res['counts'][:, list(bs)].sum(1)
    ok = cnt > 0
    n = int(ok.sum())
    row = dict(episodes=n, entries=int(cnt.sum()))
    if n == 0:
      out[gname] = row
      continue
    per = {name: res['sums'][name][:, list(bs)].sum(1)[ok] / cnt[ok]
           for name in res['names']}
    row['loss'] = {name: float(v.mean()) for name, v in per.items()}
    idx = rng.integers(0, n, (nboot, n))          # bootstrap over episodes
    if base in per and joint in per:
      gap = per[base] - per[joint]
      head = per['floor'] - per[joint]
      g_b = gap[idx].mean(1)
      r_b = g_b / np.maximum(head[idx].mean(1), 1e-9)
      row['G'] = float(gap.mean())
      row['G_ci'] = tuple(float(q) for q in np.percentile(g_b, [2.5, 97.5]))
      row['R'] = float(gap.mean() / max(head.mean(), 1e-9))
      row['R_ci'] = tuple(float(q) for q in np.percentile(r_b, [2.5, 97.5]))
    for name in per:
      if name != 'floor':
        d = per['floor'] - per[name]
        row.setdefault('beats_floor_ci', {})[name] = tuple(
            float(q) for q in np.percentile(d[idx].mean(1), [2.5, 97.5]))
    out[gname] = row
  return out


# The rule, fixed before any data is seen (docs/proofs-telescoper.md §4).
RULE = dict(min_episodes=10, s1_share=0.25, s2_eta=0.5, yes_r=0.25, no_r=0.10)


def verdict(summary, rule=RULE):
  """YES / NO / INCONCLUSIVE, or VOID when a sanity gate fails. Returns
  (verdict, reasons)."""
  why = []
  view, long = summary.get(BIN_NAMES[0], {}), summary.get(LONG_NAME, {})
  if long.get('episodes', 0) < rule['min_episodes']:
    return 'VOID', [f'only {long.get("episodes", 0)} episodes have cells '
                    f'out of view for 33+ steps (need {rule["min_episodes"]})']
  # S1: the probe reads what is in view from h1. If it cannot, it is too weak
  # to say anything about memory.
  lv = view.get('loss', {})
  share = (lv['floor'] - lv['h1']) / max(lv['floor'], 1e-9) if lv else 0.0
  if share < rule['s1_share']:
    return 'VOID', [f'S1 failed: in view, h1 removes {share:.0%} of the floor '
                    f'(need {rule["s1_share"]:.0%}); use a stronger probe']
  why.append(f'S1 ok: in view, h1 removes {share:.0%} of the floor')
  # S2: where the run has a trained map head, a probe on h2 must recover a fair
  # share of what that head knows at long ages, or the probe is too weak.
  ll = long['loss']
  if 'decoder' in ll:
    eta = (ll['floor'] - ll['h2']) / max(ll['floor'] - ll['decoder'], 1e-9)
    if eta < rule['s2_eta']:
      return 'VOID', why + [f'S2 failed: the h2 probe recovers {eta:.0%} of '
                            f'the trained head (need {rule["s2_eta"]:.0%}); '
                            'use a stronger probe']
    why.append(f'S2 ok: the h2 probe recovers {eta:.0%} of the trained head')
  g_lo = long['G_ci'][0]
  r, r_hi = long['R'], long['R_ci'][1]
  why.append(f'age 33+: G = {long["G"]:.4f} (95% CI {g_lo:.4f} .. '
             f'{long["G_ci"][1]:.4f}), R = {r:.2f} (CI up to {r_hi:.2f})')
  if g_lo > 0 and r >= rule['yes_r']:
    return 'YES', why + ['RSSM-2 holds map memory that RSSM-1 lacks']
  if r_hi < rule['no_r']:
    return 'NO', why + ['RSSM-1 already holds what RSSM-2 remembers']
  return 'INCONCLUSIVE', why


def report(summary, names, log=print):
  """The table: mean per-entry BCE (nats) per bin, then G and R."""
  log(f'{"cells":<10}{"eps":>5}{"entries":>9}' +
      ''.join(f'{n:>10}' for n in names) + f'{"G":>9}{"R":>7}')
  for gname, row in summary.items():
    if 'loss' not in row:
      log(f'{gname:<10}{row["episodes"]:>5}{row["entries"]:>9}  (none)')
      continue
    cells = ''.join(f'{row["loss"].get(n, float("nan")):>10.4f}' for n in names)
    g = f'{row["G"]:>9.4f}{row["R"]:>7.2f}' if 'G' in row else ''
    log(f'{gname:<10}{row["episodes"]:>5}{row["entries"]:>9}{cells}{g}')
