"""Is the Telescoper's manager a weak chooser, or is there little to choose?
(docs/design-known-goals.md §7; CPU only, no agent training.)

Part 1, real picks. In a learned-code run's real play (replay: goal2, gphase2,
the observation vector, reward), does what the manager picks change what
happens next? Per manager decision: the state (8 yes/no facts: thirsty,
hungry, tired, has wood, next to a table, water within 2 tiles, a tree
within 2, a cow in view), the code picked, which of the 16 known events
(dreamerv3/craftax_known.py) happen in the next 16 steps, and the discounted
game return still to come in the life, in spreads of the game return (the
unit of the manager's values). Within each state, how much do the event
rates and the return differ between codes, beyond what shuffling the codes
gives? That is the value spread a perfect critic could show the manager,
against the 0.004 its critic shows.

Part 2, the manager's learning rule on 16 known options. A small bandit
built from real play: the context is a logged state; the manager picks one
of the 16 known options; the outcome is a real return drawn from the same
state, from a step where that option happened (the worker succeeded) or
from one where it did not. Two workers: obedient (a picked option that
happens in this state at all is carried out 60% of the time) and ignoring
(a pick changes nothing: options happen at their logged rates, which is
what the gated worker's 3x drop in goal-following points to). The learner
is the manager's own: a critic Q(state, option) fitted to the outcomes of
the manager's picks, and a softmax picker following the exact gradient
sum_c pi(c) (Q(c) - mean) plus entropy 1e-3. Two state inputs: 26 compact
numbers, or the whole observation vector projected to 512 numbers (a goal
one-hot next to a wide state, as in the real critic). A last run trains the
picker on the true values, to separate the critic from the picker.

Usage, on the box as a side job:
  ~/safe_job.sh -m 12 env JAX_PLATFORMS=cpu ~/envs/dv3b/bin/python \
      tools/manager_offline.py --part 1 --runs tele_L2_gated tele_L2
  ~/safe_job.sh -m 12 env JAX_PLATFORMS=cpu ~/envs/dv3b/bin/python \
      tools/manager_offline.py --part 2 --runs tele_L2_gated
"""
import argparse
import pathlib
import sys
import time

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from dreamerv3 import craftax_known as K  # noqa: E402
from dreamerv3 import craftax_map as M  # noqa: E402
from dreamerv3 import craftax_potential as P  # noqa: E402
import known_effects as E  # noqa: E402

HOLD = 16
FACTS = ('thirsty', 'hungry', 'tired', 'has wood', 'by a table',
         'water near', 'tree near', 'cow in view')
EVENTS = ('wood', 'sapling', 'plant', 'drink', 'eat', 'sleep', 'table')
WATER = (P.WATER,)
TREE = (5, 28, 29)
RNG = np.random.default_rng(0)


def context(vec, known):
  """The 8 yes/no facts of one step, and its compact state (26 numbers)."""
  view = M.decode_view(vec)
  blocks = view['blocks']
  cy, cx = M.OBS_H // 2, M.OBS_W // 2
  near = blocks[cy - 2:cy + 3, cx - 2:cx + 3]
  f = dict(zip(K.NAMES, known))
  facts = np.array([
      f['drink'] <= 4, f['eat'] <= 4, f['sleep'] <= 4, f['wood'] >= 1,
      f['table'] > 0.5, np.isin(near, WATER).any(), np.isin(near, TREE).any(),
      bool(view['passive'].any())], np.float32)
  s = vec[-51:]
  extra = np.array([s[22] * 10, float(s[44] > 0.5)], np.float32)  # health, asleep
  return facts, np.concatenate([known, facts, extra])


def load(run, chunks, project=0):
  run = pathlib.Path.home() / 'logdir' / run
  files = sorted((run / 'replay').glob('*.npz'))[-chunks:]
  proj = (RNG.normal(size=(M.OBS_LEN, project)).astype(np.float32)
          / np.sqrt(M.OBS_LEN)) if project else None
  out = {k: [] for k in ('known', 'facts', 'state', 'z', 'reward', 'is_first',
                         'goal2', 'gphase2')}
  for f in files:
    with np.load(f) as d:
      vec = d['vector']
      known = np.stack([K.features(v) for v in vec])
      fs = [context(v, k) for v, k in zip(vec, known)]
      out['known'].append(known)
      out['facts'].append(np.stack([x[0] for x in fs]))
      out['state'].append(np.stack([x[1] for x in fs]))
      if proj is not None:
        out['z'].append(vec.astype(np.float32) @ proj)
      out['reward'].append(d['reward'])
      out['is_first'].append(d['is_first'].astype(bool))
      for k in ('goal2', 'gphase2'):
        if k in d.files:
          out[k].append(d[k])
  out = {k: np.concatenate(v) for k, v in out.items() if v}
  G, L, life, whole = E.to_go(out['reward'].astype(np.float64), out['is_first'])
  out.update(G=G, L=L, life=life, whole=whole)
  starts = np.arange(len(G) - HOLD)
  best = np.full((len(starts), K.N), -np.inf, np.float32)
  for d in range(1, HOLD + 1):
    best = np.maximum(best, out['known'][starts + d])
  ev = np.zeros((len(G), K.N), bool)
  ev[starts] = best - out['known'][starts] >= 1 - 1e-3
  same = np.zeros(len(G), bool)
  same[starts] = life[starts + HOLD] == life[starts]
  out['event'], out['ok'] = ev, whole & same
  out['bucket'] = (out['facts'] @ (2 ** np.arange(len(FACTS)))).astype(int)
  out['scale'] = E.rscale(run)
  return out, len(files)


def spread_by_code(x, bucket, code, minn=30):
  """Mean over states of the std across codes of mean(x | state, code)."""
  num, den = 0.0, 0
  for b in np.unique(bucket):
    m = bucket == b
    cs, n = np.unique(code[m], return_counts=True)
    cs = cs[n >= minn]
    if len(cs) < 2:
      continue
    means = [x[m & (code == c)].mean() for c in cs]
    w = np.isin(code[m], cs).sum()
    num += w * np.std(means)
    den += w
  return num / max(den, 1)


def part1(run, chunks):
  d, nf = load(run, chunks)
  dec = np.flatnonzero(d['gphase2'] == 0)
  dec = dec[d['ok'][dec]]
  code, b = d['goal2'][dec], d['bucket'][dec]
  G = d['G'][dec] / d['scale']
  print(f'\n==== {run}: {nf} chunks, {len(dec)} manager picks in {len(np.unique(b))} '
        f'states; game return spread {d["scale"]:.2f}')

  def corrected(x):
    obs = spread_by_code(x, b, code)
    # Chance level: the codes shuffled within each state, 5 times.
    nulls = []
    for _ in range(5):
      c2 = code.copy()
      for s in np.unique(b):
        m = np.flatnonzero(b == s)
        c2[m] = RNG.permutation(c2[m])
      nulls.append(spread_by_code(x, b, c2))
    null = np.mean(nulls)
    return obs, null, np.sqrt(max(obs ** 2 - null ** 2, 0.0))

  o, n, s = corrected(G)
  print(f'  return still to come, std across codes within a state: {o:.4f} spreads '
        f'(shuffled codes {n:.4f}; beyond chance {s:.4f})')
  print('  known events in the 16 steps after a pick, rate by code within a state:')
  for name in EVENTS:
    k = K.NAMES.index(name)
    x = d['event'][dec, k].astype(np.float64)
    o, n, s = corrected(x)
    print(f'    {name:8s} overall {100 * x.mean():5.1f}%   std across codes '
          f'{100 * o:5.2f} pts (shuffled {100 * n:5.2f}; beyond chance {100 * s:5.2f})')


def part2(run, chunks, steps, every):
  import jax
  import jax.numpy as jnp
  import optax
  d, nf = load(run, chunks, project=512)
  idx = np.flatnonzero(d['ok'])[::every]
  b, H, G = d['bucket'][idx], d['event'][idx], d['G'][idx] / d['scale']
  nb = 2 ** len(FACTS)
  # Per state and option: how often it happens, and the returns with and without.
  yes_n = np.zeros((nb, K.N))
  yes_m = np.zeros((nb, K.N))
  no_m = np.zeros((nb, K.N))
  for s in np.unique(b):
    m = b == s
    for c in range(K.N):
      y = m & H[:, c]
      yes_n[s, c] = y.sum()
      yes_m[s, c] = G[y].mean() if y.any() else 0.0
      no_m[s, c] = G[m & ~H[:, c]].mean() if (m & ~H[:, c]).any() else G[m].mean()
  bn = np.bincount(b, minlength=nb)
  rate = yes_n / np.maximum(bn[:, None], 1)
  can = yes_n >= 20
  workers = {'obedient': np.where(can, 0.6, rate), 'ignoring': rate}

  # Sampling tables: per (state, option), the steps where it did / did not happen.
  def table(mask_fn):
    order, offs, cnts = [], np.zeros((nb, K.N), int), np.zeros((nb, K.N), int)
    for s in range(nb):
      ms = np.flatnonzero(b == s)
      for c in range(K.N):
        sel = ms[mask_fn(ms, c)]
        offs[s, c], cnts[s, c] = len(order), len(sel)
        order.extend(sel.tolist())
    return np.array(order), offs, cnts
  yes_t = table(lambda ms, c: H[ms, c])
  no_t = table(lambda ms, c: ~H[ms, c])

  def draw(tab, s, c):
    order, offs, cnts = tab
    n = cnts[s, c]
    pick = offs[s, c] + (RNG.random(len(s)) * np.maximum(n, 1)).astype(int)
    return np.where(n > 0, G[order[np.minimum(pick, len(order) - 1)]], np.nan)

  xs = {'compact': d['state'][idx], 'wide': d['z'][idx]}
  for k in xs:
    x = xs[k]
    xs[k] = ((x - x.mean(0)) / (x.std(0) + 1e-6)).astype(np.float32)
  n = len(idx)
  test = RNG.random(n) < 0.2
  tr, te = np.flatnonzero(~test), np.flatnonzero(test)
  print(f'\n==== part 2 on {run}: {nf} chunks, {n} states (every {every} steps; '
        f'{len(te)} held out), game return spread {d["scale"]:.2f}')
  print('  options that happen at all (20+ times) in a state, share of states: ' +
        ', '.join(f'{K.NAMES[c]} {100 * can[b, c].mean():.0f}%' for c in range(K.N)
                  if can[b, c].mean() > 0))

  def mlp(sizes):
    def init(key):
      ps = []
      for i, o in zip(sizes[:-1], sizes[1:]):
        key, k1 = jax.random.split(key)
        ps.append((jax.random.normal(k1, (i, o)) / np.sqrt(i), jnp.zeros(o)))
      return ps
    def apply(ps, x):
      for j, (w, bias) in enumerate(ps):
        x = x @ w + bias
        if j < len(ps) - 1:
          x = jax.nn.silu(x)
      return x
    return init, apply

  def run_condition(worker, xname, oracle=False):
    s_succ = workers[worker]
    qtrue = s_succ * yes_m + (1 - s_succ) * no_m               # (nb, 16)
    X = xs[xname]
    dim = X.shape[1]
    cinit, capply = mlp([dim + K.N, 256, 256, 1])
    pinit, papply = mlp([dim, 256, 256, K.N])
    params = {'q': cinit(jax.random.PRNGKey(1)), 'p': pinit(jax.random.PRNGKey(2))}
    opt = optax.adam(3e-4)
    state = opt.init(params)
    eye = jnp.eye(K.N)

    def qall(qp, x):
      xx = jnp.repeat(x[:, None], K.N, 1)
      inp = jnp.concatenate([xx, jnp.broadcast_to(eye, (len(x), K.N, K.N))], -1)
      return capply(qp, inp)[..., 0]

    def loss(params, x, c, y, qt):
      q = qall(params['q'], x)
      lq = ((jnp.take_along_axis(q, c[:, None], 1)[:, 0] - y) ** 2).mean()
      logits = papply(params['p'], x)
      pi = jax.nn.softmax(logits)
      qq = qt if oracle else q
      # As telescoper.py: the whole advantage, baseline included, is held
      # fixed. With the baseline inside the gradient, sum_c pi(c) A(c) is
      # zero for every pi and the picker never moves.
      adv = jax.lax.stop_gradient(qq - (pi * qq).sum(-1, keepdims=True))
      ent = -(pi * jax.nn.log_softmax(logits)).sum(-1)
      lp = -((pi * adv).sum(-1) + 1e-3 * ent).mean()
      return lq + lp

    @jax.jit
    def update(params, state, x, c, y, qt):
      g = jax.grad(loss)(params, x, c, y, qt)
      up, state = opt.update(g, state)
      return optax.apply_updates(params, up), state

    @jax.jit
    def act(params, x, key):
      return jax.random.categorical(key, papply(params['p'], x))

    key = jax.random.PRNGKey(3)
    for step in range(steps):
      bi = tr[RNG.integers(0, len(tr), 512)]
      key, k1 = jax.random.split(key)
      c = np.asarray(act(params, X[bi], k1))
      ok = RNG.random(len(bi)) < s_succ[b[bi], c]
      y = np.where(ok, draw(yes_t, b[bi], c), draw(no_t, b[bi], c))
      y = np.where(np.isnan(y), G[bi], y)
      params, state = update(params, state, X[bi], c, y.astype(np.float32),
                             qtrue[b[bi]].astype(np.float32))
    # Held-out read.
    q = np.asarray(qall(params['q'], X[te]))
    pi = np.asarray(jax.nn.softmax(papply(params['p'], X[te])))
    qt = qtrue[b[te]]
    regret = (qt.max(1) - (pi * qt).sum(1)).mean()
    rnd = (qt.max(1) - qt.mean(1)).mean()
    unreach = (pi * (s_succ[b[te]] < 0.01)).sum(1).mean()
    corr = np.corrcoef(q.ravel(), qt.ravel())[0, 1]
    need = []
    for name, fact in (('drink', 0), ('eat', 1), ('sleep', 2)):
      c = K.NAMES.index(name)
      low = d['facts'][idx][te][:, fact] > 0.5
      if low.any() and (~low).any():
        need.append(f'{name} x{pi[low, c].mean() / max(pi[~low, c].mean(), 1e-9):.1f}')
    top = np.argsort(-pi.mean(0))[:4]
    tag = f'{worker:8s} {xname:7s}' + (' picker on TRUE values' if oracle else '')
    print(f'  {tag:44s} true spread {qt.std(1).mean():.4f}  learned spread '
          f'{q.std(1).mean():.4f}  corr {corr:+.2f}  regret {regret:.4f} '
          f'(random {rnd:.4f})  unreachable picks {100 * unreach:4.1f}%  '
          f'need {" ".join(need)}  top: '
          + ', '.join(f'{K.NAMES[c]} {100 * pi.mean(0)[c]:.0f}%' for c in top))

  t0 = time.time()
  for worker in ('obedient', 'ignoring'):
    for xname in ('compact', 'wide'):
      run_condition(worker, xname)
  run_condition('obedient', 'wide', oracle=True)
  print(f'  ({time.time() - t0:.0f} s)')


def main():
  p = argparse.ArgumentParser()
  p.add_argument('--part', type=int, choices=(1, 2), required=True)
  p.add_argument('--runs', nargs='+', default=['tele_L2_gated'])
  p.add_argument('--chunks', type=int, default=150)
  p.add_argument('--steps', type=int, default=15000)
  p.add_argument('--every', type=int, default=4)
  args = p.parse_args()
  for run in args.runs:
    if args.part == 1:
      part1(run, args.chunks)
    else:
      part2(run, args.chunks, args.steps, args.every)


if __name__ == '__main__':
  main()
