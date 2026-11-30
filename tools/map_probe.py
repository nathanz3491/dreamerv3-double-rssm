"""Does RSSM-1's state already hold the map that RSSM-2 remembers?

Check 1 of the Telescoper proofs (`docs/proofs-telescoper.md`). If
RSSM-1's state predicts the out-of-view map as well as RSSM-2's state does, a
second world model adds no memory, and level 2 of the stack can be a head on
RSSM-1 instead of a model of its own.

  collect  Play a trained checkpoint on the fixed worlds. At every step record
           RSSM-1's state h1 (deter + flattened stoch: 5120 floats at
           size50m), RSSM-2's state h2 (deter2: 1024 floats), the 9x9
           egocentric crop of the map the agent has seen so far
           (craftax_map.ObservedTargets: the labels RSSM-2 trains on) with how
           many steps ago each cell was last in view, and, for map runs,
           RSSM-2's own decoded map cropped the same way.
  analyze  Fit the same probe on h1, h2 and h1+h2, held out by episode, and
           print the table and the verdict (tools/probe_stats.py).

Box only for `collect` (JAX and a checkpoint). Run each checkpoint with its own
branch's code, through the box's guard for side jobs:

  cd <code dir of the run's branch>
  ~/safe_job.sh -m 16 env PYTHONPATH=. python <family/v-telescoper>/tools/map_probe.py \\
      collect --logdir ~/logdir/v12_nomask --config-from-run \\
      --out ~/probe/v12_nomask.npz
  ~/safe_job.sh -m 16 python <family/v-telescoper>/tools/map_probe.py \\
      analyze ~/probe/v12_nomask.npz
  ~/safe_job.sh -m 16 python <family/v-telescoper>/tools/map_probe.py \\
      analyze ~/probe/v12_nomask.npz --hidden 512      # the A3 check

`analyze` is numpy only and also runs off the box.
"""

import argparse
import json
import pathlib
import sys

import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import probe_stats as P  # noqa: E402

CROP = 9          # the egocentric window the v1.2 actor reads
N_TERRAIN = 13    # craftax_map planes 0-12: water .. path. Mobs move and
                  # plane 15 is recency, so neither is a map to remember.
NEVER = 1 << 30


def collect(known, rest):
  import jax
  import elements
  sys.path.insert(0, '.')                 # the run's own code (cwd)
  import death_eval as DE                 # this branch's tools: config, reseed
  from dreamerv3 import main as dv3main
  from dreamerv3 import craftax_map as M

  argv = rest + [f'--logdir={known.logdir}']
  config = (DE.from_run(known.logdir, argv) if known.config_from_run
            else DE.build(argv))
  agent = dv3main.make_agent(config)
  env = dv3main.make_env(config, 0)
  cp = elements.Checkpoint(elements.Path(known.logdir) / 'ckpt')
  cp.agent = agent
  cp.load(keys=['agent'])

  rows = {k: [] for k in ('h1', 'h2', 'tgt', 'known', 'age', 'pred', 'ep',
                          'step')}
  for ep in range(known.episodes):
    DE.reseed(env, known.seed + ep)
    obs = env.step({'action': np.zeros((), np.int32),
                    'reset': np.ones((), bool)})
    carry = agent.init_policy(batch_size=1)
    observer = M.ObservedTargets()
    last_act, first, level, lastview = 0, True, None, None
    for t in range(known.max_steps):
      batched = {k: np.asarray(v)[None] for k, v in obs.items()
                 if not k.startswith('log/')}
      carry, act, out = agent.policy(carry, batched, mode='probe')
      tg = observer.step(obs['vector'], last_act, first)
      # The observer starts a fresh frame on a new episode or level; the ages
      # live in that frame, so they restart with it.
      if first or observer.level != level:
        lastview = np.full((M.COARSE, M.COARSE), -NEVER, np.int64)
      first, level = False, observer.level
      lastview[M.seen_at(None, observer.pos) > 0.5] = t
      age = (t - lastview).astype(np.float32)
      stack = np.concatenate([tg['map12'][..., :N_TERRAIN],
                              tg['mapknown'][..., None], age[..., None]], -1)
      crop = M.crop_egocentric(stack, int(tg['mappos']), CROP)
      with jax.transfer_guard('allow'):
        dyn, mapc = carry[1], carry[3]
        h1 = np.concatenate([np.asarray(dyn['deter']).astype(np.float32).ravel(),
                             np.asarray(dyn['stoch']).astype(np.float32).ravel()])
        h2 = (np.asarray(mapc['deter2']).astype(np.float32).ravel()
              if mapc and 'deter2' in mapc else None)
        pred = (np.asarray(out['map_pred']).astype(np.float32)[0]
                if 'map_pred' in out else None)
      if h2 is None:
        raise SystemExit('this run has no RSSM-2 state (deter2): nothing to '
                         'compare RSSM-1 against')
      rows['h1'].append(h1.astype(np.float16))
      rows['h2'].append(h2.astype(np.float16))
      rows['tgt'].append(crop[..., :N_TERRAIN].astype(np.float16))
      # Padding outside the level crops to known = 0, so it is never scored.
      rows['known'].append(crop[..., N_TERRAIN] > 0)
      rows['age'].append(np.minimum(crop[..., N_TERRAIN + 1], 32767)
                         .astype(np.int16))
      if pred is not None:
        rows['pred'].append(M.crop_egocentric(
            pred, int(tg['mappos']), CROP)[..., :N_TERRAIN].astype(np.float16))
      rows['ep'].append(ep)
      rows['step'].append(t)
      last_act = int(np.asarray(act['action'])[0])
      obs = env.step({'action': np.int32(last_act),
                      'reset': np.zeros((), bool)})
      if bool(obs['is_last']):
        break
    n_ep = sum(1 for e in rows['ep'] if e == ep)
    print(f'  ep {ep + 1:>3}/{known.episodes}  {n_ep:>5} steps', flush=True)

  data = {k: np.stack(v) for k, v in rows.items() if v}
  data['meta'] = np.array(json.dumps(dict(
      logdir=str(known.logdir), episodes=known.episodes, seed=known.seed,
      max_steps=known.max_steps,
      target=str(config.agent.mapmodel.target))))
  out = pathlib.Path(known.out).expanduser()
  out.parent.mkdir(parents=True, exist_ok=True)
  np.savez_compressed(out, **data)
  print(f'wrote {out}: {len(data["ep"])} steps')


def flatten(data):
  """Per-step arrays -> the (n, m) layout of probe_stats, m = 9 * 9 * 13."""
  n = len(data['ep'])
  y = data['tgt'].astype(np.float32).reshape(n, -1)
  w = np.repeat(data['known'][..., None], N_TERRAIN, -1).reshape(n, -1)
  age = np.repeat(data['age'][..., None], N_TERRAIN, -1).reshape(n, -1)
  bins = np.where(w, P.age_bin(age), -1).astype(np.int8)
  dec = (data['pred'].astype(np.float32).reshape(n, -1)
         if 'pred' in data else None)
  blocks = dict(h1=data['h1'].astype(np.float32),
                h2=data['h2'].astype(np.float32))
  return blocks, y, w.astype(np.float32), bins, data['ep'], dec


def analyze(known):
  path = pathlib.Path(known.data).expanduser()
  with np.load(path) as f:
    data = {k: f[k] for k in f.files}
  meta = json.loads(str(data.pop('meta')))
  blocks, y, w, bins, episodes, dec = flatten(data)
  k = known.k
  specs = {'h1': [('h1', 2 * k)], 'h2': [('h2', k)],
           'h1+h2': [('h1', k), ('h2', k)]}
  print(f'{meta["logdir"]}: {len(episodes)} steps, '
        f'{len(np.unique(episodes))} episodes, RSSM-2 target {meta["target"]}')
  print(f'probe: {"linear" if not known.hidden else f"MLP {known.hidden}"}, '
        f'k = {k}, {known.folds} folds by episode')
  res = P.crossval(blocks, specs, y, w, bins, episodes, folds=known.folds,
                   hidden=known.hidden, epochs=known.epochs, batch=known.batch,
                   lr=known.lr, seed=known.seed, decoder=dec, log=print)
  summary = P.summarize(res, seed=known.seed)
  print('\nmean BCE per (cell, plane) entry, in nats; held-out episodes')
  P.report(summary, res['names'])
  verdict, why = P.verdict(summary)
  print(f'\nVERDICT: {verdict}')
  for line in why:
    print(f'  {line}')
  tag = 'linear' if not known.hidden else f'mlp{known.hidden}'
  out = path.with_name(f'{path.stem}.{tag}.json')
  out.write_text(json.dumps(dict(meta=meta, probe=tag, k=k, verdict=verdict,
                                 why=why, summary=summary, rule=P.RULE),
                            indent=1))
  print(f'wrote {out}')


def main():
  ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
  sub = ap.add_subparsers(dest='cmd', required=True)
  c = sub.add_parser('collect')
  c.add_argument('--logdir', required=True)
  c.add_argument('--out', required=True)
  c.add_argument('--episodes', type=int, default=30)
  c.add_argument('--max-steps', type=int, default=1200)
  c.add_argument('--seed', type=int, default=0,
                 help='episode i is built from seed + i (the scoring worlds)')
  c.add_argument('--config-from-run', action='store_true')
  a = sub.add_parser('analyze')
  a.add_argument('data')
  a.add_argument('--k', type=int, default=256,
                 help='PCA components per block; h1 alone gets 2k')
  a.add_argument('--hidden', type=int, default=0, help='0 = linear probe')
  a.add_argument('--folds', type=int, default=5)
  a.add_argument('--epochs', type=int, default=40)
  a.add_argument('--batch', type=int, default=1024)
  a.add_argument('--lr', type=float, default=1e-3)
  a.add_argument('--seed', type=int, default=0)
  known, rest = ap.parse_known_args()
  if known.cmd == 'collect':
    collect(known, rest)
  else:
    if rest:
      ap.error(f'unknown arguments: {rest}')
    analyze(known)


if __name__ == '__main__':
  main()
