# DreamerV3 on Craftax: the affordance agent (`family/afford`)

**This branch is `family/market` at `dbfd46f` plus the affordance model**
(`dreamerv3/afford.py`, `--agent.afford.enabled True`, off by default): an
ensemble that learns from the agent's own observations which actions would
change anything, as an honest replacement for the rule mask. Design, arms and
checks before a run: [docs/design-afford.md](docs/design-afford.md). It has not
been trained or scored. The rest of this README describes the market base.

# The market agent (`family/market`)

**Status: `market12` (6.28 on 60 worlds) is the best honest run so far,
level with v1.2; `market12_full`, the first moving-price run, is training
(see Results).** Every part of the design is built: the survival goals
(`env.craftax.goals_survival`), the slope quota (`env.craftax.quota.enabled`,
v1 `mode window` or v2 `mode log`), the Q-heads at a fixed price
(`agent.market.enabled`) and the moving price (`agent.market.shift`). So is
`market12` (v1.2's tech-tree potential, `env.craftax.survival potential`; see
below). Every new part is behind a flag that defaults off, so with the
defaults the code is `family/next`'s agent. The design is
[docs/design-market.md](docs/design-market.md); its table says which parts are
built. The base, `next_nomask`, is the honest next agent from `family/next`. For
the plain baseline and the index of every family, see `main`.

## What it is

The agent trades two goods, **score** (achievements) and **survival**, in one
market:

- **The price.** A small network reads how the world just changed and shifts
  the market's supply and demand curves. That moves the price P\*, how much
  survival one unit of score is worth.
- **Who uses it.** The critic, the actor and the manager all value things at
  P\*, through per-action Q-heads for score and for life.
- **The floor.** A quota keeps the agent pursuing score. v1 (`mode window`):
  at least one achievement per window. v2 (`mode log`): at least a logarithmic
  floor fitted to the agent's own recent lives (design §4).
- **The manager's goals** get v1.3's survival goals (DRINK, EAT) beside the 13
  named goals, so that it can act on a high price for survival.

The game's rule mask stays off; it counts as cheating. Full design, the
decisions behind it and the open questions:
[docs/design-market.md](docs/design-market.md).

## Base agent

The code here is `family/next`'s (merged up to `f89e4d9`). Its docs describe the base:
[docs/design-manager.md](docs/design-manager.md),
[docs/design-v2.md](docs/design-v2.md) and
[docs/taste-on-manager.md](docs/taste-on-manager.md). The base run,
`next_nomask`:

```bash
python dreamerv3/main.py --logdir ~/logdir/next_nomask \
  --configs craftax size50m --env.craftax.survival none \
  --env.craftax.valid_obs True --env.craftax.goals_obs True \
  --agent.mapmodel.enabled True --agent.mapmodel.to_actor True \
  --agent.mapmodel.target memory --agent.valid.mask False \
  --agent.manager.enabled True --agent.manager.critic shared \
  --agent.manager.hold 32 --agent.manager.goals named \
  --agent.curiosity.enabled True \
  --agent.taste.enabled True --agent.taste.target manager \
  --agent.taste.center True --agent.taste.pos 1.43 --agent.taste.neg 1.43 \
  --agent.taste.lam_mgr 0.0
```

Taste at `lam_mgr 0.0` adds exactly zero. Its runs and results live on
`family/next`.

## The ablation grid

Each adds to `next_nomask`'s flags (below as `$NEXT`) the survival goals and
one or more layers of the market. The rule mask stays off. The layers are
cumulative (quota only, then Q-heads at a fixed price, then a moving price).
Each layer runs on both quotas, v1 and v2, which gives six runs, one each,
about 17.5 h apiece:

```bash
NEXT="--configs craftax size50m --env.craftax.survival none   --env.craftax.valid_obs True --env.craftax.goals_obs True   --agent.mapmodel.enabled True --agent.mapmodel.to_actor True   --agent.mapmodel.target memory --agent.valid.mask False   --agent.manager.enabled True --agent.manager.critic shared   --agent.manager.hold 32 --agent.manager.goals named   --agent.curiosity.enabled True   --agent.taste.enabled True --agent.taste.target manager   --agent.taste.center True --agent.taste.pos 1.43 --agent.taste.neg 1.43   --agent.taste.lam_mgr 0.0 --env.craftax.goals_survival True"

# 1. Quota only: does the floor alone help or hurt?
python dreamerv3/main.py --logdir ~/logdir/market_quota $NEXT   --env.craftax.quota.enabled True

# 1b. The same on quota v2, the logarithmic floor (market_quota's flags + mode log)
python dreamerv3/main.py --logdir ~/logdir/market_quota2 $NEXT   --env.craftax.quota.enabled True --env.craftax.quota.mode log

# 2. Quota + Q-heads at a fixed price P* = 0.01: does valuing survival help?
python dreamerv3/main.py --logdir ~/logdir/market_fixed $NEXT   --env.craftax.quota.enabled True --env.craftax.quota.mode log --agent.market.enabled True

# 3. The full market: does a moving price beat a fixed one?
python dreamerv3/main.py --logdir ~/logdir/market_full $NEXT   --env.craftax.quota.enabled True --env.craftax.quota.mode log --agent.market.enabled True   --agent.market.shift True

# 2b, 3b. The same two on quota v1 (mode window, the default)
python dreamerv3/main.py --logdir ~/logdir/market_fixed_q1 $NEXT   --env.craftax.quota.enabled True --agent.market.enabled True
python dreamerv3/main.py --logdir ~/logdir/market_full_q1 $NEXT   --env.craftax.quota.enabled True --agent.market.enabled True   --agent.market.shift True
```

Runs without a suffix after `market_quota` use quota v2 (`--env.craftax.quota.mode
log`). `market_quota` and the `_q1` runs use v1 (`mode window`). The box's runs
also pass `--env.craftax.logs True`, which adds metrics only. The v2 and `_q1`
runs use code 93873d1; from `market_fixed_q1`'s resume on, with the NaN
guard (see Results). `market_quota` used 297635f, whose v1 quota code is the
same. The quota's per-life penalty, death charge, floor and fit are logged
as `log/quota_pen`, `_death`, `_floor` (and `_a`, `_c` in v2), each as
`<key>/sum`, `/avg`, `/max`.

Constants (`env.craftax.quota.*`, `agent.market.*`) are untuned defaults; each
is documented in `dreamerv3/configs.yaml` and chosen in
[docs/design-market.md](docs/design-market.md). With none of the flags the code
is `family/next`'s agent. The box's own launch rules (memory guard, detached
start) apply.

## market12: the market on v1.2's shaping

The grid suggests the market loses most where it stops sleeping and climbing
past wood, while v1.2 (`v12_nomask` on `family/v`, 6.13 on 60 worlds) is the
best honest agent so far. `market12` combines the parts chosen on 2026-11-12:

- **v1.2's tech-tree potential** (`--env.craftax.survival potential`),
  ported from `family/v` without its map labels or map target, so RSSM-2
  stays the honest memory model. It is potential-based shaping, F = γ·Φ(s′) −
  Φ(s) with Φ handed back at a true death, so it cannot change the optimal
  policy. Φ is built from the tech-tree spine, which is game knowledge.
- **The shaping is kept out of the score.** The env sends it as its own key,
  `shape`, and leaves `reward` (game reward plus quota) alone. The agent
  learns it with its own head, `shp`, and adds it to what the critic and the
  manager see. The market's score Q-head learns from the game reward plus the
  quota only.
- **Quota v1** (`mode window`) and **the Q-heads at a fixed price**
  (`agent.market.enabled`, P\* = 0.01).
- **No curiosity**, as in v1.2 (v2 used curiosity in place of the potential).
  Taste (inert at `lam_mgr 0`) and `valid_obs` (unused with the mask off)
  are dropped too.

```bash
python dreamerv3/main.py --logdir ~/logdir/market12 \
  --configs craftax size50m --env.craftax.survival potential \
  --env.craftax.goals_obs True --env.craftax.goals_survival True \
  --agent.mapmodel.enabled True --agent.mapmodel.to_actor True \
  --agent.mapmodel.target memory --agent.valid.mask False \
  --agent.manager.enabled True --agent.manager.critic shared \
  --agent.manager.hold 32 --agent.manager.goals named \
  --env.craftax.quota.enabled True --agent.market.enabled True
```

Against `market_fixed_q1` it differs in the shaping and in curiosity being off.
With `survival none` the code trains exactly as before: no `shape` key, no
`shp` head. Tests: `dreamerv3/test_shaping.py` (needs Craftax).

### market12_lphi: the tech-tree potential, learned (a patch)

`market12_lphi` is `market12_noq` with v1.2's hand-written tech-tree potential
replaced by a learned one (`--agent.lphi.enabled True`, `env.craftax.survival
none`). It is a patch of the existing agents, not a new method.

- **Head `rdy`** reads the world-model feature (stop-gradient, like `rew`) and
  predicts, for each of the 67 achievements, whether it unlocks within the next
  `horizon` = 32 steps. The labels come from replay in hindsight (`obs['ach']`
  over the window, same episode only). No game rules are involved.
- **Φ(s) = 0.25 × Σ_k p_k(s)**, shaping γΦ(s′) − Φ(s) with Φ handed back at a
  death, added for the critic and the manager in imagination and in the replay
  value. An achievement unlocks once per episode, so its probability falls to
  0 as its reward is paid: the run-up fills a quarter of an achievement and the
  unlock pays the rest, the same ramp as the hand-written potential's
  `PREREQ_CEIL`.
- **A prior** (`lphi.bias0` = −4.6) starts every probability at 1%. Without it
  an untrained head's 50% put Φ near 8 and the early shaping at −4 per step.

Tests: `dreamerv3/test_lphi.py`. Run 2026-11-15 16:21 – 2026-11-16 08:46 CST
(`~/run_market10.sh`, code `~/vmlphi`).

**Result: the learned Φ does not replace the hand-written one.**
`market12_lphi` scored 5.77 ± 0.20 on the 30 fixed worlds, 5.90 ± 0.13 on 60.
Paired on 60 worlds it is −0.57 ± 0.23 against `market12_noq` (hand-written
Φ) and level with `market_quota` (no Φ, −0.15 ± 0.23) and `next_nomask`
(+0.08 ± 0.23). It trained level with or above `market12_noq` but did not
test that way. It sleeps in 93% of test lives and lives longest (288 steps),
but reaches stone in 7% of lives against 32% with the hand-written Φ. A
plausible reading: the head can only ramp toward unlocks it has seen often, so
it pays for frequent, easy achievements (sleep) and not for the deeper ones
the hand-written Φ walks the agent toward.

### market12_full: the moving price on market12

`market12_full` is `market12` plus the moving price, so against `market12` it
isolates what the moving price adds. It replaces `market_full_q1` (decided
2026-11-13): that run would have added the moving price to `market_fixed_q1`,
the weakest honest base.

The price net now holds each draw (`agent.market.hold`, default 1 = a new draw
every step, as before). With `hold 1`, 32 different draws share one 32-step
return, so the REINFORCE credit of any single draw is almost pure noise. With
`hold 32` the net draws once (and at every new episode), the price stays put
for 32 steps, and only the drawing step is scored, against exactly the
achievements of the steps it priced.

```bash
python dreamerv3/main.py --logdir ~/logdir/market12_full \
  <market12's flags> --agent.market.shift True --agent.market.hold 32
```

The market's metrics: `market/draw_frac` (the share of steps that drew, about
1/32), `market/valid_frac` (the share scored), `market/logpi` (how likely the
stored draws are under today's net; it must stay near 0) and `market/mu_abs`.

**The first `market12_full` run diverged and was stopped at 165k env steps**
(kept on the box as `market12_full_bug`). Its price net was trained by
REINFORCE on replayed draws. A draw that did worse than average pushed the net's
mean away from it, harder the further the mean went, and nothing pushed back:
`market/logpi` fell from 0.3 to −3,600 by 13k steps and −10 million by 165k.
Both curve shifts ended pinned at the tanh bound, cancelling, so the price sat
at about `price0` and the run was market12 with a near-constant price. The net
is now trained by advantage-weighted regression (every draw pulls the mean
toward itself, the better ones harder; nothing pushes) and its mean is
soft-capped at ±1.5 (`agent.market.mu_bound`).

**A GPU fault, worked around.** With that code every launch on the box faulted
the GPU at its first steps (kernel Xid 13, `CUDA_ERROR_LAUNCH_FAILED`), with or
without the cap; the old code ran clean on the same GPU minutes apart. With
`XLA_FLAGS=--xla_gpu_enable_triton_gemm=false` (cuBLAS instead of XLA's Triton
matrix-multiply kernels) it trains, so `market12_full` runs with that flag;
its matmuls differ slightly from earlier runs. Turning off autotuning did not
help. The cause inside the compiled graph is not known.

`market12_full` scored 5.27 ± 0.19 on 60 worlds: paired, −1.02 ± 0.27 against
`market12` and −1.20 ± 0.25 against `market12_noq`. Its lives are shorter
(255 steps), it barely sleeps (WAKE_UP 0.05) and makes the wood pickaxe in 27%
of lives (market12: 50%). The price net never learned: P\* stayed within about
±16% of 0.0107 all run, the size of its own draw noise, so the price acted as
noise on the actor's and critic's input. One run, and a −1.0 gap is at the
edge of what single runs can show (seeds of one agent differ by up to 1.8),
but there is no sign the moving price helps.

`market12_noq` (market12 without the Q-heads) ran by accident: queue v7's
smoke hit that fault and fell back to it. It is the best honest run so far,
6.47 ± 0.20 on 60 worlds: +0.18 ± 0.27 over `market12` (so the Q-heads add
nothing), +0.33 ± 0.28 over `v12_nomask`, +0.65 ± 0.26 over `next_nomask`. It
sleeps in 60% of test lives against 28% for `market12`.

**A CPU stall, seed-specific.** At debug sizes on the CPU with seed 0, runs
with the moving price (hold 1 or 32) stop at step 1,320, waiting inside a
Craftax world reset; without the moving price the same run finishes. With
seeds 1 and 2 the moving price (hold 32) finishes too. Each env's key advances
every step, so which worlds a run generates depends on when its episodes end;
the stall looks like one world-generation key that never finishes, which only
the seed-0 moving-price runs reach. The moving price has still never trained
on the GPU, so the queue first runs a 6000-step GPU smoke of `market12_full`,
launches the full run only if that finishes, and otherwise runs
`market12_noq`. Every launch has a watchdog that kills a run whose step has
not moved for 30 minutes.

## Results

| run | quota | achievements ± SE | 60 worlds | status |
|---|---|---|---|---|
| `next_nomask` | none | 5.63 ± 0.27 | 5.82 ± 0.17 | the base agent (`family/next`) |
| `market_quota` | v1 | 6.03 ± 0.24 | 6.05 ± 0.18 | run 2026-11-09 17:42 – 2026-11-10 11:08 CST |
| `market_quota2` | v2 | 5.30 ± 0.21 | 5.38 ± 0.16 | run 2026-11-10 18:38 – 2026-11-11 12:13 CST |
| `market_fixed` | v2 | 5.10 ± 0.30 | 5.37 ± 0.19 | run 2026-11-11 12:13 – 2026-11-12 07:05 CST |
| `market_fixed_q1` | v1 | 5.27 ± 0.23 | 4.95 ± 0.19 | run 2026-11-12 07:05 – 2026-11-13 04:13 CST (NaN crash at 100k, resumed from 90k) |
| `market12` | v1 | 6.43 ± 0.25 | 6.28 ± 0.19 | run 2026-11-13 04:13 – 22:04 CST: v1.2's potential, fixed price; the best honest run so far |
| `market12_full` | v1 | 5.33 ± 0.27 | 5.27 ± 0.19 | run 2026-11-14 22:09 – 2026-11-15 16:21 CST: market12 + the moving price, draws held 32 steps, AWR price net, Triton GEMM off. The first launch (2026-11-13 22:11) diverged; see above |
| `market12_lphi` | v1 | 5.77 ± 0.20 | 5.90 ± 0.13 | run 2026-11-15 16:21 – 2026-11-16 08:46 CST: market12_noq with a learned potential; −0.57 ± 0.23 against it |
| `market12_noq` | v1 | 6.27 ± 0.27 | 6.47 ± 0.20 | run 2026-11-14 01:15 – 17:42 CST: market12 without the Q-heads; the best honest run so far |
| `market_full_q1` | v1 | | | dropped 2026-11-13 for `market12_full` |
| `market_full` | v2 | | | dropped 2026-11-12: quota v2 stopped the agent sleeping |

The quota alone is level with the base agent. Paired world by world on 60
worlds, `market_quota` is +0.23 ± 0.23 over `next_nomask`. Its lives are
slightly longer (272 steps against 256). Its deaths split evenly between food,
drink and mobs, where `next_nomask` mostly died of thirst. During training it
trailed `next_nomask` by 0.6–1.2 achievements per episode up to 800k env steps.
It caught up only in the last stretch.

Quota v2 gives no sign of helping. Paired on 60 worlds, `market_quota2` is
0.67 ± 0.23 below `market_quota` and 0.43 ± 0.23 below `next_nomask`. It led v1
slightly up to ~300k env steps. It then stayed near 4.2 achievements per
training episode until ~950k, while v1 climbed. These are single runs, so this
does not show that v2 is worse. Entries are in `docs/eval_results.json`.

The Q-heads at a fixed price buy a little life and no score on quota v2.
Paired on 60 worlds, `market_fixed` is −0.02 ± 0.27 against `market_quota2`
and −0.45 ± 0.22 against `next_nomask`. Its lives are the longest of the grid
so far (285 steps, +21 ± 15 over `market_quota2`). Its deaths are mostly
hunger (31 of 60), then mobs (16) and thirst (13).

On quota v1 the Q-heads at a fixed price hurt. `market_fixed_q1` is the
lowest honest run so far: paired on 60 worlds it is −1.10 ± 0.27 against
`market_quota` (the same quota without the Q-heads) and −0.87 ± 0.28 against
`next_nomask`, with lives of about the same length (274 steps). It almost never
sleeps (WAKE_UP in 4% of test lives, 1% in training from 1M env steps), and
without WAKE_UP it is still 0.38 below `market_quota`.

`market12` is the best honest score so far, but level with v1.2: paired on 60
worlds it is +0.15 ± 0.27 against `v12_nomask` (6.13), +0.47 ± 0.26 against
`next_nomask` and +0.23 ± 0.24 against `market_quota`. Against
`market_fixed_q1`, the same quota and Q-heads with curiosity and no
potential, it is +1.33 ± 0.22, so the potential (or dropping curiosity) is what
rescued the Q-heads. It makes the wood pickaxe in 50% of test lives, reaches
stone in 18% and a furnace in some, and sleeps again: WAKE_UP 0.28 against
0.04 for `market_fixed_q1`. Lives are 272 steps; deaths are mostly hunger.
It uses less game knowledge than `v12_nomask` (no map labels or map target).
It is scored with `~/score_run.sh market12 ~/vm12 potential`: its observation
carries `shape`, so the scorer keeps the potential on (the score itself reads
the achievements).

`market_fixed_q1` died at 99,990 env steps on a NaN in a sampled observation;
the replay saved on disk was finite, so the source is unknown. The env now
zeroes a NaN in Craftax's observation and logs `[craftax] NaN in obs` with the
dims (the box's `~/vmarket3`, used from `market_fixed_q1`'s resume on).

## Install

```bash
pip install -U -r requirements.txt
pip install craftax==1.6.1      # the version every scored run used
python -c "from dreamerv3.craftax_features import validate_against_craftax as v; print(v())"
```

## Test

```bash
python -m pytest dreamerv3/
python -m pytest embodied/tests/test_replay.py -k save_skip
python -m pytest dreamerv3/test_shaping.py      # needs Craftax
python -m pytest dreamerv3/test_afford.py       # the affordance model
python tools/run_tests.py afford                # the same without pytest
```

`test_audit_fixes.py`, `test_taste.py`, `test_mapmodel_step.py` and
`test_market.py` need JAX. `test_quota.py`, `test_market_math.py` and
`test_market_config.py` run without it (the two env tests in `test_quota.py`
need Craftax).
The craftax tests are skipped without Craftax. The other tests in
`embodied/tests/test_replay.py` fail with
`'Replay' object has no attribute 'dataset'` here and at `49a6bc3` alike.

## Score

Every run is scored on the same 30 fixed worlds (world hash `9067302a2635`),
paired world by world against `next_nomask`:

```bash
python tools/death_eval.py --logdir ~/logdir/<run> --episodes 30 --config-from-run > <run>.log
python tools/eval_entry.py <run>.log --id <run> --label "<label>" --short <short>
```

A 30-world score moves by about ±0.55, so a gap under ~1.1 between two single
runs is not evidence.

`--config-from-run` drops keys that this branch's `configs.yaml` lacks, so score
each run from the branch it belongs to. `next_nomask`'s results live on
`family/next`.
