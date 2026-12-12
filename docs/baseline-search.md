# Baseline search: tuning plain DreamerV3 around tele_L1

Started 2026-12-12. Goal: find the best settings for the plain agent near
`tele_L1` and make them `main`'s baseline, as a named preset. This is tuning
a baseline, not a new design, so by the user's call (2026-12-12) it runs on a
written plan and decision rule rather than a proof.

## Why tele_L1

`tele_L1` is plain DreamerV3 (`--agent.tele.levels 0` on `family/v-telescoper`,
which is `main`'s agent) trained as the one-level arm of the Telescoper depth
test. It is the best honest plain run so far:

| run | settings | 30 worlds | 60 worlds |
|---|---|---|---|
| `abl_plain` | stock: `size50m`, batch 16 × 64, 15-step dreams from every step, jax 0.4.33 | 4.77 ± 0.28 | — |
| `abl_plain_s1` | same, seed 1 | 4.77 ± 0.21 | — |
| `tele_L1` | `size25m`, batch 8 × 128, 72-step dreams from the last 32 steps of each row, report off, jax 0.6.2 | 5.93 | **6.15 ± 0.17** |

The 30-world gap (+1.16) sits at the edge of what one pair of runs can show
(about 1.1). Four things changed at once, so nothing yet says which of them
helped. The jax version is a fifth change that this search can't afford to
test; it changes speed, not the maths, as far as anyone has checked.

## The knobs

tele_L1's flags (every arm starts from these; later flags win):

```bash
--configs craftax size25m --env.craftax.survival none --seed 0 \
  --batch_size 8 --batch_length 128 --agent.imag_length 72 \
  --agent.imag_last 32 --agent.report False
```

- **Size:** `size25m` against stock `size50m`.
- **Batch shape:** 8 rows of 128 steps against 16 of 64. Both replay 1,024
  steps an update, so `train_ratio 512` means the same updates either way.
- **Dreams:** 72-step dreams from the last 32 steps of each row (8 × 32 = 256
  dreams) against 15-step dreams from every step (1,024 dreams). Dream length
  and dream count move together; the arms keep that pairing explicit.

## Stage 1: what made the difference (4 runs)

| arm | flags on top of tele_L1's | question |
|---|---|---|
| `base_ref_s1` | `--seed 1` | Does `main`'s code reproduce tele_L1, and how far does a second seed move? |
| `base_d15` | `--agent.imag_length 15 --agent.imag_last 0` | Do the long dreams matter? (1,024 dreams of 15 steps, the stock pairing) |
| `base_b16` | `--batch_size 16 --batch_length 64 --agent.imag_last 16` | Do the long rows matter? (dreams held at 256 × 72) |
| `base_50m` | `--configs craftax size50m` | Does the smaller model matter? |

About 8.5 h per `size25m` run on the 5090 and more for `size50m`: roughly
1.5–2 days for the stage. Queue: `tools/box/run_base.sh 1 ...` (below).

## Stage 2: push what mattered (about 3 runs)

Picked after stage 1 by the rule below, from this menu, and written here
before they start:

- Long dreams helped → `--agent.imag_length 128` (longer still), or
  `--agent.imag_last 64` (512 dreams of 72 steps).
- Long rows helped → `--batch_size 4 --batch_length 256 --agent.imag_last 64`.
- The smaller model helped or tied → `--configs craftax size12m`.
- Nothing in stage 1 mattered → the learning knobs at tele_L1's settings:
  `--agent.opt.lr 8e-5`, `--agent.imag_loss.actent 1e-3`.

`train_ratio 1024` is left out: it doubles the update count and so the time
per run.

## Stage 3: confirm (2 runs)

The best config gets two more seeds, so it stands on three. If it is tele_L1's
own settings, `tele_L1` and `base_ref_s1` are two of the three.

## Decision rule

Each arm is read at 1.1M steps only: before about 600k the training curve
doesn't rank honest runs (`early curves` note, 2026-12-05). The 650k reads are
logged but don't decide anything.

- **Reference:** the mean of `tele_L1` and `base_ref_s1` on 60 worlds.
- **Better:** an arm's 60-world score is at least 0.8 above the reference
  *and* its training average over the last 100k steps is above both
  reference seeds'.
- **Worse:** at least 0.8 below the reference on 60 worlds.
- **Tie:** anything between. Ties go to the cheaper setting (smaller model,
  fewer updates, less time per run).

0.8 is about twice the standard error of a difference between two 60-world
scores once seed spread is included. If `base_ref_s1` lands more than 0.8 from
`tele_L1`, the seed spread is larger than assumed: stage 2 then gives each
arm a second seed instead of trying new knobs.

## The result

The winner becomes `main`'s baseline as a named preset (`--configs craftax
base`), with the README, the changelog and the family index updated. The old
stock flags keep training `abl_plain` exactly.

## Running it

The code on the box is `main` at the commit this branch started from, copied
to `~/vbase`; the queue is `~/run_base.sh`, and its events go to
`~/logdir/tele_status.txt`, which `telemon status` reads.

```bash
setsid nohup ~/run_base.sh 1 \
  "base_ref_s1|--seed 1" \
  "base_d15|--agent.imag_length 15 --agent.imag_last 0" \
  "base_b16|--batch_size 16 --batch_length 64 --agent.imag_last 16" \
  "base_50m|--configs craftax size50m" \
  > ~/logdir/run_base1.out 2>&1 < /dev/null &
```

## Results

Stage 1 started 2026-12-12. Scores go here as the arms finish.
