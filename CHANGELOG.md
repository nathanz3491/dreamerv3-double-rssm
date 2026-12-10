# Changelog

All notable changes to `family/v` (the goal-manager family: manager v1-v1.3
and v2 on DreamerV3 for Craftax) are recorded here. The format follows
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/).

The branch is `main` plus this family; `main`'s own entries (the plain
Craftax adapter, the scoring tools, the general fixes) are in `main`'s
`CHANGELOG.md`. The full history up to the split, all families together, is in
`CHANGELOG.md` at tag `archive/full-2026-11-08`.

## [Unreleased]

### Added
- `tools/manager_offline.py`, the small known-goal experiment (CPU, no
  agent training; docs/design-known-goals.md §7, 2026-12-10). Part 1: in
  real play, picking one code over another moves wood, saplings or a table
  by 2–3 points and drinking or eating by under 1, worth about the critic's
  0.004 spreads. Part 2: the manager's own learning rule on 16 known
  options in a bandit built from real returns takes 45–78% of the available
  gain when the worker obeys, and piles onto impossible options (70%) when
  picks change nothing. Verdict: the manager can choose; the worker barely
  acts on its picks. The full known-goal GPU run was cancelled.
- The known-goal manager experiment, `docs/design-known-goals.md`
  (2026-12-10), a diagnostic of whether the Telescoper's manager can choose
  when its options are known to differ. `--agent.tele.goals known` swaps
  level 2's learned codes for 16 goals with plain-word meanings
  (`dreamerv3/craftax_known.py`: chop wood, drink water, eat, sleep, make a
  wood pickaxe, ...), each a rise of one unit in a quantity read off the
  observation; `--env.craftax.known_obs True` emits those quantities as
  `obs['known']`, which a head (`khead`, loss `tknown`) learns to predict for
  the dreams. Game knowledge, so not a contender. `tools/known_rates.py`
  (how often each goal happens in a run's play: 7 of 16 at 1–25% within 16
  steps in `tele_L2_gated`, the tool goals about 0), `tools/known_effects.py`
  (how much reaching each goal changes the return still to come in a life,
  in the unit of the manager's values: 0.03–0.21 spreads on `tele_L2_gated`,
  8–50× its value spread, so a flat spread there is not just a faint
  signal), `tools/known_readout.py` (picks per goal in words, reach,
  need-tracking for drink/eat/sleep, picks on unreachable goals, and what
  the picks led to next to the manager's own value spread), tests in
  `dreamerv3/test_known_goals.py`, and the queue `tools/box/run_known.sh`
  (`tele_L2_known`, after `tele_L3_gated`).
- Readout of `tele_L2_gated` against `tele_L2` (design-gated-goals.md §3):
  no score effect (5.85 vs 5.65), the hold removed every one-step hit, but
  the codes predict outcomes no better (0.10 bits), the manager's value
  spread stays flat (0.004) and the worker follows its goal 3× less.
- The two gates of `docs/design-gated-goals.md` in the Telescoper
  (2026-12-09). `--agent.tele.code_gate rate`: only clips with more
  achievements than the agent's running rate move the goal codes (commitment,
  moving average, revival); the encoder still learns from every clip.
  `--agent.tele.min_hold N`: no goal counts as reached before N ticks of the
  level below, in real play and in dreams. Defaults keep today's rules and
  checkpoint layout. New metrics `tele/ach_rate` and
  `tele/codes{k}/gated`, `gated_frac`; tests in
  `dreamerv3/test_gated_goals.py`; `tools/hold_check.py` checks the hold on a
  run's replay.
- `tools/box/run_gated.sh`, the box queue for `tele_L2_gated` then
  `tele_L3_gated` (1.1M steps each, unattended): waits for the 650k nudge
  test, runs the unit tests, a `hold_check` self-test and a resumed GPU smoke
  run of each depth, then trains with flag fallback and crash/stall resume,
  and scores each run and its 650k checkpoint. `telemon` now follows this
  queue, with `tele_L2`, `tele_L3` and `tele_L1` as its references.
- Telescoper depth results in `docs/design-telescoper.md` §15 (2026-12-07):
  at matched size, batch and dreams the plain agent (`tele_L1`, 6.15) beats
  2, 3 and 4 levels (5.65, 5.27, 5.63; one seed each, 60 worlds).
- `tools/mgr_readout.py`: the managers' real-play picks from replay (goal
  segments, how they end, code vs state/action/outcome mutual information
  against a shuffled null, achievements per 100 steps by code). On
  `tele_L2`–`tele_L4` the picks depend on state and steer the worker, but
  they don't favour the codes that lead to achievements (Q is flat), and the
  goals that get reached are the cheap ones (design §15).
- `docs/design-gated-goals.md`: design and proof for the user's two gates
  on the Telescoper's goal codes (2026-12-07). Codes learn only from clips
  with more achievements than the agent's running average (the encoder
  still learns from every clip), and a goal can't count as reached before 2
  ticks. Theorem G gives the hold's one-step gain,
  w[(κ−1)a_rest − a_free], so the hold alone can hurt when the remaining
  goal credit points against the game. Proposition C: gated codes point
  only along achievement changes. Checked on old data: clip supply
  (`tools/gate_supply.py`; 95–131 gated clips a batch at level 2, 2–3 at
  level 4) and clustering by type (`tools/ach_clusters.py`; wake-up, drink
  and plant separate, wood, table and sapling don't). Not built; gated on
  measurement M-G.
- `tools/nudge_test.py`, a direct check of A5 in the gated-goals design
  (design §7): moves the worker's actor both ways along a reward stream's
  dreamed direction (game, free hits, rest), plays real lives with each, and
  reports the return difference per life. Both arms of a pair play the same
  worlds with the same random draws, so they stay identical until the nudge
  first changes an action; the push is set by a target KL. The game pair is
  the control. `mg_measure.py`'s dream and Adam steps are now a function,
  `dream_directions`, that both tools share. Run on `tele_L2` final
  (4,096 lives per arm, KL 0.05, 3 h 16 min on the GPU): the game direction
  raises score by +0.056 ± 0.021 per life and the free-hit direction lowers
  it by −0.091 ± 0.020, so A5 holds there and the hold raises one update's
  gain by about a fifth of the game credit's. On `tele_L2_650k` the game
  direction raises score (+0.083 ± 0.019) but the free direction is about
  neutral (−0.010 ± 0.019): A5 undecided mid-training.
- `tools/mg_measure.py`, measurement M-G of the gated-goals design: the
  worker's dreamed actor gradient split into game, free-hit and other goal
  credit (Telescoper loss, `_mg_capture`, set only by this tool), projected
  through Adam's preconditioner onto a REINFORCE estimate of the game
  gradient from real lives, with the critic as baseline. `gate_probe` now
  also records the slow levels' states, for that critic. Run on `tele_L2`
  final and 650k (120k real steps, 512 dream batches each): inconclusive.
  `--play` plays the real lives itself, many games at once on the GPU;
  rerun with 1.2M real steps per checkpoint (about 4,300 lives), errors
  fell about 3×, and the sanity check, the game stream's own projection,
  still is not positive: −0.87 ± 1.21 and −1.16 ± 0.71, leaning the wrong
  way. M-G cannot decide whether the hold is safe; a_free is
  0.12 ± 0.14 and −0.30 ± 0.40. κ is 1.01–1.03, so the hold's one-step
  effect is about −a_free (design §7).
- `tools/gate_probe.py` and Telescoper `probe`-mode outputs (each level's
  measured state, reach cosine, hit, and change size since the goal was
  set): calibrates a size gate on the reach test. Size does not mark
  achievements (AUC 0.32–0.62 at equal spans); idle hits are one-step hits.
  A minimum hold of 2 steps at level 2 blocks 91–96% of idle hits and 0–8.5%
  of achievement hits (design §15).
- `tools/code_words.py`: puts words to each goal code from replay (state at
  the pick, inventory and vitals change over the goal, action lift,
  achievements). The codes fall into idle, sleep, fresh-near-trees and
  hungry-at-night; none leads to eating, drinking or stone (design §15).
- `docs/design-borrowed-frontier.md`: design and proof for the user's
  "75% teleL2's observations, 25% teleL1 data chosen by the frontier marker"
  (2026-12-06). Two of every 8 batch rows come from `tele_L1` windows at
  progress levels `tele_L2` rarely reaches; a plain-agent control gets the
  same mix; the borrowed steps count toward the budget and are reported
  apart. Theorem B gives when replacing 2 of 8 rows raises the one-step Adam
  gain. One assumption checked on old replay: the share is always fillable,
  but from about 379 windows, so level-first sampling would replay level
  10's two windows ~136,000 times each; the design samples uniformly over
  windows. Not built; gated on the measurements in §8.
- `--agent.tele.periods`: explicit tick periods for levels 2..L, each a
  multiple of the one below (`[0]`, the default, keeps ratio^(i-1)). Level
  k's code window now scales with RSSM_(k-1)'s period (unchanged at the
  default periods). The Telescoper refuses a level whose period leaves no
  ahead/recall pair in one replay row, since it would never train. Ready on
  the box but not started (2026-12-06; it would run after `tele_L2`):
  `tele_L5` with periods 4,16,64,128 on 4 × 256 rows (code `~/vtele5`,
  queue script `run_tele6.sh` not yet uploaded); design
  §15 says why the rows must be 256 long. A unit test covers a level 5 at
  128 steps; `telemon` lists `tele_L5` and its 650k read.

### Fixed
- The box queue no longer stops on a failed run (2026-12-05). `tele_L4`
  dies at its first train step with CUDA graphs on (all of them, or fusions
  and cuBLAS only) and trains with them off, so `~/run_tele5.sh` runs it with
  graphs off and falls back by itself for any run that fails the same way;
  a crash after training started resumes, a run that still fails is skipped.
  `tele_L1` had crashed earlier because `run_tele3` passed levels 1 instead
  of 0. Design §15 has the details and the first scores.

### Added
- `tools/diag_probes.py` and `tools/diag_report.py`: the step-1 diagnosis
  of existing checkpoints, no training (`docs/diagnosis-step1.md`). Four
  probes: rigged crafting (a table on the next tile and the materials in the
  bag), the share of steps whose action changed nothing and why, a paired
  out-of-view memory test (same final view and bag, the table seen earlier on
  the left or right), and manager vs worker for the named-goal managers (each
  open goal forced on the worker for one hold, against the manager's pick and
  the goal the agent actually reached next). CPU only; loads any run the
  pre-split code loads. `tools/test_diag_report.py` tests the tables.
- The design's first test queued on the box (2026-12-05): `tele_L1` (the
  plain agent) before `tele_L4` and `tele_L2` (2 levels) after it, matched to
  `tele_L3` and `tele_L4` in size, batch and dreams; the plain references
  are not (`size50m`, 16 × 64, 15-step dreams). Design status and §15
  updated; `telemon` lists both by default.
- A 650k read of `tele_L1`, `tele_L4` and `tele_L2` (box `~/tele_650k.sh`):
  each run's first checkpoint past 650k steps is copied to `<run>_650k` and
  scored on 60 worlds while it trains on to 1.1M. `telemon scores` lists the
  reads. Design §15 says why 650k is an early read, not a result.
- `tools/telemon/` (moved here from the workspace): a read-only monitor, run
  on the Windows PC, for this family's runs on the 5090 box over `ssh`:
  `status` (queue, step, rate, ETA, GPU/RAM/disk), `returns` (matched-step
  training return against the reference runs), `scores` (60-world test
  scores), `log`, and `watch` (every 5 s; the returns heatmap every 120 s).
  A colored dashboard in the Meridian dark palette, plain text with
  `--no-color`. `telemon.cmd` makes it the `telemon` command once its folder
  is on PATH. Standard library only; `python -m unittest` in that folder.
- **The Telescoper at any depth** (`dreamerv3/telescoper.py`,
  `--agent.tele.levels L`, L >= 2; 0 keeps the stock agent): slow GRU levels
  ticking every 4^(i-1) steps with the slim targets of the size budget, one
  manager per level over a learned codebook of the lower level's changes, the
  cascade, one critic with a game head and a goal head per level, and every
  level trained in one 72-step RSSM1 dream. Design §3–§6; the choices the
  design leaves open are listed in the module docstring and design §15.
  `main.make_agent` picks it; `Agent.__init__` gained an `_extra_modules`
  hook (empty for every other agent, so earlier runs are unchanged). Replay
  stores each level's state (float32, 4 KB a step per level) and each
  level's goal and step count. A review against the design fixed, before any
  run: the window mean of levels 3+ (one term per lower tick, not per step),
  a reach that could fire on an unchanged lower state, the first goal
  reward's baseline, and dreams restarting long holds' step counts.
- `dreamerv3/test_telescoper_step.py`: the slow-level step against a linear
  stand-in (windows close every 4^(i-1) steps from the episode start, the
  training scan equals the acting path, no level sees its future, a new
  episode forgets the old one at once, a level ticks on the lower state of
  the same step, a level's window mean has one term per lower tick). Passes
  on the box with `test_mapmodel_step` (69 tests).
- **Branch `family/v-telescoper`**, from `family/v` at `e99f490`: the
  Telescoper design (`docs/design-telescoper.md`) and its proofs
  (`docs/proofs-telescoper.md`), with the first check's probe below. Draft 2
  of the design sets the clock ratio to 4 (levels tick every 1, 4, 16, 64
  steps) and the dreams to 72 steps.
- `docs/prior-art-check.md`: a prior-art check of the shared critic and the
  Telescoper. One critic shared by both levels is established (option-critic,
  DAC, HIQL); Hieros already stacks world models with goal-passing
  actor-critics at k = 4. Our runs do not isolate the critic as the cause of
  v1.2's gain over v1.1. Design §13 is updated to match. The note also
  records Hieros's depth ablation: one level beat two to four on Atari.
- Design draft 3 (`docs/design-telescoper.md`): reframed around Hieros. New
  §0 lists the five changes to Hieros's stack, what each targets and the
  ablation that tests it; §12's build order now opens with Hieros's depth
  question on Craftax (one level against two, same dreams), then one ablation
  per change.
- A size budget in the design (§4, §12). Counted from the configs, the draft-2
  Telescoper is 84M at two levels and 126M at four, against 47M for plain
  `size50m`; most of the extra is RSSM_i's wide prediction outputs, not the
  critic. Slim targets (RSSM1's stochastic state ahead, the encoder embedding
  back, the lower state at levels 3 and up, one shared head body) bring two
  levels to 63M on `size50m` or 38M on `size25m`. The depth test now runs at
  `size25m` with a `size50m` plain arm as well, so a deeper model cannot win
  by size alone (14 runs instead of 12). Not in code.
- `agent.mapmodel.imag_tick` (default `False`): RSSM-2 keeps ticking inside
  imagination on the dreamed RSSM-1 latents and actions, from its carry at
  each start state (half-filled window included), instead of being held at
  the start state. The actor, the manager and the critic read its state at
  every imagined step, in the rollout and in the loss alike. For the
  Telescoper's 72-step dreams (`--agent.imag_length 72 --agent.imag_last 16
  --agent.mapmodel.tick 4 --agent.manager.hold 16 --agent.mapmodel.imag_tick
  True`); held-goal managers (v1.2, v2) only. `False` leaves every earlier
  run's code path as it was. A test in `test_mapmodel_step` checks that a
  dream fed the real steps reproduces the training path's RSSM-2 states. Not
  yet run.
- `tools/map_probe.py` and `tools/probe_stats.py`: a probe of whether RSSM-1's
  state already holds the out-of-view map RSSM-2 remembers, for the
  Telescoper's first proof check. `collect` (box, JAX) records both states and
  the seen map on the fixed worlds; `analyze` (numpy) fits the same probe on
  each, held out by episode, and applies a decision rule fixed in advance.
  Numpy tests in `tools/test_probe_stats.py` and `tools/test_map_probe.py`;
  `collect` has not run yet.
- **The goal-manager family, re-added on top of the plain `main`** from the
  pre-split code (`49a6bc3`). Config keys, module and parameter names, RNG
  order and loss order are the pre-split ones, so old checkpoints load and the
  agent behaves the same:
  - RSSM-2 (`dreamerv3/mapmodel.py`, `agent.mapmodel.*`): map target
    (`craftax_map.py`, env `mapmodel`, `map_privileged`, `seen_decay`) and
    memory target (`memhead`), with the 2026-10-11 step-alignment fixes;
  - manager v1/v1.1 (separate critic, reach bonuses), v1.2 (shared two-headed
    critic, held goals, `imag_loss_streams`), v1.3 (survival goals,
    `survival potential+meters`), v2 (learned goal codebook, `goalcodes.py`,
    with the B06/B08 fixes);
  - named goals (`craftax_goals.py`, env `goals_obs`, `goals_survival`,
    `gphihead`);
  - curiosity (`agent.curiosity.*`, incl. `normalize`/`retlimit`);
  - potential shaping (`craftax_potential.py`, env `survival potential` and
    `potential+meters`, `phi_*`, `surv_w0/kappa/ach_ref`), with the B07
    first-step fix;
  - the B2 rule mask (`craftax_valid.py`, env `valid_obs`, `agent.valid.mask`,
    `threshold`, `validhead`), **default off and counted as cheating**.
- Tests: `test_craftax_goals`, `test_craftax_map`, `test_craftax_potential`,
  `test_craftax_valid`, `test_mapmodel_step`, and the family parts of
  `test_audit_fixes` (first shaped step, goal codebook, goal starts).
- Docs: `docs/design-manager.md`, `docs/design-v2.md`,
  `docs/architecture-v2.svg`, `docs/rssm2-step-alignment.md`, the family's
  part of `docs/ablations.md`, and the whole `docs/audit-2026-10-11.md`.
- Results: `docs/eval_results.json` holds the plain baselines and this
  family's scored runs (honest first, masked ones marked `[masked]`);
  `docs/curves/` adds every family run; `tools/plot_training_curves.py` lists
  them (masked runs as grey context); the training curves and the comparison
  report are regenerated.

### Changed
- **Split: this branch holds the goal-manager family only.** Checked against
  the pre-split code on CPU (parameter names, shapes, dtypes and initial
  values; policy outputs in train, greedy and probe mode; parameters and
  optimizer state after three and four train steps on fixed batches; train
  and report metrics):
  - bit-identical for the plain flags and those of `v2_fix` and
    `abl_manager`;
  - `v12_nomask`, `mgr`, `mgr4`, `v2cur`: identical except 1-5 recorded
    elements of the initial arrays (a ~1e-310 denormal in a zero-initialised
    optimizer slot; or a few weights out of millions, by up to 6e-5). Every
    value computed from those arrays is identical, including the same weights
    after training, and the denormal also differs between two runs of the
    pre-split code, so these are faults in the recorded copy, not code
    differences. The box segfaulted in `xla_extension.so` in about one run in
    four during these checks.

  All 16 runs' flags parse, and the parsed config equals each run's saved
  `config.yaml` on every key both have. Tests: `pytest dreamerv3
  embodied/tests` (without the two `zerofun` modules) gives 259 passed, 55
  failed; the 55 (53 in `test_replay.py`, `Replay.dataset`; 2 in
  `test_driver.py`, a `KeyError`) fail the same way on the pre-split code.
- The rule mask always leaves NOOP, the moves and DO allowed (the pre-split
  `valid.exempt_basic True`, which every run used).
- `test_craftax_valid` carries its own game oracle (`make_oracle`) instead of
  importing it from `tools/action_suppression.py`, which is on
  `family/masked`.
- `tools/death_eval.py --greedy` is documented as taking the argmax goal as
  well as the action.

### Removed
- Code of other families, kept out of this branch: taste and its hooks
  (`_masked` taste bias, the replay evidence, the manager's taste reward,
  `repl_loss`'s `outs['val']`); the B1 encoder input (`valid.input`) and the
  learned mask B3 (`valid.learned`, `feasclock`, `_feas_learned` and its
  options); the five-term `shaped` survival reward and its `surv_*` keys; the
  reward-cause head. This family's runs used none of them; their saved configs
  have them at the defaults, which `--config-from-run` drops.

## History before the split (summary)

From the pre-split changelog; numbers as reported then, before the
evaluation worlds were fixed unless stated.
- **v1** (`mgr`): a manager over 13 tech-tree goals on top of B2. It never
  trained its manager: after 900k steps it still chose uniformly.
- **v1.1** (`mgr2`): reaching the goal pays both levels; the manager reads
  the reached-this-episode flags and cannot choose goals that already hold.
- **v1.2** (`mgr3`): one two-headed critic shared by both actors, the exact
  manager gradient over all goals, goals held until reached; imagination
  resumes the replay's goal and step (`gphase` stored in replay).
- **v1.3** (`mgr4`): survival goals and the survival potential: same score,
  73 steps longer lives.
- **v2** (`v2`, `v2cur`): learned goals, curiosity, RSSM-2 as a memory; kept
  B2's mask after the learned mask B3 failed. `curiosity.normalize` added for
  v2-cur after curiosity carried ~2% of the signal in v2.
- **2026-10-11 audit**: RSSM-2 fixes (B01-B04) and the v2 goal fixes (B06,
  B08); `mgr3_fix` and `v2_fix` retrained with three seeds each.
- **2026-11**: `abl_manager` (two seeds) and `v12_nomask` measured the
  manager without the mask (`docs/ablations.md`).
