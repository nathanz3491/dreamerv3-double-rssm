# Frontier-marked replay from tele_L1 in tele_L2 training: design and proof

**Status (2026-12-06): design and proof written, nothing built, nothing run.**
One assumption has been checked on old data (§7). The box run is gated on the
measurements in §8, as the proof rule requires ("we will form a mathematical
PROOF that a design will help before running it on the box", 2026-11-27).
The proof follows the method of `docs/proofs-frontier.md` (rev 2, on
`family/frontier`), and reuses its results by number.

---

## 1. The request and what this design adds to it

**The user's spec (2026-12-06):** "can we do 75% teleL2's observations and use
the frontier marker to determine the rest of the 25% used from teleL1 data".

| | |
|---|---|
| **From the user** | `tele_L2` trains on batches that are 75% its own replay and 25% `tele_L1`'s data. The frontier marker of `family/frontier` decides which `tele_L1` data fills the 25%. |
| **Added here, to make it run** | **(a)** The unit of `tele_L1` data is the marker's own unit: a window of steps around the moment an episode first reaches a progress level (§2). **(b)** 25% means 2 of the 8 rows of every batch. If no `tele_L1` window qualifies, all 8 rows are the run's own (§7 found this never happens). **(c)** Borrowed rows go through every loss like own rows, with two exceptions forced by `tele_L1` having no goals: the replay-value term skips them, and their dream starts begin with every goal expired. **(d)** Borrowed dream starts get their own return normalizer, as in `frontier_plain`; Lemma 1 needs it. **(e)** Windows are drawn uniformly over qualifying windows, not level-first as in `frontier.py`; the check in §7 rules level-first out. **(f)** A fifth of the pool is held out to watch for memorising (§7). |
| **Added here, from the conversation** | **(g)** The step budget counts `tele_L1`'s steps, and results are reported apart from the 1.1M table (§3; the user's "is this considered cheating?"). **(h)** A control arm, the plain agent with the same mix (§4). |
| **Not part of this design** | Copying `tele_L1`'s weights (the "pretrain" idea), copying its whole buffer, and `tele_L5`. |

---

## 2. How the frontier marker picks tele_L1 moments for the 25% share

**Source.** `tele_L1`'s replay on the box: 1,074,430 steps in 1,076 chunks,
3,899 episodes (`~/logdir/tele_L1/replay`, kept in full on disk). It was
played by the plain agent with `tele_L2`'s exact settings except `levels 0`.

**Progress level** (`frontier.py`, unchanged). The level at step `t` is the
number of reward events with `r >= 0.5` so far in the episode. In Craftax
these are achievement unlocks (achievement steps pay 0.5 to 1.1 with the
health term folded in; health alone pays 0.1 a point). A one-step gain of 5+
health can also cross 0.5, which is rare (design-frontier §4.1).

**Windows.** An offline CPU job scans `tele_L1`'s replay once and cuts a
window at every step where an episode first reaches a level. A window is one
train row: 129 steps (`batch_length` 128 + `replay_context` 1). The event
sits at position 97, so the dream starts (`imag_last 32`: positions 97 to 128)
are the event and the 31 steps after it. Positions 0 to 96 rebuild the
agent's memory of how it got there, from a zero state at position 0, which is
marked `is_first`. A window cut by the episode's end is padded and masked
(`valid`).

**Pool.** Levels 1 to 6 have thousands of windows each (§7), and one window
is 4.3 MB (`vector` is 8,268 float32). The pool therefore keeps at most 512
windows per level (a random subset; all of levels 7 to 10), about 3,450
windows or 15 GB. It lives on disk as a memory-mapped array, so host RAM
holds only the 2 rows each train step reads.

**Rarity: the marker** (`FrontierArchive.is_frontier`, unchanged). It is
judged on `tele_L2`'s own last 200 finished episodes, fed by its own driver.
A level is frontier if it is at or above `tele_L2`'s best level so far, or if
at most 25% of those episodes reached it. Only `tele_L1` windows at frontier
levels can fill the 25%.

**Sampling.** Every train step draws 2 windows uniformly from the qualifying
windows (training split only) and 6 rows from `tele_L2`'s replay as now.

**What each loss does with a borrowed row:**

| Loss | Borrowed rows |
|---|---|
| World model (encoder, RSSM1, decoder, reward, continue) | as own rows; re-encoded by the current model every time, never cached |
| Slow-level targets (`tmem`) and goal codebooks (`tvq`) | as own rows |
| Actor, critic, managers (dreams from the last 32 positions) | as own rows, with every goal expired at the start, so the managers pick fresh goals |
| Critic's replay-value term (real returns, with the goals the agent had) | skipped: `tele_L1` had no goals |
| Return normalizer of the dream starts | its own (`own_retnorm`, as `frontier_plain`) |

---

## 3. Step budget, and why borrowed data is reported separately

The borrowed windows exist only because `tele_L1` played 1,074,430 env steps.
A mixed run that plays 1.1M steps of its own has used about 2.2M env steps.

This is not cheating in the sense the rule mask was: nothing in the windows
comes from outside the game or from the 60 test worlds. It would be unfair
only if the run were listed beside 1.1M-step runs as one of them. Mixed runs
therefore go in their own table, with both step counts, the way masked runs
are kept apart.

A budget-neutral version would cut windows from a `tele_L1` stopped at 550k
and train the mixed run for 550k. It needs a `tele_L1` retrain (the box keeps
only the latest checkpoint per run) and is not the default.

---

## 4. Control arm and run plan

| Arm | What | Why |
|---|---|---|
| `tele_L2_mix` | `tele_L2` (levels 2, `size25m`, 8 × 128, 72-step dreams from the last 32 steps, seed 0) for 1.1M own steps, 2 of 8 rows from the pool | the design |
| `tele_L1_mix` | the plain agent (levels 0), same settings and the same mix | a gain of `tele_L2_mix` over `tele_L2` could come from the borrowed data alone |
| `tele_L2`, `tele_L1` | the from-scratch runs (queued; 6.15) | references |

Level 2's effect under the mix is `tele_L2_mix − tele_L1_mix`, read against
`tele_L2 − tele_L1`. Cost: about 9.5 h for `tele_L1_mix` (`tele_L1` ran at
33 steps/s) and about 15 h for `tele_L2_mix` (estimate). Both run after the
current queue, and only if §8 passes.

---

## 5. Proof setup and assumptions

The setting is `proofs-frontier.md` §0: the agent-state MDP with the
unshaped Craftax reward, `J(θ)` the discounted return, and the optimizer AGC
→ `scale_by_rms` → momentum → lr. Actions are discrete, so the actor uses
REINFORCE through imagined rollouts.

**Groups.** $R$: a row of `tele_L2`'s own replay. $B$: a borrowed window.
Each row gives 32 dream starts. The plain batch is $8R$; the mixed batch is
$6R+2B$. **The number of dream starts is the same in both** (256). Unlike
`frontier_plain`, which added starts, this design needs no "more
imagination" control (proofs-frontier Corollary 1).

**Assumptions.**

| | Assumption | Status |
|---|---|---|
| A0 | The posterior latent is Markov. | as proofs-frontier; strained by the 96-step context (§9) |
| A1 | Adam's second moment is at its steady state, the momentum mean equals $\bar g$, AGC is inactive. | measured (M2) |
| A2 | A qualifying `tele_L1` window exists at every point of `tele_L2`'s training. | **checked on old data: holds** (§7) |
| A3 | Each group has its own return normalizer, computed from its own real rows. | by design (§2) |
| A4 | Rows of the two groups are drawn independently. | by design |
| A5 | Per coordinate, the actor gradient is noise-dominated: $\bar g_i^2\ll\sigma_i^2$. | measured (M2) |
| A6 | Novelty: `tele_L2`'s world-model loss on borrowed windows is higher than on its own held-out replay. | to measure (M6) |
| A7 | No harm: training the world model with the mix raises its loss on own held-out replay by at most ε = 1%. | to measure (M7) |

---

## 6. What the proof shows

### 6.1 The batch gradient is an exact mixture (proofs-frontier Lemma 1)

Under A3 the loss is an equal-weight mean over real starts, and every term
depends only on its own row and its group's scale. So the mixed actor
gradient is $\hat g_{\rm mix}=\tfrac34\hat g_R+\tfrac14\hat g_B$, with the
fractions taken over valid starts (a borrowed window cut by death has fewer).

### 6.2 One Adam step (proofs-frontier Lemma 2)

Under A1,
$\mathbb E\,J(\theta^+)-J(\theta)=\mathrm{lr}\cdot\Gamma+O(\mathrm{lr}^2LD)$,
with the lookahead gain $\Gamma=\langle\nabla J,\ \bar g/\sqrt\nu\rangle$ taken
per coordinate. Each arm has its own $\nu$.

### 6.3 Theorem B: when replacing 2 of 8 rows helps

Fix a coordinate. Let $a_X=\partial_iJ\cdot\bar g_X$ be a row's mean
contribution along the true gradient, and $\sigma_X^2$ a row's variance, for
$X\in\{R,B\}$. Write $b=a_B/a_R$ and $\rho=\sigma_B^2/\sigma_R^2$. Assume A4
and A5, $a_R>0$, and $6+2b>0$. Then the mixed batch's contribution to
$\Gamma$ beats the plain batch's **if and only if**

$$b>2\sqrt{3+\rho}-3 .$$

*Proof.*
1. Plain: mean $a_R$, variance $\sigma_R^2/8$. Under A5 the contribution is $\propto a_R\sqrt8/\sigma_R$.
2. Mixed (6.1, A4): mean $(6a_R+2a_B)/8$, variance $(6\sigma_R^2+2\sigma_B^2)/64$. The contribution is $\propto(6a_R+2a_B)/\sqrt{6\sigma_R^2+2\sigma_B^2}$.
3. Both are positive, so square: $(6+2b)^2>8(6+2\rho)$, that is, $b^2+6b-3-4\rho>0$.
4. The positive root is $2\sqrt{3+\rho}-3$, and $6+2b>0$ puts $b$ above the negative one. $\square$

If $a_R\le0$, the mix wins whenever its own ratio from step 2 exceeds plain's;
there is nothing to square.

**Reading it.**
- At equal noise ($\rho=1$) the bar is $b>1$: a borrowed row must carry more true-gradient signal than an own row. Relabelling rows of equal value changes nothing, as it should.
- Noisier borrowed rows raise the bar ($\rho=2$: $b>1.47$); quieter ones lower it ($\rho=0.5$: $b>0.74$).
- **Why $b>1$ is plausible, but not proven.** proofs-frontier Lemma 4 bounds a state's true policy-gradient size by $r_E\max(q_E,\ \mathbb 1\{E\text{ one action away}\}+\bar q_E)$. Borrowed starts sit at and just after a progress event at a level the learner rarely reaches, where the next achievement is often one action away. Most own rows of a learner past 300k sit in mastered states. Lemma 4 is only an upper bound, so this suggests $b>1$; it cannot show it.
- **Where the bias enters.** $\bar g_B$ is computed through the learner's model and critic at states it has rarely seen, so it carries their bias (proofs-frontier Lemma 3). The measurement in M3a projects $\bar g$ onto an independent estimate of $\nabla J$, so that bias is counted once, in the measured $\Gamma$.
- By proofs-frontier Proposition 0, a gain can only come through noise, bias in $\bar g_R$, replay being off-policy, the critic, or multi-step effects. Here two extras belong to the bias and critic channels: borrowed windows are kept *because* the event happened (success selection, an optimistic pull on the critic), and their starts come from another policy's states.

### 6.4 Proposition W: the world-model claim

The 25% also changes the world model's data, which changes the encoder, the
policy's inputs and the critic, so it is not one actor step. The claim is
separate and conditional.

1. **The optimum does not move** (proofs-frontier Lemma R1). $\mathbb E_{s\sim q}\mathrm{KL}(P\Vert\hat P)$ is minimised at $\hat P=P$ for every data distribution $q$. A well-specified model has the same optimum with or without the mix; the mix acts only through finite data and finite capacity.
2. **Where the learner lacks data, error falls.** Under A6 the learner's model is worse at the borrowed states. Training on them lowers that error, and under A7 it raises the own-data error by at most ε.
3. **Why that matters to the actor.** The model term of the bias of $\bar g_B$ is bounded by the total variation between imagined and real state distributions along the dream, and that is at most the sum of the model's one-step TV errors (proofs-frontier Lemma 3; each bounded by $\sqrt{\mathrm{KL}/2}$, Pinsker). Lower model error at frontier states therefore shrinks that bias in Theorem B.

**Verdict rule for this part:** M7's fine-tune must show own-data held-out
loss up by at most 1%, borrowed held-out loss down, and the held-out gap of
§7 small.

### 6.5 What the proof does not claim

It makes no claim about the managers. Manager $i$ scores code $c$ only by the
critic's game value and its parent's goal value given $c$
(`telescoper.py`, manager loss). Those values separate codes only if the
levels below follow goals, and in `tele_L3` and `tele_L4` they barely do: the
values of the 16 codes differ by about 0.5% of a return spread, and goal-2
hits fall from 23 to 2.5 per dream over training. The mix changes the data,
not that incentive, so it may lift both arms alike. The manager metrics
(`tele/mgr*_qspread`, `tele/reach*`) are watched, not predicted.

---

## 7. Checks on old data: a pool of 379 windows and the repetition risk

`tools/frontier_cover.py`, run on the box (2026-12-06, a `safe_job` side job), applies
the marker at every 50k steps of a learner's own replay, and counts the
`tele_L1` windows that would qualify. `tele_L2` has not run yet, so three
learners stand in for it: `tele_L3` (from scratch, 5.27), `tele_L4` (to 848k)
and `tele_L1` itself.

**`tele_L1`'s windows by level:**

| level | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 | 10 |
|---|---|---|---|---|---|---|---|---|---|---|
| windows | 3,885 | 3,826 | 3,710 | 3,412 | 2,849 | 1,764 | 316 | 53 | 8 | 2 |

**Frontier levels for each learner, and the qualifying windows:**

| learner steps | `tele_L3` | `tele_L4` | `tele_L1` |
|---|---|---|---|
| 50k | 5–10 (4,992) | 5–10 (4,992) | 6–10 (2,143) |
| 150k | 6–10 (2,143) | 6–10 (2,143) | 7–10 (379) |
| 350k | 7–10 (379) | 6–10 (2,143) | 7–10 (379) |
| 650k | 7–10 (379) | 7–10 (379) | 7–10 (379) |
| 1.05M | 7–10 (379) | — | 7–10 (379) |
| mean level at the end | 5.37 | 5.21 (800k) | 5.61 |

**Findings.**
- **A2 holds.** All three learners have qualifying windows at every 50k checkpoint.
- **The mix never switches itself off within 1.1M steps.** `tele_L1`'s levels 7 to 10 stay rare even for `tele_L1`. (The chat answer that it would "switch itself off" as `tele_L2` catches up was wrong for this pool.)
- **From about 150k–350k on, the pool is 379 windows** (levels 7 to 10, about 49k steps), and it serves a quarter of all training.

**Repetition.** At `train_ratio` 512, a quarter of the replayed steps is
about 141M borrowed row-steps over 1.1M env steps.
- **Level-first sampling** (`frontier.py`'s rule): level 10's 2 windows get a quarter of all draws, so each of their steps is replayed about 136,000 times. **Ruled out.**
- **Window-uniform sampling** (this design): each borrowed step is replayed about 2,900 times, against about 384 for an own step: 7.5× as often.
- To watch it, 20% of the pool (by episode) is held out. The world model's loss on held-out against trained-on windows measures memorising (M7, and logged during the run).

---

## 8. Measurements still needed before running

All of them run as `safe_job` side jobs; none is a training run.

| # | What | Data | Status |
|---|---|---|---|
| M6 | A6: world-model loss on borrowed windows vs own held-out replay | `tele_L2_650k`, `tele_L2` final; `tele_L1_650k`, `tele_L1` final for the control | a loss-on-rows tool is needed (not built) |
| M7 | A7 and the repetition gap: fine-tune the world model about 5k updates from `tele_L2_650k`, with and without the mix, on the same data | as M6 | not built |
| M1–M2 | $w=\bar g/\sqrt\nu$ for $8R$ and $6R+2B$ from the real sampler and loss; A1 and A5 | as M6 | not built |
| M3a | $\Gamma_{\rm mix}-\Gamma_{\rm plain}$, paired, by projected REINFORCE on fresh real episodes with the unshaped reward | as M6 | not built (planned in `family/frontier`, never built) |

**Decision rule.** `tele_L2_mix` runs only if A6 holds, A7 holds (own-data
loss up by at most 1%), and $\Gamma_{\rm mix}-\Gamma_{\rm plain}>0$ with its
confidence interval clear of 0 at both `tele_L2` checkpoints. `tele_L1_mix`
follows the same rule on `tele_L1`'s checkpoints.

`tele_L1`'s checkpoints exist now, so the control arm's measurements can start
before `tele_L2` finishes. `tele_L2`'s come from the current queue (its 650k
copy and final checkpoint).

---

## 9. Open weak points

1. **One step, first order.** Over a run the model, critic, pool weighting and $\nu$ co-evolve. Passing at two checkpoints is heuristic evidence for a from-scratch run, not a proof.
2. **Stand-in learners for A2.** `tele_L2`'s own episodes decide online; the stand-ins progress alike (mean level 5.2 to 5.6 at the end).
3. **Repetition over many steps.** M7 measures it at one point; the held-out gap must be logged throughout.
4. **Success selection** pulls the critic up at borrowed starts. It may be the design's real mechanism, and it shows up in the measured $\Gamma$.
5. **Context.** Borrowed rows rebuild memory from 96 steps and a zero state. The slow level's ticks count from the window's start, not the episode's, and the model may not know which achievements were already earned (a repeat-reward risk; proofs-frontier Lemma 3).
6. **Goals.** Borrowed starts begin with expired goals, so their goal mix differs from own rows'.
7. **Budget.** About 2.2M env steps in total; the budget-neutral version (§3) needs a retrain.
8. **The manager loop is unchanged** (§6.5).
9. **Health events** that cross 0.5 miscount a level, rarely.
