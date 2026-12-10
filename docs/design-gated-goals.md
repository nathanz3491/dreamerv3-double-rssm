# Two gates for goal codes (achievement clips and a minimum hold): design and proof

**Status (2026-12-09): built and queued on the box (`tools/box/run_gated.sh`):
`tele_L2_gated`, then `tele_L3_gated` (§3), after the nudge test on
`tele_L2_650k` and the pre-training checks. Measurement M-G could not decide;
the nudge test (§7) settled A5 at `tele_L2` final: the free-hit credit lowers
real score (−4.6 SE) and the game credit raises it (+2.7 SE), so the hold is
safe to first order on today's codes there. At `tele_L2_650k` the free
credit is about neutral (−0.5 SE): A5 undecided, so the decision rule is not
fully met; the queue trains anyway at the user's instruction.** Branch `family/v-telescoper`. It fixes
the two faults that design-telescoper.md §15 found in the Telescoper's
goals: the 16 codes describe common changes, not useful ones, and many
goals count as reached after a single step, with nothing done. Not for
public posts.

---

## 1. What was asked and what this design adds

The user's words, 2026-12-07:
- "we will add a gate of 'how much achievements are made a single step'
  (slope where x axis is step count and y axis is achievement count). only
  if a pile crosses the gate will be pile neter the 16 pile thingy. the gate
  should be flexible and should be changed by the AC1?"
- "shouldn't adding a gate of how much the env changes fix the idle
  loophole"
- "run analysis on the magnitude of change in the idle loophole and the
  productive pile and decide the gate"

| | The user's spec | This design | Why |
|---|---|---|---|
| Gate 1 | Only clips above an achievement rate join the 16 codes | Same. The rate counts rewards ≥ 0.5 per step | The reward is something the agent already sees. The 67-slot achievement list is not, so it is not used in training |
| Gate 1's level | Flexible, set by AC1 | Flexible, set by a running mean of the agent's own rate. AC1 does not set it | AC1 is paid for reaching goals, so it would lower the gate until goals were easy again |
| Gate 2 | A floor on how much the state changes | A **minimum hold**: no goal counts as reached before 2 ticks of the state it is measured on | The calibration the user asked for: size does not mark achievements, and a size floor acts as a clock (§6.3; design-telescoper.md §15) |

Additions, each with its reason:
- **(a) The encoder still learns from every clip; only the codes use the
  gated ones.** The reach test encodes every change the agent makes, not
  just achievement changes. An encoder trained only on achievement clips
  would meet ordinary changes out of distribution at the reach test.
- **(b) The hold applies in real play and in dreams alike.** Otherwise the
  worker would learn from dreamed hits that real play does not count.
- **(c) An optional switch measures level 2 on RSSM1's deterministic half.**
  It is off in the planned run (§2.3).

Left out: AC1 setting the gate; any size floor; any change to the managers'
loss.

---

## 2. How the two gates work

### 2.1 Gate 1: which clips train the codes

Level k learns its codes from clips of w_k steps of replay: 8 for level 2,
32 for level 3, and min(128, 127) for level 4 (`telescoper.py`, the `tvq`
block). Today a clip counts when it does not cross a life boundary
(`valid`). The gate adds:

```
n(clip)  = rewards >= 0.5 in (t, t + w]
rbar     = running mean of rewards >= 0.5 per step   # EMA, decay 0.99, from
                                                     # the batch's own rows
gated    = valid and n(clip) > rbar * w
```

- `rbar` starts at 0, so early on any clip with an achievement passes. It
  rises as the agent improves.
- `goalcodes.vq_loss` gets the second mask. Reconstruction trains the
  encoder and decoder on `valid` clips, addition (a). The commitment term,
  the codebook's moving average, and the revival of unused codes use
  `gated` clips only. `GoalBook.update` already takes a mask and leaves the
  book unchanged when a batch has no valid clip (`has`), so a batch with no
  gated clip moves no code.
- Flag: `--agent.tele.code_gate rate` (default `none`, today's behaviour).

### 2.2 Gate 2: the minimum hold

A goal counts as reached when the change since it was set has the goal as
its nearest code, with cosine above `code_reach` 0.3. Today that can happen
one step after the goal was set. The hold adds one condition:

```
reached = nearest_code(change) == goal  and  cosine > 0.3
          and  steps held >= min_hold * period(level below)
```

- With `min_hold` 2 ticks: level 2 needs 2 steps, level 3 needs 8, and
  level 4 needs 32.
- Real play: the hit line of `policy` (`telescoper.py` ~line 404) uses the
  carry's `gphase` (steps since the goal was set). Dreams: the hit line of
  the dream scan (~line 647) uses `since` (the same count), so `since` moves
  above the hit.
- Flag: `--agent.tele.min_hold 2` (default 0, today's rule).

### 2.3 Optional: measure level 2 on the deterministic half

RSSM1's feature is [deter 3,072, stoch 32 × 24]. The stochastic half is
resampled every step and moves about 7 on its own, the same for idle and
achievement hits (§6.3). `--agent.tele.code_feat deter` would make level 2's
codes and reach test use the deterministic half only. This is untested as a
reach test, so it is **off in the planned run** and would be its own
follow-up.

### 2.4 What each loss sees

| Loss | Change |
|---|---|
| World model, `tmem` (slow levels) | none |
| `tvq` (codes) | reconstruction on `valid` clips as now; commitment, EMA and revival on `gated` clips |
| Worker (AC1) goal stream | fewer hits (the hold), and goals point at achievement-type changes (gate 1) |
| Managers | none in the loss; their codes change meaning |

---

## 3. Arm and run plan

**`tele_L2_gated`**: `tele_L2`'s flags plus `code_gate rate` and `min_hold
2`. About 13–14 h on the 5090 (`tele_L2` took 13.3 h with CUDA graphs on).
It is compared with `tele_L2` (5.65 ± 0.15) and `tele_L1`, the plain agent
at the same size, batch and dreams (6.15 ± 0.17).

**One seed decides little.** Between single runs a gap under about 1.1 is
not evidence (30-world noise ±0.55). So the run is also judged on what the
gates are meant to change, read with `tools/mgr_readout.py`,
`tools/code_words.py` and `tools/gate_probe.py`:
- the share of level-2 hits that come within 1 step: today 33–61%; it
  should be 0;
- how well codes predict which achievement follows, MI(code; outcome): today
  0.10 bits at level 2;
- the manager's spread of Q across codes: today 0.005;
- whether any code leads to eating or drinking: today none does.

**Result, `tele_L2_gated` (2026-12-10; 60 worlds, mean ± SE over worlds).**

| | ungated | gated | gap |
|---|---|---|---|
| final (1.1M) | `tele_L2` 5.65 ± 0.15 | `tele_L2_gated` 5.85 ± 0.13 | +0.20 (+1.0 SE) |
| 650k | `tele_L2_650k` 5.42 ± 0.12 | `tele_L2_gated_650k` 5.53 ± 0.13 | +0.11 (+0.6 SE) |
| plain agent, final | `tele_L1` 6.15 ± 0.17 | | gated −0.30 |

No score effect: +0.20 is one SE of world noise alone, and between single
runs a gap under about 0.8 on 60 worlds is not evidence. The gated agent
also does not reach the plain agent. The readouts above (codes, Q spread,
eat/drink) say whether the gates changed the hierarchy without it showing
in score, or did not change it.

**Readout, last quarter (825k–1.1M), `tools/mgr_readout.py` and
`tools/code_words.py`, 2026-12-10.**

| | `tele_L2` | `tele_L2_gated` |
|---|---|---|
| level-2 hits within 1 step | 51% | 0 (hold verified) |
| goals reached / timed out at 16 steps | 40% / 56% | 24% / 71% |
| mean steps to a hit | 3.4 | 5.6 |
| MI(code; outcome), bits (null) | 0.102 (0.005) | 0.097 (0.006) |
| MI(code; action) per step | 0.108 | 0.034 |
| MI(code; state) | 0.375 | 0.258 |
| manager Q spread across codes | 0.0054 | 0.0039 |
| picks on the top 3 codes | 56% | 81% |
| code perplexity (of 16) | 13.5 | 14.2 |
| achievements per 100 steps: all / hit-ended | 1.89 / 1.50 | 2.01 / 2.22 |

- **Gate 2 did its job:** no free hits. The old idle code (code 9: 96% hit
  in 1.8 steps, spamming an action that does nothing) is gone.
- **Gate 1 did not make the codes more telling.** MI with the next
  achievement is unchanged (0.10 bits). There are a few more codes that
  come with wood, saplings and water (codes 14, 7, 3, 15, 0: wood
  +0.1–0.24 over the goal, 2–3 achievements per 100 steps), but together
  they get about 11% of picks.
- **The manager still cannot tell codes apart** (Q spread 0.004) and puts
  81% of its picks on three context codes: night and sleep (12), low food
  at night (5), full vitals by day (1).
- **The worker now mostly ignores the goal.** Its actions depend on the code
  3× less than before (MI 0.108 → 0.034); goals are reached less often and
  mostly time out. With the loophole closed, the goal layer lost most of
  its grip on behaviour, and the agent moved toward the plain one in score.
- **No code leads to eating.** Drinking shows up at similar rates in both
  runs.

So the bottleneck is upstream of the codes: the manager has no value
signal that separates them, so achievement codes go unpicked, and the
worker cannot reach them in 16 steps when they are picked (hit 8–27%).

**`tele_L3_gated`** (the user's addition, 2026-12-09): `tele_L3`'s flags
plus both gates, after `tele_L2_gated`; about 17–18 h (`tele_L3` took 17.5
h). Compared with `tele_L3` (5.27). Gate 1 has enough clips at level 3
(A2, §6.1). The hold there is 8 steps, two level-2 ticks; A5 was measured
for level 2's free hits only, so level 3's hold rests on the same argument
without its own measurement.

One gate alone is not queued: Theorem G shows the hold alone can lower the
worker's gain (§5.2).

**How it is built and run.**
- `telescoper.py`: gate 1 in the `tvq` block (`goalcodes.clip_achievements`,
  `goalcodes.AchievementRate`, the `gated` mask of `goalcodes.vq_loss`);
  gate 2 on the hit lines of `policy` and of the dream scan. With the
  defaults (`code_gate none`, `min_hold 0`) nothing changes, and the
  rate's state exists only in gated runs, so older checkpoints still load.
- Metrics: `tele/ach_rate` (the gate's bar, per step) and
  `tele/codes{k}/gated`, `gated_frac` (gated clips per batch, and their
  share of valid clips).
- Tests: `dreamerv3/test_gated_goals.py` (gate 1). Gate 2 is checked end to
  end by `tools/hold_check.py` on a run's replay: no hit-ended goal segment
  shorter than the hold. On ungated `tele_L2` with `--hold 2` it must fail.
- The queue, `tools/box/run_gated.sh` (box copy `~/run_gated.sh`, code
  `~/vgated`): waits for the 650k nudge test and stops if A5 fails there;
  runs the unit tests, the `hold_check` self-test, and a tiny 3,000-step
  GPU run of each depth, resumed once from its checkpoint and checked with
  `hold_check`; then trains both runs with `tele_L2`'s crash and stall
  handling, scores each on 60 worlds and its 650k checkpoint too. Events
  go to `telemon`.
- What the first launch (2026-12-09) actually checked: the unit tests (15
  passed) and the gated agent's checkpoint reload. Its `hold_check`
  self-test crashed on `tele_L2`'s older config and was redone by hand (it
  flags 23,329 of 45,990 `tele_L2` hits, 51%, as held under 2 steps). Its
  smoke runs saved no replay, because `run.save_every` counts seconds and
  they ran for 2 minutes, so the hold was not checked on them; it is checked
  on `tele_L2_gated`'s own replay once the run saves. Both are fixed in the
  repo's script (smoke saves every 20 s; `hold_check --min-hits 1`; a crash
  exits 1, a failed check 3).
- `tele_L2_gated` died at its first train step with CUDA graphs on and with
  them partly on (exit 134/139, `CUDA_ERROR_LAUNCH_FAILED`, as `tele_L4`
  did), and trains with them off from 18:05, at about 18 steps/s (~17 h).
  On its first saved replay `hold_check` found 460 level-2 hits, none held
  under 2 steps: the hold works in real play. At 22k steps gate 1 passes
  about 6% of valid level-2 clips (54 a batch), the bar is 0.008
  achievements a step, and the codes stay in use (perplexity 14.8 of 16).

---

## 4. Proof setup and assumptions

The setting is `proofs-frontier.md` §0: the agent-state MDP with the unshaped
Craftax reward, `J(θ)` the discounted game return, and the optimizer AGC →
`scale_by_rms` → momentum → lr. One update's lookahead gain is
$\Gamma=\langle\nabla J,\ \bar g/\sqrt\nu\rangle$ (proofs-frontier Lemma 2).

**The worker's gradient.** The actor follows
$\hat A=\hat A_{\rm game}+w\,\hat A_{\rm goal}$ with $w=0.5$
(`imag_loss_streams`). The goal advantage is
$\hat A_{\rm goal}=(R^\lambda_{\rm goal}-V_{\rm goal})/S$, where $S$ is the
P95−P5 spread of goal returns, floored at 1 (`retnorm: perc`).
- In `tele_L2`'s last quarter $S=8.7$, so the floor does not bind.
- The goal advantage's mean size is 0.074 against the game's 0.051. At
  weight 0.5 the goal stream carries about 42% of the actor's advantage
  magnitude.

The worker follows level 2's goal only, so only level 2's hits enter its
gradient. The goal reward is `goal_reward` × the change in cosine to the
code, plus `reach_bonus` 1 on a hit. Split it as
$r_{\rm goal}=r_{\rm free}+r_{\rm rest}$, where $r_{\rm free}$ is the reach
bonus on hits within one step of the goal being set, the hits the hold
removes.

**Assumptions.**

| | Assumption | Status |
|---|---|---|
| A0 | The posterior latent is Markov. | as proofs-frontier |
| A1 | Adam's second moment is at its steady state, the momentum mean is $\bar g$, AGC is inactive. Each arm has its own $\nu$. | as proofs-frontier; not measured here |
| A2 | Gate 1 leaves enough clips to train the codes at every level. | **checked on old replay** (§6.1): levels 2–3 yes, level 4 thin |
| A3 | Achievement clips of one type look alike in RSSM1's state, and different types look different. | **checked on fresh play: holds for wake-up, drink and plant, not for wood, table and sapling** (§6.2) |
| A4 | Within one update the critic and $S$ are held fixed. | first-order convention |
| A5 | The free-hit credit does not point along the game gradient: $a_{\rm free}\le0$. | **holds at `tele_L2` final** (nudge test, §7): the free direction lowers score, −0.091 ± 0.020 per life (−4.6 SE). **Undecided at `tele_L2_650k`**: −0.010 ± 0.019 (−0.5 SE). M-G could not decide. Checked on today's codes only (weak point 10) |
| A6 | The remaining goal credit does not point against it: $a_{\rm rest}\ge0$. | not decided for today's codes (M-G leans positive, +0.6 and +1.7 SE); not measurable for gated codes before a run; matters little while κ ≈ 1 |
| A7 | Removing free bonuses does not widen the goal-return spread: $\kappa=S_{\rm old}/S_{\rm new}\ge1$. | **holds** (M-G): κ = 1.01–1.03 |

---

## 5. What the proof shows

### 5.1 Lemma S: the goal gradient splits by reward

Under A4, the λ-return is linear in the rewards, given the fixed critic. The
REINFORCE estimate $\nabla\log\pi\cdot\hat A$ is linear in the return. So the
goal stream's mean gradient splits exactly:
$\bar g_{\rm goal}=\frac1S\,(G_{\rm free}+G_{\rm rest})$, where $G_X$ is the
mean gradient from $r_X$'s share of the returns. The baseline and bootstrap
terms do not depend on which rewards are deleted, so they cancel in any
difference between arms. $\square$

### 5.2 Theorem G: when the minimum hold raises the worker's gain

Write $P=\mathrm{diag}(1/\sqrt\nu)$,
$a_{\rm free}=\langle\nabla J,PG_{\rm free}\rangle/S_{\rm old}$,
$a_{\rm rest}=\langle\nabla J,PG_{\rm rest}\rangle/S_{\rm old}$, and
$\kappa=S_{\rm old}/S_{\rm new}$. Under A1 and A4, the hold changes one
update's gain by

$$\Gamma_{\rm hold}-\Gamma_{\rm now}=w\,\big[(\kappa-1)\,a_{\rm rest}-a_{\rm free}\big].$$

*Proof.*
1. Lemma S gives $\bar g_{\rm now}=\bar g_{\rm game}+\frac{w}{S_{\rm old}}(G_{\rm free}+G_{\rm rest})$.
2. The hold deletes $r_{\rm free}$, and $S$ becomes $S_{\rm new}$:
   $\bar g_{\rm hold}=\bar g_{\rm game}+\frac{w}{S_{\rm new}}G_{\rm rest}$.
3. Subtract, take $\langle\nabla J,P\,\cdot\rangle$, and use
   $\frac{1}{S_{\rm new}}=\frac{\kappa}{S_{\rm old}}$. $\square$

**Reading it.**
- **If A5, A6 and A7 hold, the hold never lowers the gain**, and it raises
  it if either $a_{\rm free}<0$ or ($\kappa>1$ and $a_{\rm rest}>0$).
- **The hold alone can hurt.** If the remaining goal credit points against
  the game ($a_{\rm rest}<0$), a narrower spread ($\kappa>1$) amplifies it.
  §15 suggests today's codes may be like this: they steer the worker toward
  goals no better than average. That is why the hold comes with gate 1,
  whose job is to make $a_{\rm rest}\ge0$, and why it is not run alone.
- **The free hits are a large share.** On fresh play, 33–61% of level-2
  hits come within 1 step (§6.3), and 24–27% of dreamed hits (§7), so
  $G_{\rm free}$ is not small. Removing them barely narrows $S$: M-G
  measured $\kappa=1.01$–$1.03$, so the first term is near zero and the
  hold's gain is about $-w\,a_{\rm free}$. Only A5 decides its sign. The
  nudge test found $a_{\rm free}<0$ at `tele_L2` final (§7), so there the
  hold raises one update's gain, by about a fifth of what the game credit
  gains.
- Removing a hit also keeps the goal from being re-picked, which changes the
  goal sequence in later steps. That is a multi-step effect outside the
  one-step gain (weak point 5).

### 5.3 Proposition C: where gated codes can point

`GoalBook.update` keeps, per code $j$, a moving use share $s_j$ and a moving
sum $T_j$, both with decay $d=0.99$, and sets the code to
$e_j=\mathrm{unit}(T_j/s_j)$. An unused code jumps to one encoded clip. With
gate 1, every encoding that enters $T_j$, and every revival, is a gated
clip's. So after $n$ updates since code $j$'s start or last revival,

$$T_j = d^{\,n}\,T_j^{(0)} + \sum_m c_m z_m,\qquad c_m\ge0,$$

where each $z_m$ is a gated clip's encoding.

*Proof.* By induction over updates: each update multiplies $T_j$ by $d$ and
adds a nonnegative multiple of the mean of the gated encodings assigned to
$j$. A revival replaces $T_j$ by a gated encoding times $1/16$. $\square$

**Reading it.** After 500 updates without a revival the starting term
weighs under 0.7%, and a run has about 550,000 updates (`train_ratio` 512,
1,024 steps per batch). So every code points along a positive mix of changes
that came with achievements. No code can settle on "walked on grass at
dusk", the kind that took most codes today (design-telescoper.md §15).

What it does not give:
- that each achievement type gets its own code (that is A3 and how k-means
  settles, §6.2);
- that ordinary changes stay away from the codes at the reach test (the
  false-reach rate, §6.2).

### 5.4 What the proof does not claim

- **No score claim.** The one-step gain is first order; over a run the
  codes, the critic, the managers and $\nu$ move together.
- **No manager claim.** Manager i scores code c by the critic's game value
  given c, plus its parent's goal value (`telescoper.py`, manager loss).
  Today those values differ by about 0.005 across codes. Codes that lead to
  different achievements could separate them, but nothing here shows it.
  `tele/mgr*_qspread` is watched, not predicted.
- **Gate 1's main effect, a better menu, has no gain theorem.** Proposition
  C says where codes can point; A3 says whether achievement types can be
  told apart there. Whether the worker then gains is $a_{\rm rest}$ for the
  gated codes, which exists only after a run.

---

## 6. Checks on old data

### 6.1 A2: how many clips pass gate 1

`tools/gate_supply.py` on `tele_L2`'s and `tele_L4`'s full replay, with the
bar set from each quarter's own rate:

| level (clip) | share passing | gated clips per batch | bar (achievements per clip) |
|---|---|---|---|
| 2 (8 steps) | 10–14% | 95–131 | 0.11–0.15 |
| 3 (32 steps) | 30–38% | 228–290 | 0.45–0.61 |
| 4 (127 steps) | 26–41% | 2–3 | 1.8–2.4 |

Levels 2 and 3 have plenty. Level 4 gets 2–3 clips a batch, about 1.4M over
a run but heavily overlapping, so its codes move slowly. A2 holds for levels 2–3. The planned run
has only level 2.

### 6.2 A3: do achievement clips cluster by type?

`tools/ach_clusters.py` on a fresh 30,000-step `tele_L2` probe (108 lives).
It takes the 8-step change of RSSM1's deterministic half around each
achievement and labels it with the achievement's type, using the env's
67-slot list for analysis only. Six types had at least 15 events (530
clips). Raw state changes stand in for the learned encoder.

| | result | chance |
|---|---|---|
| mean cosine, same type vs different types | 0.062 vs 0.004 | — |
| nearest-type-centroid accuracy, held out | 0.48 | 0.22 (commonest type) |
| 16-cluster k-means purity | 0.44 | 0.19 |

Recall by type, held out:

| `wake_up` | `collect_drink` | `place_plant` | `collect_wood` | `place_table` | `collect_sapling` |
|---|---|---|---|---|---|
| 0.95 | 0.74 | 0.53 | 0.25 | 0.22 | 0.14 |

**A3 holds for half the types.** Waking, drinking and planting leave a
distinct trace in the state. Wood, table and sapling do not (0.14–0.25,
where chance among six is 0.17). They all come from facing a tree or grass
and pressing `do`, and the 8 steps around them are mostly walking. So
gated codes can be expected to include a drink code, the one §15 found
missing, while wood, table and sapling may share codes.

**False reaches** with the six type centroids as codes and the 0.3 floor:
- 9.0% of 8-step changes with no achievement (n = 25,102) would count as
  reaching some type;
- only 29% of achievement changes reach their own type.

Raw cosines are small (same-type mean 0.06), so the 0.3 floor is strict in
this space. The learned encoder works in 64 dimensions, where real changes
match their nearest code at about 0.38 (`goalcodes.py`). These two rates
are a stand-in, not a forecast.

### 6.3 Gate 2: is a 2-tick hold the right length?

`tools/gate_probe.py`, 30,000 fresh steps each with `tele_L2`, `tele_L3` and
`tele_L4` (design-telescoper.md §15 has the full readout):

| | `tele_L2` | `tele_L3` | `tele_L4` |
|---|---|---|---|
| level-2 hits | 615 | 940 | 1,060 |
| within 1 step | 33% | 35% | 61% |
| idle hits blocked by a 2-step hold | 96% | 91% | 91% |
| achievement hits blocked by a 2-step hold | 8.5% | 3.0% | 0.0% |
| achievement hits blocked by a 3-step hold | 17% | 12% | 7.1% |
| does size mark an achievement? AUC at equal spans (0.5 = no) | 0.40–0.62 | 0.49–0.61 | 0.32–0.59 |

At level 3 (`tele_L3`, 2 ticks = 8 steps) the hold blocks 89% of idle hits
and 7.7% of achievement hits. Level 4 had 7 hits, too few to calibrate; it
takes the same 2-tick rule.

---

## 7. What still has to be measured before running

| # | What | Data | Status |
|---|---|---|---|
| M-G | $a_{\rm free}$, $a_{\rm rest}$ and $\kappa$ for today's codes: split the dreamed goal reward into hits within one tick and the rest, compute each part's actor gradient through the real sampler and loss, and project it on an independent estimate of $\nabla J$ (projected REINFORCE on fresh real episodes, as in proofs-frontier M3a) | `tele_L2_650k`, `tele_L2` final | run 2026-12-07 (`tools/mg_measure.py`), then again with 10× the real games: **cannot decide**, the sanity check failed both times (below) |
| Nudge | The sign of $\langle\nabla J,v_X\rangle$ for the game and free directions, from paired real play with the actor nudged both ways along each | `tele_L2` final, `tele_L2_650k` | run 2026-12-08 and 12-09 (`tools/nudge_test.py`): **A5 holds at the end, undecided at 650k**; the control passes at both (below) |

**How `tools/mg_measure.py` measures it.**
1. **Dreamed gradients.** On 512 replay batches of 8 × 129 steps, the loss
   runs in a measurement mode that training never sets (`_mg_capture`). It
   returns the actor's dreamed advantage split three ways, $c_{\rm game}$,
   $c_{\rm free}$ and $c_{\rm rest}$, with the stored normalisers read, not
   updated. They sum exactly to the advantage training uses (Lemma S).
   Each part's actor gradient is taken w.r.t. the actor's parameters only.
   Odd and even batches are kept apart, so the cosine between the halves
   shows how settled each gradient is.
2. **Adam's preconditioner.** $P=1/\sqrt{\hat\nu}$, read from the
   checkpoint's optimizer state.
3. **The game gradient, from real play.** Fresh lives with the same
   checkpoint: 120,000 steps recorded by `tools/gate_probe.py` (about 430
   lives) in the first run, 1.2M steps played on the GPU by `--play`, 64
   games at once (about 4,300 lives), in the second. Per life,
   $g_l=\nabla\sum_t(G_t-V(s_t))\log\pi(a_t|x_t)$, where $G_t$ is the
   unshaped reward still to come in that life and $V$ the critic's game
   value, a baseline that does not depend on the action.
   $a_X=\sum_l\langle g_l,PG_X\rangle/\text{steps}$, with a standard error
   clustered by life.
4. **Sanity check.** $a_{\rm game}$, the game stream's own projection, must
   come out positive. If it does not, the real-play estimate is too noisy to
   judge $a_{\rm free}$.

For the 650k checkpoint, replay rows come from `tele_L2`'s replay before
step 666,840. A row starts from a zero state (the stored replay context is
not on disk), and dreams start in its last 32 steps, after 96 steps of
warm-up.

**Result (2026-12-07): M-G cannot decide; the sanity check failed in both
runs.** The first run (CPU, about 430 lives per checkpoint) was too noisy.
The second played 10× the real games on the GPU (1.2M steps, about 4,300
lives per checkpoint, 1 h 43 min for both) with the same 512 dream batches.

| | `tele_L2` final, 1× | `tele_L2` final, 10× | `tele_L2_650k`, 1× | `tele_L2_650k`, 10× |
|---|---|---|---|---|
| real play | 119,856 steps, 426 lives | 1,189,383 steps, 4,303 lives | 119,795 steps, 435 lives | 1,188,567 steps, 4,326 lives |
| free hits per dream (of all hits) | 0.39 of 1.62 (24%) | same | 0.79 of 2.92 (27%) | same |
| dreamed gradients settled? cosine of halves, game / free / rest | 0.75 / 0.82 / 0.93 | 0.78 / 0.80 / 0.93 | 0.75 / 0.80 / 0.78 | 0.70 / 0.83 / 0.86 |
| κ | 1.014 | 1.013 | 1.036 | 1.034 |
| **$a_{\rm game}$ (sanity: must be > 0)** | **−1.81 ± 3.34** | **−0.87 ± 1.21** | **3.48 ± 2.18** | **−1.16 ± 0.71** |
| $a_{\rm free}$ | −0.71 ± 0.45 | 0.12 ± 0.14 | 0.15 ± 1.37 | −0.30 ± 0.40 |
| $a_{\rm rest}$ | 3.08 ± 3.27 | 0.70 ± 1.09 | −4.17 ± 1.85 | 1.09 ± 0.65 |
| Theorem G, $(\kappa-1)a_{\rm rest}-a_{\rm free}$ | 0.75 ± 0.46 | −0.11 ± 0.14 | −0.30 ± 1.41 | 0.34 ± 0.42 |

(± is one standard error, clustered by life.)

- **The dreamed side is fine.** 512 batches settle every gradient (half
  cosines 0.70–0.93).
- **10× the games cut the errors by 2.8–3.4×**, close to the expected
  $\sqrt{10}\approx3.2$. The estimator's noise behaves as it should.
- **The first run's leanings were noise.** $a_{\rm free}$ at the end went
  from −1.6 SE to +0.9 SE; $a_{\rm rest}$ at 650k went from −2.3 SE to
  +1.7 SE.
- **$a_{\rm game}$ is still not positive, and now leans the wrong way:**
  −0.7 SE at the end, −1.6 SE at 650k, about −1.8 SE taken together. With
  more games it moved away from positive, not toward it. So this is
  probably not noise. Either the dreamed game gradient does not point where
  real play's score gradient points at these checkpoints (bias,
  proofs-frontier Lemma 3), or the true gradient is too small to see near
  where training stopped. More real games will not fix either.
- **The decision rule is not met.** $a_{\rm free}$'s interval is not clear
  of positive values at either checkpoint (95%: −0.15 to 0.39 at the end,
  −1.09 to 0.49 at 650k). Nothing here says the free credit helps score
  either.
- **κ is close to 1** (1.01–1.03), confirmed. Theorem G reduces to about
  $-a_{\rm free}$: the hold's one-step effect is whatever the free credit
  does, nothing more.
- **What M-G can still say:** nothing about the sign of the hold's effect.
  Projection on real-play REINFORCE is the wrong tool for these
  checkpoints.

**The nudge test (`tools/nudge_test.py`), a direct check of A5.** Instead of
estimating $\nabla J$ and projecting, it measures the score change along
each direction. For $v_X=PG_X$ (M-G's steps 1–2), it plays real lives with
the worker's actor at $\theta+\epsilon v_X$ and at $\theta-\epsilon v_X$:

$$\Delta J_X=J(\theta+\epsilon v_X)-J(\theta-\epsilon v_X)=2\epsilon\,\langle\nabla J,v_X\rangle+O(\epsilon^3).$$

- **Symmetric pair:** the second-order term cancels, so $\epsilon$ can be
  larger than a one-sided test allows.
- **Same worlds, same random draws:** lives run in rounds of $K$ at once;
  round $r$, slot $k$ plays the world of seed $s+rK+k$, and the policy's
  sampling keys follow the round's step count. The two arms take the same
  actions until the nudge first changes one. With no nudge the two arms give
  identical lives (smoke test on `tele_L2`, 2026-12-08: 4 of 4 identical,
  paired difference exactly 0). But at a useful push the arms split early:
  median 7–13 steps at KL 0.01, against lives of about 220 steps. So the
  pairing removes only part of the noise, and the test's power comes from
  the number of lives and the size of the push.
- **Push size:** $\epsilon$ is set per direction so the nudged policy is a
  fixed mean KL (default 0.05 nats) from the checkpoint's, on the states of
  a calibration round. The signal grows like $\sqrt{\rm KL}$ while the
  noise, once the arms split early, barely changes, so 0.05 gives about 2.2×
  the signal of 0.01. On `tele_L2` final with 512 dream batches, KL 0.05
  took 8.2 Adam updates of the game stream alone, or 65 of the free stream
  ($\epsilon/\text{lr}$, ignoring momentum and AGC). The 32-batch smoke test
  gave smaller counts because its noisier mean gradients are longer.
- **Reading it:** $\Delta J_{\rm free}\le0$ with its 95% interval clear of
  positive values is A5, and the hold is safe to first order;
  $\Delta J_{\rm free}>0$ clear of 0 means the hold removes credit that
  raises score. Unlike M-G, this verdict does not rest on the control. The
  game pair, $\Delta J_{\rm game}$, shows whether the dreamed game direction
  raises real score (M-G's bias question) and how large an effect this push
  can show.

**Result (2026-12-08, `tele_L2` final): A5 holds and the control passes.**
4 arms × 4,096 lives (64 rounds of 64 games), KL 0.05, the same 512 dream
batches as M-G; 3 h 16 min on the GPU.

| | game direction | free direction |
|---|---|---|
| push, in Adam updates of that stream alone | 8.2 | 65 |
| mean return per life, $+\epsilon$ / $-\epsilon$ | 4.475 / 4.418 | 4.395 / 4.485 |
| **$\Delta J$, paired** | **+0.056 ± 0.021 (+2.7 SE)** | **−0.091 ± 0.020 (−4.6 SE)** |
| 95% interval | +0.015 to +0.097 | −0.130 to −0.052 |
| achievements per life, $+$ minus $-$ | +0.053 ± 0.022 | −0.090 ± 0.021 |
| SE if unpaired | 0.026 | 0.026 |
| lives identical in both arms | 0.05% | 0.2% |
| median steps before the arms split (lives ≈ 277) | 14 | 22 |
| slope $\langle\nabla J,v_X\rangle=\Delta J/2\epsilon$ | +85.6 | −17.5 |

- **The control passes.** The dreamed game direction raises real score
  (+2.7 SE) and achievements (+2.4 SE). So M-G's negative $a_{\rm game}$ was
  the REINFORCE projection's fault, not the dreamed direction's, and this
  test can see an effect of this size.
- **A5 holds at the end of training.** The free direction lowers score
  (−4.6 SE) and achievements (−4.4 SE); nearly all of the return change is
  achievements.
- **Per update, the free credit costs about a fifth of what the game credit
  gains.** Under A1 one update moves the actor by lr·$v_X$ per stream, so a
  stream's first-order gain per update is lr·$\langle\nabla J,v_X\rangle$:
  +0.0034 return for game, −0.0007 for free. With κ ≈ 1.01, Theorem G puts
  the hold's gain at about +0.0007 per update, 20% of the game stream's.
  The rest stream was not nudged; its term, $(\kappa-1)a_{\rm rest}$, is
  under 2% of $a_{\rm rest}$ at this checkpoint.
- **Steep but short.** At the same KL the free direction moves score more
  (−0.091) than the game direction does (+0.056): per unit of behaviour
  change it points downhill more steeply than the game credit points uphill.
  It costs less per update only because an update moves the policy along it
  8× less.
- **Pairing helped less than hoped.** Paired errors are 21–25% below
  unpaired (about 40% less variance); the arms split after a median of
  14–22 steps.
- **Not covered:** the rest direction, the gated agent's own codes (weak
  point 10), and anything beyond one update (weak points 1 and 6).

**Result (2026-12-09, `tele_L2_650k`): A5 undecided; the control passes.**
Same settings (replay rows from before step 666,840); 3 h 13 min.

| | game direction | free direction |
|---|---|---|
| push, in Adam updates of that stream alone | 9.7 | 16 |
| mean return per life, $+\epsilon$ / $-\epsilon$ | 4.257 / 4.174 | 4.199 / 4.208 |
| **$\Delta J$, paired** | **+0.083 ± 0.019 (+4.4 SE)** | **−0.010 ± 0.019 (−0.5 SE)** |
| 95% interval | +0.046 to +0.121 | −0.046 to +0.027 |
| achievements per life, $+$ minus $-$ | +0.085 ± 0.020 | −0.020 ± 0.019 |
| SE if unpaired | 0.024 | 0.025 |
| lives identical in both arms | 0.10% | 0.15% |
| median steps before the arms split | 13 | 18 |
| slope $\langle\nabla J,v_X\rangle$ | +107.7 | −7.5 ± 14.3 |

- **The control passes again**, more clearly (+4.4 SE).
- **The free credit is close to neutral at 650k.** Its push lowers score by
  only −0.5 SE. Per update: +0.0043 return for game, −0.0003 ± 0.0006 for
  free, so the free credit's effect lies between −33% and +19% of the game
  credit's gain (95%).
- **It moves the policy 4× more per update than at the end** (16 updates
  for KL 0.05 against 65), yet changes score less. The free hits went from
  about neutral mid-training to clearly harmful by the end.
- So the hold's one-step gain is about 0 at 650k (anywhere from −19% to
  +33% of the game credit's) and about +20% at the end.

**Decision rule.** `tele_L2_gated` runs when A5 holds, the free direction's
effect on score $\le0$ with its 95% interval clear of positive values, at
both checkpoints. M-G could not test it; the nudge test does. Met at
`tele_L2` final (2026-12-08); **not met at `tele_L2_650k`** (2026-12-09):
undecided, the interval reaches +0.027. The queue was set to stop only on
a clear failure, at the user's instruction to train after this test, so it
went on to train.
A2 holds for level 2. A3 holds for half the common types (§6.2), which the
user accepts or rejects before the run. $a_{\rm rest}$ for today's codes is
reported but does not gate the run: the run exists to change it.

---

## 8. Known weak points

1. **One step, first order.** Theorem G is about one update with the
   critic, $S$ and $\nu$ held fixed.
2. **Gate 1's benefit is not proven**, only where codes can point (§5.4).
3. **False reaches.** The encoder still sees every change; an ordinary
   change can lie nearest an achievement code with cosine above 0.3. On raw
   state changes, 9% of quiet 8-step changes would count (§6.2); the
   learned encoder's rate is unknown.
4. **Half the types blur together.** Wood, table and sapling do not
   separate in RSSM1's state (§6.2). Training the encoder on gated clips
   only might separate them better, but it would leave ordinary changes out
   of its training (addition (a) chose the opposite). This is an open choice
   for a second run.
5. **Only achievements the agent already gets can have codes.** Gate 1 makes
   no stone code if the agent never mines stone.
6. **The hold changes goal sequences.** A goal that is not hit stays set
   until the cap or the level above changes it; Theorem G does not see that.
7. **`wake_up` is semi-automatic.** It comes from sleeping through the night,
   and it separates best of all (recall 0.95), so it will claim a code.
8. **Only rewards ≥ 0.5 count.** Health changes (±0.1) do not.
9. **One seed** (§3).
10. **A5 is checked on today's codes.** Gated codes point at achievement
    changes (Proposition C), so a one-step hit on one may be a real
    achievement rather than idling. Whether their free hits also point
    downhill can only be measured after a gated run; the hold's safety
    there carries over from today's codes, not from a measurement.
