# The manager on a known menu: 16 goals with plain-word meanings (diagnostic)

**Status (2026-12-10): answered offline (§7); the full GPU run
(`tools/box/run_known.sh`) was cancelled before it started, at the user's
word that this should be a small experiment.** Verdict: the manager can
choose; its picks barely change what the worker does, so there is little to
choose. Built, unit-tested and smoke-run, in case a full run is wanted. Branch
`family/v-telescoper`. A diagnostic: its goals carry game knowledge, so it
is not a contender and its score is not compared with honest runs as one.
Not for public posts.

## 1. Why

The user, 2026-12-10, after the gated readout: "seems like a manager skill
issue. investigate and run a experiment what they do using a known 16 piles
to choose from. (the piles need to be translated too natural lang)."

What points at the manager:
- **`tele_L2_gated`** (design-gated-goals.md §3): the manager's value
  spread across its 16 codes is 0.004, it puts 81% of picks on three
  situational codes, and the codes that come with wood, saplings and water
  get about 11% of picks.
- **The old named-goal manager (design-manager.md, v1.2)** scored goals the
  same way, by the critic's value of the state with each goal. With 13
  tech-tree goals it favoured goals it could not complete: iron pickaxe,
  iron sword and diamond took 50–60% of picks around 800k.

The learned codes cannot settle it: if the manager ignores them, either the
manager cannot value goals, or the codes are not worth valuing. A menu whose
options are known to differ separates the two.

## 2. What changes

`tele_L2_known` = `tele_L2_gated`'s flags with level 2's 16 learned codes
replaced by the 16 goals below (`--agent.tele.goals known
--env.craftax.known_obs True`). Worker, critic, manager loss, the 2-step
hold and the 16-step cap are unchanged. Gate 1 has nothing to gate (no
codes).

Each goal is one quantity read off the observation vector
(`dreamerv3/craftax_known.py`), and it is reached when that quantity has
risen by one unit since the goal was set. Real play reads the observed
quantity; dreams read a head that predicts the 16 quantities from RSSM1's
(stop-gradient) state, trained on the observed ones (`khead`, loss `tknown`),
and count a predicted rise of half a unit. Progress, for the worker's goal
reward, is the rise clipped to [0, 1].

| goal | in words | quantity | happens within 16 steps in `tele_L2_gated`'s play |
|---|---|---|---|
| wood | chop a tree for wood | wood count | 18.7% |
| sapling | pick up a sapling | sapling count | 25.0% |
| plant | plant a sapling | minus the sapling count | 7.3% |
| drink | drink water | drink meter | 8.4% (8.3% when thirsty) |
| eat | eat (a cow or a plant) | food meter | 1.1% (1.4% when hungry) |
| sleep | sleep to restore energy | energy meter | 24.1% |
| table | get next to a crafting table | table in the 8 tiles around | 10.6% |
| wood_pickaxe | make a wood pickaxe | holds a pickaxe | 0.04% |
| wood_sword | make a wood sword | holds a sword | 0 |
| stone | mine stone | stone count | 0.02% |
| place_stone | place a stone block | minus the stone count | 0 |
| furnace | get next to a furnace | furnace in the 8 tiles around | 0 |
| coal | mine coal | coal count | 0 |
| iron | mine iron | iron count | 0 |
| stone_pickaxe | make a stone pickaxe | holds a stone pickaxe | 0 |
| stone_sword | make a stone sword | holds a stone sword | 0 |

(The last column is `tools/known_rates.py` on the last 100 replay chunks of
`tele_L2_gated`, 91,739 start steps: how often the quantity rises within 16
steps of a random step, with no goal steering toward it. "Thirsty" and
"hungry": the meter at 4 or less of 9.)

## 3. The claim

The manager follows only Q(s, c) = V_game(s, goal c, phase 0), the critic's
game value of the state with goal c just set (`telescoper.py`, manager
loss). So it can choose well only if (A) the worker can reach some goals,
(B) reaching them changes the game return within the critic's horizon, and
(C) the critic's value tells the goals apart.

**A flat value spread alone is not a skill problem** (raised by a side
agent, 2026-12-10). The critic values the rest of the life, about 333 steps
at this discount, and a goal lasts at most 16, so even a useful goal may
move that value only a little. If the goals' real effect on the rest of the
life is as small as the value spread, the signal is faint and the manager
cannot be blamed. So (B) is measured, in the same unit as the manager's
values (spreads of the game return, `train/game/rscale`): on old play below
(§4), and in the run on its own picks (`tools/known_readout.py` part 2).

**If (A) and (B) hold, a manager without a skill problem shows:**
1. a value spread across goals of the same order as the outcome gaps its
   picks lead to (at least a third of the largest gap);
2. need-tracking: drink, eat and sleep picked at least 2× as often when
   their meter is low as when it is not;
3. under 20% of picks on goals reached on under 1% of their picks.

**Reading:**
- (A) and (B) hold, and 1–3 fail: the manager does not see a signal that is
  there, a manager skill problem, whatever the menu.
- 1–3 hold: the manager can choose; the learned menu was the problem.
- (B) fails in the run (outcome gaps no larger than about twice the value
  spread): the signal is too faint for a value over the whole life; the
  manager's objective, not its skill, would be the next thing to change
  (for example a shorter horizon for its values).
- (A) fails (no goal reached on over 20% of its picks): the test says
  nothing about the manager.

## 4. Assumptions checked on old data

- **(A), partly.** With no steering at all, seven goals happen within 16
  steps on 1–25% of starts (table above). A worker paid to reach them
  should do better. Nine are about 0: this agent never makes a tool. They
  are left in on purpose: a skilled manager learns not to pick them, and
  v1.2's manager did not.
- **(B), measured on old play** (`tools/known_effects.py` on the last 200
  replay chunks of `tele_L2_gated`: 198,576 steps, 720 lives; game return
  spread 4.37; mean return still to come 0.57 and 180 steps of life). Starts
  where the goal's quantity rose within 16 steps, against starts where it
  did not, ± over lives:

  | goal | gap in return still to come, spreads | gap in life left, steps |
  |---|---|---|
  | wood | +0.180 ± 0.010 | +6 ± 5 |
  | sapling | +0.058 ± 0.009 | +4 ± 4 |
  | table | +0.055 ± 0.010 | −9 ± 5 |
  | plant | −0.003 ± 0.010 | −3 ± 5 |
  | sleep | −0.054 ± 0.007 | −6 ± 4 |
  | drink | −0.096 ± 0.012 | +14 ± 5 |
  | drink, when thirsty | +0.034 ± 0.010 | +28 ± 6 |
  | eat, when hungry | +0.206 ± 0.015 | +96 ± 17 |
  | sleep, when tired | +0.071 ± 0.045 | +25 ± 49 |

  The gaps are 8–50× `tele_L2_gated`'s value spread of 0.004, and eating
  when hungry adds about 96 steps of life. Observational: drinking or
  sleeping when not in need goes with later, emptier parts of a life (a
  life's first drink pays an achievement, later ones do not), and wood goes
  with forests. So these are the size of the signal a critic could pick up,
  not causal effects. A 16-step goal is not too short to matter at this
  scale; the run's own gaps decide.
- **(C)** is what the run measures.

## 5. Readout and run

- `tools/known_readout.py`: per goal in words, the share of picks, how often
  a pick was reached, the mean hold, and for the meters the pick rate when
  low against when not; the share of picks on unreachable goals; what the
  picks led to (return still to come after picking a goal, minus after the
  other picks in the same state, in spreads) next to the manager's own value
  spread; the manager's entropy and pick perplexity per quarter, and the
  head's error (`tele/known_abserr`).
- `tools/known_effects.py` on the run's play, as in §4.
- `tools/mgr_readout.py` and `tools/code_words.py` for the comparison with
  `tele_L2_gated` (MI with state, action and outcome).
- Score: 60 worlds, secondary, and not as a contender.
- The queue `tools/box/run_known.sh` waits for `tele_L3_gated`'s queue,
  trains 1.1M steps with `tele_L2_gated`'s crash handling (CUDA graphs on
  first, as `tele_L3_gated` runs; off if they fail, as `tele_L2_gated`
  needed), scores the run and runs the readouts.

## 6. Weak points

1. **Game knowledge in the goals.** Diagnostic only.
2. **The head can be wrong in dreams.** A predicted rise of half a unit is a
   hit; `tele/known_abserr` is watched. Real play is exact.
3. **Table and furnace flags are reached by walking.** "Get next to a
   table" counts an old table.
4. **No "no goal" option.** The manager must always pick one of the 16.
5. **One seed**, like the gated runs.

## 7. The small experiment (offline, CPU, 2026-12-10)

`tools/manager_offline.py`, no agent training. Two parts, one per side of
the question.

**Part 1: does what the manager picks change what happens?** Real picks of
the learned-code runs (last 150 replay chunks each). Within each of up to
256 states (8 yes/no facts: thirsty, hungry, tired, has wood, by a table,
water within 2 tiles, a tree within 2, a cow in view), how much the known
events in the 16 steps after a pick differ between codes, beyond what
shuffling the codes within the state gives:

| beyond chance, std across codes | `tele_L2_gated` (10,666 picks) | `tele_L2` (12,846 picks) |
|---|---|---|
| sleep | 5.3 points (rate 21%) | 13.2 (23%) |
| wood | 2.8 (19%) | 3.6 (16%) |
| sapling | 2.3 (26%) | 5.1 (19%) |
| table | 2.0 (11%) | 3.1 (8%) |
| plant | 2.0 (8%) | 2.7 (6%) |
| drink | 0.8 (9%) | 1.8 (7%) |
| eat | 0.2 (1%) | 0.3 (1%) |
| return still to come | 0.100 spreads | 0.107 spreads |

- **Picks steer little.** Choosing one code over another moves wood,
  saplings or a table by 2–3 points, drinking by under 1 and eating by 0.2,
  in the gated run; the ungated worker followed its codes a little more
  (sleep most).
- **The value of choosing, through these events, is about the critic's
  spread.** Steering times what each event is worth (§4): wood 0.028 ×
  0.18 ≈ 0.005, table 0.020 × 0.055 ≈ 0.001, eating when hungry 0.002 ×
  0.21 ≈ 0.0004, drinking when thirsty under 0.0003, sleep 0.053 × (−0.05
  to +0.07) ≈ ±0.003. Together about 0.005–0.01 spreads, the order of the
  critic's 0.004.
- The return still to come differs by 0.10 spreads between codes in the
  same state, 20× what the events explain. Most of that is the manager
  picking codes in different finer situations than the 8 facts separate
  (it reads the state: MI 0.26 bits), so it is not the effect of the pick.

**Part 2: can the manager's learning rule choose among 16 known options?**
A bandit built from `tele_L2_gated`'s play (35,060 states, 20% held out):
the manager picks an option; the outcome is a real return still to come from
the same state, from a step where the option happened or one where it did
not. Obedient worker: an option that happens at all in the state is carried
out 60% of the time. Ignoring worker: a pick changes nothing. The learner is
the manager's own (critic Q(state, option) fitted to its picks' outcomes;
softmax picker on the exact gradient with entropy 1e-3), 15,000 updates.

| worker, state input | true value spread | critic: learned spread, corr with truth | gain captured (1 − regret / random's) | picks on impossible options | picked more when in need |
|---|---|---|---|---|---|
| obedient, 26 compact numbers | 0.018 | 0.030, +0.97 | 78% | 7% | eat ×1.4, drink ×0.5, sleep ×0 |
| obedient, whole obs vector (512) | 0.018 | 0.015, +0.88 | 45% | 22% | drink ×5.4, eat ×15, sleep ×0 |
| obedient, picker on the true values | 0.018 | — | 73% | 10% | drink ×6.2, eat ×2.7, sleep ×2.2 |
| ignoring, compact | 0 | 0.029, — | — | 72% | none |
| ignoring, whole obs vector | 0 | 0.015, — | — | 70% | (noise) |

- **The rule can choose.** When picks change outcomes, the critic learns
  the options' values (correlation 0.88–0.97 with the truth, from single
  noisy returns), and the picker takes 45–78% of the available gain,
  mostly avoids options that cannot happen, and with good values picks
  drink, eat and sleep more when in need.
- **When picks change nothing, the same rule chases the critic's noise and
  piles onto impossible options** (70%: iron, furnace, pickaxes). That is
  v1.2's iron-and-diamond pattern (design-manager.md) and the gated
  manager's 81% on three codes: what a sound manager does when its choice
  does not matter.
- Even an obedient worker leaves only 0.018 spreads between the best and an
  average option: the value of the whole remaining life dilutes a 16-step
  choice (the side agent's point), so the picker learns slowly and imperfectly.
- A first run had a bug in this replica, not in the agent: the advantage's
  baseline was inside the gradient, which makes the picker's update zero
  (`telescoper.py` holds the whole advantage fixed). Fixed before the
  numbers above.

**Verdict.** Not a manager skill issue in the sense of a manager that
cannot learn to choose. The gap is between picking and doing: the worker
barely changes what it does for a goal, so the true value of a pick is
about the critic's 0.004, and the manager, correctly, has little to choose.
The side agent's point holds, with a sharper cause: the faint signal is
weak steering times a whole-life value. Two manager-side weaknesses add to
it: with no real signal it drifts onto noise and impossible goals, and its
whole-life value makes even real differences small.

**Action plan, in order (each needs its own proof before a run):**
1. **Make goals steer the worker.** The target is the steering table above
   (and MI(code; action), 0.034 gated, 0.108 ungated). Candidates: a larger
   goal weight than 0.5, or the goal stream's advantage normalised on its
   own so it competes with the game stream. Checkable offline first: the
   steering numbers of `tele_L2` (stronger worker) against `tele_L2_gated`
   say how much a stronger worker buys.
2. **Give the manager a value that sees its own pick:** the return over the
   goal's own segment (16 steps) plus a discounted bootstrap, or its own
   advantage normalisation. Testable in this offline bandit before any run.
3. **Make the manager safe when choices do not matter:** a "no goal"
   option or a stronger entropy floor, so critic noise does not send it to
   impossible goals.
4. The full known-goal GPU run is not needed for the manager question; it
   would only be worth running after 1, to see a steering worker with a
   known menu.
