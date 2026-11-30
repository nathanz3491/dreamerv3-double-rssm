# Design — Telescoper

*A stack of identical levels. Each level has a world model that ticks 4× slower
than the one below and an actor-critic that hands a goal down. Add a level by
copying the block.*

The name is for the way the timescales nest, 1, 4, 16 and 64 steps, like the
sections of a telescope. One level is a **Telescoper block**.

Draft 2 · 2026-11-30 · Branch `family/v-telescoper` (from `family/v`: the
architecture underneath is v1.2's) · Builds on
[`design-manager.md`](design-manager.md), [`design-v2.md`](design-v2.md) and
the workspace's `docs/design-map-model.md`

Draft 2 settles the clock ratio (r = 4) and the dream length (72 steps, with
the upper world models ticking inside the dream; §3).

**Status: design, plus one piece of code.** Levels 1–2 exist in code
(`family/v`, `family/next`); nothing above level 2 does. The 72-step dreams for
level 2 are in code behind `agent.mapmodel.imag_tick` (§3), not yet run. The
first check's proof is written and waits for the box (§11). Not for public
posts.

---

## 1. The idea

Level 1 is DreamerV3: RSSM1 and an actor-critic AC1 that picks actions. Each
level above adds a slower world model RSSM_i, which reads only the level below,
and an actor-critic AC_i, which sets a goal for AC_(i-1). One critic network
judges every level. Everything a level is trained on is defined from the level
below it, never from the game, so level i+1 is level i copied.

```
  Env ─► RSSM1 ──► RSSM2 ──► RSSM3 ──► RSSM4        latents flow up
           │  ╲       │         │         │
           │   ╲──────┼─────────┼─────────┤         RSSM1 to every AC
           ▼          ▼         ▼         ▼
  Env ◄─  AC1 ◄──── AC2 ◄──── AC3 ◄──── AC4         goals flow down
           ▲          ▲         ▲         ▲
        goal 2     goal 3    goal 4      │          one goal head per receiver
           └──────────┴─────────┴── game ┘          game head to every AC
```

## 2. One Telescoper block

A Telescoper block is three parts that share an index:

| part | what it is | level 1 | level i ≥ 2 |
|---|---|---|---|
| RSSM_i | world model | DreamerV3's RSSM | slow GRU over RSSM_(i-1) (§4) |
| AC_i | actor-critic | picks actions | picks a goal for AC_(i-1) (§5) |
| goal head i+1 | critic head that scores progress on the goal AC_i was handed | goal 2 head | goal i+1 head; the top level has none |

Shared across all levels: the critic torso and its **game head** (§6).

## 3. Clocks

| level | ticks every | goal it sets is held for at most | ticks in one 72-step dream |
|---|---|---|---|
| 1 | 1 step | — (acts every step) | 72 |
| 2 | 4 steps | 16 steps | 18 |
| 3 | 16 steps | 64 steps | 4 or 5 |
| 4 | 64 steps | 256 steps | 1 or 2 |

The ratio is r = 4. v1.2 used 8, but lives are short (about 265 steps, §9.1):
at r = 8 level 4 would tick every 512 steps, about twice a life. Each hold cap
is 4 of the level's own ticks, the rule behind v1.2's `hold 32` at r = 8, so
level 2's cap drops from v1.2's 32 to 16 steps (untested). Every tick divides
the 64-step replay chunk.

- **Aligned windows.** Windows count from the episode start and close on
  multiples of r^(i-1), so whenever level i ticks, every level below it ticks
  in the same step.
- **Bottom-up within a step.** RSSM1 updates, then RSSM2 closes its window,
  then RSSM3, and so on. The state a step sees is the last closed window, which
  may include the step itself (as RSSM-2 already does, `agent.py:_map_step`).
  No level reads a stale state below it at its own tick.
- **Between ticks a level is stale by design.** Anything that needs fresh
  information reads RSSM1 directly (§5).

### Dreams are 72 steps

Every actor-critic learns inside imagined rollouts. Stock DreamerV3 dreams 15
steps, which is shorter than one level-3 tick, so nothing above level 2 could
change inside a dream and AC2 could never be paid for obeying AC3. The
Telescoper dreams 72 steps:

- **Why 72.** It is at least 64, so every dream holds at least one level-4 tick
  and a whole level-3 hold. It is a multiple of 4, so it holds whole level-2
  windows.
- **The upper world models tick inside the dream.** RSSM_i keeps running on the
  dreamed states of RSSM_(i-1) and the dreamed actions, on its own clock, from
  the carry it had at the start state (the half-filled window included). With
  dreams this long, holding it at the start state (as v1.2 and v2 do) would
  freeze level 2 for 18 of its ticks. AC_i and the critic read its state at
  every imagined step. The rollout that picks the actions and the loss that
  scores them read the same states; `imag_shift` broke that rule and the policy
  loss ran away (`configs.yaml`). Gradients stay stopped in both directions
  (§4).
- **Fewer starts.** Dreams start from the last 16 steps of each 64-step replay
  row (`imag_last 16`) instead of from all 64: 256 rollouts × 73 states =
  18.7k imagined states, 1.14× stock (1024 × 16 = 16.4k). Dreaming 50 steps
  from all 1024 starts (52k states) never finished a training step on the old
  48 GB card; 30 steps (31.7k) trained. The 5090 has 32 GB.

| level | what a 72-step dream shows it |
|---|---|
| 2 | 18 ticks; every goal AC2 sets for AC1 is reached or runs out inside the dream |
| 3 | 4–5 ticks; one whole level-3 hold, so AC2 is seen working an AC3 goal to the end |
| 4 | 1–2 ticks; at most 72 of a level-4 goal's 256 steps; the rest is the critic's guess |

What it costs, in §9.2 and §9.7: dream drift, which nobody has measured for our
RSSM1, and noisier gradients from fewer starts. The drift check (§11.4) must
pass before any 72-step run.

In code (this branch, level 2 only): `--agent.imag_length 72
--agent.imag_last 16 --agent.mapmodel.tick 4 --agent.manager.hold 16
--agent.mapmodel.imag_tick True`. `imag_tick` threads RSSM-2 through the
held-goal rollouts of v1.2 and v2 (`_imagine_hold`, `_imagine_learned`);
`False` reproduces every earlier run.

## 4. World model RSSM_i (i ≥ 2)

| | |
|---|---|
| **Input, at each tick** | (a) RSSM_(i-1)'s **last** state, taken right after its update in the same step; (b) the **mean** of RSSM_(i-1)'s states over the window; (c) **action counts** summed over the window (raw one-hot, no hand-computed movement) |
| **State** | deterministic GRU, no KL (RSSM-2 models slow structure, not one-step noise) |
| **Goes to** | RSSM_(i+1), AC_i and the critic |
| **Trained to** | predict RSSM_(i-1)'s state 1, 2 and 4 of its own ticks ahead; recall RSSM_(i-1)'s input 1, 2 and 4 ticks back |
| **Gradients** | stopped on the way in (RSSM_i's loss never shapes RSSM_(i-1)) and on the way out (policy gradients never reach any RSSM) |

For i = 2 this is v2's label-free RSSM-2 (`mapmodel.target memory`,
`ahead: [1, 2, 4]`, `back: [1, 2, 4]`), plus input (a). v2 reads only the mean.

**Why the last state as well as the mean.** Under a plain mean, the newest step
carries 1/4 of the weight at each level, so 1/64 inside RSSM4's input. The
last state of a GRU is already a summary of everything before it, so at levels
3 and up it carries the fresh information the mean dilutes.

**Why v1.2's map RSSM-2 is not the block.** Its targets (a 12×12 map of the
level and the agent's cell) are read from the game, and there is no "map of
maps" to give RSSM3. It can stay as an extra head on level 2 only. On the
honest runs it is not shown to beat the label-free version (§10).

**Not a direct RSSM1 → RSSM_i link.** It would add no freshness that aligned
clocks don't already give (§3); it would feed the mean of 16 or 64 RSSM1
latents, which is more diluted still; and it would make RSSM_i's input grow
with i. Add it only if the check in §11.3 fails.

## 5. Actor-critic AC_i

| | AC1 | AC_i, i ≥ 2 |
|---|---|---|
| **Reads** | RSSM1's latent; goal from AC2 and steps since it was set | RSSM1's latent; RSSM_i's state; goal from AC_(i+1) and steps since it was set |
| **Outputs** | an action, every step | a goal code for AC_(i-1) |
| **Decides** | every step | when its goal is reached, when its hold cap runs out, or when AC_(i+1) changes the goal it was given |
| **Trained by** | imagined rollouts: game value (weight 1) + goal-2 value (weight 0.5) | at decision points: every candidate code scored by the critic, exact gradient over all codes (§6) |

**Only RSSM1 crosses levels.** AC_i reads its own RSSM and RSSM1, nothing else.
RSSM1 gives it the present; RSSM_i gives it the slow context. This drops the
9×9 map crop AC1 reads in v1.2 (and the RSSM-2 state AC1 reads in v2). No run
has tested an actor without it (§9.5).

**What a goal is.** AC_i's goal for AC_(i-1) is a code from a codebook learned
over **changes in RSSM_(i-1)'s state**: "move level i-1's world this way".
- progress = cosine between the change in RSSM_(i-1)'s state since the goal was
  set and the code;
- reached = that change is classified as the code;
- the receiver's goal reward = goal_reward × the change in progress + a reach
  bonus on reaching.

For i = 2 this is v2's learned goals (`manager.goals learned`, 16 codes,
`agent.py:863`). It mirrors §4: RSSM_i predicts where level i-1's state will
go; AC_i asks for where it should go. Both live in the same space, so AC_i can
read RSSM_i's "ahead" predictions to see which codes are reachable.

**Cascade.** When AC_i picks a new goal, every AC_j with 2 ≤ j < i re-picks
too, since the order it was following is gone. In v1.2 there is no level below
the manager that holds a goal, so this rule changes nothing at two levels.

**No hand-written inputs.** v1.2's manager also reads the 13 reached-this-episode
flags; the block drops them, as v2's learned-goal manager already does.

## 6. The shared critic

One network, used in training only.

| head | learns | read by |
|---|---|---|
| game | Craftax reward | every AC |
| goal k (k = 2 … L) | progress on AC_k's goal | AC_(k-1) only |

L levels need L heads.

**The routing rule: an AC is trained by the goal it is given, never by the goal
it gives.** The game head trains everyone. In v1.2 this is already so: the
manager scores goals with `heads['game']` only (`agent.py:964`), and the actor
trains on `game` at 1.0 and `goal` at `goal_weight` 0.5 (`agent.py:1364`). The
reason: a goal head pays progress plus a reach bonus, so an AC that read the
head for its own goals would earn most by ordering easy ones.

**Input.** The union of what the ACs see: RSSM1's latent, the states of RSSM2 …
RSSM_L, the held goals g2 … g_L and the steps since each was set. A critic that
sees more than its actors is standard.

**Scoring a decision.** At AC_i's decision point, the critic evaluates every
candidate code c with the goals above held fixed and the goals below set to an
"unset" token (by the cascade, they are about to be re-picked):

- Q_i(s, c) = V_game(s, g_i = c) + w · V_goal(i+1)(s, g_i = c), with w = 0 at
  the top level;
- loss = −Σ_c π(c|s) · (Q_i(s, c) − Σ_c' π(c'|s) Q_i(s, c')), plus entropy.

This is v1.2's `_mgr_loss_shared` with the goal-(i+1) term added for levels
that have a boss.

**Per-head details.** Each head gets its own return normaliser and may get its
own discount. If the heads interfere, split the torso and keep the routing:
the routing is the design, not the shared weights.

## 7. What already exists

| piece | where | matches the block? |
|---|---|---|
| RSSM1 + AC1 | DreamerV3, `main` | yes |
| RSSM-2, label-free (ahead/recall) | v2, `family/v` | yes, minus the last-state input |
| RSSM-2, map labels | v1.2, `family/v` | no (targets read from the game) |
| learned goal codes over RSSM1 changes | v2, `family/v` | yes |
| 13 named goals | v1.2, `family/v` | no (hand-written) |
| hold until reached or capped | v1.2 (`hold 32`) | yes |
| shared critic, Q over all goals, exact gradient | v1.2 (`critic shared`) | yes, at two levels |
| named goals on v2's RSSM-2 | `family/next` | half (named goals) |
| RSSM-2 ticking inside 72-step dreams | `agent.mapmodel.imag_tick`, this branch | yes; not yet run |

Level 2 of the block is therefore v2's RSSM-2 and goals with v1.2's manager
training and hold rule, plus the last-state input and 72-step dreams. No run
has exactly this.

## 8. Changes from v1.2, in one list

1. RSSM-2's targets: map and position → ahead/recall of RSSM1 (v2).
2. RSSM-2's input: hand-computed movement → raw action counts (v2); plus RSSM1's
   last state (new).
3. Goals: 13 named → learned codes over RSSM1 changes (v2).
4. AC1 no longer reads RSSM-2 (no map crop). New, untested.
5. Manager drops the reached flags.
6. Clock: RSSM-2 ticks every 4 steps instead of 8; goals held at most 16 steps
   instead of 32.
7. Dreams: 15 steps from every replay step → 72 steps from the last 16 steps
   of each replay row, with RSSM-2 ticking inside them (new, §3).
8. Levels ≥ 3: everything in §3–§6 above level 2. New.

## 9. Known limits

1. **Lifespan.** Plain runs live about 265 steps (`abl_plain`). At r = 4,
   RSSM3 ticks about 16 times a life and RSSM4 about 4; RSSM4's "4 ticks ahead"
   target is 256 steps away and level 4's hold cap is about a whole life. Level
   4 pays off only once agents live longer.
2. **Dream drift is unmeasured.** RSSM1 is trained to predict one step ahead,
   and no scored run of ours has dreamed past 15 steps. Over 72 steps the dream may
   invent rewards the actors then chase, or miss slow changes (inventory,
   food, health). RSSM2 and up tick on dreamed latents they were never trained
   on, so their errors add up the stack, and a "goal reached" check can fire in
   a dream that would not fire in the game. Check before running: §11.4.
3. **Memory needs gradients through time.** Backprop runs inside one 64-step
   replay chunk: 64 steps for RSSM1, 16 ticks for RSSM2, 4 for RSSM3, 1 for
   RSSM4. RSSM4 would carry a state but never learn what to keep in it. Fix:
   store each level's per-tick input in replay and train RSSM_i on 16–32 of its
   own ticks. The stored inputs go stale as the level below trains; refresh them
   as the replay-context latents are refreshed.
4. **The mean dilutes.** Handled by the last-state input (§4); untested.
5. **AC1 without the map crop.** v1.2's actor reads it, v2's actor reads RSSM-2's
   state; the block cuts both.
6. **Codes have no names.** Nothing stops a code from meaning "time passed" or
   "walked left". Director's goals can be decoded into images; ours are changes
   and cannot be decoded directly.
7. **Fewer dream starts.** 256 rollouts per batch instead of 1024, and 16
   starts from one row are close neighbours, so the actor and critic gradients
   are noisier. The replay value loss also covers only the last 16 steps of each
   row (it runs where the dreams start). Level 4 still sees at most 72 of a
   goal's 256 steps; the rest of goal 4's value is bootstrap.

## 10. Evidence so far

Honest runs only (no rule mask). 30 worlds unless noted; a 30-world score moves
by about ±0.55 between world sets.

| run | what | score |
|---|---|---|
| `abl_plain` | level 1 only | 4.77 ± 0.28 |
| `abl_rssm2` | + RSSM-2 | 5.33 ± 0.22 |
| `abl_manager` ×2 | + RSSM-2 + manager, no shaping | 5.77 ± 0.24 / 5.30 ± 0.23 |
| `v12_nomask` | v1.2 (map RSSM-2, named goals) | 6.13 ± 0.22 (60 worlds) |
| `next_nomask` | named goals on v2's RSSM-2, curiosity | 5.82 ± 0.17 (60 worlds) |
| `v2_norules` | v2, learned goals | trained, not scored |

- Two levels beat one: +0.77 ± 0.22 (paired, two seeds).
- The manager's own share is small: +0.20 ± 0.24 over RSSM-2 alone.
- Map labels vs label-free RSSM-2: 6.13 vs 5.82 on 60 worlds, within noise, and
  the runs differ in more than RSSM-2.
- Learned goal codes have no honest score yet.
- Nothing above level 2 has been run.

## 11. Before it runs

Each design needs a written proof (a conditional claim, with its assumptions
checked on old data) before it goes on the box. Checks, cheapest first:

1. **Does level 2 need its own world model?** Proof written:
   [`proofs-telescoper.md`](proofs-telescoper.md) (rev 1). Probe RSSM1's and
   RSSM2's states for the out-of-view map in `v12_nomask` and `next_nomask`,
   with the decision rule fixed in advance. The assumptions that can be checked
   on old data pass; the probe itself waits for the 5090 box
   (`tools/map_probe.py` on this branch).
2. **Is level 4 reachable at all?** Lifespans of the honest v1.2 and v2 runs
   from their eval logs. If lives stay near 265 steps, RSSM4 ticks about 4
   times a life: build it last.
3. **Does the chain lose information?** Probe whether RSSM-2's state predicts
   what happened in its window (achievements unlocked, floor changes). If not,
   consider the RSSM1 → RSSM_i link.
4. **Do 72-step dreams stay close to the game?** Not written yet. Start RSSM1
   from real replay states of an old checkpoint and dream along the actions
   the agent really took; compare with what happened at 1, 5, 15, 30, 64 and
   72 steps: reward events (hits and false alarms), decoded inventory, health
   and food, the distance between the dreamed and the observed latent, and
   RSSM-2 ticked on dreamed vs real latents (would the same goals count as
   reached?). Decision rule fixed in advance; minutes of GPU as a side job. Its
   blind spot: along the agent's own actions it measures accuracy, not how far
   an actor could exploit the model's errors.

## 12. Build order

1. Level 2 as the block: v2's RSSM-2 + last-state input, learned codes, v1.2's
   manager training and hold, no reached flags, r = 4 and 72-step dreams (§3).
   Score against `v12_nomask` and `next_nomask` on 60 worlds, at least 2
   seeds. The dreams come in at level 2 because every level above needs them;
   §11.4 must pass first.
2. If 1 holds: level 3, with per-level training sequences (§9.3).
3. Level 4 only once lives are long enough for RSSM4 to tick several times.

## 13. Prior work

- **Director** (Hafner et al. 2022, read in full). One RSSM; the manager picks
  every 8 steps a goal state (8×8 discrete autoencoder codes over RSSM states,
  decoded back into a state); the worker is rewarded by max-cosine closeness to
  it; the manager is rewarded by task reward plus an exploration bonus, with
  critics of its own. Its manager is never paid by the worker's goal reward, so
  that property is not new here. Its future-work list includes three things
  this design has: re-picking once the goal is reached, choosing goals by their
  value under the critic, and temporally abstract dynamics to get past two
  levels without exponentially longer batches. It removes the need for memory
  in its tasks (Pin Pad draws the history on screen; Ant Maze walls are
  coloured), which RSSM2 and up exist for. Tested on Crafter, not Craftax.
- **HAC, HSD-3**: three-level hierarchies, with hand-designed goal spaces (HAC)
  or joint-space goals with masks (HSD-3).
- **FeUdal Networks, HIRO**: two-level manager/worker agents.
- **Clockwork VAE, THICK, Hieros**: multi-timescale world models. **Hieros must
  be read before any novelty claim**: check whether it already stacks world
  models with goal-passing actor-critics.

What may be new, pending that check: one critic whose heads are routed by the
rule in §6 across any number of levels; a manager scored by Q over all goals
instead of its own critic; a slow world model fed only by the level below and
trained only on targets defined from it.

## 14. Open questions

- Should the hold caps scale by r per level, or be learned? Level 2 at 16
  steps instead of v1.2's tested 32 is the first test of the rule.
- Are 16 starts per replay row enough? More starts fit only if the 5090's
  memory allows (§3).
- "Unset" token or the old lower goals when scoring a decision (§6).
- Should AC_i read RSSM_i's ahead predictions explicitly to filter reachable
  codes?
- What goal_weight w for middle levels.
- Does the cascade (§5) make lower levels thrash when a higher level re-picks
  often?
