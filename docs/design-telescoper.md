# Design — Telescoper

*A Hieros-style stack of levels, changed where Hieros's own results say its
stack failed. Each level has a world model that ticks 4× slower than the one
below and an actor-critic that hands a goal down. Add a level by copying the
block.*

The name is for the way the timescales nest, 1, 4, 16 and 64 steps, like the
sections of a telescope. One level is a **Telescoper block**.

Draft 3 · 2026-12-01 · Branch `family/v-telescoper` (from `family/v`: the
architecture underneath is v1.2's) · Builds on
[`design-manager.md`](design-manager.md), [`design-v2.md`](design-v2.md) and
the workspace's `docs/design-map-model.md`

Draft 3 starts from Hieros (§0), which already published the stack: the
design is now the changes to it, each with its own ablation, and the build
order opens with Hieros's depth question (§12). It also sets a size budget:
smaller prediction targets for the slow world models (§4), and a depth test
bracketed by model size, so that a deeper model cannot win by being bigger
(§12). Draft 2 settled the clock ratio (r = 4) and the dream length (72 steps,
with the upper world models ticking inside the dream; §3).

**Status: in code at any depth; `tele_L1`–`tele_L4` trained and scored
(2026-12-07); `tele_L5` (level 5 every 128 steps) built and tested, not
started.** The plain agent beats every depth at matched settings: 6.15 vs
5.65 (2 levels), 5.27 (3) and 5.63 (4) (§15). `--agent.tele.levels L`
builds the whole stack (`dreamerv3/telescoper.py`; §15). On 2026-12-04 the
user queued 3 and 4 levels on the 5090 box (`tele_L3` → `tele_L4`), ahead of
the checks in §11 and the build order in §12: these runs are not the depth
test, and they have no written proof. A 5-level run at 256-step ticks was
planned and dropped before it started (§15). On 2026-12-05 the user added
§12's first test around them: `tele_L1` (the plain agent with the same size,
batch and dreams) before `tele_L4`, and `tele_L2` after it, so the order is
L3 → L1 → L4 → L2. On 2026-12-06 the user added `tele_L5` last, with level 5
at 128-step ticks and 256-step rows (§15).
Not for public posts.

---

## 0. Starting point: Hieros

[Hieros](https://arxiv.org/abs/2310.05167) (Mattes, Schlosser, Herbrich, ICML
2024) is already this stack: DreamerV3 split into levels, each with its own
world model (S5), its own actor-critic and a subgoal autoencoder; level i+1's
world model trained on level i's states; goals held for 4 of the lower level's
steps; every level paid game reward plus the goal it is given. Defaults: 3
levels, ratio 4. Atari 100k only. Comparison and sources:
[`prior-art-check.md`](prior-art-check.md).

**Hieros did not show that its levels help.** Its depth ablation (Appendix
F.3: depths 1–4 on Krull, Breakout, Battle Zone, Freeway) found one level
significantly better than two or more. Its explanation: Atari's dynamics look
the same at every timescale, and its subgoals could say nothing useful (in
Breakout, only "raise the score").

**The question this design asks:** does depth pay in a long game once the
reasons Hieros gives are addressed? So the Telescoper is Hieros plus the
changes below, and a change stays only if switching it off costs score.

| # | change | Hieros | Telescoper | what it targets (hypothesis) | ablation at two levels | in code? |
|---|---|---|---|---|---|---|
| 1 | one dream (§3) | each level dreams 16 own steps in its own world model | all levels in one 72-step RSSM1 dream; slow models tick on dreamed states | upper levels learning inside models that drift from the game and from each other | `--agent.mapmodel.imag_tick False`: slow model frozen at the dream's start | yes |
| 2 | actors read RSSM1 (§5) | an actor reads its own level only | AC_i reads RSSM1 and RSSM_i | upper levels blind to the present | manager without RSSM1's latent | needs a flag |
| 3 | shared critic, exact gradient (§6) | each level's own actor-critic | every goal scored under one critic, Σ_c π(c) A(c) | noisy credit for a goal choice (v1's manager never learned to choose) | `--agent.manager.critic separate --agent.manager.hold 0 --agent.manager.every 4` | partly (below) |
| 4 | re-pick on reach (§5) | goal held a fixed 4 steps | re-picked when reached, at the cap, or when the boss changes | goals that are done but still held tell the level below nothing | `--agent.manager.code_reach 1.5` | yes, config only |
| 5 | small slow model (§4) | full S5 world model per level | deterministic GRU, small ahead/recall targets | cost, not a Hieros failure | not ablated | needs code (slim targets) |

- **Change 1's ablation is not Hieros's own dream.** That needs a slow world
  model that dreams by itself under the manager's goals; ours only predicts
  RSSM1 ahead. Porting Hieros to Craftax as a baseline is an open question
  (§14).
- **Change 3's flags are v1.1's manager**: its own critic, one sampled goal per
  decision, decisions every 4 steps, so they switch off change 4 as well.
  `imag_tick` asserts the shared critic, so this run uses
  `imag_tick False` unless `_imagine_mgr` gains it. Learned codes have not run
  on the separate path; check before use.
- **Change 4's flag:** a code counts as reached only when its cosine is above
  `code_reach` (`goalcodes.progress`); a cosine above 1 cannot happen while the
  codebook stays inside the unit ball, so goals run to the 16-step cap. It also
  removes the reach bonus.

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

Already in Hieros: the stack, each world model fed by the level below, goals
passed down, r = 4, and the reward routing (game for everyone, the goal you are
given). Not in Hieros: the RSSM1 links to every AC, the one critic, the one
dream (§0).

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
| **Trained to** | predict the level below 1, 2 and 4 of its own ticks ahead and recall it 1, 2 and 4 ticks back, with the small targets below: at level 2, RSSM1's stochastic state ahead and the encoder's embedding back; at levels 3 and up, RSSM_(i-1)'s state both ways |
| **Gradients** | stopped on the way in (RSSM_i's loss never shapes RSSM_(i-1)) and on the way out (policy gradients never reach any RSSM) |

For i = 2 this is v2's label-free RSSM-2 (`mapmodel.target memory`,
`ahead: [1, 2, 4]`, `back: [1, 2, 4]`), plus input (a), with smaller targets
(below). v2 reads only the mean.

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

### Size budget

DreamerV3 agents in other work often run at about 30M parameters; our plain
runs use `size50m` (47M). Counted from the configs (every linear layer's
weights; norm scales ignored; not from a built model):

| model | RSSM1 preset | 1 level | 2 levels | 3 levels | 4 levels |
|---|---|---|---|---|---|
| plain DreamerV3 | `size25m` | 28M | — | — | — |
| plain DreamerV3 | `size50m` | 47M | — | — | — |
| plain DreamerV3 | `size100m` | 99M | — | — | — |
| Telescoper, draft-2 targets | `size50m` | — | 84M | 111M | 126M |
| Telescoper, slim targets | `size50m` | — | 63M | 75M | 88M |
| Telescoper, slim targets | `size25m` | — | 38M | not counted | 56M |

**Where the draft-2 size went.** Not the critic: at four levels its input is
8.6k values wide and it has 5.4M parameters (3.3M in plain DreamerV3). Most of
it is RSSM_i's output layers, each predicting a wide target three times (1, 2
and 4 ticks): level 2 predicts RSSM1's 5,120-value state and recalls the
8,268-value observation, and level 3 recalls RSSM2's 10,283-value input. At
four levels the recall heads alone have 34M.

**The slim targets.**
- **Level 2 predicts RSSM1's stochastic state** (32 categoricals of 32
  classes, 1,024 values) instead of its whole 5,120-value state. The
  deterministic part is RSSM1's own memory, built from earlier stochastic
  states and actions; the stochastic part is what each new observation added.
- **Level 2 recalls the encoder's embedding** (512 values, gradient stopped)
  instead of the raw observation: what RSSM1 saw, already compressed.
- **Levels 3 and up predict and recall RSSM_(i-1)'s 1,024-value state**, not
  its input.
- **RSSM1's state is projected to 512 values once** (a learned linear layer,
  behind the stop-gradient) before it feeds RSSM2's last-state and mean inputs.
- **One body for all six outputs** (3 ahead, 3 back) instead of v2's two
  (`memfut`, `memrec`).

On `size25m` the level-2 targets are narrower (a 768-value stochastic state, a
384-value embedding). At two levels on `size50m` the slim block adds 15.7M over
plain: RSSM2 5.5M, its heads 3.2M, AC2 3.7M, the goal-code networks 2.7M and
the critic's wider input 0.6M.

**Untested.** v2's RSSM-2 learned with the full targets; nothing shows the
small ones teach as much. The embedding also moves as the encoder trains (as
RSSM1's states, already targets in v2, do). Check after the depth test (§12):
the §11.3 probe on the slim RSSM-2 and on `next_nomask`'s (v2's targets). If
the slim state holds clearly less, go back to v2's targets at level 2 (at most
+21M at two levels).

**Parameters are not the main cost.** RSSM2, RSSM3 and RSSM4 tick every 4, 16
and 64 steps, so per-step compute is still mostly RSSM1, and the memory of a
72-step dream goes to activations, not weights. Size matters for the
comparison instead: a deeper model that wins may be winning by size, so the
depth test is bracketed by size (§12).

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
| slim targets, one head body (§4) | not in code | yes; untested |

Level 2 of the block is therefore v2's RSSM-2 and goals with v1.2's manager
training and hold rule, plus the last-state input and 72-step dreams. No run
has exactly this.

## 8. Changes from v1.2, in one list

1. RSSM-2's targets: map and position → ahead/recall of RSSM1 (v2), shrunk to
   RSSM1's stochastic state and the encoder's embedding (new, §4).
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
9. Size: RSSM1 on `size25m` instead of `size50m` for the depth test and the
   ablations (§12).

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

Every run is honest (no rule mask), at least 2 seeds, scored on 60 worlds, and
needs its written proof first (§11).

1. **The drift check passes** (§11.4). Without it, no 72-step run.
2. **Depth, Hieros's question on Craftax, bracketed by size.** Three arms, all
   with 72-step dreams from the last 16 steps (§3):
   - level 1 alone on `size25m` (28M);
   - two levels as the block on a `size25m` RSSM1 with slim targets (38M):
     v2's RSSM-2 + last-state input, learned codes, v1.2's manager training
     and hold, no reached flags, r = 4;
   - level 1 alone on `size50m` (47M), the size of our earlier runs.

   Two levels beat one only if the block beats the larger plain arm, by more
   than twice the standard error of the paired 60-world difference: it then
   wins with fewer parameters. If it beats `size25m` but not `size50m`, size
   can still explain the gain; add a plain arm matched to 38M before going on.
   If it does not beat `size25m`, that is Hieros's result again: stop and find
   out why before building anything else. `abl_plain` (`size50m`, stock
   15-step dreams) and `v12_nomask` / `next_nomask` stay as references.
3. **One ablation per change** (§0, changes 1–4) at two levels, on the depth
   test's `size25m` slim block. A change stays only if switching it off lowers
   the paired 60-world score by more than twice its standard error; otherwise
   the simpler Hieros choice replaces it.
4. **Level 3** only if two levels beat one, with per-level training sequences
   (§9.3).
5. **Level 4** only once lives are long enough for RSSM4 to tick several times.

Steps 2–3 are 14 runs (3 arms × 2 seeds, 4 ablations × 2 seeds). Changes 2
and 3 need code first (§0), and so do the slim targets (§4).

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
- **Hieros** (Mattes et al., ICML 2024), read: it already stacks levels, each
  with its own world model and actor-critic, the world model of level i+1
  trained on the states of level i, subgoals held k steps, each level paid
  game reward plus the goal it is given. Defaults: 3 levels, k = 4. The stack
  itself, r = 4 and the routing rule are therefore not new. Its own depth
  ablation found one level beat two to four on Atari (§0).
- **Option-critic, DAC, HIQL**: one critic serving both levels is not new
  either, nor is a manager with no critic of its own.
- **Clockwork VAE, THICK, SF-RSSM**: multi-timescale world models without a
  goal hierarchy.

What may be new: all levels trained in one bottom-level dream with the slow
world models ticking on dreamed latents; one critic network routed by §6
across any number of levels, with managers scored by Q over all codes. Full
comparison and sources: `docs/prior-art-check.md`.

## 14. Open questions

- Port Hieros itself to Craftax as a baseline? It is the only way to test
  change 1 against Hieros's own per-level dreams rather than a frozen slow
  model (§0).
- Do the slim targets teach RSSM-2 as much as v2's full ones (§4)?
- Is `size25m` big enough for Craftax? The depth test's two plain arms answer
  it for one level.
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

## 15. Implementation (`telescoper.py`) and the first runs

`--agent.tele.levels L` (L ≥ 2) builds §3–§6 with the slim targets of §4.
Choices the design left open:
- **Scoring a decision** uses the lower goals as they are in the dream, not
  an "unset" token: the critic never sees an unset goal in training, so its
  value there would be a guess (§14's open question, settled for now).
- **Goal step counts** reach the actor and the critic as 16 buckets of the
  hold (exact for level 2, whose hold is 16 steps).
- **Level k's codebook** learns from changes over 8 × 4^(k-2) steps, capped
  at the batch length minus one.
- **Inputs to RSSM_i**: the lower level's last value, the window mean and the
  window's action frequencies (counts divided by the steps summed). For
  i ≥ 3 the mean has one term per lower tick (4 a window), so the newest
  carries 1/4 as §4 says; a per-step mean of a held state would count the
  previous window's state and round small inputs away in the bf16 sum.
- **Level 2's ahead target** is RSSM1's posterior over its stochastic state
  (the softmax probabilities), not the sampled one-hot.
- **Reached** (goals 3 and up) can fire only on a step where the measured
  level ticked: between ticks the change since the goal was set can be
  exactly zero, and a zero change still encodes to some unit vector.
- **A new goal's progress** starts at what a zero change scores against its
  code, so the first goal reward is the change actually made.
- **Dreams resume a goal's true step count.** A goal set before the replay
  chunk began has its progress measured from the chunk's first step (its start
  state is not in the chunk); its count stays true, so the hold runs out and
  the step bucket reads as while acting. Only goals 4 and 5 are affected:
  goal 2's and goal 3's holds fit inside the chunk before the dreams start.
- These choices follow a review of the code against this design by a separate
  agent (2026-12-04), which found the first, third and fifth points as bugs.

The first runs (`~/run_tele.sh` on the box, code `~/vtele`):

| | value | why |
|---|---|---|
| RSSM1 | `size25m` | §4's size budget |
| batch | 8 × 128 (stock 16 × 64) | same steps per update; RSSM3 gets 8 ticks a row and RSSM4 2, so both have ahead/recall pairs |
| dreams | 72 steps from the last 32 steps of each row | 256 rollouts, as §3 |
| reward | game only (`survival none`), no mask | honest runs |
| report | off (`--agent.report False`) | its compile took 20 min a launch |
| steps | 1.1M, seed 0 | as the honest references |
| size | 68.4M parameters at 5 levels (counted by the optimizer) | |
| JAX | 0.6.2 (`~/envs/dv3b`), `--xla_gpu_enable_triton_gemm=false`, CUDA graphs on (off for `tele_L4`, see below) | the references used 0.4.33. On the 5090, 0.4.33 needs CUDA graphs off as well, and a small 72-step-dream model trained 1.42× faster on 0.6.2 with graphs on. Triton's GEMM kernels fail to launch under either version |

A first `tele_L3` on jax 0.4.33 was stopped at step 7,770 and restarted from
scratch on 0.6.2 (2026-12-04 18:45).

On 2026-12-05 `~/run_tele3.sh` replaced the queue while `tele_L3` trained:
L3 → `tele_L1` → `tele_L4` → `tele_L2`, same flags. `tele_L1` is
`--agent.tele.levels 0`, the stock agent, which reads `imag_last` the same
way. It is the one-level arm the plain references cannot be: they are
`size50m`, 16 × 64, 15-step dreams. No run had used 2 levels alone, or the
stock agent with these dreams, so a tiny run of each (`size1m`, on the box's
CPU) went first: both acted and trained with finite losses.

The runs still train to 1.1M, but `~/tele_650k.sh` copies each queued run's
first checkpoint past 650k steps (`<run>_650k`) and scores it on 60 worlds
while the run trains on: an early read, not a result. Over the 24 scored
honest runs, the training curve ranks the final test scores only from about
575k (rank correlation 0.48 at 650k, 0.86 at 1.1M), and the gap between the
best and worst thirds at 650k is half the final one. `tele_L3` has no 650k
read: it was past it, and the box keeps only each run's latest checkpoint. On the box a CPU job needs `JAX_PLATFORMS=cpu`: `--jax.platform cpu`
moves only the agent, and the Craftax env still takes ~6 GB of the GPU.

`run_tele3`'s `tele_L1` crashed at start: it passed `--agent.tele.levels 1`,
and any non-zero value builds the Telescoper, which needs 2 or more levels.
`~/run_tele4.sh` reran it with 0. Results so far (60 worlds): `tele_L3`
5.27 ± 0.15, `tele_L1` 6.15 ± 0.17 (5.60 ± 0.13 at its 650k read). The plain
agent beat three levels by 0.9 at matched settings.

`tele_L4` then died at its first train step three times: "Failed to launch
CUDA graph: CUDA_ERROR_LAUNCH_FAILED" (exit 139/134), and `run_tele4` stopped
the queue. With CUDA graphs on only for fusions and cuBLAS
(`--xla_gpu_enable_command_buffer=FUSION,CUBLAS,CUBLASLT`) it died the same
way; with graphs off (`--xla_gpu_enable_command_buffer=`) it trained cleanly
in a 12-minute full-size check. Graphs change speed only, not the maths, and
cost ~30% of the speed on the small check model. `~/run_tele5.sh` (from
2026-12-05 22:07) runs `tele_L4` with graphs off, then `tele_L2` with graphs
on, and needs no one watching: a CUDA-graph error, or two deaths before the
first metrics line, moves a run to the next flag set (graphs partly off,
then off); a crash after training started resumes from the checkpoint, up to
3 times; a run that still fails is logged `gaveup` and the queue moves on.
It starts `~/tele_650k.sh` for both runs and scores each finished run.

On 2026-12-06 the user added `tele_L5`, with level 5 ticking every 128 steps
(2 of level 4's ticks) instead of 256: `--agent.tele.periods 4,16,64,128`. A
level trains on pairs of its own ticks inside one replay row, and the code
skips any pair at least a row apart, so 128-step ticks in 128-step rows would
leave RSSM5 untrained (the 256-step plan had the same flaw). `tele_L5`
therefore uses 4 × 256 rows (the same 1,024 steps an update) and
`imag_last 64` (the same 256 dreams), and it is not matched to `tele_L1`–`L4`
in row length: longer rows also give RSSM4 4 ticks a row instead of 2. RSSM5
gets a pair only from rows covering steps 128 and 256 of one life (lives
average ~280 steps), and it never ticks inside a 72-step dream. The code now
refuses any level whose period leaves no pair in a row. The code is on the
box as `~/vtele5`. A queue script, `run_tele6.sh`, is written but not
started: it would wait for `run_tele5` to finish training `tele_L2`, then
train and score `tele_L5` by the same unattended rules, with a 650k read
(`tele_650k2.sh`). It is held while the user weighs pretraining and the
borrowed-data design (`docs/design-borrowed-frontier.md`). Expected ~30
GPU-hours.

`run_tele5` finished on 2026-12-07 at 13:06 with no crash after the flag
change. Final scores, 60 worlds, one seed each:

| run | levels | 1.1M | 650k read |
|---|---|---|---|
| `tele_L1` | 1 (plain) | **6.15 ± 0.17** | 5.60 ± 0.13 |
| `tele_L2` | 2 | 5.65 ± 0.15 | 5.42 ± 0.12 |
| `tele_L3` | 3 | 5.27 ± 0.15 | — |
| `tele_L4` | 4 | 5.63 ± 0.12 | 4.95 ± 0.17 |

Every depth scores below the plain agent, and the order of L2–L4 does not
follow depth. One-seed gaps under ~1.1 are within run-to-run noise, so no
single gap is evidence by itself. What is consistent is the direction: 3 of 3
deeper runs land below L1.

**What the managers do** (`tools/mgr_readout.py` on the three runs' full
replay, 2026-12-07; numbers are the last quarter unless a range is given).
The hierarchy is wired: every number below is far above its shuffled-code
null.
- **Picks depend on the state:** MI(code; achievements so far) 0.14–0.45
  bits (null ≤ 0.04). A lower manager follows the goal above it (0.15–0.26
  bits).
- **The worker follows the code:** MI(code; action) 0.07–0.11 bits a step
  at level 2. This falls over training at every level: level 2 from
  0.13–0.16 in the first quarter, level 3 from 0.06–0.09 to 0.03–0.04,
  level 4 from 0.086 to 0.018.
- **Codes differ in what they lead to:** achievements per 100 steps range
  from 0.34 to 3.40 across a run's most-picked codes.
- **The most-picked codes are not the productive ones,** though mostly
  because of when they are picked (see "What the codes mean" below). In
  `tele_L2` the most-picked code (27% of picks) runs at 0.95 per 100 steps
  against 1.89 overall. `tele_L3`'s level 3 gives 43% of its picks to a code
  at 1.45 against 1.83, while its 3.0–3.4 codes get 5–7% each. In `tele_L4`,
  level 2 collapsed onto one average code (63% of picks).
- **The manager's Q barely separates codes:** a spread of 0.004–0.007 in
  return-spread units, against the worker's action advantages of ~0.053.
  Its entropy is still low (0.45–1.0 nats of 2.77) because the entropy
  bonus is 1e-3, so the softmax sharpens on differences that small.
- **Goals mostly time out or get cut:** level 2 ends by a hit 35–40% of the
  time, by the 16-step cap 42–56%, and by the level above 26% (3 and 4
  levels).
- **Reached goals are the cheap ones:** they last 2.6–3.4 steps, and at
  levels 2–3 they yield 1.3–1.6 achievements per 100 steps against 2.0–2.2
  for goals that time out. Each run has an "instant" code, reached ≥ 90% of
  the time in under 2 steps, which pays the worker the reach bonus for
  nearly nothing.
- **Level 4 is one goal per life:** segments average 137 steps and half
  end at death.

The codes are state-dependent rather than random, and the worker does
follow them. But the managers can't tell good codes from bad (flat Q), so
part of the worker's effort goes to goals that are no better than average
and are often trivially reached, for `goal_weight` 0.5 of its signal. That
fits every depth scoring below the plain agent. It is a reading of one seed
per depth, not a proof. The code-vs-outcome numbers are not causal either:
codes are picked in situations (one is mostly picked asleep), and those
situations drive the achievement rate.

**What the codes mean.** `tools/code_words.py` describes each run's
most-picked codes from the last quarter of replay: the state when a code is
picked, what changes while it is the goal, and the worker's actions against
the level's average. The codes fall into four kinds, and they name
situations more than tasks:
- **Idle**: `tele_L2` code 9, `tele_L3` code 10, `tele_L4` level-2 code 12.
  The worker presses a button that does nothing at that point
  (`make_iron_pickaxe` ×5.4 its usual rate, `shoot_arrow` ×7.1 with no bow,
  `level_up_dexterity` ×22 with no XP). The goal is reached in under 2
  steps, which pays the reach bonus for nothing.
- **Sleep**: `tele_L2` codes 13 and 5, `tele_L3` code 11, `tele_L4` level-2
  code 9. The agent is asleep for 29–46% of these goals, against 12–20% at
  a typical pick. `sleep` runs at up to 4.2× its usual rate, energy rises,
  and `wake_up` is a top achievement.
- **Fresh and near trees**: for example `tele_L2` codes 0 and 6, `tele_L4`
  level-2 code 2, level-3 code 6, level-4 codes 4 and 10. These are picked
  well fed (food 5.6–9), by day, often next to a tree or right after
  spawning. Wood and saplings come in, and they carry the best rates (1.7
  wood a 100 steps for `tele_L4` code 2). They get 3–16% of picks.
- **Hungry at night**: `tele_L2` codes 1 and 15, `tele_L3` codes 12, 7 and
  3, and `tele_L4` level-4 code 13 (food 1.8, night 66%, health −4.1 over
  the goal: dying). These have the lowest rates, and they take the biggest
  share of picks (`tele_L2` code 1: 27%).

Under codes of levels 3 and 4, every action runs at 0.7–1.4× its average
rate, so the worker does not act differently under them. Those codes mark
the phase of a life, from just spawned to well fed to starving. No code at
any level leads to eating or drinking: food and drink fall under every
code, `eat_cow` is nearly absent, and no code reaches stone or a pickaxe.
So the managers' vocabulary is "where am I" plus "idle" and "sleep". The
hungry-at-night codes score badly because their situation is bad, and there
is no code for getting out of it.

**Calibrating a gate on the reach test** (2026-12-07). The user proposed
two gates: codebook clips must reach an achievement rate, and a reach must
move the state far enough, which would close the idle loophole.
`tools/gate_probe.py` played 30,000 fresh steps with each of `tele_L2`,
`tele_L3` and `tele_L4` (104–115 lives, 523–613 achievements, on the box's
CPU). At every reach test it recorded how far the measured state had moved
since the goal was set. The findings:
- **Size does not mark an achievement.** Over spans of the same length, a
  change that contains an achievement is no bigger than one that doesn't:
  at level 2 the AUC is 0.32–0.62 (0.5 = no difference). Over one step, an
  achievement is if anything smaller.
- **Every step already moves the state ~7.** RSSM1's stochastic half is
  resampled each step and alone moves ~7 (p50 6.6–7.6), the same for idle
  and achievement hits. It adds noise to the reach test and carries no
  signal for it.
- **Idle hits are one-step hits.** At level 2 they come after exactly 1 step
  (p10, p50 and p90 all 1). Achievement hits come after 8–10 steps. Size
  separates the two (median 7.3–10.1 against 15.6–18.4) only because it
  grows with time: a size floor is a clock in disguise.
- **Most other level-2 hits are short too:** median span 1 in `tele_L4`, 3 in
  the others. Much of level 2's "reaching" is noise landing on a code.

So no size number does the job, and the gate that does is time. A
**minimum hold**, under which a goal can't count as reached in its first
step at level 2:
- blocks 91–96% of idle hits and 0–8.5% of achievement hits;
- also blocks 20–60% of other hits, mostly one-step hits themselves.

Allowing 3 steps starts to cost achievement hits (7–17%). At level 3 the
same rule is 2 ticks (8 steps): 89% of `tele_L3`'s idle hits blocked, 8–22%
of achievement hits. Level 4 had 7 hits, too few to calibrate. A second
change follows from the stochastic half's flat size: measure the reach test
on RSSM1's deterministic half only. That is untested as a reach test.
Both gates, with their proof, are in `docs/design-gated-goals.md`.

Known gaps in these runs:
- **The 5-level run has a different row length** (above), so `tele_L5` vs
  `tele_L4` mixes depth with row length.
- **RSSM4 gets only the 1-tick target** (2 ticks a row; 4 in `tele_L5`).
- **Lives are short** (§9.1): RSSM4 ticks about 4 times a life.
- **One seed each, and a different batch shape and model size from the
  references**, so a score gap against `abl_plain` or `next_nomask` is not
  evidence for depth (§12). `tele_L1`, `tele_L2`, `tele_L3` and `tele_L4`
  are matched in size, batch and dreams, but are still one seed each.
