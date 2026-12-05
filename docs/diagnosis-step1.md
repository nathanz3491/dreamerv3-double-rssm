# Step 1: where do the honest agents fail? (diagnosis of existing checkpoints)

Status: run on 2026-12-05 on the 5090 box, CPU only, beside the Telescoper
queue. Tools: `tools/diag_probes.py` (the probes) and `tools/diag_report.py`
(the tables). Logs: box `~/logdir/diag/`.

## The plan (an English summary of the brief we were given)

Two signals had no diagnosed cause:

1. **The plain baseline is low.** `abl_plain` scores 4.77 ± 0.28
   achievements (1.71% of the maximum return) and never collects stone, while
   strong single-level world models on Symbolic Craftax-1M are reported at
   6.59% (Simulus) and 7.23% (EASimulus). Before adding a second world model,
   find out whether the plain agent fails at **local execution**, at
   **pure-imagination training with `train_ratio 512`**, or at **long-horizon
   decisions**.
2. **The rule mask doubles the score (5.63 → 11.20 for the `next` agent), and
   the honest gains are small.** `honest_map_fix` (5.70) and `next_nomask`
   (5.63) are within the 30-world noise (~1.1) of `abl_plain`. Is the failure
   **"can't do what's in front of it" (rules)**, **"forgets what left the
   view" (memory)**, or **"the manager asks for goals the worker can't reach"
   (competence gap)**?

Experiment 1A (no training) probes the existing checkpoints:

- **Probe 1, local execution:** with materials, table and position ready, how
  often is a wood or stone pickaxe made within 1–3 steps? And in normal play,
  how many actions silently become no-ops because a precondition fails?
- **Probe 2, out-of-view memory:** paired scenes whose current 9×11 view and
  inventory are identical and whose histories differ (a crafting table seen
  earlier on the left or on the right, now out of view, and worth returning
  to); a control with the table still in view. Does `honest_map_fix` beat the
  plain agent only when the target is out of view?
- **Probe 3, competence gap:** on `v12_nomask` and `next_nomask`, compare what
  the manager expects of its candidate goals with what the worker actually
  achieves in the real game from the same states, and substitute a truly
  reachable goal for the manager's (the Hi-LeWM test) to see whether the worker
  can execute at all.

Experiment 1B (only if probe 1 shows the plain agent stuck locally): two cheap
single-level fixes on `main`, 1.1M steps, 3 seeds, 60 fixed worlds each:
**Dyna with warmup** (start imagination training later and keep mixing real
and imagined trajectories in the policy update) and **time-balanced replay**
(Hieros's O(1) ETBS sampling instead of uniform replay).

References named by the brief: Craftax (Matthews et al., ICML 2024); Dedieu et
al., ICML 2025 (Dyna with warmup on Craftax-1M); Simulus (Cohen et al.);
Hieros (Mattes et al., ICML 2024; ETBS); LAPA and Hi-LeWM (competence gap and
the real-subgoal substitution). The external scores above are the brief's; we
did not re-check them.

## What we checked first

- The brief's numbers for our runs hold: `abl_plain` 4.77 ± 0.28, return
  1.71%, COLLECT_STONE 0% (`docs/eval_results.json`); `train_ratio 512` is in
  its config.
- **`abl_plain`'s checkpoint no longer exists** (deleted with 27 other runs'
  on 2026-11-13 to free disk). `vanilla` stands in: plain DreamerV3, same size
  and flags, 4.63 on the same 30 worlds. `honest_map_fix`, `v12_nomask` and
  `next_nomask` have their checkpoints. `tele_L3` (the 3-level Telescoper) was
  added once it finished training.
- `tools/craft_probe.py` and `tools/action_audit.py` existed but built configs
  from flags; the new tool loads each run from its own saved config (as
  `death_eval.py` does) and runs in the pre-split code (`~/vtmgr`), which
  loads all four runs.

## Method

Every probe acts with the training policy (sampled, as the test scores do),
on the CPU, from fixed world seeds.

**Rigged crafting.** 200 worlds per item. The 3×3 around the agent becomes
grass, a crafting table goes on the tile north of it, meters are filled.
Wood pickaxe: 5 wood, no pickaxe. Stone pickaxe: 5 wood, 5 stone, the wood
pickaxe. The agent starts from a fresh state (the scene is its first
observation) and acts for 40 steps; success is the pickaxe in the bag.

**Wasted actions.** 20 full episodes on worlds 0–19. A step is wasted when
nothing about the agent changed: position, inventory, achievements, the block
it faces, sleep, mob health, and food or drink going up. Split by action:
NOOP; a move that did not move; DO on nothing; any other action (craft,
place, sleep, ...) that changed nothing, which is a failed precondition, with
the subset that can never succeed on floor 1 (potions, magic, enchanting,
attribute points, diamond and iron tiers) counted separately.

**Out-of-view memory.** 100 worlds × 2 sides × 2 conditions. A 13 × 27 area
is cleared to grass, mobs are removed, the bag holds 1 wood (2 are needed to
place a new table, 1 makes a pickaxe at an old one). The agent starts next to
a table, is walked 7 tiles away by a fixed script (its actions are fed to its
own state as if it had chosen them), then steps down and up on the same
column: once (delay 0) or 21 times (delay 40). It ends on the same tile,
facing up, with the table 8 tiles to the left or right: out of the 11-wide
view. Control: the table 3 tiles away, in view. Then the agent acts for 60
steps. Measures: the first sideways move is toward the table; tiles moved
toward its side by step 20; reached the table; made the pickaxe. Only pairs
whose two final observations are identical are counted in the main rows (a
mob spawning in view breaks a pair).

**Manager vs worker.** 60 worlds, the first 6 manager decisions of each
(`v12_nomask`, `next_nomask`: shared critic, 13 named goals, hold 32). At each
decision the env and the agent's state are saved; for every goal not yet
reached, the state is restored, the goal is pinned for one hold (32 steps),
and the probe records whether the worker reached it. Compared: the goal the
manager picked, the manager's distribution over open goals, the mean and the
best over open goals, and the goal the agent actually reached next within 64
steps of free play (a goal known to be reachable from that state).

## Results

(filled in below as the runs finish)
