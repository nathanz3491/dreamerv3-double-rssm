# Design: the affordance agent (`family/afford`)

`dv3-afford` is a copy of `family/market` at `dbfd46f` (2026-12-05) with the
affordance model added. `dv3-market` is untouched. Every flag of the new
component is off by default, so the copy trains the base agent until
`--agent.afford.enabled True` is passed.

## The idea in one paragraph

The rule mask is the biggest lever this project has found (+2.6 to +2.9
achievements wherever it was measured) and it is cheating: it reads the game's
action rules through `obs['valid']`. The affordance agent asks the same question
of the agent's own data -- *what would each of the 43 actions do here?* -- with
an ensemble of small heads on the world-model feature, and spends the answer in
two places: a **soft logit prior** against actions the members confidently call
inert, and an **exploration probe** on the actions the members disagree about.
Telling "does nothing" apart from "not learned yet" is the whole design. The two
learned masks of `family/masked` failed because a single model cannot.

## 0. Starting point

| run | rule mask | achievements |
|---|---|---|
| plain DreamerV3 | no | 4.77 ± 0.28 (30 worlds) |
| + RSSM-2 | no | 5.33 |
| `v12_nomask` | no | 6.13 (60) |
| `next_nomask` | no | 5.82 (60) |
| `market12_noq` | no | **6.47 ± 0.20 (60)** |
| best masked run | yes | 11.20 |

The mask is worth +2.63 ± 0.38 on fixed code with three seeds (+2.23 on the
old code). Why, is measured too (`family/masked`, experiment A): only 36-40% of
the policy's probability lands on actions that do anything; the old record could
have placed a furnace in 386 states and never did; one control stood at a table
able to craft a wood pickaxe in 150 states and gave it 0.0% in every one. The
agent reaches the frontier of the tech tree and does not press the button there.

Two learned replacements were tried and both failed:

- **B3** (labels from the world model's latent KL): 87% of its "did something"
  labels were wrong, and the labels fed back into the world model.
- **B3-fix** (labels from the decoded observation, margin and threshold
  calibrated against the rules): at 254k steps its hard mask let through only
  45% of the actions the rules allow. A single model's "does nothing" cannot be
  told apart from "not learned yet".

`dv3-masked/README.md` names the open idea this family implements: *"Block an
action only when a world-model ensemble agrees it does nothing, so an effect not
yet learned stays pressable."*

## Where it sits

Base recipe: `market12_noq`, the best honest run, unchanged --
`--configs craftax size50m --env.craftax.survival potential --env.craftax.goals_obs True --env.craftax.goals_survival True --agent.mapmodel.enabled True --agent.mapmodel.to_actor True --agent.mapmodel.target memory --agent.valid.mask False --agent.manager.enabled True --agent.manager.critic shared --agent.manager.hold 32 --agent.manager.goals named --env.craftax.quota.enabled True`
-- plus `--agent.afford.enabled True`.

The gate is applied in the same three places the rule mask was: while acting, in
the imagined rollouts, and where the imagination losses re-read the policy. The
policy the actor is trained under is the policy it acts with.

## 1. The effect label

For a transition that really happened, with `Δ = obs[t+1] - obs[t]` over the
8268 dimensions of Craftax's own observation (`vector`):

```
e = Σ_j w_j · log1p(|Δ_j| / eps)        eps = 1e-3
y = log1p(e)                            what the ensemble predicts
```

`eps` is the resolution below which a change is noise: the meters tick by a few
thousandths a step, an inventory slot changes by a tenth or more. `w_j` are the
rarity weights of §6. Nothing here knows which dimension is which.

The label needs no rules, no action index and no layout: it is the size of the
change the agent's own observation underwent. It is computed for the action that
was actually taken; the ensemble is asked about all 43.

## 2. The ensemble

`members: 5` MLP heads (`layers: 2`, `units: 512`, silu, RMS norm) on the
stop-gradient world-model feature, each predicting `y` for all 43 actions at
once. Stop-gradient on the way in *and* on the way out: the ensemble is a model
of what the actions do, and neither the actor's nor the critic's loss may
reshape it into whatever raises return.

- **`outscale: 1.0` on purpose.** A zero-initialised head has every member
  predict the same thing from the first step; the ensemble would look confident
  about everything and the gate would suppress every action it had not seen yet.
- **`bootstrap: 0.5` on purpose.** Each member sees an independent
  Bernoulli(0.5) mask over the batch, resampled every update, and its loss is
  scaled by 1/p so the loss scale is unchanged. Members trained on exactly the
  same data differ only by initialisation, and after a few hundred thousand
  updates on a deterministic target they converge towards one function; the
  disagreement the gate and the probe read would then shrink towards zero
  everywhere, and the gate would quietly become a mask on the mean -- the
  B3-fix failure mode with extra steps. Under a bootstrap mask a rare
  state-action pair is seen by about half the members, so "not learned yet"
  stays visible as disagreement for as long as it is true. `bootstrap: 0.0`
  gives the plain deep ensemble, for the ablation.

Mean over members is what the ensemble believes; standard deviation over members
is how much they disagree. Both are in the label's log units.

## 3. The gate

```
reference  ref = min_a mu(a)                 the state's most inert action
rel        rel = mu - ref
inert      = σ((tau_rel - rel)/s_rel) · σ((tau_sd - sd)/s_sd) · σ((tau_sd - ref_sd)/s_sd)
unknown    = 1 - σ((tau_sd - sd)/s_sd)
bias       = -beta · inert + gamma · unknown
```

Three properties are deliberate:

- **The reference is the state's own most inert action**, not a fixed index and
  not an assumed "do nothing" key. In a state where a mob is walking through the
  view, every action's label carries that drift; the minimum over actions is the
  drift level, and an action is inert when it does no more than that. The only
  assumption is that some action in every state changes nothing, and if it fails
  the gate errs towards allowing.
- **Confidence is required twice**, about the action and about the reference. An
  action the members disagree about gets `unknown`, which cancels the penalty and
  adds a small bonus; the reference's own disagreement weakens the whole test.
- **The bias is soft and stop-gradiented.** `inert` is at most 1, so the largest
  possible penalty is `beta` logits (default 6), never a hard zero, and no
  gradient flows from the gate into the ensemble or the actor's logits.

`tau_sd: 0.35` and `tau_rel: 0.7` are provisional: 0.35 log units of
disagreement, and "twice the reference's effect". They are to be calibrated from
the logged `afford/sd` of a short rule-free run, never against the rules (§10).

## 4. The probe

While **collecting** training data, on a `probe: 0.05` share of the steps, the
action is drawn from the ensemble's disagreement instead of the actor:

```
q = (1 - probe_uniform) · softmax(probe_temp · sd / mean(sd)) + probe_uniform / A
```

An action nobody has pressed in that kind of state is one the members cannot
agree about, so the probe presses exactly the frontier keys that experiment A
found dead, and the data it brings back is what teaches the world model and the
ensemble about them. The uniform share keeps every action reachable, and
`probe_temp` is scale-free because the disagreement is normalised by the state's
own mean.

The probe runs only in the new driver mode `'collect'`
(`embodied/run/train.py`, `train_eval.py`). Scoring runs `mode='train'`
(`tools/death_eval.py` keys on `known.greedy`), so a score measures the gated
policy without the exploration.

## 5. The exploration floor

```
p = (1 - floor) · softmax(logits + bias) + floor · q
q = (1 - floor_uniform) · softmax(bias) + floor_uniform / A
```

`floor: 0.01` is the mass DreamerV3 reserves for exploration. Here it is spent
on the actions the gate does not call inert, with a uniform share kept on all 43
so nothing is starved of data. `floor_dist: uniform` replaces `q` by the uniform
distribution, which is DreamerV3's unimix.

**That control matters because of a bug in this fork.** `configs.yaml` sets
`policy.unimix: 0.01`, but `embodied/jax/heads.py:101` builds
`outs.Categorical(logits)` without passing it, and `outs.Categorical` defaults
to `unimix=0.0`. The categorical actor of this fork has had no exploration floor
at all, in every run so far. (Same in `localplay/embodied/jax/heads.py`.)
`afford.floor_dist: uniform` is therefore both the ablation of the gate's floor
and the first honest run with the unimix the recipe always claimed.

## 6. Clocks and frozen counts

- **`affclock`** counts train updates and lives with the parameters, so acting
  can read it. Before `afford.warmup` updates (10,000, about 20k env steps) the
  gate and the probe are off: the distribution is the actor's own, multiplied by
  a traced 0/1 rather than a Python branch.
- **`affrar`** counts, per observation dimension, how many transitions changed it
  by more than `eps`, and freezes at the warm-up. The weights are
  `w_j = -log(rate_j + rarity_floor)`, normalised to mean 1: a dimension that
  changes every step (a meter) gets ~0, one that changes in a thousand
  transitions (an inventory slot) gets ~7. Freezing matters -- if the weights
  kept following the data, an action the agent starts using would make its own
  dimensions look less rare, its effect would shrink towards the drift level,
  and the gate would start suppressing the very action that had just become
  useful.

## 7. What it reads, and what it does not

Reads: the agent's own observations (`vector`, the 8268-float Craftax
observation), its own actions, and its own world-model feature.

Does not read: `obs['valid']` (the constructor asserts the rule mask is off),
`obs['ach']`, the goal features (`goalphi`, `goalreach` are separate keys and
are not in `vector`), the action indices, the meaning of any action or of any
observation dimension, or the game's rules. The label is symmetric over the 43
actions and over the 8268 dimensions.

Disclosed hand-written knowledge that stays in the run because it is part of the
base recipe, not of this component: the named goals and the tech-tree potential
(`--env.craftax.goals_obs`, `--env.craftax.survival potential`), the survival
quota, and the map-model targets. A purist arm without them is listed in §9.

## 8. What it costs

Five heads of 10240 → 512 → 512 → 43: about 27.6M parameters at `size50m`, a
little over half the base model, none of them in the world model. They are
evaluated once per acting step, once per imagined step, and twice per update
where the losses re-read the policy. `members: 3, units: 256, layers: 1` is
about 7.9M and is the first thing to try if throughput drops by more than 15%.

## 9. How it will be judged

Honest scoring, 60 worlds, at least 2 seeds, paired standard errors, one change
at a time. Every arm is `market12_noq` plus:

| arm | flags | what it answers |
|---|---|---|
| `afford_full` | `--agent.afford.enabled True` | does the whole component beat 6.47 ± 0.20? |
| `afford_gate` | `... --agent.afford.probe 0.0` | the gate alone |
| `afford_probe` | `... --agent.afford.gate False` | the probe and the floor alone |
| `afford_unimix` | `... --agent.afford.gate False --agent.afford.probe 0.0 --agent.afford.floor_dist uniform` | the fork's missing unimix, nothing else: the control every other arm is measured against |
| `afford_noboot` | `... --agent.afford.bootstrap 0.0` | is the bootstrap mask needed? |
| `afford_purist` | full, without `goals_obs`, `survival potential`, `quota`, `mapmodel` | the component with no hand-written knowledge in the setup |

Decision rules, fixed in advance: an arm replaces the base recipe only if its
paired 60-world difference exceeds twice its standard error. `afford_full` has
to beat `afford_unimix`, not just 6.47: the floor is a confound and the control
separates "the gate helps" from "the actor finally explores".

## 10. Before it runs

Checks, cheapest first (the rule from `family/v-telescoper` §11: a written proof,
then its assumptions checked on data). Details in
[`proofs-afford.md`](proofs-afford.md).

1. **Unit tests** (`tools/run_tests.py afford`, 27+ tests): label, rarity
   weights, ensemble statistics, gate, floor, probe; and the agent's use of
   them, including that the warm-up leaves the actor's distribution untouched
   and that `floor_dist: uniform` reproduces DreamerV3's unimix exactly.
2. **A short rule-free run** at `size50m` for ~30k updates, reading
   `afford/sd`, `afford/sd_taken`, `afford/label`, `afford/inert_frac`,
   `afford/mass_inert_raw → mass_inert`. Fix `tau_sd` from the distribution of
   `sd` *before* looking at any score, and never against the rules. If `sd`
   collapses towards 0 across the board, the bootstrap mask is not doing its job
   and the gate has become a mask on the mean: stop, do not launch.
3. **Experiment A on the checkpoint** (`family/masked`'s
   `tools/action_suppression.py`): the rule-free question is whether the
   probability on actions that do anything rises from 36-40% and whether the
   frontier keys lift off zero where they work. This is an offline diagnostic
   that reads the rules; it is never used to tune a threshold.

## 11. Known limits

- **The label is observational.** A mob crossing the view or a meter ticking
  changes the observation whatever the agent does. The reference of §3 removes
  the part of that drift which is common to all actions in a state; a drift that
  is systematically tied to one action (for instance an action that makes time
  pass) is not removed, and the gate may call such an action inert.
- **An action that is inert for a reason the observation cannot show** (a
  craft that needs an ingredient the agent has but the state does not reveal)
  is indistinguishable from one that is inert by rule. The gate can only be as
  good as the world model's feature, which is why it is a prior and not a mask.
- **The gate acts on the actor's logits, so it competes with the actor's own
  learning.** If the actor had already learned to avoid an inert action, the
  bias is redundant; if it had not, the bias is doing the work and the actor's
  gradients still push against valid-action suppression underneath.
- **Bootstrap masks cost data per member.** Each member sees half the batch;
  with `members: 5` that is still 20% of every update for each of them, far more
  than a rare pair needs to be learned -- but the ensemble's mean is now an
  average over five half-data fits, not five full-data fits.
- **It has not been run.** Everything above is a design plus unit tests plus
  the rule-free checks of §10. There is no score yet.

## 12. Open questions

1. Does the gate's reference (`min_a mu`) stay stable when all 43 actions do
   something, as in a state where every key has an effect? Then the gate should
   do nothing, and it does; but the ensemble has to be accurate enough to say so.
2. Is `floor: 0.01` the right share once the floor is spent on non-inert
   actions? A larger floor explores more; the uniform share inside it
   (`floor_uniform: 0.2`) is the knob that keeps the old behaviour available.
3. Should the ensemble read the map model's feature as well as the world
   model's? The map model knows what is in view; the ensemble has to infer
   "facing a tree" from the feature, which the world model does carry.
4. Does the probe's data actually reach the ensemble? The probe presses
   high-disagreement actions; if the world model cannot represent what they do,
   the disagreement never falls and the probe keeps pressing the same keys. The
   rule-free check is whether `afford/sd` on probed steps falls over training.
5. Frontier dreaming (`family/frontier`) and the Telescoper are not merged in.
   The gate would sit naturally in front of both.
