# Prior-art check: the shared critic and the Telescoper

2026-12-01. One pass of web and paper search; abstracts read for every paper
below, and Hieros's method section and hyperparameter table read in full. Not
a full literature review: a paper that turns up later can still collide.

Prompted by two claims: "a shared critic is very original", and "the shared
critic is what raised v1.2 [masked] over v1.1".

## 1. The shared critic (v1.2, and the Telescoper's §6)

What v1.2 does (`docs/design-manager.md`): one critic network with a `game`
head read by both actors and a `goal` head read by the bottom actor only. The
manager has no critic of its own: it scores all 13 goals with the game head,
Q(s, g) = V_game(s, g, step 0), and follows the exact gradient
Σ_g π(g|s) A(s, g).

| part of it | prior work |
|---|---|
| one critic serving the high and the low policy | **Option-critic** (Bacon, Harb, Precup, AAAI 2017): the policy over options picks by the option-value Q_Ω(s, ω), and the intra-option policies learn from Q_U, which is built from the same Q_Ω. No separate manager critic. |
| | **DAC** (Zhang, Whiteson, NeurIPS 2019): an actor-critic on each of two augmented MDPs, and a proof that with state-value critics "only one critic is necessary". |
| | **HIQL** (Park et al., NeurIPS 2023): both levels' policies extracted from one goal-conditioned value function (offline). |
| the manager scores a goal by a goal-conditioned value | Q_Ω(s, ω) in option-critic is exactly this; universal value functions (Schaul et al. 2015) for the goal-conditioned form. |
| exact gradient over all goals | Mean Actor-Critic (Allen et al. 2017), Expected Policy Gradients (Ciosek, Whiteson 2018). |
| separate heads or critics per reward stream, each with its own return | RND (Burda et al. 2018); Director (Hafner et al. 2022) learns one critic per reward signal. |
| worker trained on game reward plus a weighted goal reward; manager on game reward only | **FeUdal Networks** (Vezhnevets et al. 2017): worker advantage R + αR^I, manager on R alone. **Director** and **Hieros** route rewards the same way. So "the worker's goal reward cannot pay the manager" is not new. |

Also found, not read past the title or abstract: Huang et al., *Hierarchical
RL with attention-driven multi-actor A2C and shared critic for fleet
management* (Expert Systems with Applications, 2026; full text bot-blocked);
Yang et al. (IEEE TNNLS 2018), several skill actors under one shared critic
with a separate meta critic.

**Verdict.** Sharing one critic between hierarchy levels is established (2017,
2019, 2023). What we did not find as a whole: one network whose game head is
read by every level while each goal head is read only by the level that
receives that goal, with managers trained by the exact expectation over all
goals under that head. That is a combination of known parts (option-critic or
DAC for the sharing, FuN for the routing, Mean Actor-Critic for the update).
It may be a fair engineering contribution. It is not "very original".

## 2. Did the shared critic raise v1.2 over v1.1?

Not shown by our runs.

- **Five things changed at once** from v1.1 (`mgr2`) to v1.2 (`mgr3`): the
  shared two-headed critic; the exact all-goals manager gradient (instead of
  one sampled goal); goals held until reached or 32 steps; imagination resuming
  the replay's goal and step, with the replay value loss back on; separate
  per-stream returns instead of one summed reward with a manager bonus. No run
  removes the critic alone.
- **The test gap is under the noise bar.** On the fixed worlds 0–29: v1.1
  9.40 ± 0.54, v1.2 9.97 ± 0.36, a gap of +0.57. One seed each; a gap under
  about 1.1 between two single 30-world runs is not evidence
  (`docs/ablations.md`).
- **Training points the same way but is one seed each:** 9.85 against 8.81
  over the last 100k steps.
- **Both are pre-fix code.** Both had the RSSM-2 leak (training saw up to 7
  future steps), and `docs/ablations.md` judges that old v1.2 likely exploited
  it. v1.2 on the fixed code scores 8.77 / 8.83 / 8.73 on the same worlds,
  under v1.1's 9.40; v1.1 was never rerun on the fixed code, so there is no
  clean comparison either way.
- **Both are masked runs**, which count as cheating from 2026-11-08. On honest
  runs the manager's own share over RSSM-2 alone is +0.20 ± 0.24
  (two seeds): not established.

The test that would settle it: honest v1.2 with only the critic switched back
to v1.1's separate critics, everything else equal, two or more seeds, scored
on 60 worlds.

## 3. The Telescoper

**Hieros** (Mattes, Schlosser, Herbrich, ICML 2024; arXiv 2310.05167) is close
to a duplicate of the stack:
- built on DreamerV3; every layer has its own world model (S5), its own
  actor-critic and a subgoal autoencoder;
- only the bottom layer touches the environment; layer i+1's world model is
  trained on the k consecutive states of layer i's world model;
- subgoals are held for k steps of the layer below, so layer 3 picks every k²
  steps; the paper says the stack "can easily be scaled to multiple hierarchy
  levels";
- each layer's reward is extrinsic + w_g × subgoal reward from the layer above
  + novelty: the same routing as the Telescoper's (game for everyone, the goal
  you are given, never the goal you give);
- defaults: **3 layers, k = 4**, imagination horizon 16, 8×8 categorical
  subgoals; Atari 100k.

So "a stack of identical levels, each a world model plus an actor-critic,
ticking 4× slower and passing goals down" is taken, down to r = 4.

**But Hieros does not show that its stack helps.** Its depth ablation
(Appendix F.3: depth 1, 2, 3, 4 on Krull, Breakout, Battle Zone, Freeway)
finds one layer "significantly better" than two or more. Its headline
(Atari100k mean human-normalised 120 against DreamerV3's 112, three seeds)
comes with a new world model (S5) and a new replay sampler as well, and no
depth ablation over the whole benchmark. Its own explanation: Atari's dynamics
look the same at every timescale, and in Breakout the subgoals only said
"raise the score", which told the level below nothing. Its biggest gains are
in Frostbite, James Bond and Private Eye, games with distinct stages, which
it credits to the subgoals. Whether a stack helps in a long game is open.

| | Hieros | Telescoper |
|---|---|---|
| critic | one per layer | one network, game head shared, goal heads routed (§1 above) |
| manager update | its own actor-critic | Q over all codes from the shared critic, exact gradient |
| where upper levels learn | each layer imagines in its own world model, 16 of its own steps | all levels in one 72-step RSSM1 dream, upper RSSMs ticking on dreamed latents (`imag_tick`) |
| what each actor reads | its own layer's state | RSSM1 (the present) plus its own RSSM_i |
| upper world model | full S5 world model per layer | deterministic GRU, predicts the lower state 1/2/4 ticks ahead and recalls it back |
| goal | a target state (Director-style autoencoder codes), held k steps | a direction of change in the lower state (FuN's cosine progress, as a learned codebook), re-picked on reach, cap or a cascade from above |

Each row on the right is a candidate difference; none is tested yet. FuN
already defines goals as directions with cosine progress, so only the
codebook, the re-pick rule and the cascade are ours in the last row.

Other related work:
- **Clockwork VAE** (Saxena, Ba, Hafner, NeurIPS 2021): latent levels ticking
  at fixed, slower clock rates; video prediction, no control.
- **THICK** (Gumbsch et al., ICLR 2024): a high-level world model that ticks
  at learned context changes, used for planning.
- **SF-RSSM** (Wang et al., AAAI 2026): an RSSM with a fast branch and a slow
  GRU branch, distillation from slow to fast, curiosity where they disagree.
  Close to RSSM-2 as "a slow world model", without goals or a hierarchy.
- **HAC** (Levy et al., ICLR 2019): three and more levels passing goals down,
  one critic per level, no world model.
- On Craftax, the 2026 hierarchical work found (CODE-SHARP, LLM-evolved
  program policies, VLM-guided goals) is LLM- or program-based. No
  world-model goal hierarchy on Craftax turned up.

## 4. What may still be new

- Training every level inside one bottom-level dream, with the slow world
  models ticking on the dreamed latents.
- The critic routing of §1 as one network across any number of levels.
- v1.2's map RSSM-2, trained on hindsight map labels limited to what the agent
  saw (searched only lightly).
- A world-model goal hierarchy on Craftax.

Any write-up should cite option-critic, DAC, FuN, Director and Hieros, and
present the critic as a design choice to be tested, not as the source of the
v1.2 gain.
