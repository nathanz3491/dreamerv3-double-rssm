# Proofs for the Telescoper

Companion to [`design-telescoper.md`](design-telescoper.md) (§11). Revision 1,
2026-11-30, on `family/v-telescoper`.

**Rule (from 2026-11-27).** A design runs on the box only after a written proof
that it helps, and only after the proof's assumptions have been checked on
existing data.

**What this proof can show.** Not a score. It answers one design question with
a conditional claim: *does level 2 of the stack need a world model of its own,
or does RSSM1's state already hold what RSSM2 remembers?* The answer decides
which run comes next: a separate level-2 world model (the Telescoper as
written), or a head on RSSM1 (ablation B in the design discussion).

---

## 0. Setting

| symbol | what it is |
|---|---|
| $Y = h_1$ | RSSM1's state: `deter` and the flattened `stoch`, 5120 floats at `size50m` |
| $Z = h_2$ | RSSM2's state `deter2`, 1024 floats: the last closed 8-step window |
| $c, p$ | a cell of the 9×9 egocentric window (each cell is 4×4 tiles) and one of the 13 terrain planes (water … path) |
| $M_{c,p}$ | what the agent has seen of cell $c$: the fraction (water, stone, sand, plant) or presence (the rest) of plane $p$ among its seen tiles. Built by `craftax_map.ObservedTargets` from the agent's own observations and actions, the same labels RSSM2 trains on |
| $X_{c,p}$ | a Bernoulli($M_{c,p}$) variable: "a random seen tile of $c$ is of type $p$". Binary for presence planes |
| $a_{t,c}$ | steps since cell $c$ was last in view |

The question is about **long memory**: entries with $a_{t,c}\ge 33$, half
RSSM1's 64-step training window and more. Entries in view ($a=0$) are the
sanity check: RSSM1 sees them.

## 1. Lemma 1: RSSM2 cannot change what RSSM1 holds

RSSM2's input is stop-gradiented when acting (`agent.py:1065`) and when
training (`agent.py:1174`). So no RSSM2 loss reaches RSSM1, and in `v12_nomask`
and `next_nomask` RSSM1 is what DreamerV3's RSSM learns from that run's data.
Whatever RSSM1 remembers there, it would remember without RSSM2, on the same
data. $\square$

(The data itself differs from a plain run, because the policy reads RSSM2. That
is assumption A1.)

## 2. Lemma 2: the value of extra information is bounded by conditional mutual information

Let a decision $a$ be taken after seeing $Y$, or after seeing $(Y,Z)$, with
payoff $u(a,X,W)\in[0,U]$. Assume (A2) that $Z$ tells nothing about the rest
of the payoff-relevant state $W$ beyond $X$: $W\perp Z\mid (Y,X)$. Then

$$V_{YZ}-V_Y\;\le\;U\,\mathbb E\,\mathrm{TV}\big(P(X|Y,Z),P(X|Y)\big)\;\le\;U\sqrt{\tfrac12\,I(X;Z\mid Y)}.$$

*Proof.* With $\tilde u(a,x,y)=\mathbb E[u(a,x,W)\mid y,x]\in[0,U]$, A2 gives
$\mathbb E[u\mid y,z]=\mathbb E_{X|y,z}\,\tilde u(a,X,y)$ and
$\mathbb E[u\mid y]=\mathbb E_{X|y}\,\tilde u(a,X,y)$. For each $(y,z)$,

$$\max_a\mathbb E[u|y,z]-\max_a\mathbb E[u|y]\le\max_a\big(\mathbb E[u|y,z]-\mathbb E[u|y]\big)\le U\,\mathrm{TV}\big(P(X|y,z),P(X|y)\big),$$

since a function with values in $[0,U]$ changes its mean by at most $U$ times
the total variation. Average over $(y,z)$, since $V_Y$ does not depend on $z$.
Pinsker gives $\mathrm{TV}\le\sqrt{\mathrm{KL}/2}$, and Jensen (the square root
is concave) gives $\mathbb E\sqrt{\mathrm{KL}/2}\le\sqrt{\mathbb E\,\mathrm{KL}/2}$,
with $\mathbb E_{Y,Z}\,\mathrm{KL}\big(P(X|Y,Z)\,\|\,P(X|Y)\big)=I(X;Z\mid Y)$. $\square$

Applied with $X$ one map entry $X_{c,p}$, the bound covers every decision that
turns on that entry ("is there water up and to the left"). Information in nats.

## 3. From probes to $I(X;Z\mid Y)$

For any predictor $q$, the expected log-loss is
$\mathbb E[-\log q(X|\cdot)]=H(X|\cdot)+\mathbb E\,\mathrm{KL}(P\,\|\,q)$. The
binary cross-entropy of a probe against the soft target $M$ is exactly this
log-loss on $X$. Write $\ell_Y,\ell_{YZ}$ for the held-out losses of a probe on
$Y$ and on $(Y,Z)$, and $\varepsilon_Y,\varepsilon_{YZ}$ for their excess
(KL) terms. Then

$$G\;=\;\ell_Y-\ell_{YZ}\;=\;I(X;Z\mid Y)+(\varepsilon_Y-\varepsilon_{YZ}).$$

So the probe gap $G$ measures the conditional information exactly when the two
probes are equally efficient (A3). The Bernoulli noise in $X$ is the same for
every predictor and cancels.

**How the probes are kept comparable** (`tools/probe_stats.py`):
- Both inputs have the same width: $Y$ alone gets $2k$ PCA components; the pair
  gets $k$ from each. The PCA and the probe are fitted on training episodes
  only.
- Folds split by episode (world), never inside one, so a test world is never
  seen in training.
- Each probe starts as the floor (its bias is the training mean), stops early
  on held-out training episodes, and is scored on the test episodes.
- Also reported: $R=G/(\ell_{\text{floor}}-\ell_{YZ})$, the share of what the
  pair knows above the floor that $Y$ alone lacks. $R\approx 0$: RSSM1 holds
  it all. $R\approx1$: all of it comes from RSSM2.

## 4. The claim and the decision rule

**Theorem.** Under A1–A5, on long-memory entries ($a\ge33$):

1. If $G\le g$, then for decisions that each turn on one map entry, reading
   RSSM2 as well as RSSM1 gains at most $U\sqrt{g/2}$, averaged over the
   entries (Lemma 2 with §3, then Jensen over entries:
   $\mathbb E_k\sqrt{I_k/2}\le\sqrt{\mathbb E_kI_k/2}$). At $g=0.01$ nats that
   is $0.07\,U$. A single entry can sit above the average.
2. If $G>0$, then $I(X;Z\mid Y)>0$ for some entry: RSSM2 holds map memory that
   RSSM1 does not.

**The rule**, fixed before any data is seen (`probe_stats.RULE`). Read on the
pooled $a\ge33$ entries, with 95% bootstrap intervals over episodes:

| verdict | condition | next step |
|---|---|---|
| VOID | fewer than 10 test episodes with such entries; or **S1** fails (in view, the $Y$ probe removes < 25% of the floor's loss); or **S2** fails (map runs: the $Z$ probe recovers < 50% of what RSSM2's own trained map head gains over the floor) | the probe is too weak or the data too thin: rerun with an MLP probe or 60 worlds before reading anything |
| YES | $G$'s interval is above 0 and $R\ge0.25$ | keep a separate level-2 world model, as the design has it |
| NO | $R$'s interval is below 0.10 | RSSM2 adds no map memory here. Run ablation B (one RSSM with RSSM2's heads) before a separate model; level 2 of the stack can be a head on RSSM1 |
| INCONCLUSIVE | anything else | 60 worlds and a second seed before deciding |

A verdict counts only if the linear and the MLP probe (`--hidden 512`) agree.
That is the A3 check: if RSSM1 held the map in a form a linear probe misses,
the MLP probe closes the gap and the verdict changes.

**Two runs, two questions.**
- `v12_nomask` (RSSM2 trained on map labels; S2 applies): does a slow model
  built *for* the map hold more than RSSM1?
- `next_nomask` (label-free RSSM2: the Telescoper's own block at level 2): does
  the block hold any map memory beyond RSSM1? A NO here says the block, as
  designed, would not supply memory through the map. It does not say RSSM2 is
  useless there: a label-free RSSM2 is trained to predict RSSM1 ahead and recall
  observations, so it may hold things other than the map (A2 is weaker for it).

## 5. Assumptions and their checks

| # | assumption | check | status |
|---|---|---|---|
| A0 | the checkpoints exist | `ckpt/latest` of `v12_nomask` (2026-11-04) and `next_nomask` (2026-11-09) on mm, `~/dev/shared/summerschool/home/logdir`. The `abl_*` checkpoints were deleted on 2026-11-13 | ✅ 2026-11-30 |
| A1 | the run's own states on the 30 scoring worlds are the states that matter | same worlds as scoring, same sampling policy. One checkpoint (1.1M steps), one seed each | stated; not testable |
| A2 | RSSM2 informs decisions only through the map ($W\perp Z\mid Y,X$) | `v12_nomask`: RSSM2's only losses are the map and its own cell (`mapmodel.loss`). `next_nomask`: its losses are wider (RSSM1 ahead, observation back) | partial; weakest for `next_nomask` |
| A3 | the probes are equally efficient on $Y$ and on $(Y,Z)$ | S1, S2 and the linear/MLP agreement, at run time | at run time |
| A4 | the labels are honest and in RSSM2's frame | the same `ObservedTargets` class builds RSSM2's training targets; `test_craftax_map` checks it against the true state | ✅ by construction |
| A5 | RSSM2 cannot shape RSSM1 | stop-gradient at `agent.py:1065` and `agent.py:1174` (Lemma 1) | ✅ 2026-11-30 |
| A6 | the actor reads RSSM2 at all | at 1.1M steps, `v12_nomask`'s `map/gate` is −0.54 and `next_nomask`'s `memory/gate` is 0.97 (`metrics.jsonl`) | ✅ 2026-11-30 |

## 6. What is still weak

- **Information, not format.** Lemma 2 bounds what RSSM2 adds as information.
  It says nothing about format: a decoded map crop may be easier for the actor
  to use than the same facts spread through RSSM1's state. A NO verdict
  therefore points to a head on RSSM1 (ablation B), not to dropping the map
  altogether.
- **One entry at a time.** The bound is per entry. Decisions that combine many
  entries are bounded by the joint information, which the per-entry probes do
  not measure.
- **A1.** One checkpoint, one seed, the end of training. RSSM1 may hold more or
  less earlier in training.
- **Ages are in the observer's frame.** After a ladder the frame restarts, so
  ages and labels on lower floors start over.

## 7. How to run it

The probe is a side job: it goes through `~/safe_job.sh` and runs once the 5090
box is up. The code is on this branch: `tools/map_probe.py`, `tools/probe_stats.py`,
with numpy tests in `tools/test_probe_stats.py` and `tools/test_map_probe.py`
(12 pass locally). The JAX half (`collect`) has not run yet.

```bash
# v12_nomask: this branch's agent code is family/v's, so run from here
cd <family/v-telescoper>
~/safe_job.sh -m 16 env PYTHONPATH=. python tools/map_probe.py \
    collect --logdir ~/logdir/v12_nomask --config-from-run --out ~/probe/v12_nomask.npz
~/safe_job.sh -m 16 python tools/map_probe.py analyze ~/probe/v12_nomask.npz
~/safe_job.sh -m 16 python tools/map_probe.py analyze ~/probe/v12_nomask.npz --hidden 512
# next_nomask: its own agent code, this branch's tool
cd <family/next>
~/safe_job.sh -m 16 env PYTHONPATH=. python <family/v-telescoper>/tools/map_probe.py \
    collect --logdir ~/logdir/next_nomask --config-from-run --out ~/probe/next_nomask.npz
# then analyze it twice, as above
```

Collecting takes about as long as scoring 30 worlds. Each `.npz` holds at most
36k steps × 6144 float16 features, under 0.5 GB.
