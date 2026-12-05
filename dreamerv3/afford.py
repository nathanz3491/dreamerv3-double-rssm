"""The affordance model: what each action would do here (docs/design-afford.md).

The rule mask that this family replaces reads the game's action rules: it knows
which of the 43 actions can change anything in a given state, and it costs the
agent nothing to be told. It is worth +2.6 to +2.9 achievements wherever it was
measured, and it counts as cheating. The affordance model asks the same question
of the agent's own data instead:

  effect    how much does the observation change if this action is taken here?
  known     do the members of an ensemble agree about that?

An action the ensemble *confidently* calls inert gets its logit pushed down (a
soft prior, never a hard zero). An action the members *disagree* about is left
alone and is what the probe explores. The distinction is the whole point: the
learned mask of B3-fix failed because a single model's "does nothing" cannot be
told apart from "not learned yet", so it blocked 55% of the actions that would
have worked and starved the world model of the data that would have taught it.

Nothing here reads the game's rules, the action indices, ``obs['valid']``, the
observation's layout or the achievement flags: only the agent's own
observations and actions. The label is

  e = sum_j w_j * log1p(|delta_j| / eps)

over the change ``delta`` in the observation vector, with ``w_j`` a frozen
per-dimension weight (see ``rarity_weights``) that makes a change in a
rarely-changing dimension (the inventory: crafting) count for more than a change
in an always-changing one (the meters, a mob walking through the view).

Pure numpy; every function takes ``xp`` (numpy or jax.numpy) so the tests run
without JAX and the agent runs jitted.
"""

import numpy as np

EPS = 1e-8


def _sigmoid(x, xp):
  """Logistic, without scipy (numpy) or jax.nn (jax) on the import path."""
  return 1.0 / (1.0 + xp.exp(-xp.clip(x, -30.0, 30.0)))


def _softmax(x, xp):
  """Softmax over the last axis, shifted by its maximum."""
  x = x - x.max(-1, keepdims=True)
  e = xp.exp(x)
  return e / e.sum(-1, keepdims=True)


def effect_label(delta, weights, eps, xp=np):
  """(..., D) change in the observation -> (...) the effect size of the action
  that caused it. Zero change is exactly zero; a change in one dimension of
  size ``s`` contributes ``w_j * log1p(s / eps)``.

  ``eps`` is the resolution below which a change counts as noise: the Craftax
  meters tick by a few thousandths a step, an inventory slot changes by a tenth
  or more. ``weights`` is (D,), normally the rarity weights.
  """
  return (weights * xp.log1p(xp.abs(delta) / eps)).sum(-1)


def rarity_weights(changed, steps, floor=1e-4, xp=np):
  """Per-dimension weights from how often each dimension changed.

  ``changed`` (D,) counts the transitions in which dimension j changed by more
  than eps, ``steps`` how many transitions were counted. A dimension that
  changes every step (a meter) gets weight ~0, one that changes in a thousand
  transitions (an inventory slot) gets ~7, so the label separates "a mob moved"
  and "the meters ticked" from "an item was crafted". Normalised to mean 1, so
  the label keeps the scale of the unweighted one.
  """
  rate = changed / xp.maximum(steps, 1.0)
  w = -xp.log(rate + floor)
  return w / xp.maximum(w.mean(), EPS)


def ensemble_stats(preds, xp=np):
  """(E, ..., A) member predictions -> (mean, std) over the members, (..., A).

  The mean is what the ensemble believes the action does; the std is how much
  its members disagree, which is the epistemic part the gate and the probe read.
  """
  return preds.mean(0), preds.std(0)


def member_loss(preds, taken, label, masks, xp=np):
  """(E, ..., A) member predictions, (...) the action that was taken, (...) its
  label and (E, ...) per-member bootstrap masks -> (E, ...) each member's
  squared error on the taken action, zero where its mask is 0.

  Only the taken action is supervised: nothing here knows what the other 42
  would have done. The masks are what keeps the members from collapsing onto
  one function (docs/design-afford.md §2); the caller divides by the mask's
  rate so the loss keeps its scale.
  """
  pick = lambda p: xp.take_along_axis(p, taken[..., None], -1)[..., 0]
  err = xp.stack([xp.square(pick(p) - label) for p in preds], 0)
  return err * masks


def ensemble_loss(preds, taken, label, masks, rate, xp=np):
  """(...) the ensemble's loss per sample: the members' squared errors on the
  taken action (``member_loss``), averaged over members and divided by the
  bootstrap ``rate``.

  Each member sees a share ``rate`` of the batch, so without the division its
  loss -- and with it the heads' effective learning rate -- would shrink by
  that share. ``rate`` is 1 for the plain ensemble, whose masks are all 1.
  """
  return member_loss(preds, taken, label, masks, xp).mean(0) / rate


def gate(mu, sd, tau_rel, tau_sd, s_rel, s_sd, beta, gamma, xp=np):
  """The additive logit bias of the affordance gate.

  ``mu`` and ``sd`` are (..., A), the ensemble's mean and disagreement about
  each action's effect (in the label's log units). The state's *reference* is
  its most inert action, ``min_a mu(a)``: an action is inert when it does no
  more than the most inert action does, which is the level of the drift (meters,
  mobs) in that state. Nothing here needs to know which action is "do nothing",
  or that one exists beyond the weakest assumption that some action in every
  state changes nothing.

  Returns ``(bias, info)``:

    inert     in [0, 1]: the action does no more than the reference AND the
              ensemble agrees about it AND it agrees about the reference
    unknown   in [0, 1]: the members disagree about this action
    bias      = -beta * inert + gamma * unknown

  ``tau_rel`` is how much more than the reference counts as an effect (log
  units, so 0.7 is "twice as much"), ``tau_sd`` how much disagreement counts as
  not known yet, ``s_*`` the softness of the two tests. Both tests are
  sigmoids, so the bias is smooth in the ensemble's output.
  """
  idx = xp.argmin(mu, -1)[..., None]
  ref = xp.take_along_axis(mu, idx, -1)
  ref_sd = xp.take_along_axis(sd, idx, -1)
  rel = mu - ref
  agree = _sigmoid((tau_sd - sd) / s_sd, xp)
  agree_ref = _sigmoid((tau_sd - ref_sd) / s_sd, xp)
  inert = _sigmoid((tau_rel - rel) / s_rel, xp) * agree * agree_ref
  unknown = 1.0 - agree
  bias = -beta * inert + gamma * unknown
  info = {'rel': rel, 'inert': inert, 'unknown': unknown, 'ref': ref,
          'ref_sd': ref_sd, 'agree': agree}
  return bias, info


def mix_floor(logits, bias, floor, uniform, xp=np):
  """The policy's logits with the gate and the exploration floor applied:

    p = (1 - floor) * softmax(logits + bias) + floor * q
    q = (1 - uniform) * softmax(bias) + uniform / A

  so the actor's own distribution is shifted by the gate, and the floor -- the
  mass DreamerV3 reserves for exploration -- goes to the actions the gate does
  not call inert instead of being spread evenly over all 43. ``uniform`` keeps a
  share of the floor on every action, so no action is ever starved of data.
  Returns log-probabilities, ready for a Categorical.
  """
  A = logits.shape[-1]
  probs = _softmax(logits + bias, xp)
  q = _softmax(bias, xp)
  q = (1.0 - uniform) * q + uniform / A
  probs = (1.0 - floor) * probs + floor * q
  return xp.log(xp.maximum(probs, 1e-12))


def probe_probs(sd, temp, uniform, xp=np):
  """(..., A) ensemble disagreement -> (..., A) the probe's sampling
  distribution: softmax(temp * sd / mean(sd)), mixed with uniform.

  The probe is the data-collection half of the design: it presses the actions
  the ensemble does not understand, which is where the frontier keys are (an
  action nobody has pressed in that kind of state is one the members cannot
  agree about). Normalising by the state's own mean disagreement keeps ``temp``
  scale-free.
  """
  A = sd.shape[-1]
  scale = xp.maximum(sd.mean(-1, keepdims=True), EPS)
  q = _softmax(temp * sd / scale, xp)
  return (1.0 - uniform) * q + uniform / A
