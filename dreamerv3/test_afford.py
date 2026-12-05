"""The affordance model: label, gate, floor and probe (afford.py, agent.py).

The pure-maths part runs without JAX; the agent-level part needs it and builds
a stand-in agent, as test_market.py does, so every property is exact.

Run: python -m pytest dreamerv3/test_afford.py
"""

import functools
import types

import numpy as np
import pytest

from dreamerv3 import afford as aff

EPS = 1e-3


# --- the effect label ----------------------------------------------------------
def test_no_change_is_no_effect():
  got = aff.effect_label(np.zeros((3, 5)), np.ones(5), EPS)
  assert got.shape == (3,) and float(np.abs(got).max()) == 0.0


def test_one_dimension_changing_is_log1p_of_its_size():
  delta = np.zeros((1, 4))
  delta[0, 2] = 0.1
  got = float(aff.effect_label(delta, np.ones(4), EPS)[0])
  assert abs(got - np.log1p(0.1 / EPS)) < 1e-5


def test_the_label_does_not_care_about_the_sign():
  delta = np.array([[0.1, -0.1, 0.0]])
  assert abs(float(aff.effect_label(delta, np.ones(3), EPS)[0])
             - float(aff.effect_label(np.abs(delta), np.ones(3), EPS)[0])) < 1e-9


def test_the_label_weighs_dimensions_by_their_weights():
  delta = np.array([[0.1, 0.1]])
  a = float(aff.effect_label(delta, np.array([1.0, 0.0]), EPS)[0])
  b = float(aff.effect_label(delta, np.array([0.0, 2.0]), EPS)[0])
  assert abs(a - np.log1p(0.1 / EPS)) < 1e-5
  assert abs(b - 2 * np.log1p(0.1 / EPS)) < 1e-5


def test_a_change_below_eps_counts_almost_nothing():
  # The meters tick by thousandths; an inventory slot moves by tenths. A tick
  # must not look like an item.
  small = float(aff.effect_label(np.array([[1e-4]]), np.ones(1), EPS)[0])
  big = float(aff.effect_label(np.array([[0.1]]), np.ones(1), EPS)[0])
  assert small < 0.11 and big > 4.0


# --- the rarity weights --------------------------------------------------------
def test_always_changing_dimensions_weigh_almost_nothing():
  # steps = 1000; dimension 0 changed in all of them, dimension 1 in none.
  w = aff.rarity_weights(np.array([1000.0, 0.0]), 1000.0)
  assert w[0] < 1e-3 * w[1]
  assert abs(float(w.mean()) - 1.0) < 1e-6      # normalised to mean 1


def test_a_rare_dimension_weighs_more_than_a_common_one():
  w = aff.rarity_weights(np.array([900.0, 10.0, 1.0]), 1000.0)
  assert w[0] < w[1] < w[2]


def test_weights_are_finite_before_any_transition_was_counted():
  w = aff.rarity_weights(np.zeros(4), 0.0)
  assert np.isfinite(w).all() and abs(float(w.mean()) - 1.0) < 1e-6


# --- the ensemble --------------------------------------------------------------
def test_ensemble_stats_are_the_mean_and_std_over_members():
  preds = np.array([[[1.0, 2.0]], [[3.0, 2.0]], [[5.0, 2.0]]])   # (E, 1, A)
  mu, sd = aff.ensemble_stats(preds)
  np.testing.assert_allclose(mu, [[3.0, 2.0]], atol=1e-6)
  np.testing.assert_allclose(sd, [[np.std([1., 3., 5.]), 0.0]], atol=1e-6)


# --- the ensemble's loss -------------------------------------------------------
def test_each_member_is_scored_only_on_the_action_that_was_taken():
  preds = np.array([[[1.0, 2.0, 9.0]], [[1.0, 3.0, 9.0]]])   # (E, 1, A)
  got = aff.member_loss(preds, np.array([1]), np.array([2.0]), np.ones((2, 1)))
  np.testing.assert_allclose(got, [[0.0], [1.0]], atol=1e-6)


def test_a_bootstrap_mask_zeroes_what_a_member_did_not_see():
  # Two samples, two members; each member sees one sample. Member 0's error of
  # 9 on sample 1 and member 1's error of 4 on sample 0 are both masked out.
  preds = np.array([[[1.0, 2.0], [1.0, 5.0]], [[1.0, 4.0], [1.0, 4.0]]])
  masks = np.array([[1.0, 0.0], [0.0, 1.0]])
  got = aff.member_loss(preds, np.array([1, 1]), np.array([2.0, 2.0]), masks)
  np.testing.assert_allclose(got, [[0.0, 0.0], [0.0, 4.0]], atol=1e-6)


def test_without_masks_the_loss_is_the_plain_mean_over_members():
  preds = np.random.default_rng(0).normal(size=(5, 4, 7))
  taken = np.array([0, 3, 6, 2])
  label = np.array([0.5, -1.0, 2.0, 0.0])
  got = aff.member_loss(preds, taken, label, np.ones((5, 4)))
  pick = np.take_along_axis(preds, taken[None, :, None], -1)[..., 0]
  np.testing.assert_allclose(got, (pick - label) ** 2, atol=1e-6)


def test_a_half_mask_keeps_the_scale_of_the_loss_on_average():
  # ensemble_loss (what the agent calls) divides by the mask's rate; over many
  # draws the masked loss is the unmasked one, so bootstrap does not rescale
  # the heads' learning rate.
  preds = np.random.default_rng(1).normal(size=(3, 1, 5))
  taken, label = np.array([2]), np.array([0.0])
  full = float(aff.ensemble_loss(preds, taken, label, np.ones((3, 1)), 1.0)[0])
  rng = np.random.default_rng(2)
  acc = 0.0
  for _ in range(2000):
    masks = (rng.random((3, 1)) < 0.5).astype(np.float64)
    acc += float(aff.ensemble_loss(preds, taken, label, masks, 0.5)[0])
  assert abs(acc / 2000 - full) < 0.05 * max(full, 1e-3)


def test_the_loss_is_divided_by_the_bootstrap_rate():
  # Before this was a function, the agent divided by max(rate, 1) = 1 and the
  # bootstrap ensemble trained at half the documented loss scale.
  preds = np.random.default_rng(3).normal(size=(4, 2, 6))
  taken, label = np.array([1, 5]), np.array([0.3, -0.2])
  ones = np.ones((4, 2))
  plain = aff.ensemble_loss(preds, taken, label, ones, 1.0)
  np.testing.assert_allclose(
      aff.ensemble_loss(preds, taken, label, ones, 0.5), 2.0 * plain, rtol=1e-6)
  np.testing.assert_allclose(
      plain, aff.member_loss(preds, taken, label, ones).mean(0), rtol=1e-6)


# --- the gate ------------------------------------------------------------------
def _gate(mu, sd, **kw):
  args = dict(tau_rel=0.7, tau_sd=0.35, s_rel=0.15, s_sd=0.1, beta=6.0,
              gamma=0.5)
  args.update(kw)
  return aff.gate(np.asarray(mu, np.float32), np.asarray(sd, np.float32),
                  xp=np, **args)


def test_an_action_at_the_reference_that_the_members_agree_on_is_inert():
  # Action 0 is the most inert (mu 1.0) and all members agree (sd 0.05);
  # action 1 does far more (mu 4.0). The gate is soft, so "inert" tops out near
  # 0.9 rather than at 1: two sigmoids, one for the action and one for the
  # reference it is compared with.
  bias, info = _gate([[1.0, 4.0]], [[0.05, 0.05]])
  assert float(info['inert'][0, 0]) > 0.85
  assert float(bias[0, 0]) < -5.0            # pushed down by ~beta
  assert float(info['inert'][0, 1]) < 0.01
  assert abs(float(bias[0, 1])) < 0.05       # an effective action is untouched


def test_an_action_the_members_disagree_about_is_never_suppressed():
  # Same means as above, but nobody knows what action 0 does here (sd 1.5).
  bias, info = _gate([[1.0, 4.0]], [[1.5, 0.05]])
  assert float(info['inert'][0, 0]) < 0.01
  assert float(info['unknown'][0, 0]) > 0.99
  assert float(bias[0, 0]) > 0.4             # +gamma, the optimistic side


def test_an_uncertain_reference_switches_the_gate_off():
  # The most inert action is itself unknown, so "does no more than the most
  # inert action" means nothing: nothing may be suppressed (the safe direction,
  # and the failure B3-fix had in the other one).
  bias, info = _gate([[1.0, 1.2, 4.0]], [[1.5, 0.05, 0.05]])
  assert float(info['inert'].max()) < 0.05
  assert float(bias.min()) > -0.5


def test_the_reference_is_the_most_inert_action_not_a_fixed_index():
  # The inert action is index 2 here: the gate must not assume which one it is
  # (family/masked's B3 assumed action 0 is NOOP).
  bias, info = _gate([[4.0, 5.0, 1.0]], [[0.05, 0.05, 0.05]])
  assert float(info['ref'][0, 0]) == 1.0
  assert float(info['inert'][0, 2]) > 0.85
  assert float(info['inert'][0, 0]) < 0.01


def test_the_gate_is_monotone_in_the_effect():
  mus = np.linspace(1.0, 4.0, 9)[None]
  bias, info = _gate(mus, np.full((1, 9), 0.05))
  assert (np.diff(np.asarray(info['inert'][0])) <= 1e-6).all()
  assert (np.diff(np.asarray(bias[0])) >= -1e-6).all()


# --- the floor -----------------------------------------------------------------
def test_the_floor_keeps_a_distribution_and_puts_its_mass_off_inert_actions():
  logits = np.array([[2.0, 0.0, 0.0, 0.0]])
  bias = np.array([[-6.0, 0.0, 0.0, 0.0]])       # action 0 confidently inert
  out = np.asarray(aff.mix_floor(logits, bias, 0.01, 0.2))
  probs = np.exp(out)
  assert abs(float(probs.sum()) - 1.0) < 1e-5
  raw = np.exp(logits) / np.exp(logits).sum()
  assert probs[0, 0] < raw[0, 0]                 # the inert action lost mass
  assert probs[0, 1:].sum() > raw[0, 1:].sum()


def test_no_floor_is_the_gated_policy():
  logits = np.array([[2.0, 0.0, 0.0]])
  bias = np.array([[-6.0, 0.0, 0.0]])
  out = np.asarray(aff.mix_floor(logits, bias, 0.0, 0.2))
  want = np.exp(logits + bias) / np.exp(logits + bias).sum()
  np.testing.assert_allclose(np.exp(out), want, atol=1e-5)


def test_a_uniform_floor_is_dreamerv3s_unimix():
  # floor_dist 'uniform' with the gate off is exactly (1 - u) softmax + u / A,
  # the floor this fork's categorical actor never applied.
  logits = np.array([[2.0, 0.0, 0.0, 0.0]])
  zero = np.zeros_like(logits)
  out = np.asarray(aff.mix_floor(logits, zero, 0.01, 1.0))
  probs = np.exp(out)
  want = 0.99 * np.exp(logits) / np.exp(logits).sum() + 0.01 / 4
  np.testing.assert_allclose(probs, want, atol=1e-5)


def test_no_action_is_ever_starved_by_the_floor():
  logits = np.zeros((1, 43))
  bias = np.full((1, 43), -6.0)
  probs = np.exp(np.asarray(aff.mix_floor(logits, bias, 0.01, 0.2)))
  assert float(probs.min()) > 1e-9


# --- the probe -----------------------------------------------------------------
def test_the_probe_prefers_the_actions_the_members_disagree_about():
  sd = np.array([[1.5, 0.1, 0.1, 0.1]])
  q = np.asarray(aff.probe_probs(sd, 2.0, 0.2))
  assert abs(float(q.sum()) - 1.0) < 1e-5
  assert q[0, 0] > q[0, 1] > 0.2 / 4 * 0.9


def test_the_probe_keeps_a_uniform_share_on_every_action():
  sd = np.array([[10.0, 0.0, 0.0, 0.0]])
  q = np.asarray(aff.probe_probs(sd, 4.0, 0.2))
  assert float(q.min()) >= 0.2 / 4 - 1e-6


def test_the_probe_is_uniform_when_nobody_disagrees():
  q = np.asarray(aff.probe_probs(np.zeros((2, 5)), 2.0, 0.0))
  np.testing.assert_allclose(q, np.full((2, 5), 0.2), atol=1e-5)


# --- the agent's use of them (needs JAX) ---------------------------------------
jax = pytest.importorskip('jax')
pytest.importorskip('ninjax')
import jax.numpy as jnp  # noqa: E402

from dreamerv3 import agent as agentlib  # noqa: E402


class _Head:
  """A stand-in ensemble member with fixed predictions, broadcast over the
  batch."""

  def __init__(self, vals):
    self.vals = jnp.asarray(vals, jnp.float32)

  def __call__(self, x, bdims):
    vals = jnp.broadcast_to(self.vals, (*x.shape[:bdims], self.vals.shape[-1]))
    return types.SimpleNamespace(pred=lambda: vals)


class _Clock:
  def __init__(self, n):
    self.n = jnp.asarray(n, jnp.int32)

  def read(self):
    return self.n


def _agent(members, clock=100000, enabled=True, **over):
  af = types.SimpleNamespace(
      gate=True, beta=6.0, gamma=0.5, tau_rel=0.7, tau_sd=0.35, s_rel=0.15,
      s_sd=0.1, floor=0.01, floor_dist='gate', floor_uniform=0.2, probe=0.05,
      probe_temp=2.0, probe_uniform=0.2, warmup=10000)
  for k, v in over.items():
    setattr(af, k, v)
  a = types.SimpleNamespace(
      _use_afford=enabled, _af=af, _af_warmup=10000,
      afford=[_Head(m) for m in members], affclock=_Clock(clock),
      feat2tensor=lambda x: jnp.zeros((x['deter'].shape[0], 3), jnp.float32))
  for name in ('_afford', '_afford_live', '_afford_preds'):
    setattr(a, name, functools.partial(getattr(agentlib.Agent, name), a))
  return a


def _policy(logits):
  from embodied.jax import outs as jouts
  return {'action': jouts.Categorical(jnp.asarray(logits, jnp.float32))}


def _probe(a, feat, act):
  """The probe draws from nj.seed(), which needs a ninjax context. ninjax
  takes the seed on the purified call, not on nj.pure()."""
  import ninjax as nj
  fn = nj.pure(agentlib.Agent._afford_probe)
  _, (got, do) = fn({}, a, feat, act, seed=0)
  return got, do


def test_disabled_returns_the_policy_untouched():
  a = _agent([[[1.0, 4.0]]], enabled=False)
  pol = _policy([[2.0, 0.0]])
  out = a._afford(pol, jnp.zeros((1, 3)), 1)
  assert out is pol


def test_through_the_warmup_the_distribution_is_the_actors_own():
  a = _agent([[[1.0, 4.0]], [[1.0, 4.0]]], clock=0)
  pol = _policy([[2.0, 0.0]])
  out = a._afford(pol, jnp.zeros((1, 3)), 1)
  np.testing.assert_allclose(
      np.asarray(jax.nn.softmax(out['action'].logits, -1)),
      np.asarray(jax.nn.softmax(pol['action'].logits, -1)), atol=1e-6)


def test_the_gate_moves_mass_from_the_inert_action_to_the_others():
  # Two members agree that action 0 does nothing and action 1 does a lot.
  a = _agent([[[1.0, 4.0]], [[1.05, 4.1]]])
  pol = _policy([[2.0, 0.0]])
  out, mets = a._afford(pol, jnp.zeros((1, 3)), 1, stats=True)
  before = np.asarray(jax.nn.softmax(pol['action'].logits, -1))
  after = np.asarray(jax.nn.softmax(out['action'].logits, -1))
  assert after[0, 0] < before[0, 0]
  assert after[0, 1] > before[0, 1]
  assert float(mets['mass_inert']) < float(mets['mass_inert_raw'])
  assert float(mets['live']) == 1.0
  assert abs(float(after.sum()) - 1.0) < 1e-5


def test_the_uniform_floor_control_adds_only_dreamerv3s_unimix():
  a = _agent([[[1.0, 4.0]], [[1.05, 4.1]]], gate=False, floor_dist='uniform')
  pol = _policy([[2.0, 0.0]])
  out = a._afford(pol, jnp.zeros((1, 3)), 1)
  want = 0.99 * np.asarray(jax.nn.softmax(pol['action'].logits, -1)) + 0.01 / 2
  np.testing.assert_allclose(
      np.asarray(jax.nn.softmax(out['action'].logits, -1)), want, atol=1e-5)


def test_the_probe_replaces_the_action_on_a_small_share_of_steps():
  # The members agree about action 0 and disagree about action 1: the probe has
  # to press the one nobody understands.
  a = _agent([[[1.0, 4.0]], [[1.0, 1.0]]])
  feat = {'deter': jnp.zeros((4096, 1)), 'stoch': jnp.zeros((4096, 1, 1))}
  act = {'action': jnp.zeros((4096,), jnp.int32)}
  got, do = _probe(a, feat, act)
  fired = np.asarray(do) > 0
  frac = float(fired.mean())
  assert 0.02 < frac < 0.09              # probe 0.05 over 4096 draws
  picks = np.asarray(got['action'])[fired]
  assert picks.mean() > 0.7              # mostly action 1 (uniform share 0.1)
  # Where the probe did not fire the action is the actor's.
  assert bool((np.asarray(got['action'])[~fired] == 0).all())
  assert int(np.asarray(got['action']).max()) < 2


def test_the_probe_never_fires_through_the_warmup():
  a = _agent([[[1.0, 4.0]], [[1.05, 4.1]]], clock=0)
  feat = {'deter': jnp.zeros((256, 1)), 'stoch': jnp.zeros((256, 1, 1))}
  act = {'action': jnp.zeros((256,), jnp.int32)}
  _, do = _probe(a, feat, act)
  assert float(jnp.asarray(do).sum()) == 0.0
