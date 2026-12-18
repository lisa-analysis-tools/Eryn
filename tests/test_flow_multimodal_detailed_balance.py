# tests/test_flow_multimodal_detailed_balance.py
"""End-to-end exactness gate for a flow on a MultimodalWhiteningTransform.

The flow is wrong on purpose: it was trained on clumps at -7 and +7 in column 0, and the target has most of its
mass on the cut between them. Its draws are made eight times wider than trained, so many leave the cell of their
mode (void draws) or land in a cell without a mode. The sampler must still recover the target: that is the
claim that void draws, mode weights and cells without a mode are handled exactly.

Each of the three ways of getting this wrong is then put in on purpose and must be caught, so that the gate is
known to be able to fail.

The chains are seeded but not bit-reproducible across machines and thread counts, so the bounds are set from the
scatter over seeds (2026-12-18, offsets from the target of the share of the chain left of the cut):

    correct code       -0.018 to +0.010 over five seeds (bound: 0.04, four standard deviations)
    relabelled voids   -0.088, -0.091, -0.093           (bound: below -0.06)
    dropped weights    +0.106, +0.123                   (bound: above +0.06)
    void as -inf       0.96 of the chain in a cell without a mode (bound: above 0.02; correct code: 0)
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zuko")

from scipy import stats  # noqa: E402

from eryn.ensemble import EnsembleSampler  # noqa: E402
from eryn.moves import ConditionalFlowMove, StretchMove  # noqa: E402
from eryn.prior import ProbDistContainer, uniform_dist  # noqa: E402
from eryn.state import State  # noqa: E402
from eryn.utils import PeriodicContainer  # noqa: E402

from ._flow_multimodal_toy import TWO_PI, fitted_toy  # noqa: E402

pytestmark = pytest.mark.slow

NWALKERS, NSTEPS, BURN = 100, 3000, 300
BAND = 1.5
FLOW_WEIGHT, BETA = 0.9, 1.0 / 64.0  # draws eight times wider than trained


def _target_samples(n, seed):
    rng = np.random.default_rng(seed)
    return np.column_stack([rng.normal(0.0, 3.0, n), rng.normal(0.0, 1.0, n), rng.normal(2.5, 0.5, n) % TWO_PI])


def _log_target(x):
    """Normal(0, 3) x Normal(0, 1) x wrapped Normal(2.5, 0.5) (nearest image), unnormalised."""
    x = np.atleast_2d(x)
    d = (x[:, 2] - 2.5 + np.pi) % TWO_PI - np.pi
    return -0.5 * (x[:, 0] / 3.0) ** 2 - 0.5 * x[:, 1] ** 2 - 0.5 * (d / 0.5) ** 2


@pytest.fixture(scope="module")
def toy():
    return fitted_toy()


def _run(flow, flow_weight=FLOW_WEIGHT, beta=BETA, seed=0):
    """Statistics of a chain that mixes the flow move (with wider draws) with a little of a stretch move.

    The stretch move is there for the walkers the flow cannot move; it also pulls a wrong chain back to the
    target, which is why it gets a small weight.
    """
    np_state, torch_state = np.random.get_state(), torch.get_rng_state()
    try:
        torch.manual_seed(seed)  # the flow draws from the global torch generator
        move = ConditionalFlowMove(flow, branch_name="x")
        move.active_condition = 0
        move.active_betas = np.array([beta])  # base_scale beta**-0.5: the draws cross the cuts
        priors = {
            "x": ProbDistContainer(
                {0: uniform_dist(-60.0, 60.0), 1: uniform_dist(-60.0, 60.0), 2: uniform_dist(0.0, TWO_PI)}
            )
        }
        sampler = EnsembleSampler(
            NWALKERS, {"x": 3}, _log_target, priors,
            tempering_kwargs=dict(ntemps=1), vectorize=True,
            periodic=PeriodicContainer({"x": {2: TWO_PI}}),
            moves=[(move, flow_weight), (StretchMove(), 1.0 - flow_weight)], branch_names=["x"],
        )
        sampler.random_state = np.random.RandomState(seed).get_state()
        start = _target_samples(NWALKERS, seed=7 + seed)
        # five walkers start in the cell without a mode: the flow must never move them (zero density there),
        # the stretch move brings them back
        start[:5] = [-7.0, 12.0, 2.5] + 0.01 * np.random.default_rng(8).standard_normal((5, 3))
        sampler.run_mcmc(State({"x": start.reshape(1, NWALKERS, 1, 3)}), NSTEPS, burn=BURN, progress=False)
        chain = sampler.get_chain()["x"][:, 0, :, 0, :].reshape(-1, 3)
    finally:
        np.random.set_state(np_state)
        torch.set_rng_state(torch_state)

    transform = flow.data_transform
    (cut,) = transform._table(0).cuts[0]  # the one cut of column 0, between the two trained clumps
    return {
        "left": float((chain[:, 0] < cut).mean()),
        "left_target": float(stats.norm.cdf(cut / 3.0)),
        "band": float((np.abs(chain[:, 0] - cut) < BAND).mean()),
        "band_target": float(stats.norm.cdf((cut + BAND) / 3.0) - stats.norm.cdf((cut - BAND) / 3.0)),
        "no_mode": float((transform.mode_of(chain, 0) == -1).mean()),
    }


def test_recovers_target(toy):
    flow, transform, _ = toy
    assert transform.n_modes(0) == 2
    s = _run(flow)
    assert abs(s["left"] - s["left_target"]) < 0.04, s
    assert abs(s["band"] - s["band_target"]) < 0.04, s
    assert s["no_mode"] < 0.005, s


def _relabel_voids(flow, monkeypatch):
    """Wrong: a draw that left its mode is scored with the density of the mode it landed in."""
    original = flow.sample_and_log_prob

    def relabelled(n, context=None, base_scale=None):
        x, logq = original(n, context=context, base_scale=base_scale)
        void = np.isnan(logq)
        landing = flow.log_prob(x[void], context=context, base_scale=base_scale)
        logq[void] = np.where(np.isfinite(landing), landing, np.nan)
        return x, logq

    monkeypatch.setattr(flow, "sample_and_log_prob", relabelled)


def _drop_weights(flow, monkeypatch):
    """Wrong: the density leaves out the weight of the mode."""
    transform = flow.data_transform
    log_prob, sample_and_log_prob = flow.log_prob, flow.sample_and_log_prob

    def without_weight(x, logq):
        mode = transform.mode_of(x, 0)
        return logq - np.where(mode >= 0, transform.log_weights(0)[mode], 0.0)

    def unweighted(x, context=None, base_scale=None):
        return without_weight(x, log_prob(x, context=context, base_scale=base_scale))

    def unweighted_draws(n, context=None, base_scale=None):
        x, logq = sample_and_log_prob(n, context=context, base_scale=base_scale)
        return x, without_weight(x, logq)

    monkeypatch.setattr(flow, "log_prob", unweighted)
    monkeypatch.setattr(flow, "sample_and_log_prob", unweighted_draws)


def _void_as_minus_inf(flow, monkeypatch):
    """Wrong: a void draw carries zero density, which every Metropolis-Hastings step accepts."""
    original = flow.sample_and_log_prob

    def minus_inf(n, context=None, base_scale=None):
        x, logq = original(n, context=context, base_scale=base_scale)
        logq[np.isnan(logq)] = -np.inf
        return x, logq

    monkeypatch.setattr(flow, "sample_and_log_prob", minus_inf)


def test_gate_catches_relabelled_voids(toy, monkeypatch):
    flow, _, _ = toy
    _relabel_voids(flow, monkeypatch)
    s = _run(flow)
    assert s["left"] - s["left_target"] < -0.06, s


def test_gate_catches_dropped_weights(toy, monkeypatch):
    flow, _, _ = toy
    _drop_weights(flow, monkeypatch)
    s = _run(flow)
    assert s["left"] - s["left_target"] > 0.06, s


def test_gate_catches_void_as_minus_inf(toy, monkeypatch):
    flow, _, _ = toy
    _void_as_minus_inf(flow, monkeypatch)
    s = _run(flow)
    assert s["no_mode"] > 0.02, s
