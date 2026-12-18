# tests/test_flow_multimodal_density.py
"""ZukoFlow on a MultimodalWhiteningTransform: a mixture over the modes of one network density.

The density of a point is that of the mode whose cell it lies in, times the mode's weight; it is zero in a cell
without a mode. A draw that leaves the cell of the mode it was drawn for is void: it carries ``NaN``, never a
density (a Metropolis-Hastings step rejects it), which keeps the proposal exact although it does not integrate
to one.
"""
import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zuko")

from eryn.flows.torch.transforms import MultimodalWhiteningTransform, WhiteningTransform  # noqa: E402

from ._flow_multimodal_toy import TWO_PI, fitted_toy, toy_flow, toy_rows  # noqa: E402


@pytest.fixture(scope="module")
def toy():
    return fitted_toy()


def test_fit_leaves_out_rows_without_a_mode(toy):
    flow, transform, rows = toy  # the fit did not raise on the 40 rows that have no mode
    assert transform.n_modes(0) == 2
    assert transform.fit_summary[0]["no_mode"] == 40
    assert np.isfinite(flow.log_prob(rows[:3000], context=0)).all()


def test_fit_trains_on_the_kept_rows_only(monkeypatch):
    # rows without a mode or outside the core of their mode never reach the network
    rows = toy_rows()
    rows[5] = [-7.0, 0.0, 2.5 + 3.0]  # in the first mode's cell, far out in the angle
    transform = MultimodalWhiteningTransform(ndim=3, periodic={2: (0.0, TWO_PI)}, min_rows=100)
    flow = toy_flow(transform)
    seen = {}
    original = torch.utils.data.TensorDataset

    def spy(*tensors):
        seen.setdefault("rows", []).append(tensors[0].shape[0])
        return original(*tensors)

    monkeypatch.setattr("eryn.flows.torch.flows.TensorDataset", spy)
    flow.fit(rows, n_epochs=1, batch_size=1024, seed=0)
    kept = transform.kept(rows, 0)
    assert not kept[5] and not kept[3000:].any()
    assert sum(seen["rows"][:2]) == int(kept.sum()) < 3040


def test_density_by_label(toy):
    flow, _, _ = toy
    logq = flow.log_prob(np.array([[-7.0, 12.0, 2.5], [-7.0, 0.0, 2.5], [7.0, 0.0, 2.5]]), context=0)
    assert logq[0] == -np.inf
    assert np.isfinite(logq[1:]).all()


def test_density_is_periodic(toy):
    flow, _, _ = toy
    x = np.array([[-7.0, 0.3, 2.0], [7.0, -0.2, 3.1]])
    shifted = x + np.array([0.0, 0.0, TWO_PI])
    np.testing.assert_allclose(flow.log_prob(shifted, context=0), flow.log_prob(x, context=0), atol=1e-4)


@pytest.mark.parametrize("base_scale", [None, 4.0])
def test_void_draws(toy, base_scale):
    flow, transform, _ = toy
    torch.manual_seed(1)
    ctx, condition = flow._resolve(0)
    x, logq, modes = flow._sample_and_log_prob_modes(20000, ctx, condition, base_scale)
    assert x.shape == (20000, 3) and logq.shape == (20000,) and modes.shape == (20000,)
    void = transform.mode_of(x, 0) != modes
    np.testing.assert_array_equal(np.isnan(logq), void)
    assert not np.isinf(logq).any()  # -inf on a proposed point would be accepted by any MH step
    np.testing.assert_array_equal(logq[~void], flow.log_prob(x[~void], context=0, base_scale=base_scale))
    # the modes are drawn by their weights
    np.testing.assert_allclose(np.bincount(modes, minlength=2) / 20000, np.exp(transform.log_weights(0)), atol=0.02)
    if base_scale == 4.0:
        assert 0.02 < void.mean() < 0.5

    torch.manual_seed(1)
    x2, logq2 = flow.sample_and_log_prob(20000, context=0, base_scale=base_scale)
    np.testing.assert_array_equal(x2, x)
    np.testing.assert_array_equal(logq2, logq)


def test_density_integrates_to_one_minus_void_share(toy):
    flow, transform, _ = toy
    base_scale = 4.0
    torch.manual_seed(2)
    ctx, condition = flow._resolve(0)
    _, logq, _ = flow._sample_and_log_prob_modes(200000, ctx, condition, base_scale)
    valid_share = 1.0 - np.isnan(logq).mean()

    rng = np.random.default_rng(3)
    width = 12.0
    x = np.column_stack([width * rng.standard_normal((400000, 2)), TWO_PI * rng.random(400000)])
    log_p = -0.5 * (x[:, :2] ** 2).sum(axis=1) / width**2 - np.log(2 * np.pi * width**2) - np.log(TWO_PI)
    integral = np.exp(flow.log_prob(x, context=0, base_scale=base_scale) - log_p).mean()
    assert abs(integral - valid_share) < 0.03
    assert valid_share < 0.98  # the comparison is not trivially "integrates to one"


def test_sample_returns_valid_points(toy):
    flow, transform, _ = toy
    torch.manual_seed(4)
    x = flow.sample(2000, context=0)
    assert x.shape == (2000, 3)
    assert (transform.mode_of(x, 0) >= 0).all()
    assert np.isfinite(flow.log_prob(x, context=0)).all()
    assert abs((x[:, 0] < 0).mean() - 0.7) < 0.05  # both modes, by their weights
    assert flow.sample(0, context=0).shape == (0, 3)


def test_sample_gives_up(toy, monkeypatch):
    flow, transform, _ = toy
    monkeypatch.setattr(transform, "mode_of", lambda x, condition=0: np.full(len(x), -1))
    with pytest.raises(RuntimeError, match="valid"):
        flow.sample(10, context=0)


def test_grad_is_not_supported(toy):
    flow, _, _ = toy
    with pytest.raises(NotImplementedError, match="MultimodalWhiteningTransform"):
        flow.log_prob_and_grad(np.array([[-7.0, 0.0, 2.5]]), context=0)


def test_one_mode_gives_the_density_of_plain_whitening():
    # with one mode and no row left out the two transforms are the same map: same training, same density
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((1500, 3))
    rows[:, 2] = (2.5 + 0.5 * rows[:, 2]) % TWO_PI
    periodic = {2: (0.0, TWO_PI)}
    flows = []
    for transform in (MultimodalWhiteningTransform(3, periodic), WhiteningTransform(3, periodic)):
        flow = toy_flow(transform)
        flow.fit(rows, n_epochs=3, batch_size=512, seed=0)
        flows.append(flow)
    assert flows[0].data_transform.kept(rows, 0).all()
    x = rows[:200]
    for base_scale in (None, 2.0):
        np.testing.assert_array_equal(
            flows[0].log_prob(x, context=0, base_scale=base_scale),
            flows[1].log_prob(x, context=0, base_scale=base_scale),
        )


# ---------------------------------------------------------------------- modes separated in a periodic column


@pytest.fixture(scope="module", params=[False, True], ids=["block", "cholesky"])
def angle_toy(request):
    """Two modes half a turn apart in the periodic column, one of them on the wrap."""
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((3000, 3))
    rows[:2000, 2] = (0.05 + 0.2 * rows[:2000, 2]) % TWO_PI
    rows[2000:, 2] = (np.pi + 0.2 * rows[2000:, 2] + 0.1 * rows[2000:, 0]) % TWO_PI  # correlated with column 0
    transform = MultimodalWhiteningTransform(ndim=3, periodic={2: (0.0, TWO_PI)}, periodic_in_cholesky=request.param)
    torch.manual_seed(0)
    flow = toy_flow(transform)
    flow.fit(rows, n_epochs=50, batch_size=1024, seed=0)
    return flow, transform, rows


def test_modes_in_a_periodic_column(angle_toy):
    flow, transform, rows = angle_toy
    assert transform.n_modes(0) == 2
    assert transform.fit_summary[0]["cuts"] == {2: 1}
    mode = transform.mode_of(rows, 0)
    assert (mode[:2000] == 0).all() and (mode[2000:] == 1).all()
    # the mode on the wrap is one mode on both sides of it, and the density does not see the wrap
    x = np.array([[0.2, -0.1, 0.02], [0.2, -0.1, TWO_PI - 0.02], [0.2, -0.1, 0.02 + TWO_PI], [0.2, -0.1, -0.02]])
    np.testing.assert_array_equal(transform.mode_of(x, 0), 0)
    logq = flow.log_prob(x, context=0)
    np.testing.assert_allclose(logq[2], logq[0], atol=1e-4)
    np.testing.assert_allclose(logq[3], logq[1], atol=1e-4)
    assert abs(logq[1] - logq[0]) < 1.0  # continuous across the wrap, to the accuracy of a small flow


@pytest.mark.parametrize("base_scale", [None, 16.0])
def test_periodic_modes_integrate_to_one_minus_void_share(angle_toy, base_scale):
    # with draws sixteen times wider a point can go round the circle and come back to its own mode: the wrapped
    # images are then part of the density, mode by mode. Measured: the integral is 0.491 against a valid share
    # of 0.492; without the sum over the images it is 0.355.
    flow, transform, _ = angle_toy
    torch.manual_seed(5)
    ctx, condition = flow._resolve(0)
    x, logq, modes = flow._sample_and_log_prob_modes(200000, ctx, condition, base_scale)
    void = transform.mode_of(x, 0) != modes
    np.testing.assert_array_equal(np.isnan(logq), void)
    assert not np.isinf(logq).any()
    assert ((x[:, 2] >= 0.0) & (x[:, 2] < TWO_PI)).all()
    np.testing.assert_array_equal(logq[~void][:500], flow.log_prob(x[~void][:500], context=0, base_scale=base_scale))
    if base_scale is not None:
        assert 0.2 < void.mean() < 0.7  # the gate below is not trivial

    rng = np.random.default_rng(6)
    width = 1.5 * (1.0 if base_scale is None else base_scale)
    y = np.column_stack([width * rng.standard_normal((400000, 2)), TWO_PI * rng.random(400000)])
    log_p = -0.5 * (y[:, :2] ** 2).sum(axis=1) / width**2 - np.log(2 * np.pi * width**2) - np.log(TWO_PI)
    integral = np.exp(flow.log_prob(y, context=0, base_scale=base_scale) - log_p).mean()
    assert abs(integral - (1.0 - void.mean())) < 0.02


# ---------------------------------------------------------------------- a transform that is not refitted


def test_frozen_transform_with_no_row_left_says_why():
    # the modes were found on other rows: nothing of the new cloud lies in them, and the fit must say so
    flow, transform, rows = fitted_toy(n_epochs=2)
    moved = rows + [0.0, 60.0, 0.0]
    moved[:, 2] %= TWO_PI
    assert not transform.kept(moved, 0).any()
    with pytest.raises(ValueError, match="outside the modes.*refit"):
        flow.fit(moved, n_epochs=1, batch_size=1024, seed=0, refit_data_transform=False)
    # refitted with the flow, the same rows train
    flow.fit(moved, n_epochs=1, batch_size=1024, seed=0, refit_data_transform=True)
    assert transform.kept(moved, 0).sum() > 2900
