# tests/test_flow_multimodal_whitening.py
"""MultimodalWhiteningTransform: every mode of a condition is whitened with its own map."""
import inspect
import pickle

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zuko")

from eryn.flows.torch.transforms import MultimodalWhiteningTransform as T  # noqa: E402
from eryn.flows.torch.transforms import WhiteningTransform as W  # noqa: E402

TWO_PI = 2 * np.pi
MIX = np.array([[1.0, 0.0, 0.0], [0.6, 0.8, 0.0], [-0.3, 0.2, 0.5]])  # correlates the columns


def _one_clump(seed=0, n=2000):
    """One clump in 3 columns; column 2 is an angle around 1."""
    rng = np.random.default_rng(seed)
    rows = rng.standard_normal((n, 3)) @ MIX.T
    rows[:, 2] = (1.0 + 0.3 * rows[:, 2]) % TWO_PI
    return rows


def _clumps(sizes, centres, seed=0):
    """Correlated clumps of the given sizes, displaced along column 0."""
    rng = np.random.default_rng(seed)
    return np.concatenate(
        [rng.standard_normal((n, 3)) @ MIX.T + np.array([c, 0.0, 0.0]) for n, c in zip(sizes, centres)]
    )


def _three_clumps():
    return _clumps((2000, 900, 40), (0.0, 14.0, 28.0))


@pytest.mark.parametrize("periodic_in_cholesky", [False, True])
def test_one_mode_equals_whitening(periodic_in_cholesky):
    rows = _one_clump()
    periodic = {2: (0.0, TWO_PI)}
    t = T(ndim=3, periodic=periodic, periodic_in_cholesky=periodic_in_cholesky)
    w = W(ndim=3, periodic=periodic, periodic_in_cholesky=periodic_in_cholesky)
    t.fit(rows)
    w.fit({0: rows})
    assert t.n_modes(0) == 1
    assert t.kept(rows, 0).all()  # the equality holds only when no row is left out

    x = _one_clump(seed=1, n=300)
    z = w.forward(x, 0)
    np.testing.assert_array_equal(t.forward(x, 0).numpy(), z.numpy())
    assert t.forward(x, 0).dtype == torch.float32
    np.testing.assert_array_equal(t.inverse(z, 0, mode=0), w.inverse(z, 0))
    np.testing.assert_array_equal(
        t.log_abs_det_jacobian(x, z, 0).numpy(), w.log_abs_det_jacobian(x, z, 0).numpy()
    )
    np.testing.assert_array_equal(
        t.maps(0).periodic_alias_offsets(0, order=1, shell="full"),
        w.periodic_alias_offsets(0, order=1, shell="full"),
    )


def test_each_mode_is_whitened():
    rows = _clumps((2000, 900), (0.0, 14.0))
    t = T(ndim=3)
    t.fit(rows)
    assert t.n_modes(0) == 2
    mode, kept = t.mode_of(rows, 0), t.kept(rows, 0)
    z = t.forward(rows, 0).numpy().astype(np.float64)
    for m in (0, 1):
        z_m = z[(mode == m) & kept]
        np.testing.assert_allclose(z_m.mean(axis=0), 0.0, atol=1e-6)
        np.testing.assert_allclose(np.cov(z_m.T), np.eye(3), atol=1e-5)  # the map uses the n - 1 covariance
    np.testing.assert_array_equal(mode[:2000], 0)
    np.testing.assert_array_equal(mode[2000:], 1)


def test_far_row_does_not_move_the_map():
    rows = _clumps((500,), (0.0,))
    with_far = np.concatenate([rows, [[30.0, 0.0, 0.0]]])
    a, b = T(ndim=3), T(ndim=3)
    a.fit(rows)
    b.fit(with_far)
    assert a.kept(rows, 0).all() and b.kept(rows, 0).all()
    assert not b.kept(with_far, 0)[-1]
    assert b.mode_of(with_far, 0)[-1] == 0  # left out of the map, still in the mode's cell
    np.testing.assert_allclose(b.forward(rows, 0).numpy(), a.forward(rows, 0).numpy(), rtol=0, atol=1e-12)
    assert torch.isfinite(b.forward(with_far, 0)).all()


def test_round_trip():
    rng = np.random.default_rng(0)
    rows = _clumps((2000, 900), (0.0, 14.0))
    rows[:, 2] = (rows[:, 2] + np.where(np.arange(2900) < 2000, 0.1, 3.0)) % TWO_PI  # one clump sits on the wrap
    t = T(ndim=3, periodic={2: (0.0, TWO_PI)}, periodic_in_cholesky=True)
    t.fit(rows)
    assert t.n_modes(0) == 2
    x = rows[rng.choice(2900, 400, replace=False)]
    mode = t.mode_of(x, 0)
    assert set(mode) == {0, 1}
    back = t.inverse(t.forward(x, 0), 0, mode=mode)
    diff = back - x
    diff[:, 2] = (diff[:, 2] + np.pi) % TWO_PI - np.pi
    np.testing.assert_allclose(diff, 0.0, atol=1e-5)  # latents are float32


def test_inverse_of_one_mode_for_all_rows():
    rows = _clumps((2000, 900), (0.0, 14.0))
    t = T(ndim=3)
    t.fit(rows)
    z = torch.zeros(5, 3)
    np.testing.assert_array_equal(t.inverse(z, 0, mode=1), t.inverse(z, 0, mode=np.ones(5, dtype=int)))
    assert abs(t.inverse(z, 0, mode=1)[0, 0] - 14.0) < 0.2  # latent zero is the mode's mean


def test_log_det_is_per_mode():
    rows = _clumps((2000, 900), (0.0, 14.0))
    rows[2000:] = 14.0 * np.eye(3)[0] + 0.5 * (rows[2000:] - 14.0 * np.eye(3)[0])  # second clump half as wide
    t = T(ndim=3)
    t.fit(rows)
    x = rows[[0, 2500, 1]]
    logdet = t.log_abs_det_jacobian(x, t.forward(x, 0), 0)
    assert logdet.shape == (3,)
    assert logdet[0] == logdet[2]
    np.testing.assert_allclose(float(logdet[1] - logdet[0]), 3 * np.log(2.0), atol=0.15)
    for i, m in ((0, 0), (1, 1)):
        expected = t.maps(0).log_abs_det_jacobian(x[i : i + 1], t.forward(x[i : i + 1], 0), m)
        assert float(logdet[i]) == float(expected[0])


def test_rows_without_a_mode():
    rows = _three_clumps()
    t = T(ndim=3, min_rows=100)
    t.fit(rows)
    assert t.n_modes(0) == 2
    x = np.array([[28.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    np.testing.assert_array_equal(t.mode_of(x, 0), [-1, 0])
    z = t.forward(x, 0)
    assert torch.isnan(z[0]).all()
    assert torch.isfinite(z[1]).all()
    logdet = t.log_abs_det_jacobian(x, z, 0)
    assert torch.isnan(logdet[0]) and torch.isfinite(logdet[1])
    with pytest.raises(ValueError, match="mode"):
        t.inverse(torch.zeros(2, 3), 0)
    with pytest.raises(ValueError, match="mode"):
        t.inverse(torch.zeros(2, 3), 0, mode=np.array([0, -1]))


def test_fit_summary_and_weights():
    rows = _three_clumps()
    t = T(ndim=3, min_rows=100)
    assert not t.is_fitted
    t.fit(rows)
    assert t.is_fitted
    summary = t.fit_summary[0]
    assert sum(summary["modes"]) == int(t.kept(rows, 0).sum())
    assert summary["no_mode"] == 40
    assert summary["cuts"] == {0: 2}
    np.testing.assert_allclose(np.exp(t.log_weights(0)), np.array(summary["modes"]) / sum(summary["modes"]))


def test_conditions_are_fitted_separately():
    t = T(ndim=3)
    t.fit({4: _clumps((500,), (0.0,)), 7: _clumps((2000, 900), (0.0, 14.0))})
    assert (t.n_modes(4), t.n_modes(7)) == (1, 2)
    assert set(t.fit_summary) == {4, 7}
    assert t.mode_of(np.array([[14.0, 0.0, 0.0]]), 7)[0] == 1
    assert t.mode_of(np.array([[14.0, 0.0, 0.0]]), 4)[0] == 0


def test_unseen_condition_raises():
    t = T(ndim=3)
    t.fit({0: _clumps((500,), (0.0,))})
    for call in (
        lambda: t.forward(np.zeros((1, 3)), 3),
        lambda: t.mode_of(np.zeros((1, 3)), 3),
        lambda: t.maps(3),
        lambda: t.log_weights(3),
    ):
        with pytest.raises(ValueError, match="3"):
            call()


def test_not_fitted_raises():
    with pytest.raises(RuntimeError, match="fit"):
        T(ndim=3).forward(np.zeros((1, 3)), 0)


def test_non_finite_rows_raise_and_keep_the_previous_fit():
    rows = _clumps((500,), (0.0,))
    t = T(ndim=3)
    t.fit({0: rows, 2: rows})
    before = t.forward(rows, 2).numpy()
    bad = rows.copy()
    bad[7, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite rows in condition 2"):
        t.fit({0: rows + 1.0, 2: bad})
    np.testing.assert_array_equal(t.forward(rows, 2).numpy(), before)
    np.testing.assert_array_equal(t.forward(rows, 0).numpy(), before)  # condition 0 was not half-updated


def test_pickle_round_trip():
    rows = _three_clumps()
    t = T(ndim=3, min_rows=100)
    t.fit(rows)
    u = pickle.loads(pickle.dumps(t))
    np.testing.assert_array_equal(u.forward(rows, 0).numpy(), t.forward(rows, 0).numpy())
    np.testing.assert_array_equal(u.mode_of(rows, 0), t.mode_of(rows, 0))
    np.testing.assert_array_equal(u.log_weights(0), t.log_weights(0))
    assert u.fit_summary == t.fit_summary


def test_exported():
    import eryn.flows
    from eryn.flows import MultimodalWhiteningTransform
    from eryn.flows.torch import MultimodalWhiteningTransform as from_torch

    assert MultimodalWhiteningTransform is T is from_torch
    assert "MultimodalWhiteningTransform" in eryn.flows.__all__
    assert issubclass(T, eryn.flows.DataTransform)
    assert {"ndim", "periodic"} <= set(inspect.signature(T).parameters)


def test_has_no_single_map_interface():
    # callers that need one whitening map (the alias sum, FlowNUTS) must go through maps(condition)
    assert not hasattr(T, "_transform_for")
    assert not hasattr(T, "periodic_alias_offsets")
