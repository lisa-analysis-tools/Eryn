# tests/test_flow_modes.py
"""Modes of a cloud of rows from the empty gaps of each column (eryn.flows.modes; numpy only)."""
import time

import numpy as np
import pytest

from eryn.flows.modes import ModeTable, gap_cuts

TWO_PI = 2 * np.pi


def _tracks(rng, snapshots, rho=0.96, nwalkers=12):
    """``(snapshots, nwalkers)`` stationary AR(1) walker tracks of unit variance."""
    x = np.empty((snapshots, nwalkers))
    x[0] = rng.standard_normal(nwalkers)
    for i in range(1, snapshots):
        x[i] = rho * x[i - 1] + np.sqrt(1 - rho**2) * rng.standard_normal(nwalkers)
    return x


def _clumps(rng, sizes, centres, ndim=3, width=1.0):
    """Normal clumps of the given sizes, displaced along column 0."""
    rows = [width * rng.standard_normal((n, ndim)) + np.eye(ndim)[0] * c for n, c in zip(sizes, centres)]
    return np.concatenate(rows)


# ---------------------------------------------------------------------- gap_cuts


def test_four_modes_on_a_circle():
    rng = np.random.default_rng(1)
    c = rng.choice(4, 6000, p=[0.4, 0.3, 0.2, 0.1])
    x = (0.7 + c * TWO_PI / 4 + 0.1 * rng.standard_normal(6000)) % TWO_PI
    origin, cuts = gap_cuts(x, period=TWO_PI, min_side=60)
    assert len(cuts) == 3
    assert 0.0 <= origin < TWO_PI
    assert np.all(np.diff(cuts) > 0)


@pytest.mark.parametrize("name", ["normal", "student_t", "uniform", "lognormal"])
def test_single_clump_is_not_cut(name):
    draw = {
        "normal": lambda rng: rng.standard_normal(6000),
        "student_t": lambda rng: rng.standard_t(3, 6000),
        "uniform": lambda rng: rng.random(6000),
        "lognormal": lambda rng: rng.lognormal(0.0, 1.0, 6000),
    }[name]
    for seed in range(20):
        _, cuts = gap_cuts(draw(np.random.default_rng(seed)))
        assert len(cuts) == 0, f"{name}, seed {seed}: {cuts}"


@pytest.mark.parametrize("distance, expected", [(6.0, 0), (20.0, 1)])
def test_two_gaussians(distance, expected):
    for seed in range(10):
        rng = np.random.default_rng(seed)
        x = np.where(rng.random(6000) < 0.5, 0.0, distance) + rng.standard_normal(6000)
        _, cuts = gap_cuts(x, min_side=60)
        assert len(cuts) == expected, f"seed {seed}: {cuts}"
        if expected:
            assert 8.0 < cuts[0] < 12.0


@pytest.mark.parametrize("snapshots", [20, 500])
def test_walker_tracks_are_not_cut(snapshots):
    # what the trainer really gets: correlated walker tracks, flattened (snapshot, walker)
    for seed in range(10):
        x = _tracks(np.random.default_rng(seed), snapshots).ravel()
        _, cuts = gap_cuts(x)
        assert len(cuts) == 0, f"seed {seed}: {cuts}"


def test_large_buffer_is_fast():
    x = np.random.default_rng(0).standard_normal(200_000)
    tic = time.perf_counter()
    _, cuts = gap_cuts(x)
    assert time.perf_counter() - tic < 2.0
    assert len(cuts) == 0


def test_thinning_keeps_every_walker():
    # 72000 rows ordered (snapshot, walker): a stride of 12 would keep one walker and lose a mode
    x = _tracks(np.random.default_rng(0), 6000)
    x[:, 6:] += 20.0
    _, cuts = gap_cuts(x.ravel(), min_side=60)
    assert len(cuts) == 1
    assert 5.0 < cuts[0] < 15.0


def test_stuck_walkers_do_not_cut_a_single_mode():
    # rejected proposals repeat rows: a walker that stays put for many snapshots is one point, not a clump
    for seed in range(20):
        rng = np.random.default_rng(seed)
        values = _tracks(rng, 60).ravel()
        x = np.repeat(values, rng.geometric(0.1, size=values.size))
        _, cuts = gap_cuts(x)
        assert len(cuts) == 0, f"seed {seed}: {cuts}"


def test_no_recursion_error():
    x = np.random.default_rng(0).random(6000)
    gap_cuts(x, min_side=2)  # as deep as the search gets; must return


def test_too_few_rows_give_no_cut():
    assert len(gap_cuts(np.array([]))[1]) == 0
    assert len(gap_cuts(np.array([0.0, 100.0]))[1]) == 0


# --------------------------------------------------------------------- ModeTable


def test_mode_on_the_wrap():
    rng = np.random.default_rng(0)
    angle = np.concatenate([0.05 + 0.1 * rng.standard_normal(3000), np.pi + 0.1 * rng.standard_normal(3000)])
    rows = np.column_stack([angle % TWO_PI, rng.standard_normal(6000)])
    table = ModeTable.fit(rows, periodic={0: (0.0, TWO_PI)})
    assert table.n_modes == 2
    labels = table.mode_of(np.array([[6.2, 0.0], [0.1, 0.0], [0.1 + TWO_PI, 0.0], [0.1 - TWO_PI, 0.0]]))
    assert labels[0] >= 0
    assert np.all(labels == labels[0])
    assert table.mode_of(np.array([[np.pi, 0.0]]))[0] not in (-1, labels[0])


def test_periodic_window_with_offset():
    rng = np.random.default_rng(0)
    angle = np.concatenate([np.pi - 0.05 + 0.1 * rng.standard_normal(3000), 0.1 * rng.standard_normal(3000)])
    rows = ((angle + np.pi) % TWO_PI - np.pi)[:, None]
    table = ModeTable.fit(rows, periodic={0: (-np.pi, np.pi)})
    assert table.n_modes == 2
    labels = table.mode_of(np.array([[3.1], [-3.1], [0.0]]))
    assert labels[0] == labels[1] >= 0
    assert labels[2] not in (-1, labels[0])


def test_point_on_a_cut():
    rng = np.random.default_rng(0)
    rows = _clumps(rng, (3000, 3000), (0.0, 14.0), ndim=1)
    table = ModeTable.fit(rows)
    assert table.n_modes == 2
    (cut,) = table.cuts[0]
    on_cut = table.mode_of(np.array([[cut]]))[0]
    assert on_cut >= 0
    assert on_cut == table.mode_of(np.array([[cut + 1e-9]]))[0]  # the cut belongs to the cell on its right
    assert on_cut != table.mode_of(np.array([[cut - 1e-9]]))[0]


def test_small_cell_has_no_mode():
    rng = np.random.default_rng(0)
    rows = _clumps(rng, (2000, 900, 40), (0.0, 14.0, 28.0))
    table = ModeTable.fit(rows, min_rows=100)
    assert table.n_modes == 2
    np.testing.assert_array_equal(table.mode_of(np.array([[0.0, 0, 0], [14.0, 0, 0], [28.0, 0, 0]])), [0, 1, -1])
    assert not table.kept(np.array([[28.0, 0.0, 0.0]]))[0]
    assert table.summary["no_mode"] == 40
    assert table.summary["rows"] == 2940
    assert table.summary["cuts"] == {0: 2}
    assert table.summary["fallback"] is False
    weights = np.exp(table.log_weights)
    np.testing.assert_allclose(weights.sum(), 1.0)
    assert abs(weights[0] - 2000 / 2900) < 0.01  # modes are numbered by decreasing size
    assert table.summary["modes"] == [int(table.kept(rows[:2000]).sum()), int(table.kept(rows[2000:2900]).sum())]


def test_default_min_rows_is_ten_per_dimension():
    rng = np.random.default_rng(0)
    assert ModeTable.fit(_clumps(rng, (2000, 29), (0.0, 14.0))).n_modes == 1  # 29 < 10 * 3
    assert ModeTable.fit(_clumps(rng, (2000, 31), (0.0, 14.0))).n_modes == 2


def test_fallback_single_mode():
    rng = np.random.default_rng(0)
    rows = _clumps(rng, (20, 20), (0.0, 14.0))
    table = ModeTable.fit(rows)
    assert table.n_modes == 1
    assert table.summary["fallback"] is True
    assert table.summary["cuts"] == {}
    assert table.summary["modes"] == [40]
    assert table.summary["no_mode"] == 0
    np.testing.assert_array_equal(table.mode_of(rows), 0)
    assert table.kept(rows).all()
    assert table.kept(np.array([[1e3, 1e3, 1e3]]))[0]  # nothing is left out of the fallback mode
    np.testing.assert_allclose(table.log_weights, [0.0])


def test_far_row_is_left_out():
    rng = np.random.default_rng(0)
    rows = np.concatenate([rng.standard_normal((500, 3)), [[30.0, 0.0, 0.0]]])
    table = ModeTable.fit(rows)
    assert table.n_modes == 1
    kept = table.kept(rows)
    assert not kept[-1]
    assert kept[:500].sum() >= 495
    assert table.mode_of(rows[-1:])[0] == 0  # it stays in the mode's cell
    assert table.summary["far"] == [int((~kept).sum())]
    assert table.summary["modes"] == [int(kept.sum())]


def test_repeated_rows_are_not_a_mode():
    # 210 rows that are 14 points: enough distinct values for a cut, too few distinct rows for a mode
    rng = np.random.default_rng(0)
    points = 40.0 * np.eye(3)[0] + 0.1 * rng.standard_normal((14, 3))
    rows = np.concatenate([rng.standard_normal((2000, 3)), np.repeat(points, 15, axis=0)])
    table = ModeTable.fit(rows, min_rows=30)
    assert table.n_modes == 1
    assert table.summary["cuts"] == {0: 1}
    np.testing.assert_array_equal(table.mode_of(points), -1)
    assert table.summary["no_mode"] == 210


def test_few_repeated_points_are_far_rows_of_their_cell():
    # 200 rows that are 6 points: too few distinct values for a cut; they are far rows of the mode they fall in
    rng = np.random.default_rng(0)
    points = 40.0 * np.eye(3)[0] + 0.1 * rng.standard_normal((6, 3))
    rows = np.concatenate([rng.standard_normal((2000, 3)), np.repeat(points, 34, axis=0)[:200]])
    table = ModeTable.fit(rows, min_rows=30)
    assert table.n_modes == 1
    assert table.summary["cuts"] == {}
    np.testing.assert_array_equal(table.mode_of(points), 0)
    assert not table.kept(points).any()
    assert table.summary["far"] == [int((~table.kept(rows)).sum())]
    assert table.summary["far"][0] >= 200


def test_a_cell_whose_core_is_a_few_points_is_not_a_mode():
    # more than half of the second clump's rows are 3 points: its core has no covariance to whiten with
    rng = np.random.default_rng(0)
    clump = 14.0 * np.eye(3)[0] + rng.standard_normal((60, 3))
    atoms = 14.0 * np.eye(3)[0] + 1e-3 * rng.standard_normal((3, 3))
    rows = np.concatenate([rng.standard_normal((2000, 3)), clump, np.repeat(atoms, 40, axis=0)])
    table = ModeTable.fit(rows, min_rows=30)
    assert table.n_modes == 1
    assert table.mode_of(np.array([[14.0, 0.0, 0.0]]))[0] == -1


def test_non_finite_point_has_no_mode():
    table = ModeTable.fit(np.random.default_rng(0).standard_normal((500, 2)))
    x = np.array([[np.nan, 0.0], [0.0, np.inf], [0.0, 0.0]])
    np.testing.assert_array_equal(table.mode_of(x), [-1, -1, 0])
    np.testing.assert_array_equal(table.kept(x), [False, False, True])


def test_constant_column():
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((1000, 3))
    rows[:, 1] = 2.5
    table = ModeTable.fit(rows)
    assert table.n_modes == 1
    assert table.kept(rows).all()


def test_non_finite_rows_raise():
    rows = np.random.default_rng(0).standard_normal((100, 2))
    rows[3, 1] = np.nan
    with pytest.raises(ValueError, match="non-finite"):
        ModeTable.fit(rows)


def test_modes_does_not_import_torch():
    import subprocess
    import sys

    code = "import sys, eryn.flows.modes; sys.exit(int('torch' in sys.modules))"
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_fallback_keeps_the_cuts_it_found():
    # two clumps of 60 rows: a cut is found but no cell holds min_rows, so there is one mode on all rows.
    # The summary must still say that a cut was found: "no cuts" and "cuts, cells too small" read differently.
    rng = np.random.default_rng(0)
    rows = rng.standard_normal((120, 3))
    rows[:60, 1] += 30.0
    table = ModeTable.fit(rows, min_rows=100)
    assert table.n_modes == 1
    assert table.summary["fallback"] is True
    assert table.summary["cuts"] == {}  # none in use
    assert table.summary["cuts_found"] == {1: 1}

    one_clump = ModeTable.fit(rng.standard_normal((120, 3)), min_rows=100)
    assert one_clump.summary["fallback"] is False
    assert one_clump.summary["cuts_found"] == {} == one_clump.summary["cuts"]

    two_modes = ModeTable.fit(rows, min_rows=50)
    assert two_modes.n_modes == 2
    assert two_modes.summary["cuts_found"] == {1: 1} == two_modes.summary["cuts"]
