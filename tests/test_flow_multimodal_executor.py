# tests/test_flow_multimodal_executor.py
"""A trainer refit that changes the number of modes: the move takes each snapshot and goes on proposing."""
import pickle
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zuko")

from eryn.flows.executors import InlineExecutor, ProcessExecutor  # noqa: E402
from eryn.flows.torch.transforms import MultimodalWhiteningTransform, WhiteningTransform  # noqa: E402
from eryn.moves import ConditionalFlowMove  # noqa: E402

from ._flow_multimodal_toy import TWO_PI, toy_flow, toy_rows  # noqa: E402

PERIODIC = {2: (0.0, TWO_PI)}


def _clump(centre, seed, n=3000):
    rng = np.random.default_rng(seed)
    rows = rng.standard_normal((n, 3))
    rows[:, 0] += centre
    rows[:, 2] = (2.5 + 0.5 * rows[:, 2]) % TWO_PI
    return rows


def _propose(move, points):
    """One proposal of the move for ``points``: ``(new points, factors)``, both ``(n, ...)``."""
    coords = {"x": points.reshape(1, len(points), 1, 3)}
    move.setup(coords)  # loads the newest snapshot
    q, factors = move.get_proposal(coords, np.random.RandomState(0))
    return q["x"].reshape(-1, 3), factors[0]


def test_refit_that_changes_the_modes():
    torch.manual_seed(0)
    flow = toy_flow(MultimodalWhiteningTransform(ndim=3, periodic={2: (0.0, TWO_PI)}))
    executor = InlineExecutor(flow, fit_kwargs=dict(n_epochs=3, batch_size=1024), min_train_samples=1, refit_transform_every=1)
    move = ConditionalFlowMove(flow, branch_name="x", executor=executor, harvest_every=None)
    move.active_condition = 0

    first, second = _clump(0.0, seed=1), _clump(14.0, seed=2)
    points = np.concatenate([first[:50], second[:50]])

    executor.submit({0: first})
    version, snapshot = executor.latest_weights()
    assert snapshot["data_transform"].n_modes(0) == 1
    pickle.dumps(snapshot)
    new, factors = _propose(move, points)
    assert move._loaded_version == version
    assert flow.data_transform.n_modes(0) == 1
    assert np.isfinite(new).all()
    assert not np.isposinf(factors).any()

    executor.submit({0: second})  # the buffer now holds both clumps
    version_2, snapshot = executor.latest_weights()
    assert version_2 > version
    assert snapshot["data_transform"].n_modes(0) == 2
    assert snapshot["data_transform"].fit_summary[0]["cuts"] == {0: 1}
    pickle.dumps(snapshot)
    new, factors = _propose(move, points)
    assert move._loaded_version == version_2
    assert flow.data_transform.n_modes(0) == 2  # the transform came with the weights
    assert np.isfinite(new).all()
    assert not np.isposinf(factors).any()
    assert np.isfinite(factors).any()  # some proposals stayed in the cell of their mode
    # points of both clumps have a density now; with one mode the second clump was 14 sigma out
    assert np.isfinite(flow.log_prob(points, context=0)).all()


def test_process_trainer_sends_the_modes_with_the_weights():
    # the production path: the transform is fitted in a spawned worker and comes back inside the snapshot
    torch.manual_seed(0)
    flow = toy_flow(MultimodalWhiteningTransform(ndim=3, periodic={2: (0.0, TWO_PI)}))
    executor = ProcessExecutor(flow, epochs_per_round=2, min_train_samples=50, refit_transform_every=1, seed=5)
    try:
        rows = np.concatenate([_clump(0.0, seed=1, n=1500), _clump(14.0, seed=2, n=1500)])
        assert executor.submit({0: rows}) is True
        deadline = time.monotonic() + 60.0
        while executor.latest_weights() is None and time.monotonic() < deadline:
            time.sleep(0.1)
        assert executor.latest_weights() is not None, "the worker produced no weights"
        _, snapshot = executor.latest_weights()
        assert snapshot["data_transform"].n_modes(0) == 2
        assert snapshot["data_transform"].fit_summary[0]["modes"] == [1500, 1500]

        assert not flow.data_transform.is_fitted
        move = ConditionalFlowMove(flow, branch_name="x", executor=executor, harvest_every=None)
        move.active_condition = 0
        new, factors = _propose(move, rows[[0, 1, 1500, 1501]])
        assert flow.data_transform.n_modes(0) == 2
        assert np.isfinite(new).all()
        assert not np.isposinf(factors).any()
    finally:
        executor.shutdown()
    assert executor._process.exitcode == 0


def _wait_for_version(executor, target, seconds=90.0):
    deadline = time.monotonic() + seconds
    while time.monotonic() < deadline:
        latest = executor.latest_weights()
        if latest is not None and latest[0] >= target:
            return latest
        time.sleep(0.1)
    raise AssertionError(f"the worker did not reach version {target}")


def test_process_trainer_as_a_run_configures_it(tmp_path):
    # a checkpoint file, diagnostics with corner plots, two sources, rows without a mode; then a resume
    pytest.importorskip("h5py")
    pytest.importorskip("corner")
    pytest.importorskip("matplotlib")
    save_path, diagnostics_dir = str(tmp_path / "flow_latest.h5"), str(tmp_path / "diagnostics")
    kwargs = dict(
        epochs_per_round=2, min_train_samples=50, refit_transform_every=1, seed=5,
        save_path=save_path, diagnostics_dir=diagnostics_dir, plot_corner=True,
    )
    samples = {0: toy_rows(), 1: _clump(3.0, seed=4, n=600)}

    def new_flow(transform_class=MultimodalWhiteningTransform, **transform_kwargs):
        torch.manual_seed(0)
        return toy_flow(transform_class(ndim=3, periodic=PERIODIC, **transform_kwargs), nleaves=2)

    executor = ProcessExecutor(new_flow(min_rows=100), **kwargs)
    try:
        assert executor.submit(samples) is True
        version, snapshot = _wait_for_version(executor, 1)
    finally:
        executor.shutdown()
    assert executor._process.exitcode == 0
    transform = snapshot["data_transform"]
    assert (transform.n_modes(0), transform.n_modes(1)) == (2, 1)
    assert transform.fit_summary[0]["no_mode"] == 40
    assert (tmp_path / "flow_latest.h5").exists()
    written = sorted(path.name for path in (tmp_path / "diagnostics").iterdir())
    assert any("loss" in name for name in written), written
    assert sum("corner" in name for name in written) == 2, written  # one per source: flow.sample worked

    # a new run on the same folder starts from the checkpoint, modes included
    flow = new_flow(min_rows=100)
    assert not flow.data_transform.is_fitted
    resumed = ProcessExecutor(flow, **kwargs)
    try:
        resumed_version, resumed_snapshot = resumed.latest_weights()
        assert resumed_version == version
        move = ConditionalFlowMove(flow, branch_name="x", executor=resumed, harvest_every=None)
        move.active_condition = 0
        new, factors = _propose(move, samples[0][[0, 1, 2100, 3000]])
        assert isinstance(flow.data_transform, MultimodalWhiteningTransform)
        assert flow.data_transform.n_modes(0) == 2
        assert factors[3] == -np.inf or np.isnan(factors[3])  # a walker in the cell without a mode stays
        assert not np.isposinf(factors).any()
    finally:
        resumed.shutdown()


@pytest.mark.parametrize(
    "written, configured",
    [(WhiteningTransform, MultimodalWhiteningTransform), (MultimodalWhiteningTransform, WhiteningTransform)],
)
def test_resume_refuses_a_checkpoint_of_another_transform(tmp_path, written, configured):
    # a snapshot carries its transform: loading it would silently replace the configured one for the whole run
    pytest.importorskip("h5py")
    save_path = str(tmp_path / "flow_latest.h5")
    kwargs = dict(fit_kwargs=dict(n_epochs=2, batch_size=1024), min_train_samples=1, save_path=save_path)
    torch.manual_seed(0)
    first = InlineExecutor(toy_flow(written(ndim=3, periodic=PERIODIC)), **kwargs)
    first.submit({0: _clump(0.0, seed=1, n=600)})
    assert first.latest_weights() is not None

    with pytest.raises(ValueError, match=f"{written.__name__}.*{configured.__name__}"):
        InlineExecutor(toy_flow(configured(ndim=3, periodic=PERIODIC)), **kwargs)
    with pytest.raises(ValueError, match=f"{written.__name__}.*{configured.__name__}"):
        ProcessExecutor(toy_flow(configured(ndim=3, periodic=PERIODIC)), save_path=save_path, start=False)
    # the same class resumes, and resume=False ignores the file
    InlineExecutor(toy_flow(written(ndim=3, periodic=PERIODIC)), **kwargs)
    InlineExecutor(toy_flow(configured(ndim=3, periodic=PERIODIC)), resume=False, **kwargs)


def _same_weights(a, b):
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def test_process_restart_on_a_resumed_run_drops_the_network_of_the_checkpoint(tmp_path):
    # with no learning rate a round ships what it started from: the checkpoint's network, or a new one
    pytest.importorskip("h5py")
    kwargs = dict(
        epochs_per_round=2, min_train_samples=50, refit_transform_every=1, seed=5,
        save_path=str(tmp_path / "flow_latest.h5"),
    )
    samples = {0: toy_rows()}

    def new_flow():
        return toy_flow(MultimodalWhiteningTransform(ndim=3, periodic=PERIODIC))

    as_constructed = new_flow().get_weights()
    first = ProcessExecutor(new_flow(), **kwargs)
    try:
        assert first.submit(samples) is True
        _, trained = _wait_for_version(first, 1)
    finally:
        first.shutdown()
    assert not _same_weights(trained["net"], as_constructed)

    for restart, expected in ((None, trained["net"]), (1, as_constructed)):
        flow = new_flow()
        resumed = ProcessExecutor(flow, restart_network_every=restart, fit_kwargs=dict(lr=0.0), **kwargs)
        try:
            resumed_version, _ = resumed.latest_weights()
            assert resumed.submit(samples) is True
            _, snapshot = _wait_for_version(resumed, resumed_version + 1)
        finally:
            resumed.shutdown()
        assert resumed._process.exitcode == 0
        assert _same_weights(snapshot["net"], expected), f"restart_network_every={restart}"
        flow.set_weights(snapshot)  # the transform of the round comes with it and the pair works
        assert flow.data_transform.n_modes(0) >= 2
        assert np.isfinite(flow.log_prob(samples[0][[0, 1, 2100, 2101]], context=0)).all()
