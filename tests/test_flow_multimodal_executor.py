# tests/test_flow_multimodal_executor.py
"""A trainer refit that changes the number of modes: the move takes each snapshot and goes on proposing."""
import pickle
import time

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("zuko")

from eryn.flows.executors import InlineExecutor, ProcessExecutor  # noqa: E402
from eryn.flows.torch.transforms import MultimodalWhiteningTransform  # noqa: E402
from eryn.moves import ConditionalFlowMove  # noqa: E402

from ._flow_multimodal_toy import TWO_PI, toy_flow  # noqa: E402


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
