# tests/_flow_multimodal_toy.py
"""A small flow on a MultimodalWhiteningTransform with two modes, shared by the multimodal flow tests."""
import numpy as np

from eryn.flows import OneHotLeafConditioning
from eryn.flows.torch.flows import ZukoFlow
from eryn.flows.torch.transforms import MultimodalWhiteningTransform

TWO_PI = 2 * np.pi


def toy_rows(seed=0):
    """2100 rows at (-7, 0), 900 at (+7, 0), 40 at (-7, 12); column 2 is an angle around 2.5."""
    rng = np.random.default_rng(seed)
    rows = rng.standard_normal((3040, 3))
    rows[:2100, 0] -= 7.0
    rows[2100:3000, 0] += 7.0
    rows[3000:, :2] = [-7.0, 12.0] + 0.3 * rows[3000:, :2]
    rows[:, 2] = (2.5 + 0.5 * rows[:, 2]) % TWO_PI
    return rows


def toy_flow(transform, seed=0, nleaves=1):
    """An untrained small NSF on ``transform``, with ``nleaves`` conditions."""
    return ZukoFlow(
        dims=3,
        device="cpu",
        conditioning=OneHotLeafConditioning(nleaves_max=nleaves),
        data_transform=transform,
        seed=seed,
        flow_class="NSF",
        transforms=2,
        hidden_features=(32, 32),
        bins=4,
    )


def fitted_toy(seed=0, n_epochs=50):
    """``(flow, transform, rows)``: the flow trained on :func:`toy_rows`; two modes, 40 rows without one."""
    rows = toy_rows(seed)
    transform = MultimodalWhiteningTransform(ndim=3, periodic={2: (0.0, TWO_PI)}, min_rows=100)
    flow = toy_flow(transform, seed)
    flow.fit(rows, n_epochs=n_epochs, batch_size=1024, seed=seed)
    return flow, transform, rows
