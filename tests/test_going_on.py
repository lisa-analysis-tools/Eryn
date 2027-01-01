"""A run that is stopped and continued from its backend equals one that was not stopped."""

import os
import tempfile
import unittest

import numpy as np

from eryn.backends import Backend, HDFBackend
from eryn.ensemble import EnsembleSampler
from eryn.moves import GaussianMove, NearestGroupStretchMove
from eryn.priors import ProbDistContainer, UniformDistribution
from eryn.state import State

NWALKERS, MOST, STEPS = 20, 3, 15


def log_like(x):
    return -0.5 * np.sum(x**2)


def sampler(backend, move, births, **kwargs):
    return EnsembleSampler(
        NWALKERS, 2, log_like,
        {"source": ProbDistContainer({i: UniformDistribution(-5, 5) for i in range(2)})},
        branch_names=["source"], nleaves_max=MOST, nleaves_min=1 if births else MOST,
        moves=move, rj_moves=births or None, backend=backend, **kwargs,
    )


def start(births, ntemps=1):
    np.random.seed(3)
    inds = np.tile(np.arange(MOST) < (1 if births else MOST), (ntemps, NWALKERS, 1))
    return State({"source": np.random.uniform(-2, 2, inds.shape + (2,))}, inds={"source": inds})


class GoingOnTest(unittest.TestCase):
    moves = {
        "gaussian": lambda: GaussianMove({"source": 0.5}),
        # the group is copied at call 15 in both cases
        "group stretch": lambda: NearestGroupStretchMove({"source": {0: 1.0}}, n_iter_update=5),
    }

    def same_chain(self, open_backend, move, births, ntemps=1, **kwargs):
        state = start(births, ntemps)  # first, because it sets the random state for the sampler
        whole = sampler(Backend(), move(), births, **kwargs)
        whole.run_mcmc(state, 2 * STEPS)

        state = start(births, ntemps)
        first = sampler(open_backend(), move(), births, **kwargs)
        first.run_mcmc(state, STEPS)
        # births draw from the prior with the random numbers of numpy, which no backend stores
        numbers = np.random.get_state()
        second = sampler(open_backend(), move(), births, **kwargs)
        np.random.set_state(numbers)
        second.run_mcmc(None, STEPS)

        for name in ("get_chain", "get_inds"):
            np.testing.assert_array_equal(
                getattr(second, name)()["source"], getattr(whole, name)()["source"]
            )
        return second

    def test_every_kind_of_run(self):
        for tempering in ({}, dict(ntemps=1), dict(ntemps=3)):
            kwargs = dict(tempering_kwargs=tempering) if tempering else {}
            for births in (False, True):
                for name, move in self.moves.items():
                    with self.subTest(tempering=tempering, births=births, move=name):
                        ntemps = tempering.get("ntemps", 1)
                        memory = Backend()
                        self.same_chain(lambda: memory, move, births, ntemps, **kwargs)
                        with tempfile.TemporaryDirectory() as folder:
                            path = os.path.join(folder, "run.h5")
                            self.same_chain(lambda: HDFBackend(path), move, births, ntemps, **kwargs)

    def test_a_file_without_temperatures_continued_with_one(self):
        # the ladder was never written there: it must come from the sampler, not from the file
        with tempfile.TemporaryDirectory() as folder:
            path = os.path.join(folder, "run.h5")
            sampler(HDFBackend(path), GaussianMove({"source": 0.5}), True).run_mcmc(start(True), STEPS)
            self.assertIsNone(HDFBackend(path).get_last_sample().betas)
            second = sampler(HDFBackend(path), GaussianMove({"source": 0.5}), True,
                             tempering_kwargs=dict(ntemps=1))
            second.run_mcmc(None, STEPS)
            np.testing.assert_array_equal(second.get_betas()[STEPS:], 1.0)
            np.testing.assert_array_equal(second.get_last_sample().betas, [1.0])


if __name__ == "__main__":
    unittest.main()
