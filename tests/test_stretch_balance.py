"""The stretch move keeps its target, on a periodic parameter in particular.

Write ``r`` for the lift of ``x - c`` that is stretched, so ``y = c + z r`` (mod P). The map
``(r, z) -> (z r, 1 / z)`` and ``g(1 / z) = z g(z)`` give the usual ``z^(D - 1)``. The way
back has to start from the lift ``z r`` of ``y - c``: always taking the shortest difference
breaks this when ``|z r| > P / 2``. Drawing the lift with probability ``w`` and accepting with
``z^(D - 1) w(z r) / w(r) pi(y) / pi(x)`` repairs it.
"""

import unittest

import numpy as np
from scipy import stats
from scipy.special import iv

from eryn.ensemble import EnsembleSampler
from eryn.moves import RedBlueMove, StretchMove
from eryn.priors import ProbDistContainer, UniformDistribution
from eryn.state import State
from eryn.utils import PeriodicContainer

P = 2 * np.pi


def move():
    return StretchMove(periodic=PeriodicContainer({"p": {0: P}}))


def step(mv, x, c, log_target, rng):
    """One accept/reject step of the points ``x`` against the complement ``c``."""
    q, factors = mv.get_proposal({"p": x}, {"p": [c]}, rng)
    q = q["p"]
    keep = np.log(rng.uniform(size=factors.shape)) < factors + log_target(q) - log_target(x)
    return np.where(keep[:, :, None, None], q, x)


class PeriodicStretchBalanceTest(unittest.TestCase):
    def test_flow_between_bins_is_symmetric(self):
        # x is an exact draw of the target, so detailed balance means that the joint
        # distribution of (x, y) after one step is symmetric. The complement is any fixed set.
        n, nbins = 200000, 12
        for kappa, extra in [(0.0, 0), (1.0, 0), (1.0, 2)]:
            with self.subTest(kappa=kappa, extra_dimensions=extra):
                rng = np.random.RandomState(1)
                angle = rng.vonmises(0.0, kappa, n) % P
                c_angle = np.array([0.4, 0.3 * P])[rng.randint(2, size=n)]
                x, c = (
                    np.column_stack([a, rng.standard_normal((n, extra))])[None, :, None]
                    for a in (angle, c_angle)
                )

                def log_target(v):
                    v = v[:, :, 0]
                    return kappa * np.cos(v[..., 0]) - 0.5 * (v[..., 1:] ** 2).sum(-1)

                y = step(move(), x, c, log_target, rng)

                i, j = ((v[0, :, 0, 0] / P * nbins).astype(int) for v in (x, y))
                flow = np.zeros((nbins, nbins))
                np.add.at(flow, (i, j), 1.0)
                there, back = flow[np.triu_indices(nbins, 1)], flow.T[np.triu_indices(nbins, 1)]
                used = there + back > 0
                chi2 = ((there - back)[used] ** 2 / (there + back)[used]).sum()
                self.assertGreater(stats.chi2.sf(chi2, used.sum()), 1e-3)

    def test_ensemble_keeps_von_mises_target(self):
        # many independent ensembles (first axis), started from exact draws of the target
        kappa, nens, nwalkers = 1.0, 4000, 8
        rng = np.random.RandomState(2)
        x = rng.vonmises(0.0, kappa, (nens, nwalkers, 1, 1)) % P
        mv = move()
        half = nwalkers // 2
        for _ in range(40):
            for s, c in [(slice(half), slice(half, None)), (slice(half, None), slice(half))]:
                x[:, s] = step(mv, x[:, s].copy(), x[:, c], lambda v: kappa * np.cos(v[:, :, 0, 0]), rng)
        per_ensemble = np.cos(x).mean(axis=(1, 2, 3))
        error = per_ensemble.std() / np.sqrt(nens)
        exact = iv(1, kappa) / iv(0, kappa)
        self.assertLess(abs(per_ensemble.mean() - exact), 4 * error)


class OneParameterSlotTest(unittest.TestCase):
    def test_walkers_with_the_leaf_keep_moving(self):
        # one slot with one parameter and some empty walkers: the factor is z^0, not 0 / 0
        nw = 32
        inds = (np.arange(nw) % 2 == 0)[None, :, None].copy()

        def log_like(x, groups):
            out = np.zeros(nw)
            np.add.at(out, groups, -0.5 * x[:, 0] ** 2)
            return out[np.unique(groups)]

        np.random.seed(1)
        sampler = EnsembleSampler(
            nw, 1, log_like, {"leaf": ProbDistContainer({0: UniformDistribution(-10, 10)})},
            branch_names=["leaf"], nleaves_max={"leaf": 1}, nleaves_min={"leaf": 0},
            moves=StretchMove(live_dangerously=True), vectorize=True, provide_groups=True,
        )
        coords = 0.5 * np.random.randn(1, nw, 1, 1)
        sampler.run_mcmc(State({"leaf": coords}, inds={"leaf": inds}), 1000, burn=100, progress=False)
        moved = sampler.get_chain()["leaf"][:, 0][sampler.get_inds()["leaf"][:, 0]]
        self.assertLess(abs(moved.var() - 1.0), 0.15)


class OlderSubclassTest(unittest.TestCase):
    def test_get_proposal_without_s_inds_all(self):
        class Walk(RedBlueMove):
            def get_proposal(self, sample, complement, random, gibbs_ndim=None):
                q = {name: x + random.randn(*x.shape) for name, x in sample.items()}
                return q, np.zeros(x_shape)

        x_shape = (1, 4)
        sampler = EnsembleSampler(
            8, 1, lambda x: -0.5 * x[:, 0] ** 2, {"p": ProbDistContainer({0: UniformDistribution(-10, 10)})},
            branch_names=["p"], moves=Walk(), vectorize=True,
        )
        sampler.run_mcmc({"p": np.zeros((1, 8, 1, 1))}, 5, progress=False)
        self.assertGreater(len(np.unique(sampler.get_chain()["p"])), 1)


if __name__ == "__main__":
    unittest.main()
