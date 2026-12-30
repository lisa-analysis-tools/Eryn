"""Each move must leave its target alone: known Gaussian targets, several leaves, two temperatures."""

import unittest

import numpy as np

from eryn.ensemble import EnsembleSampler
from eryn.moves import (CombineMove, DEMove, DESnookerMove, DistributionGenerate, GaussianMove, InfoMatrixMove,
                        PriorDraw, StretchMove)
from eryn.priors import Normal, ProbDistContainer, UniformDistribution
from eryn.state import State

NW, ND = 24, 2
COV = np.array([[1.0, 0.6], [0.6, 2.0]])
PREC = np.linalg.inv(COV)


def log_like(x, groups):
    """Correlated unit-scale Gaussian for every leaf."""
    out = np.zeros(int(groups.max()) + 1)
    np.add.at(out, groups, -0.5 * np.einsum("ij,jk,ik->i", x, PREC, x))
    return out


def run(move, steps=4000, nleaves=1, betas=None, seed=3, width=12.0):
    ntemps = 1 if betas is None else len(betas)
    np.random.seed(seed)
    priors = {"m": ProbDistContainer({i: UniformDistribution(-width, width) for i in range(ND)})}
    sampler = EnsembleSampler(
        NW, [ND], log_like, priors, nleaves_max=[nleaves], branch_names=["m"], moves=move, vectorize=True,
        provide_groups=True, tempering_kwargs={} if betas is None else dict(betas=np.array(betas), adaptive=False))
    start = np.random.multivariate_normal(np.zeros(ND), COV, size=(ntemps, NW, nleaves))
    sampler.run_mcmc(State({"m": start}), steps, burn=300)
    chain = sampler.get_chain()["m"]
    return chain[:, 0] if betas is None else chain


class CombineCountsTest(unittest.TestCase):
    """The moves of a combine may count their acceptances in different types."""

    def combine(self, *accepted):
        moves = [GaussianMove({"m": np.eye(ND)}) for _ in accepted]
        for move, value in zip(moves, accepted):
            move.propose = lambda model, state, value=value: (state, value)
        return CombineMove(moves).propose(None, None)[1]

    def test_booleans_and_floats_add_up(self):
        flags, counts = np.array([[True, False]]), np.array([[0.5, 0.5]])
        np.testing.assert_array_equal(self.combine(flags, counts), [[1.5, 0.5]])
        np.testing.assert_array_equal(self.combine(counts, flags), [[1.5, 0.5]])

    def test_booleans_alone_stay_booleans(self):
        a, b = np.array([[True, False, False]]), np.array([[True, True, False]])
        out = self.combine(a, b)
        self.assertEqual(out.dtype, bool)
        np.testing.assert_array_equal(out, [[True, True, False]])
        np.testing.assert_array_equal(a, [[True, False, False]])


class InvarianceTest(unittest.TestCase):
    def check(self, chain, tol):
        flat = chain.reshape(-1, ND)
        np.testing.assert_allclose(np.cov(flat.T), COV, atol=tol)
        np.testing.assert_allclose(flat.mean(axis=0), 0.0, atol=tol)

    def test_differential_evolution(self):
        self.check(run(DEMove(sigma=1e-3)), 0.12)

    def test_snooker(self):
        self.check(run([(DESnookerMove(), 0.5), (StretchMove(), 0.5)]), 0.12)

    def test_adaptive_metropolis(self):
        self.check(run(GaussianMove({"m": COV}, mode="am", single_component_prob=0.5)), 0.12)

    def test_prior_draw_with_two_leaves(self):
        prior = ProbDistContainer({i: UniformDistribution(-5.0, 5.0) for i in range(ND)})
        self.check(run([(PriorDraw({"m": prior}), 0.5), (StretchMove(), 0.5)], nleaves=2, width=5.0), 0.15)

    def test_distribution_generate_counts_every_leaf(self):
        dist = ProbDistContainer({i: Normal(0.0, 1.5) for i in range(ND)})
        self.check(run(DistributionGenerate({"m": dist}), nleaves=2, steps=6000), 0.15)

    def test_information_matrix_with_two_temperatures(self):
        betas = [1.0, 0.4]
        move = InfoMatrixMove({"m": np.zeros(ND)}, covariances={"m": 1.5 * COV})
        chain = run(move, steps=5000, betas=betas)
        self.check(chain[:, 0], 0.12)
        self.check(chain[:, 1] * np.sqrt(betas[1]), 0.12)

    def test_information_matrix_with_two_leaves(self):
        move = InfoMatrixMove({"m": np.zeros(ND)}, covariances={"m": 1.5 * COV})
        self.check(run(move, nleaves=2), 0.12)


if __name__ == "__main__":
    unittest.main()
