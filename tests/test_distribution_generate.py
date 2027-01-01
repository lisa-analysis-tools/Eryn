"""The acceptance factor of ``DistributionGenerate`` has a term for every leaf it redraws."""

import unittest

import numpy as np
from scipy.stats import norm

from eryn.moves import DistributionGenerate
from eryn.prior import ProbDistContainer


class DistributionGenerateTest(unittest.TestCase):
    def test_factor_counts_every_leaf(self):
        np.random.seed(4)
        dist = ProbDistContainer({0: norm(0.0, 1.5), 1: norm(1.0, 0.5)})
        old = np.random.randn(2, 6, 3, 2)
        inds = np.random.rand(2, 6, 3) < 0.7
        inds[0, 0] = True
        for use in (inds, None):
            kwargs = {} if use is None else {"branches_inds": {"m": use}}
            used = np.ones_like(inds) if use is None else use
            new, factors = DistributionGenerate({"m": dist}).get_proposal({"m": old}, None, **kwargs)
            change = (dist.logpdf(old.reshape(-1, 2)) - dist.logpdf(new["m"].reshape(-1, 2))).reshape(used.shape)
            np.testing.assert_allclose(factors, (change * used).sum(axis=-1))
            np.testing.assert_array_equal(new["m"][~used], old[~used])


if __name__ == "__main__":
    unittest.main()
