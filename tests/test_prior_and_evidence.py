import unittest

import numpy as np
from scipy.stats import multivariate_normal

from eryn.prior import ProbDistContainer, uniform_dist
from eryn.utils.utility import thermodynamic_integration_log_evidence


class PriorShapeTest(unittest.TestCase):
    """scipy multivariate distributions drop dimensions of length one (issue #45)."""

    sizes = [1, 5, (1, 4), (3, 1), (1, 3, 4, 1), (3, 1, 4)]

    def check(self, priors, ndim):
        for size in self.sizes:
            with self.subTest(size=size):
                out = priors.rvs(size=size)
                lead = (size,) if isinstance(size, int) else size
                self.assertEqual(out.shape, lead + (ndim,))
                # every sample is its own draw, not a broadcast copy
                self.assertEqual(len(np.unique(out[..., 0])), int(np.prod(lead)))

    def test_one_parameter(self):
        self.check(ProbDistContainer({0: multivariate_normal(0, 1), 1: uniform_dist(0, 1)}), 2)

    def test_two_parameters(self):
        cov = np.array([[0.8, -0.2], [-0.2, 0.4]])
        self.check(ProbDistContainer({(0, 1): multivariate_normal(cov=cov), 2: uniform_dist(0, 1)}), 3)


class ThermodynamicEvidenceTest(unittest.TestCase):
    def test_runs_and_matches_exact_integral(self):
        # <log L> = -beta integrates to -1/2; np.trapz does not exist in numpy >= 2.4
        betas = np.linspace(1.0, 0.0, 21)
        logz, dlogz = thermodynamic_integration_log_evidence(betas, -betas)
        self.assertAlmostEqual(logz, -0.5, places=6)


if __name__ == "__main__":
    unittest.main()
