"""The evidence estimates against a case that is known exactly."""

import unittest

import numpy as np

from eryn.utils.utility import stepping_stone_log_evidence, thermodynamic_integration_log_evidence

HALF_WIDTH = 10.0


class EvidenceTest(unittest.TestCase):
    """log L = -x^2 / 2 under a uniform prior on (-10, 10): Z = sqrt(2 pi) / 20."""

    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        cls.betas = np.concatenate([[0.0], np.geomspace(1e-3, 1.0, 40)])[::-1]
        nsteps, nwalkers = 500, 20
        logls = np.empty((nsteps, len(cls.betas), nwalkers))
        for t, beta in enumerate(cls.betas):
            grid = np.linspace(-HALF_WIDTH, HALF_WIDTH, 20001)
            cdf = np.cumsum(np.exp(-0.5 * beta * grid**2))
            x = np.interp(rng.uniform(cdf[0], cdf[-1], (nsteps, nwalkers)), cdf, grid)
            logls[:, t] = -0.5 * x**2
        cls.logls = logls
        cls.exact = np.log(np.sqrt(2 * np.pi) / (2 * HALF_WIDTH))

    def test_stepping_stone(self):
        logZ, dlogZ = stepping_stone_log_evidence(self.betas, self.logls, repeats=5)
        self.assertAlmostEqual(logZ, self.exact, delta=0.03)
        self.assertLess(dlogZ, 0.1)

    def test_thermodynamic_integration(self):
        logZ, _ = thermodynamic_integration_log_evidence(self.betas, self.logls.mean(axis=(0, 2)))
        self.assertAlmostEqual(logZ, self.exact, delta=0.05)


if __name__ == "__main__":
    unittest.main()
