"""The window of the integrated autocorrelation time."""

import unittest

import numpy as np

from eryn.ensemble import EnsembleSampler
from eryn.priors import ProbDistContainer, UniformDistribution
from eryn.utils.utility import get_acf, get_integrated_act


def series(memory, shape, seed=1):
    """x_t = memory x_(t-1) + noise, whose time is (1 + memory) / (1 - memory). ``memory``: one per last axis."""
    rng, memory = np.random.default_rng(seed), np.asarray(memory)
    x = rng.normal(size=shape)
    for t in range(1, len(x)):
        x[t] = memory * x[t - 1] + np.sqrt(1 - memory**2) * x[t]
    return x


class WindowTest(unittest.TestCase):
    memory = np.array([0.0, 0.5, 0.9, 0.99])
    times = (1 + memory) / (1 - memory)  # 1, 3, 19, 199

    def test_known_times(self):
        """Short and long times in one call. With 50 steps for all, the last one came out as 79."""
        x = series(self.memory, (40000, 1, 8, 4))
        tau = get_integrated_act(x)
        self.assertEqual(tau.shape, (1, 4))
        np.testing.assert_allclose(tau[0], self.times, rtol=0.1)
        self.assertLess(get_integrated_act(x, window=50)[0, 3], 99.0)

    def test_every_form_of_input(self):
        x = series(self.memory, (20000, 1, 2, 4))
        one = get_integrated_act(x[:, 0, 0, 2])
        self.assertIsInstance(one, float)
        self.assertAlmostEqual(one / 19.0, 1.0, delta=0.25)
        each = get_integrated_act(x, average=False)
        self.assertEqual(each.shape, (1, 2, 4))
        self.assertAlmostEqual(each[0, 0, 2], one, places=10)
        branches = get_integrated_act({"a": x[:, :, :, None, :1], "b": x[:, :, :, None, 1:]})
        np.testing.assert_allclose(np.concatenate([branches["a"], branches["b"]], axis=-1), get_integrated_act(x))

    def test_a_number_as_before(self):
        x = series(self.memory, (500, 2, 3, 4))
        before = np.average(1 + 2 * np.sum(get_acf(x)[1:30], axis=0), axis=1)
        np.testing.assert_allclose(get_integrated_act(x, window=30), before, rtol=1e-12)

    def test_short_and_empty_series(self):
        """A series without five times its length gives a finite number, one of NaN gives NaN."""
        x = series([0.999, 0.5], (100, 1, 2, 2))
        self.assertTrue(np.isfinite(get_integrated_act(x)).all())
        x[..., 1] = np.nan
        self.assertEqual(np.isnan(get_integrated_act(x)).tolist(), [[False, True]])

    def test_the_sampler(self):
        """``get_autocorr_time`` of a Gaussian with 15 parameters. It said 75 for a time of 130 to 180."""
        ndim = 15
        priors = ProbDistContainer({i: UniformDistribution(-50.0, 50.0) for i in range(ndim)})
        sampler = EnsembleSampler(40, ndim, lambda x: -0.5 * np.sum(x**2, axis=1), priors, vectorize=True)
        np.random.seed(3)
        sampler.run_mcmc(np.random.normal(size=(40, ndim)), 8000, burn=500)
        tau = sampler.get_autocorr_time()["model_0"].mean()
        self.assertGreater(tau, 110.0)
        self.assertLess(tau, 200.0)
        self.assertLess(sampler.get_autocorr_time(window=50)["model_0"].mean(), 99.0)


if __name__ == "__main__":
    unittest.main()
