"""Check an installed Eryn: sample two problems with known answers, and read a chain back.

    python tools/smoke.py

The second problem uses one of four leaf slots, as reversible-jump runs do. Releases before
1.2.8 gave a variance of 2.5 there instead of 1.
"""

import os
import tempfile

import numpy as np

import eryn
from eryn.backends import HDFBackend
from eryn.ensemble import EnsembleSampler
from eryn.prior import ProbDistContainer, uniform_dist
from eryn.state import State


def log_like(x):
    return -0.5 * np.sum(np.asarray(x) ** 2)


def sample(ndim, nleaves_max, backend=None, ntemps=2, nwalkers=20, nsteps=3000):
    """Unit Gaussian in every parameter of one leaf; the other leaf slots stay empty."""
    priors = {"model_0": ProbDistContainer({i: uniform_dist(-20.0, 20.0) for i in range(ndim)})}
    sampler = EnsembleSampler(
        nwalkers, ndim, log_like, priors, tempering_kwargs=dict(ntemps=ntemps),
        nleaves_max=nleaves_max, nleaves_min=1, backend=backend,
    )  # fmt: skip
    shape = (ntemps, nwalkers, nleaves_max)
    inds = np.zeros(shape, dtype=bool)
    inds[:, :, 0] = True
    start = State({"model_0": np.random.randn(*shape, ndim)}, inds={"model_0": inds})
    sampler.run_mcmc(start, nsteps, burn=300, progress=False)
    return sampler


def main():
    print(f"eryn {eryn.__version__} in {eryn.__file__}")
    np.random.seed(1)
    with tempfile.TemporaryDirectory() as directory:
        file = os.path.join(directory, "chain.h5")
        sampler = sample(ndim=2, nleaves_max=1, backend=HDFBackend(file))
        chain = sampler.get_chain()["model_0"]
        np.testing.assert_array_equal(HDFBackend(file).get_chain()["model_0"], chain)
        samples = chain[:, 0].reshape(-1, 2)
    print(f"Gaussian: mean {samples.mean(0).round(3)}, variance {samples.var(0).round(3)}")
    np.testing.assert_allclose(samples.mean(0), 0.0, atol=0.1)
    np.testing.assert_allclose(samples.var(0), 1.0, atol=0.15)

    variance = sample(ndim=1, nleaves_max=4).get_chain()["model_0"][:, 0, :, 0].var()
    print(f"one of four leaf slots in use: variance {variance:.3f}")
    np.testing.assert_allclose(variance, 1.0, atol=0.15)
    print("ok")


if __name__ == "__main__":
    main()
