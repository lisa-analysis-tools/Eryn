"""Options of the sampler, its moves and its backends that used to fail."""

import subprocess
import sys
import unittest
import warnings
from unittest import mock

import numpy as np

from eryn.backends import Backend, TempHDFBackend
from eryn.backends import hdfbackend
from eryn.ensemble import EnsembleSampler
from eryn.moves import GaussianMove, StretchMove
from eryn.priors import ProbDistContainer, UniformDistribution
from eryn.state import State
from eryn.utils import AdjustStretchProposalScale

NT, NW, ND = 2, 16, 3


def log_like(x):
    return -0.5 * np.sum(x**2, axis=-1)


def make_sampler(moves=None, **kwargs):
    priors = ProbDistContainer({i: UniformDistribution(-10.0, 10.0) for i in range(ND)})
    return EnsembleSampler(
        NW, ND, log_like, priors, moves=moves, vectorize=True, tempering_kwargs=dict(ntemps=NT), **kwargs)


def start(seed=1):
    return np.random.default_rng(seed).normal(size=(NT, NW, 1, ND))


class AdjustStretchTest(unittest.TestCase):
    def run_with(self, target, **kwargs):
        move = StretchMove(a=2.0)
        sampler = make_sampler(move, update_iterations=20,
                               update_fn=AdjustStretchProposalScale(target_acceptance=target), **kwargs)
        np.random.seed(5)
        sampler.run_mcmc(State({"model_0": start()}), 200, burn=60)
        return move.a

    def test_the_scale_moves_towards_the_target(self):
        self.assertGreater(self.run_with(0.05), 2.0)
        self.assertLess(self.run_with(0.95), 2.0)

    def test_the_repeats_of_a_step_are_counted(self):
        # about 60 per cent of the proposals are accepted; with five repeats that is three per step
        self.assertLess(self.run_with(0.95, num_repeats_in_model=5), 2.0)


class StartTest(unittest.TestCase):
    def test_dependent_walkers_are_refused_on_request(self):
        good, bad = start(), start()
        bad[..., 2] = 2.0 * bad[..., 1]
        sampler = make_sampler()
        list(sampler.sample(State({"model_0": good}), iterations=1, skip_initial_state_check=False))
        list(make_sampler().sample(State({"model_0": bad}), iterations=1))
        with self.assertRaisesRegex(ValueError, "linearly independent"):
            list(make_sampler().sample(State({"model_0": bad}), iterations=1, skip_initial_state_check=False))


class BackendTest(unittest.TestCase):
    def check_one_branch_by_name(self, backend):
        sampler = make_sampler(backend=backend)
        sampler.run_mcmc(State({"model_0": start()}), 3)
        chain = backend.get_value("chain", branch_names="model_0")
        self.assertEqual(list(chain), ["model_0"])
        np.testing.assert_array_equal(chain["model_0"], backend.get_chain()["model_0"])

    def test_one_branch_by_name(self):
        self.check_one_branch_by_name(Backend())
        with TempHDFBackend() as backend:
            self.check_one_branch_by_name(backend)

    def test_a_locked_file_is_tried_again(self):
        with TempHDFBackend() as backend:
            sampler = make_sampler(backend=backend)
            state = sampler.run_mcmc(State({"model_0": start()}), 2)
            real_open, calls = backend.open, []

            def busy(mode="r"):
                calls.append(mode)
                if len(calls) == 1:
                    raise BlockingIOError("unable to lock file")
                return real_open(mode)

            backend.grow(1, None)
            fractions = {key: np.zeros((NT, NW)) for key in backend.move_keys}
            with mock.patch.object(backend, "open", busy), mock.patch.object(hdfbackend.time, "sleep"), \
                    self.assertLogs("eryn", "WARNING") as logs:
                backend.save_step(state, np.zeros((NT, NW)), swaps_accepted=np.zeros(NT - 1),
                                  moves_accepted_fraction=fractions)
            self.assertIn("lock", logs.output[0])
            self.assertEqual(backend.iteration, 3)


class GaussianMoveTest(unittest.TestCase):
    def test_a_vector_of_variances(self):
        variances = np.array([0.01, 1.0, 4.0])
        coords = {"m": np.zeros((1, 40000, 1, ND))}
        random = np.random.RandomState(4)
        q, _ = GaussianMove({"m": variances}).get_proposal(coords, random)
        np.testing.assert_allclose(q["m"].var(axis=1)[0, 0], variances, rtol=0.05)

    def test_a_matrix_has_to_be_positive_definite(self):
        with self.assertRaises(np.linalg.LinAlgError):
            GaussianMove({"m": np.array([[1.0, 2.0], [2.0, 1.0]])})


class SmallThingsTest(unittest.TestCase):
    def test_the_import_asks_for_latex_only_if_there_is_one(self):
        code = ("import shutil, matplotlib, eryn.utils; "
                "assert not matplotlib.rcParams['text.usetex'] or shutil.which('latex')")
        subprocess.run([sys.executable, "-W", "ignore", "-c", code], check=True)

    def test_the_posterior_of_a_state_without_temperatures(self):
        priors = ProbDistContainer({i: UniformDistribution(-10.0, 10.0) for i in range(ND)})
        sampler = EnsembleSampler(NW, ND, log_like, priors, vectorize=True)
        state = sampler.run_mcmc(State({"model_0": start()[:1]}), 2)
        self.assertIsNone(state.betas)
        np.testing.assert_array_equal(state.get_log_posterior(), state.log_like + state.log_prior)

    def test_delayed_rejection_says_that_it_is_gone(self):
        with self.assertRaisesRegex(NotImplementedError, "before 1.3"):
            make_sampler([StretchMove()], rj_moves=True, dr_moves=True)
        make_sampler([StretchMove()], rj_moves=True, dr_moves=False)

    def test_blobs_dtype_says_that_it_does_nothing(self):
        with self.assertWarnsRegex(DeprecationWarning, "no effect"):
            make_sampler(blobs_dtype=float)
        with warnings.catch_warnings():
            warnings.simplefilter("error", DeprecationWarning)
            make_sampler()

    def test_the_help_of_get_log_like_is_about_the_likelihood(self):
        self.assertEqual(EnsembleSampler.get_log_like.__doc__, Backend.get_log_like.__doc__)

    def test_without_cupy_the_prior_says_so(self):
        from eryn.priors import probdist
        prior = ProbDistContainer({0: UniformDistribution(0.0, 1.0)}, use_cupy=True)
        with mock.patch.object(probdist, "cp", None), self.assertRaises(ImportError):
            prior.xp


if __name__ == "__main__":
    unittest.main()
