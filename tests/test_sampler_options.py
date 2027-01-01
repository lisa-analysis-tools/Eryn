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
from eryn.moves import GaussianMove, NearestGroupStretchMove, StretchMove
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


class PriorsTest(unittest.TestCase):
    """A prior for every branch and for every parameter."""

    def make(self, number, name="model_0", **kwargs):
        priors = ProbDistContainer({i: UniformDistribution(-10.0, 10.0) for i in range(number)})
        return EnsembleSampler(NW, ND, log_like, {name: priors}, vectorize=True, **kwargs)

    def test_as_many_priors_as_parameters(self):
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            self.make(ND)
        with self.assertRaisesRegex(ValueError, "3 parameters, and its priors are only for the first 2.*wide limits"):
            self.make(ND - 1)
        with self.assertRaisesRegex(ValueError, "3 parameters, and its priors are for 4"):
            self.make(ND + 1)

    def test_the_name_of_the_branch(self):
        with self.assertRaisesRegex(ValueError, r"no prior for the branch 'a'.*\['b'\].*priors=\{'a'"):
            self.make(ND, name="b", branch_names=["a"])


class MessagesTest(unittest.TestCase):
    """The errors say what to do."""

    def sample(self, like, vectorize=False, nw=NW, **kwargs):
        priors = ProbDistContainer({i: UniformDistribution(-10.0, 10.0) for i in range(ND)})
        sampler = EnsembleSampler(nw, ND, like, priors, vectorize=vectorize, **kwargs)
        return sampler.run_mcmc(np.random.default_rng(1).normal(size=(nw, ND)), 2)

    def test_what_the_likelihood_returns(self):
        for like, vectorize, error in (
            (lambda x: None, False, "returned None"),

            (lambda x: -0.5 * np.sum(x**2), True, "one number for each of the 16 walkers"),
            (lambda x: np.nan, False, "Nan, for 16 of 16 walkers"),
        ):
            with self.subTest(error), self.assertRaisesRegex(ValueError, error):
                self.sample(like, vectorize)

    def test_the_start(self):
        with self.assertRaisesRegex(ValueError, r"\(ntemps, nwalkers, nleaves_max, ndim\)"):
            make_sampler().run_mcmc(start()[:1], 2)
        with self.assertRaisesRegex(ValueError, "32 of 32 walkers start outside"):
            make_sampler().run_mcmc(start() + 100.0, 2)
        with self.assertRaisesRegex(ValueError, "no stored step"):
            make_sampler().run_mcmc(None, 2)

    def test_too_few_walkers(self):
        with self.assertRaisesRegex(RuntimeError, "4 walkers for 3 parameters.*live_dangerously=True"):
            self.sample(lambda x: -0.5 * np.sum(x**2), nw=4)

    def test_another_shape_than_in_the_file(self):
        backend = Backend()
        make_sampler(backend=backend).run_mcmc(start(), 2)
        priors = ProbDistContainer({i: UniformDistribution(-10.0, 10.0) for i in range(ND)})
        with self.assertRaisesRegex(ValueError, r"\(2, 16, 1, 3\), and this sampler \(1, 16, 1, 3\)"):
            EnsembleSampler(NW, ND, log_like, priors, vectorize=True, backend=backend)


class BlobsTest(unittest.TestCase):
    """Further numbers of the likelihood are stored with the sample they belong to."""

    def check(self, nblobs, move, ntemps=1, backend=None, **kwargs):
        def like(x):
            x = np.atleast_2d(x)
            return np.concatenate([[-0.5 * np.sum(x**2)], np.sum(x) + np.arange(nblobs)])

        leaves = kwargs.get("nleaves_max", 1)
        priors = {"a": ProbDistContainer({i: UniformDistribution(-5.0, 5.0) for i in range(ND)})}
        sampler = EnsembleSampler(
            NW, ND, like, priors, branch_names=["a"], moves=move, backend=backend,
            tempering_kwargs=dict(ntemps=ntemps) if ntemps > 1 else {}, **kwargs)
        rng = np.random.default_rng(2)
        inds = np.zeros((ntemps, NW, leaves), dtype=bool)
        inds[..., 0] = True
        coords = {"a": rng.normal(size=inds.shape + (ND,))}
        sampler.run_mcmc(State(coords, inds={"a": inds}), 40)
        sampler.run_mcmc(None, 10)
        found, chain = sampler.get_blobs(), sampler.get_chain()["a"]
        self.assertEqual(found.shape, (50, ntemps, NW, nblobs))
        expected = np.nansum(chain, axis=(-1, -2))[..., None] + np.arange(nblobs)
        np.testing.assert_allclose(found, expected, atol=1e-12)
        self.assertGreater(len(np.unique(found[:, 0, 0, 0])), 3)  # the walker moved

    def test_moves_of_one_source(self):
        cov = {"a": 0.3 * np.eye(ND)}
        for nblobs in (1, 3):
            for ntemps in (1, 3):
                with self.subTest(nblobs=nblobs, ntemps=ntemps):
                    self.check(nblobs, StretchMove(), ntemps)
                    self.check(nblobs, GaussianMove(cov), ntemps)

    def test_births_and_deaths(self):
        for ntemps in (1, 3):
            move = NearestGroupStretchMove({"a": {0: 1.0}}, freeze_after=0)
            self.check(2, move, ntemps, rj_moves=True, nleaves_min=1, nleaves_max=3)

    def test_in_a_file(self):
        with TempHDFBackend() as backend:
            self.check(2, StretchMove(), 2, backend=backend)


class ImportTest(unittest.TestCase):
    def test_eryn_does_not_use_its_deprecated_module(self):
        code = "import eryn.ensemble, eryn.moves, sys; assert 'eryn.prior' not in sys.modules"
        subprocess.run([sys.executable, "-c", code], check=True)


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
