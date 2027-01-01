"""``NearestGroupStretchMove`` against exact answers: unused leaves, births, deaths, swaps.

A friend that is chosen by the present position of a leaf would be chosen with another probability
from the proposed position. The move multiplies the acceptance by the ratio of the two. ``Mistake``
leaves this factor out, to show that the tests see it.
"""

import unittest
import warnings

import numpy as np
from scipy.special import i0, iv

from eryn.ensemble import EnsembleSampler
from eryn.moves import CombineMove, NearestGroupStretchMove, StretchMove
from eryn.priors import ProbDistContainer, UniformDistribution
from eryn.state import State
from eryn.utils import PeriodicContainer

P = 2 * np.pi


class Mistake(NearestGroupStretchMove):
    """Friends chosen by the present position, and nothing in the acceptance for it."""

    def find_friends(self, *args, **kwargs):
        friends = super().find_friends(*args, **kwargs)
        self._drawn = {}
        return friends


class OwnRule(NearestGroupStretchMove):
    """As in the tutorial: another probability, with a scale that depends on the friend.

    It needs no scales of the class. The acceptance factor must be there all the same.
    """

    def friend_log_prob(self, name, x, temp, walker):
        coords, owner = self.friends[name]
        c, owner = coords[temp], owner[temp]
        scale = 0.7 / np.maximum(abs(c[:, :, 0]), 0.5)
        log_w = -0.5 * ((x[:, None, 0] - c[:, :, 0]) / scale) ** 2
        log_w[(owner == -1) | (owner == walker[:, None])] = -np.inf
        return log_w - np.logaddexp.reduce(log_w, axis=1, keepdims=True)


def leaf_masks(nleaves_max, ndim):
    masks = np.zeros((nleaves_max, nleaves_max, ndim), dtype=bool)
    masks[np.arange(nleaves_max), np.arange(nleaves_max)] = True
    return [("leaf", mask) for mask in masks]


class StaysExactTest(unittest.TestCase):
    """Every walker starts as an exact draw, and has to be one after 20 steps.

    Two temperatures with swaps, births and deaths, two branches, one periodic parameter whose
    posterior lies across the boundary. The group is any fixed set of leaves, far from the posterior.
    """

    nwalkers, nleaves_max, betas = 1000, 3, np.array([1.0, 0.5])
    kappa, half = 2.0, 6.0
    # every number of leaves has the same evidence at beta = 1
    log_norm = np.log(2 * half * P) - np.log(np.sqrt(2 * np.pi) * P * i0(kappa))

    def log_like(self, x, groups):
        (leaf, other), (g_leaf, g_other) = x, groups
        out = np.zeros(int(g_other.max()) + 1)
        np.add.at(out, g_leaf,
                  self.log_norm - 0.5 * leaf[:, 0] ** 2 + self.kappa * np.cos(leaf[:, 1]))
        np.add.at(out, g_other, -0.5 * ((other[:, 0] - 2.0) / 0.5) ** 2)
        return out

    def leaf_fractions(self, beta):
        evidence = np.exp(beta * self.log_norm) * np.sqrt(2 * np.pi / beta) * P * i0(beta * self.kappa)
        fractions = (evidence / (2 * self.half * P)) ** np.arange(1, self.nleaves_max + 1)
        return fractions / fractions.sum()

    def largest_deviation(self, move, seed=1, steps=20):
        """Largest difference from the exact answer, in standard errors."""
        rng = np.random.RandomState(seed)
        shape = (len(self.betas), self.nwalkers, self.nleaves_max)
        leaf, other = np.zeros(shape + (2,)), np.zeros(shape[:2] + (1, 1))
        inds = np.zeros(shape, dtype=bool)
        for t, beta in enumerate(self.betas):
            leaf[t, ..., 0] = rng.standard_normal(shape[1:]) / np.sqrt(beta)
            leaf[t, ..., 1] = rng.vonmises(0.0, beta * self.kappa, shape[1:]) % P
            other[t] = 2.0 + 0.5 / np.sqrt(beta) * rng.standard_normal(other.shape[1:])
            n = rng.choice(self.nleaves_max, size=self.nwalkers, p=self.leaf_fractions(beta)) + 1
            # any of the slots may be in use
            inds[t] = rng.uniform(size=shape[1:]).argsort(axis=-1) < n[:, None]

        # a group from somewhere else: 30 leaves at beta = 1, two leaves of walker 0 at beta = 0.5
        group = np.stack([rng.uniform(-3, 3, shape), rng.uniform(0, P, shape)], axis=-1)
        in_group = np.zeros(shape, dtype=bool)
        in_group[0, :10] = in_group[1, 0, :2] = True
        move.setup_friends(State(
            {"leaf": group, "other": rng.uniform(1, 3, other.shape)},
            inds={"leaf": in_group, "other": np.ones(other.shape[:3], dtype=bool)},
        ).branches)
        move.iter, move.freeze_after = 1, 0

        np.random.seed(seed)
        sampler = EnsembleSampler(
            self.nwalkers, {"leaf": 2, "other": 1}, self.log_like,
            {"leaf": ProbDistContainer({0: UniformDistribution(-self.half, self.half),
                                        1: UniformDistribution(0, P)}),
             "other": ProbDistContainer({0: UniformDistribution(-6, 10)})},
            branch_names=["leaf", "other"], nleaves_max={"leaf": self.nleaves_max, "other": 1},
            nleaves_min={"leaf": 1, "other": 1}, moves=move, rj_moves="separate_branches",
            tempering_kwargs=dict(betas=self.betas, adaptive=False), vectorize=True,
            periodic={"leaf": {1: P}}, provide_groups=True,
        )
        state = sampler.run_mcmc(State({"leaf": leaf, "other": other}, inds={
            "leaf": inds, "other": np.ones(other.shape[:3], dtype=bool)}), steps, progress=False)

        deviations = []

        def compare(values, mean, var):
            deviations.append((values.mean() - mean) / np.sqrt(var / len(values)))

        for t, beta in enumerate(self.betas):
            now = state.branches["leaf"]
            x, angle = now.coords[t][now.inds[t]].T
            compare(x, 0.0, 1 / beta)
            compare(x**2, 1 / beta, 2 / beta**2)
            c1, c2 = (iv(n, beta * self.kappa) / i0(beta * self.kappa) for n in (1, 2))
            compare(np.cos(angle), c1, 0.5 * (1 + c2) - c1**2)
            compare(np.sin(angle), 0.0, 0.5 * (1 - c2))
            for n, p in enumerate(self.leaf_fractions(beta), start=1):
                compare(now.inds[t].sum(axis=-1) == n, p, p * (1 - p))
            y = (state.branches["other"].coords[t].ravel() - 2.0) * np.sqrt(beta) / 0.5
            compare(y, 0.0, 1.0)
            compare(y**2, 1.0, 2.0)
        self.assertGreater(np.mean(move.accepted[0] / move.num_proposals), 0.02)
        return np.abs(deviations).max()

    setups = {
        "all at once": None,
        "one branch at a time": ["leaf", "other"],
        "one leaf at a time": leaf_masks(3, 2) + ["other"],
        "one parameter at a time": [("leaf", np.tile(m, (3, 1))) for m in np.eye(2, dtype=bool)],
    }

    def test_stays_exact(self):
        scales = [{"leaf": {0: 0.7}}, {"leaf": {1: 0.5}, "other": {0: 0.3}},
                  {"leaf": {0: 0.7, 1: 0.7}}, {"leaf": {0: 0.7, 1: 0.7}}]
        for (name, setup), scale in zip(self.setups.items(), scales):
            with self.subTest(gibbs=name, scales=scale):
                move = NearestGroupStretchMove(scale, gibbs_sampling_setup=setup)
                self.assertLess(self.largest_deviation(move), 4.5)

    def test_a_rule_of_your_own(self):
        for name in ("all at once", "one branch at a time"):
            with self.subTest(gibbs=name):
                move = OwnRule({}, gibbs_sampling_setup=self.setups[name])
                self.assertLess(self.largest_deviation(move), 4.5)

    def test_sees_a_missing_factor(self):
        self.assertGreater(self.largest_deviation(Mistake({"leaf": {0: 0.7, 1: 0.7}})), 12)


def run(move, log_like, coords, inds, half, steps, **kwargs):
    """A run as a user would do it; the leaves in use, and ``inds``, of the samples."""
    nwalkers, nleaves_max, ndim = coords.shape
    np.random.seed(5)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        sampler = EnsembleSampler(
            nwalkers, ndim, log_like,
            {"leaf": ProbDistContainer({i: UniformDistribution(-h, h) for i, h in enumerate(half)})},
            branch_names=["leaf"], nleaves_max={"leaf": nleaves_max}, nleaves_min={"leaf": 1},
            moves=move, vectorize=True, provide_groups=True, **kwargs,
        )
    sampler.run_mcmc(State({"leaf": coords[None]}, inds={"leaf": inds[None]}), steps,
                     burn=500, progress=False)
    return sampler.get_chain()["leaf"][:, 0], sampler.get_inds()["leaf"][:, 0]


class GaussianLeavesTest(unittest.TestCase):
    """Each leaf is a unit Gaussian in two parameters."""

    half = (8.0, 8.0)
    log_norm = np.log(16.0**2 / (2 * np.pi))  # equal evidence for every number of leaves

    def log_like(self, x, groups):
        out = np.zeros(int(groups.max()) + 1)
        np.add.at(out, groups, self.log_norm - 0.5 * np.sum(x**2, axis=-1))
        return out

    def moves(self):
        return {
            "frozen": NearestGroupStretchMove({"leaf": {0: 2.0}}, freeze_after=500),
            "updated": NearestGroupStretchMove({"leaf": {0: 2.0}}, n_iter_update=100),
        }

    def assert_gaussian(self, leaves):
        self.assertLess(np.abs(leaves.mean(axis=0)).max(), 0.05)
        self.assertLess(np.abs(leaves.var(axis=0) - 1.0).max(), 0.07)

    def test_fixed_leaves_some_unused(self):
        rng = np.random.default_rng(1)
        coords = rng.uniform(-4, 4, (32, 3, 2))
        for n_used in (1, 2):
            inds = rng.uniform(size=(32, 3)).argsort(axis=-1) < n_used
            for name, move in self.moves().items():
                with self.subTest(used=n_used, group=name):
                    chain, used = run(move, self.log_like, coords, inds, self.half, 3000)
                    self.assertTrue(np.all(used == inds))
                    self.assert_gaussian(chain[used])

    def test_births_and_deaths(self):
        rng = np.random.default_rng(1)
        coords, inds = rng.uniform(-4, 4, (32, 3, 2)), np.arange(3) < rng.integers(1, 4, (32, 1))
        for name, move in self.moves().items():
            with self.subTest(group=name):
                chain, used = run(move, self.log_like, coords, inds, self.half, 3000, rj_moves=True)
                self.assert_gaussian(chain[used])
                for n in (1, 2, 3):
                    self.assertLess(abs(np.mean(used.sum(axis=-1) == n) - 1 / 3), 0.03)


class FarApartSourcesTest(unittest.TestCase):
    """Four sources far apart in parameter 0, in any order in the leaves of each walker.

    Every source is a unit Gaussian in three parameters. Two leaves cannot be the same source.
    """

    centres = np.array([-30.0, -10.0, 10.0, 30.0])

    def log_like(self, x, groups):
        out = np.zeros(int(groups.max()) + 1)
        source = np.abs(x[:, :1] - self.centres).argmin(axis=-1)
        np.add.at(out, groups, -0.5 * (x[:, 0] - self.centres[source]) ** 2)
        np.add.at(out, groups, -0.5 * np.sum(x[:, 1:] ** 2, axis=-1))
        leaves = np.zeros((len(out), len(self.centres)))
        np.add.at(leaves, (groups, source), 1)
        return np.where(leaves.max(axis=-1) > 1, -1e300, out)

    def moved(self, move):
        """Mean squared step of the leaves in 20 calls, per parameter (2 for independent samples)."""
        rng = np.random.default_rng(1)
        order = rng.uniform(size=(32, 5)).argsort(axis=-1)
        inds = order < 4  # one leaf is not in use
        coords = rng.standard_normal((32, 5, 3))
        coords[..., 0] += np.where(inds, self.centres[np.minimum(order, 3)], 0.0)
        chain, _ = run(move, self.log_like, coords, inds, (50.0, 10.0, 10.0), 1000)
        chain = chain[:, inds]
        near = self.centres[np.abs(chain[..., :1] - self.centres).argmin(axis=-1)]
        self.assertTrue(np.all(near == near[0]))
        chain[..., 0] -= near
        return ((chain[20:] - chain[:-20]) ** 2).mean(axis=(0, 1)), chain.reshape(-1, 3)

    def test_much_faster_than_the_plain_stretch(self):
        # Both moves call the likelihood once per walker. With a friend from another source the plain
        # stretch can only take z near 1, which moves parameter 0 but hardly the others.
        nearest, samples = self.moved(NearestGroupStretchMove({"leaf": {0: 3.0}}, freeze_after=500))
        plain, _ = self.moved(StretchMove(live_dangerously=True))
        self.assertLess(np.abs(samples.var(axis=0) - 1.0).max(), 0.12)
        self.assertTrue(np.all(nearest[1:] > 20 * plain[1:]), f"{nearest} and {plain}")


class GroupTest(unittest.TestCase):
    """When the group is copied, and who can be a friend of whom."""

    def branches(self, coords, inds):
        return State({"leaf": coords}, inds={"leaf": inds}).branches

    def test_freeze_after(self):
        updates = []

        class Watched(NearestGroupStretchMove):
            def setup_friends(self, branches):
                super().setup_friends(branches)
                if self.iter not in updates:
                    updates.append(self.iter)

        rng = np.random.default_rng(1)
        move = Watched({"leaf": {0: 1.0}}, n_iter_update=10, freeze_after=25)
        gauss = GaussianLeavesTest()
        run(move, gauss.log_like, rng.standard_normal((16, 3, 2)), np.ones((16, 3), dtype=bool),
            gauss.half, 100, rj_moves=True)
        self.assertEqual(updates, [0, 10, 20])
        self.assertEqual(move.iter, 600)

    def test_friends_are_near_and_from_other_walkers_at_the_same_temperature(self):
        rng = np.random.RandomState(1)
        coords = 100.0 * np.arange(3)[None, None, :, None] + rng.uniform(-1, 1, (2, 8, 3, 2))
        coords[1] += 1000.0  # the second temperature is somewhere else
        inds = rng.uniform(size=coords.shape[:3]) < 0.7
        coords[~inds] += 0.1  # an unused leaf must never be a friend
        move = NearestGroupStretchMove({"leaf": {0: 5.0}})
        move.setup_friends(self.branches(coords, inds))
        for part in (10_000_000, 7):  # all at once, and in parts
            move.max_pairs = part
            move._drawn, move._random = {}, np.random.RandomState(2)
            friends = move.find_friends("leaf", coords, s_inds=inds)
            if part == 7:
                np.testing.assert_array_equal(friends, last)
            last = friends
        for t, w, k in zip(*np.nonzero(inds)):
            found = np.argwhere(np.all(coords == friends[t, w, k], axis=-1))
            self.assertEqual(len(found), 1)
            t_f, w_f, k_f = found[0]
            self.assertEqual((t_f, k_f), (t, k))
            self.assertNotEqual(w_f, w)
            self.assertTrue(inds[t_f, w_f, k_f])

    def test_sources_at_different_phases_do_not_widen_the_turns(self):
        # the spread of one source counts, not the one of all sources together
        rng = np.random.RandomState(1)
        coords = np.zeros((2, 40, 4, 2))
        coords[..., 0] = 100.0 * np.arange(4) + rng.standard_normal((2, 40, 4))
        coords[..., 1] = (np.arange(4) * P / 4 + 0.1 * rng.standard_normal((2, 40, 4))) % P
        coords[1, ..., 1] = rng.uniform(0, P, (40, 4))
        move = NearestGroupStretchMove({"leaf": {0: 5.0}}, periodic=PeriodicContainer({"leaf": {1: P}}))
        move.setup_friends(self.branches(coords, np.ones((2, 40, 4), dtype=bool)))
        narrow, wide = move.lift_widths("leaf", None)[:, 0]
        self.assertLess(abs(narrow / (move.lift_scale * 0.1) - 1.0), 0.15)
        self.assertGreater(wide, P / 2)

    def test_a_walker_without_a_possible_friend_waits(self):
        rng = np.random.RandomState(1)
        coords = rng.uniform(-1, 1, (1, 4, 2, 2))
        inds = np.array([[[True, True], [False, False], [False, False], [False, False]]])
        move = NearestGroupStretchMove({"leaf": {0: 1.0}})
        move.setup_friends(self.branches(coords, inds))
        q, factors = move.get_proposal({"leaf": coords}, rng, s_inds_all={"leaf": np.ones_like(inds)})
        self.assertEqual(factors[0, 0], -np.inf)
        self.assertTrue(np.all(np.isfinite(factors[0, 1:])))
        np.testing.assert_array_equal(q["leaf"][0, 0], coords[0, 0])

    def test_in_a_combined_move(self):
        move = NearestGroupStretchMove({"leaf": {0: 2.0}}, n_iter_update=50)
        gauss = GaussianLeavesTest()
        coords = np.random.default_rng(1).standard_normal((32, 3, 2))
        run(CombineMove([move]), gauss.log_like, coords, np.arange(3) < np.ones((32, 1)), gauss.half,
            100, rj_moves=True)
        self.assertGreater(move.acceptance_fraction.mean(), 0.2)

    def test_no_factor_for_a_branch_without_scales(self):
        # all members are equally likely from everywhere: the factor must be one, to the last bit
        rng = np.random.RandomState(1)
        coords, inds = rng.standard_normal((2, 16, 3, 2)), rng.uniform(size=(2, 16, 3)) < 0.7
        factors = []
        for move in (NearestGroupStretchMove({}), Mistake({})):
            move.setup_friends(self.branches(coords, inds))
            factors.append(move.get_proposal(
                {"leaf": coords}, np.random.RandomState(2), s_inds_all={"leaf": inds})[1])
        np.testing.assert_array_equal(*factors)

    def test_empty_places_with_nan(self):
        # a backend gives nan for them, and the temperatures have different numbers of leaves
        rng = np.random.RandomState(1)
        coords = rng.uniform(0, P, (2, 16, 3, 2))
        inds = np.arange(3) < np.array([3, 1])[:, None, None] * np.ones((1, 16, 1))
        coords[~inds] = np.nan
        move = NearestGroupStretchMove(
            {"leaf": {0: 1.0}}, periodic=PeriodicContainer({"leaf": {1: P}}))
        move.setup_friends(self.branches(coords, inds))
        q, factors = move.get_proposal({"leaf": coords}, rng, s_inds_all={"leaf": inds})
        self.assertTrue(np.all(np.isfinite(factors)))
        self.assertTrue(np.all(np.isfinite(q["leaf"][inds])))

    def test_wrong_input(self):
        with self.assertRaisesRegex(ValueError, "nfriends"):
            NearestGroupStretchMove({"leaf": {0: 1.0}}, nfriends=4)
        with self.assertRaisesRegex(ValueError, "positive"):
            NearestGroupStretchMove({"leaf": {0: 0.0}})
        move = NearestGroupStretchMove({"leaves": {0: 1.0}})
        with self.assertRaisesRegex(ValueError, "leaves"):
            move.setup_friends(self.branches(np.zeros((1, 4, 1, 1)), np.ones((1, 4, 1), dtype=bool)))
        for wrong in (3, -1, "time"):
            move = NearestGroupStretchMove({"leaf": {0: 1.0, wrong: 1.0}})
            with self.assertRaisesRegex(ValueError, f"{wrong!r}.*'leaf'.*3 parameters.*0 to 2"):
                move.setup_friends(
                    self.branches(np.zeros((1, 4, 1, 3)), np.ones((1, 4, 1), dtype=bool)))


if __name__ == "__main__":
    unittest.main()
