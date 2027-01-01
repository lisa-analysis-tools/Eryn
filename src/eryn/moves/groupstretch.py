# -*- coding: utf-8 -*-
"""Stretch moves whose partner comes from a copy of the ensemble that stands still.

:class:`NearestGroupStretchMove` is ready to use. :class:`GroupStretchMove` is the base class for a
rule of your own.
"""
try:
    import cupy as xp
except (ModuleNotFoundError, ImportError):
    pass

import numpy as np

from .group import GroupMove
from .stretch import StretchMove

__all__ = ["GroupStretchMove", "NearestGroupStretchMove"]


class GroupStretchMove(GroupMove, StretchMove):
    """Base class of stretch moves whose partner comes from a copy of the ensemble that stands still.

    Like :class:`~eryn.moves.StretchMove`, it proposes ``y = c + z (x - c)`` for a leaf ``x`` (one source
    of the model) and a random number ``z``. But ``c`` is not the same leaf of another walker. It is a
    **friend**: a member of the **group**, which is a copy of the leaves that is made again only every
    ``n_iter_update`` calls. So it can be used with births and deaths (reversible jump), where the
    same source can have another leaf number in every walker. All walkers move at once.

    This class does not say how the friend is chosen. To use the move, take
    :class:`NearestGroupStretchMove`; the page :ref:`group-moves` says when and how. For a rule of your
    own, write a subclass with :meth:`~eryn.moves.GroupMove.setup_friends`, which makes the group, and
    :meth:`~eryn.moves.GroupMove.find_friends`, which returns a friend for each leaf.

    The acceptance has the factor :math:`z^{d-1}`, where ``d`` is the number of parameters that move.
    This is the whole factor only if the friend of a leaf does not depend on the present position of
    the leaf. Read in :class:`GroupMove` which rules keep the posterior right. If all you want is
    another probability for the friends, it is easier and safer to override
    :meth:`NearestGroupStretchMove.friend_log_prob`, where the class works out the missing factor.

    Periodic parameters use the randomized lift of :class:`~eryn.moves.StretchMove`, which keeps
    detailed balance across the boundary.

    Args:
        lift_scale (float, optional): For periodic parameters: width of the lift weights, in units
            of the circular standard deviation of the complement. Default ``2.0``.
        lift_kmax (int, optional): For periodic parameters: most extra turns a lift may take.
            Default ``2``.
        **kwargs: Passed whole to BOTH the :class:`~eryn.moves.GroupMove` constructor
            (``nfriends``, ``n_iter_update``, ``freeze_after``, ``live_dangerously``) and the
            :class:`~eryn.moves.StretchMove` constructor (``a``, ``return_gpu``,
            ``random_seed``, plus the :class:`~eryn.moves.RedBlueMove` keywords); each
            ignores what it does not use, and both reach :class:`~eryn.moves.Move`
            (so ``Move.__init__`` runs twice).

    Example:
        .. code-block:: python

            import numpy as np
            from eryn.moves import GroupStretchMove

            class RandomFriends(GroupStretchMove):
                def setup_friends(self, branches):
                    # the group: a copy of all positions
                    self.friends = {n: b.coords.copy() for n, b in branches.items()}

                def find_friends(self, name, s, s_inds=None, branch_supps=None):
                    ntemps, nwalkers = s.shape[:2]
                    pick = np.random.randint(nwalkers, size=(ntemps, nwalkers))
                    return np.take_along_axis(
                        self.friends[name], pick[:, :, None, None], axis=1
                    )

            move = RandomFriends(nfriends=16, n_iter_update=10, a=2.0)
    """

    def __init__(self, **kwargs):
        GroupMove.__init__(self, **kwargs)
        StretchMove.__init__(self, **kwargs)

    def get_proposal(
        self,
        s_all,
        random,
        gibbs_ndim=None,
        s_inds_all=None,
        branch_supps=None,
        **kwargs
    ):
        """Generate a group-stretch proposal for all walkers.

        For each branch, the friends come from :meth:`choose_c_vals` (that is,
        :meth:`~eryn.moves.GroupMove.find_friends`) and the new points from
        :meth:`~eryn.moves.StretchMove.get_new_points`, so every branch of a walker shares
        one stretch factor ``z``.

        Args:
            s_all (dict): ``{branch_name: coords}``, shape
                ``(ntemps, nwalkers, nleaves_max, ndim)``.
            random (object): Host random state (``model.random``); ``xp.random`` is used
                when ``use_gpu`` is set.
            gibbs_ndim (int, optional): Number of parameters actually moved; when given the
                factors are rescaled to it with
                :meth:`~eryn.moves.StretchMove.adjust_factors` (scalar only). Default
                ``None``.
            s_inds_all (dict, optional): ``{branch_name: inds}`` of the leaves taking part,
                shape ``(ntemps, nwalkers, nleaves_max)``; forwarded to ``find_friends``.
                Default ``None``.
            branch_supps (dict, optional): ``{branch_name: BranchSupplemental}`` forwarded to
                ``find_friends``; the natural place to carry friend-lookup bookkeeping.
                Default ``None``.
            **kwargs: Ignored.

        Returns:
            tuple[dict, np.ndarray]: ``(newpos, factors)``: proposed coordinates with the
            shapes of ``s_all`` and log factors ``(d - 1) log z`` of shape
            ``(ntemps, nwalkers)``, with ``d = sum(nleaves_max * ndim)`` over the branches
            (or ``gibbs_ndim`` when given), plus the periodic
            lift correction.

        Raises:
            ValueError: Branches have different walker counts.
        """
        # needs to be set before we reach the end
        self.zz = None
        random_number_generator = random if not self.use_gpu else self.xp.random
        newpos = {}

        # lift widths per periodic branch, and log w(z r) - log w(r) summed by get_new_points
        self._lift = {"log_ratio": 0.0}

        # iterate over branches
        for i, name in enumerate(s_all):
            # get points to move
            s = self.xp.asarray(s_all[name])

            Ns = s.shape[1]

            if s_inds_all is not None:
                s_inds = self.xp.asarray(s_inds_all[name])
            else:
                s_inds = None

            ntemps, nwalkers, nleaves_max, ndim_here = s.shape

            # gets rid of any values of exactly zero
            ndim_temp = nleaves_max * ndim_here

            # need to properly handle ndim
            if i == 0:
                ndim = ndim_temp
                Ns_check = Ns

            else:
                ndim += ndim_temp
                if Ns_check != Ns:
                    raise ValueError("Different number of walkers across models.")

            Ns = nwalkers

            # get actual compliment values
            c_temp = self.xp.asarray(
                self.choose_c_vals(
                    name, s, s_inds=s_inds, branch_supps=branch_supps
                )
            )

            if (
                self.periodic is not None
                and name in self.periodic.periods
                and len(self.periodic.periods[name]) > 0
            ):
                c_eval = c_temp
                if s_inds is not None:
                    c_eval = self.xp.where(s_inds[:, :, :, None], c_temp, self.xp.nan)
                self._lift[name] = self.lift_widths(name, c_eval)

            # use stretch to get new proposals
            newpos[name] = self.get_new_points(
                name, s, c_temp, Ns, s.shape, i, random_number_generator, s_inds=s_inds
            )

        # proper factors
        factors = (ndim - 1.0) * self.xp.log(self.zz)
        if self.use_gpu and not self.return_gpu:
            factors = factors.get()

        if gibbs_ndim is not None:
            # adjust factors in place
            self.adjust_factors(factors, ndim, gibbs_ndim)

        # the lift weights' ratio (after adjust_factors, which assumes (ndim - 1) log z)
        lift_log_ratio = self._lift["log_ratio"]
        self._lift = None
        self._last_log_norm = None
        if self.use_gpu and not self.return_gpu and hasattr(lift_log_ratio, "get"):
            lift_log_ratio = lift_log_ratio.get()

        return newpos, factors + lift_log_ratio


class NearestGroupStretchMove(GroupStretchMove):
    r"""Stretch move for an unknown number of sources: each leaf jumps along the line to a near friend.

    A **leaf** is one source of the model. With births and deaths (reversible jump) the same source
    can have another leaf number in every walker, and the partner that
    :class:`~eryn.moves.StretchMove` takes is then often another source. This move keeps a copy of all
    leaves in use, the **group**, which stands still. At every step each leaf ``x`` draws one member
    ``c`` of the group, its **friend**, and the new point is ``y = c + z (x - c)``. You name for each branch
    the parameters that tell its sources apart, with a scale ``s`` for each. Near members are drawn
    more often, with the probability

    .. math::

        w(c | x) \propto \exp\left(-\frac{1}{2} \sum_i \left(\frac{x_i - c_i}{s_i}\right)^2\right),

    divided by the sum over the group. Friends are at the same temperature as the leaf, and come from
    other walkers. An angle that is ``periodic`` in the sampler is compared around the circle. The move
    does not change the number of sources: that is done by births and deaths.

    The page :ref:`group-moves` has a program to copy, and the tutorial :doc:`/Group_stretch_tutorial`
    explains the move step by step.

    **The scales** decide how fast the move is, not whether it is right. Take three times the width of
    the posterior of one source, if that is well below the distance between two sources. In between,
    the speed hardly changes. With a scale as large as the distance, friends come from other sources
    and most steps are refused. With a scale much smaller than the width, the steps are short. The
    acceptance does not show this: look at how far the chains travel.

    **The result is right** (detailed balance holds) as long as the group stands still, also with
    births, deaths and temperature swaps. The acceptance is multiplied by ``w(c | y) / w(c | x)`` for
    every leaf that moves, because the same friend is drawn from ``y`` with another probability. While
    the group is still copied every ``n_iter_update`` calls, the sampler is adaptive, which can leave a
    bias. In a test with 8 walkers and a copy every 10 calls it was too small to be seen, below 1 % of
    the width of the posterior. ``freeze_after`` removes it.

    **When to take another move:** when the posteriors of the sources overlap in every parameter; for
    a source that only a few walkers have, because its friends span only a few directions (add a
    second move, for example :class:`~eryn.moves.GaussianMove`); and with thousands of leaves,
    because each one is compared with the whole group, so that the time grows as the square of the
    number of leaves in use at one temperature. A walker with a leaf that has no possible friend,
    because no other walker had a leaf when the group was copied, waits for the next copy.

    Args:
        scales (dict): ``{branch_name: {parameter index: scale}}``. In a branch that is not named, all
            members of the group are drawn with equal probability, which is what you want for a branch
            with one leaf.
        **kwargs: For :class:`GroupStretchMove`. The most useful ones:

            * ``freeze_after``: number of calls of this move after which the group is not copied any
              more. Take the length of the burn-in, or less. In a run that is continued the calls are
              counted from zero again: use ``0`` there, which copies the group once, at the first call.
            * ``n_iter_update``: number of calls between two copies. Default ``100``.
            * ``gibbs_sampling_setup``: for example ``["pulse", "noise"]`` to move one branch after the
              other. With many leaves, move them one after the other too (see the tutorial).

            There is no ``nfriends``, the scales take its place.

    Raises:
        ValueError: A scale is not positive, ``nfriends`` is given, or ``scales`` has a branch or a
            parameter that does not exist (seen at the first call).

    Example:
        .. code-block:: python

            from eryn.ensemble import EnsembleSampler
            from eryn.moves import NearestGroupStretchMove

            # sources that differ in parameter 1 (their time), each known to about 0.02
            move = NearestGroupStretchMove({"pulse": {1: 0.06}}, freeze_after=burn)
            sampler = EnsembleSampler(
                nwalkers, {"pulse": 3}, log_like, priors, branch_names=["pulse"],
                nleaves_max={"pulse": 8}, nleaves_min={"pulse": 1}, moves=move, rj_moves=True,
            )
            sampler.run_mcmc(state, nsteps, burn=burn)
    """

    # most pairs of a leaf and a possible friend that are compared at once (memory)
    max_pairs = 2_000_000

    def __init__(self, scales, **kwargs):
        if "nfriends" in kwargs:
            raise ValueError("The friends are chosen with the scales, not with nfriends.")
        self.scales = {name: dict(values) for name, values in scales.items()}
        if not all(s > 0 for values in self.scales.values() for s in values.values()):
            raise ValueError("Every scale must be positive.")
        GroupStretchMove.__init__(self, **kwargs)

    def setup_friends(self, branches):
        """Make the group: copy the leaves in use, for each temperature.

        ``self.friends[name]`` is then ``(coords, owner)``: the members, shape ``(ntemps, members,
        ndim)``, and the walker that each one came from, or -1 for an empty place.

        Args:
            branches (dict): ``{branch_name: Branch}`` of the sampler state.
        """
        xp = self.xp
        unknown = set(self.scales) - set(branches)
        if unknown:
            raise ValueError(f"scales has branches that do not exist: {sorted(unknown)}")

        self.friends, self.alone, self._widths = {}, {}, {}
        for name, branch in branches.items():
            ntemps, nwalkers, nleaves_max, ndim = branch.shape
            for ind in self.scales.get(name, {}):
                if ind not in range(ndim):
                    raise ValueError(
                        f"scales has the parameter {ind!r} for the branch {name!r}, whose leaves have "
                        f"{ndim} parameters, with the indices 0 to {ndim - 1}."
                    )
            inds = xp.asarray(branch.inds)
            owner = xp.where(inds, xp.arange(nwalkers)[None, :, None], -1).reshape(ntemps, -1)
            # leaves in use first, to drop the rest
            order = xp.argsort(-owner, axis=1)[:, : max(int((owner >= 0).sum(axis=1).max()), 1)]
            # empty places hold nan in a run that is continued from a file, and nan would spread
            coords = xp.where(inds[..., None], xp.asarray(branch.coords), 0.0).reshape(ntemps, -1, ndim)
            self.friends[name] = (
                xp.take_along_axis(coords, order[:, :, None], axis=1),
                xp.take_along_axis(owner, order, axis=1),
            )
            # walkers for which no other walker has a leaf
            nleaves = inds.sum(axis=-1)
            self.alone[name] = nleaves.sum(axis=1, keepdims=True) == nleaves

    def friend_log_prob(self, name, x, temp, walker):
        """Log probability of each member of the group to be drawn as the friend of a leaf.

        Override this method for a rule of your own. The move draws with these probabilities and puts
        their ratio into the acceptance, so the posterior stays right if they add up to 1 for each
        point, depend only on the arguments and on the group, and are ``-inf`` for empty places and for
        leaves of the same walker.

        Args:
            name (str): Branch name.
            x (xp.ndarray): Positions of the leaves, shape ``(n, ndim)``.
            temp (xp.ndarray): Their temperature rows, shape ``(n,)``.
            walker (xp.ndarray): Their walkers, shape ``(n,)``.

        Returns:
            xp.ndarray: ``log w``, shape ``(n, members)``.
        """
        xp = self.xp
        coords, owner = self.friends[name]
        owner = owner[temp]
        log_w = xp.where((owner >= 0) & (owner != walker[:, None]), 0.0, -xp.inf)
        periods = {}
        if self.periodic is not None and name in self.periodic.periods:
            periods = dict(zip(self.periodic.inds_periodic[name], self.periodic.periods[name]))
        for ind, scale in self.scales.get(name, {}).items():
            diff = x[:, ind, None] - coords[:, :, ind][temp]
            if ind in periods:
                diff = (diff + periods[ind] / 2.0) % periods[ind] - periods[ind] / 2.0
            log_w -= 0.5 * (diff / scale) ** 2
        top = log_w.max(axis=1, keepdims=True)
        return log_w - top - xp.log(xp.exp(log_w - top).sum(axis=1, keepdims=True))

    def lift_widths(self, name, c):
        """Widths for the turns of the periodic parameters, from the group alone.

        :class:`StretchMove` takes the spread of all partners together. With sources at different
        phases that is nearly the whole period, and most proposals would go round the circle. Here
        it is the spread of the friends of one leaf, averaged over the leaves of the group.

        Args:
            name (str): Branch name.
            c (xp.ndarray): Not used. The widths change only when the group is copied.

        Returns:
            xp.ndarray: Widths, shape ``(ntemps, number of periodic parameters)``.
        """
        if name not in self._widths:
            xp = self.xp
            coords, owner = self.friends[name]
            inds, period = self._get_periodic_info(name)
            used = (owner >= 0) & ~xp.take_along_axis(self.alone[name], owner, axis=1)
            temp, _ = xp.nonzero(used)
            turn = xp.exp(2j * np.pi * coords[:, :, inds] / period)
            sigma = xp.zeros(used.shape + (len(inds),))
            per_leaf = xp.zeros((len(temp), len(inds)))
            for part in self._in_parts(name, len(temp)):
                log_prob = self.friend_log_prob(
                    name, coords[used][part], temp[part], owner[used][part]
                )
                rbar = xp.abs((xp.exp(log_prob)[:, :, None] * turn[temp[part]]).sum(axis=1))
                per_leaf[part] = xp.sqrt(-2.0 * xp.log(xp.clip(rbar, 1e-12, 1.0)))
            sigma[used] = per_leaf * period / (2.0 * np.pi)
            sigma = sigma.sum(axis=1) / xp.maximum(used.sum(axis=1), 1)[:, None]
            self._widths[name] = xp.clip(self.lift_scale * sigma, 1e-3 * period, 2.0 * period)
        return self._widths[name]

    def _in_parts(self, name, n):
        """Slices of ``n`` points that keep the comparison with the group below ``max_pairs``."""
        step = max(self.max_pairs // self.friends[name][1].shape[1], 1)
        return [slice(start, start + step) for start in range(0, n, step)]

    def find_friends(self, name, s, s_inds=None, branch_supps=None):
        """Draw a friend for every leaf that moves, and keep the probabilities of the draws.

        Args:
            name (str): Branch name.
            s (xp.ndarray): Points to move, shape ``(ntemps, nwalkers, nleaves_max, ndim)``.
            s_inds (xp.ndarray, optional): Leaves that move, shape
                ``(ntemps, nwalkers, nleaves_max)``. Default ``None``: all.
            branch_supps (dict, optional): Not used.

        Returns:
            xp.ndarray: Friends, same shape as ``s``. A leaf that does not move is its own friend.
        """
        xp = self.xp
        if s_inds is None:
            s_inds = xp.ones(s.shape[:-1], dtype=bool)
        moves = s_inds & ~self.alone[name][:, :, None]
        temp, walker, _ = xp.nonzero(moves)
        x = s[moves]
        u = 1.0 - self._random.rand(len(x))  # in (0, 1]
        pick = xp.zeros(len(x), dtype=int)
        log_w = xp.zeros(len(x))
        for part in self._in_parts(name, len(x)):
            log_prob = self.friend_log_prob(name, x[part], temp[part], walker[part])
            cdf = xp.cumsum(xp.exp(log_prob), axis=1)
            pick[part] = (cdf < u[part, None] * cdf[:, -1:]).sum(axis=1)
            log_w[part] = xp.take_along_axis(log_prob, pick[part, None], axis=1)[:, 0]

        self._drawn[name] = (s, s_inds, moves, temp, walker, pick, log_w)
        friends = s.copy()
        friends[moves] = self.friends[name][0][temp, pick]
        return friends

    def get_proposal(
        self, s_all, random, gibbs_ndim=None, s_inds_all=None, branch_supps=None, **kwargs
    ):
        """Group stretch with the factor for a friend that depends on the position.

        See :meth:`GroupStretchMove.get_proposal` for the arguments and the return value.
        """
        xp = self.xp
        self._random = xp.random if self.use_gpu else random
        self._drawn = {}
        q, factors = super().get_proposal(
            s_all,
            random,
            gibbs_ndim=gibbs_ndim,
            s_inds_all=s_inds_all,
            branch_supps=branch_supps,
            **kwargs,
        )

        log_ratio = 0.0
        for name, (s, s_inds, moves, temp, walker, pick, log_w) in self._drawn.items():
            # a walker with a leaf that has no friend stays where it is
            log_ratio = log_ratio + xp.where((s_inds & ~moves).any(axis=-1), -xp.inf, 0.0)
            y = xp.asarray(q[name])
            moved = self._inds_run.get(name)
            if moved is not None:  # Gibbs split: the other parameters keep their values
                y = xp.where(xp.asarray(moved), y, s)
            y = y[moves]
            log_w_back = xp.zeros(len(y))
            for part in self._in_parts(name, len(y)):
                log_prob = self.friend_log_prob(name, y[part], temp[part], walker[part])
                log_w_back[part] = xp.take_along_axis(log_prob, pick[part, None], axis=1)[:, 0]
            per_leaf = xp.zeros(moves.shape)
            per_leaf[moves] = log_w_back - log_w
            log_ratio = log_ratio + per_leaf.sum(axis=-1)

        self._drawn = None
        if self.use_gpu and not self.return_gpu:
            log_ratio = log_ratio.get()
        return q, factors + log_ratio
