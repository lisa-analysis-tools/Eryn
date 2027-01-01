# -*- coding: utf-8 -*-
"""Group moves: the partner of a leaf comes from a copy of the ensemble that stands still.

:class:`~eryn.moves.RedBlueMove` takes the partner from the other walkers at their present
positions. :class:`GroupMove` takes it from the group, a copy of the leaves that is made in
:meth:`GroupMove.setup_friends` every ``n_iter_update`` calls. This works with births and deaths
(reversible jump) too. The move that is ready to use is
:class:`~eryn.moves.NearestGroupStretchMove`.
"""
import warnings
from abc import ABC
from copy import deepcopy

import numpy as np

from ..state import BranchSupplemental, State
from .move import Move

__all__ = ["GroupMove"]


class GroupMove(Move, ABC):
    """Base class of moves whose partner comes from a copy of the ensemble that stands still.

    A **leaf** is one source of the model. With births and deaths (reversible jump) the same source
    can have another leaf number in every walker. The leaf with the same number in another walker,
    which :class:`~eryn.moves.StretchMove` takes as a partner, is then often another source.

    A group move keeps a copy of the leaves, the **group**. For each leaf that moves, it picks one
    member of the group, the **friend**, and builds the proposal with it. The group is copied again
    every ``n_iter_update`` calls of :meth:`propose`, from the positions at the start of that call,
    and no more after ``freeze_after`` calls. In between it stands still. All walkers move at once
    (:class:`~eryn.moves.RedBlueMove` moves them in two halves).

    This class is abstract. To use a group move, take :class:`~eryn.moves.NearestGroupStretchMove`.
    The page :ref:`group-moves` says when and how.

    **For a class of your own**, implement :meth:`setup_friends` (make the group),
    :meth:`find_friends` (return a friend for each leaf) and ``get_proposal``. The hook
    :meth:`fix_friends` is for leaves that were born since the last copy. This is what decides whether
    the posterior is right:

    * The friend must not depend on the present position of the leaf, unless the acceptance has a
      factor for it. Lists of the nearest members that are made again at every step (in
      :meth:`setup`) break this rule, and the posterior comes out biased, usually too wide.
    * A list of friends for each leaf, made only in :meth:`setup_friends`, is exact for a fixed number
      of leaves as long as the group stands still.
    * **With births and deaths such lists leave a bias, which** ``freeze_after`` **does not remove.** A new
      leaf gets its list by where it was born, but its death does not depend on the list. The
      posterior comes out too wide, with a biased number of leaves. The bias is small when a list
      covers the whole posterior of the source. :class:`~eryn.moves.NearestGroupStretchMove` keeps no
      lists and does not have it.
    * A new copy of the group adapts the move to the present state. The bias from this is small when
      the friends of a leaf cover most of the posterior of its source (for example ``nfriends`` equal
      to the number of walkers, with one copy of the source in each walker), and grows when they are
      more local. ``freeze_after`` removes it.

    Args:
        nfriends (int, optional): Number of members of the group from which a leaf draws its friend,
            for use in the subclass. ``None``: the number of walkers, set at the first call of
            :meth:`propose`. Default ``None``.
        n_iter_update (int, optional): Number of calls of :meth:`propose` between two copies of the
            group. Default ``100``.
        freeze_after (int, optional): Number of calls after which the group is not copied any more.
            Take the length of the burn-in, or less, but let the sampler find the sources first. The
            calls are those of this move, burn-in included. They are counted from zero in every new
            move object, also when a stored run is continued: use ``0`` there, which copies the group
            once, at the first call. Default ``None``: the group is copied for the whole run.
        live_dangerously (bool, optional): If ``True``, allow ``n_iter_update <= 1``.
            Default ``False``.
        **kwargs: Forwarded to :class:`~eryn.moves.Move`.

    Raises:
        ValueError: ``n_iter_update <= 1`` without ``live_dangerously``.

    Attributes:
        nfriends (int): See ``nfriends``.
        n_iter_update (int): See ``n_iter_update``.
        freeze_after (int or None): See ``freeze_after``.
        iter (int): Number of :meth:`propose` calls so far.
        current_model (:class:`eryn.model.Model`): Model of the current call (set before
            ``get_proposal``, for subclasses).
        current_state (:class:`eryn.state.State`): State of the current call.

    Note:
        **Independent samplers:** with ``nsamplers > 1`` the arrays this move sees are
        FOLDED (leading axis ``nsamplers * ntemps_per_sampler``); friends must only be drawn
        from rows of the same sampler. See :meth:`find_friends`.
    """

    def __init__(
        self,
        nfriends=None,
        n_iter_update=100,
        freeze_after=None,
        live_dangerously=False,
        **kwargs
    ):

        Move.__init__(self, **kwargs)
        self.nfriends = None if nfriends is None else int(nfriends)
        self.n_iter_update = n_iter_update
        self.freeze_after = None if freeze_after is None else int(freeze_after)

        if self.n_iter_update <= 1 and not live_dangerously:
            raise ValueError("n_iter_update must be greather than or equal to 2.")

        self.iter = 0

    @property
    def update_friends_now(self):
        """``True`` if the group is copied at the current call."""
        if self.iter == 0:
            return True
        if self.freeze_after is not None and self.iter > self.freeze_after:
            return False
        return self.iter % self.n_iter_update == 0

    def find_friends(self, name, s, s_inds=None, branch_supps=None):
        """Return a friend for every leaf that moves (implemented by subclasses).

        **Independent-samplers contract:** when the sampler runs with
        ``nsamplers > 1``, the arrays received here are FOLDED — axis 0 has size
        ``nsamplers * ntemps_per_sampler`` and row ``r`` belongs to independent
        sampler ``r // ntemps_per_sampler`` (see ``self.sampler_id_rows``,
        ``self.nsamplers``, ``self.ntemps_per_sampler``). Friends for a walker
        MUST be drawn only from rows belonging to the same sampler; anything
        else silently correlates the supposedly independent ensembles.
        Selecting friends row-by-row (per axis-0 row) is automatically safe;
        the hazard is pooling coordinates across rows (e.g. a global friends
        catalog built from all temperatures).

        Args:
            name (str): Branch name of the coordinates.
            s (xp.ndarray): Coordinates of the points to move, shape
                ``(ntemps, nwalkers, nleaves_max, ndim)``.
            s_inds (xp.ndarray, optional): Boolean ``inds`` of those points, shape
                ``(ntemps, nwalkers, nleaves_max)``. Default ``None``.
            branch_supps (dict, optional): ``{branch_name: BranchSupplemental}`` (a deep
                copy of the state's); the natural place to carry per-leaf bookkeeping for
                the friend lookup. Default ``None``.

        Returns:
            xp.ndarray: The friends, same shape as ``s``.

        Raises:
            NotImplementedError: Always, in this base class.
        """
        raise NotImplementedError

    def choose_c_vals(self, name, s, s_inds=None, branch_supps=None):
        """Return the friends; calls :meth:`find_friends`.

        Overrides :meth:`~eryn.moves.StretchMove.choose_c_vals` (different signature) so
        :meth:`~eryn.moves.GroupStretchMove.get_proposal` takes the partners from the group.
        """
        return self.find_friends(name, s, s_inds=s_inds, branch_supps=branch_supps)

    def setup(self, branches):
        """Hook run at the start of every :meth:`propose` (no-op here).

        Args:
            branches (dict): The state's ``{branch_name: Branch}``.
        """
        pass

    def setup_friends(self, branches):
        """Make the group, a copy of the leaves (implemented by subclasses).

        Called by :meth:`propose` on the first call and every ``n_iter_update`` calls, with
        the branches as they were at the start of the call.

        **Independent-samplers contract:** with ``nsamplers > 1`` the branch
        arrays are folded (axis 0 = ``nsamplers * ntemps_per_sampler``) and the
        group made here must be kept separate per sampler
        (use ``branch.coords_grouped`` / ``self.sampler_id_rows``). See
        :func:`find_friends` for the full contract.

        Args:
            branches (dict): ``{branch_name: Branch}`` of the sampler state.

        Raises:
            NotImplementedError: Always, in this base class.
        """
        raise NotImplementedError

    def fix_friends(self, branches):
        """Optional hook for the friends of leaves that were born since the last copy (no-op here).

        Called by :meth:`propose` on every call that does not copy the group. See the class
        docstring for the bias that this can leave.

        Args:
            branches (dict): ``{branch_name: Branch}`` of the sampler state.
        """
        return

    @classmethod
    def get_proposal(self, s_all, random, gibbs_ndim=None, s_inds_all=None, **kwargs):
        """Generate proposal coordinates for all walkers (implemented by subclasses).

        Args:
            s_all (dict): ``{branch_name: coords}``, shape
                ``(ntemps, nwalkers, nleaves_max, ndim)``.
            random (object): Sampler random state (``model.random``).
            gibbs_ndim (int, optional): Number of parameters actually moved in this Gibbs
                split; :meth:`propose` passes a scalar. Default ``None``.
            s_inds_all (dict, optional): ``{branch_name: inds}`` of the leaves taking part,
                shape ``(ntemps, nwalkers, nleaves_max)``. Default ``None``.
            **kwargs: Extra inputs; :meth:`propose` passes ``branch_supps``.

        Returns:
            tuple[dict, np.ndarray]: ``(q, factors)``: proposed coordinates with the shapes
            of ``s_all`` and log proposal factors of shape ``(ntemps, nwalkers)``.

        Raises:
            NotImplementedError: Always, in this base class.
        """

        raise NotImplementedError("The proposal must be implemented by " "subclasses")

    def propose(self, model, state):
        """Propose a step for all walkers with friends from the group, once per Gibbs split.

        Copies the group with :meth:`setup_friends` on the first call and every
        ``n_iter_update`` calls (calling :meth:`fix_friends` on the others). For each Gibbs
        split: deep-copy the supplementals, propose with ``get_proposal`` (passing the
        split's ``inds`` and the copied ``branch_supps``), restore parameters outside the
        split, score with ``model.compute_log_prior_fn`` / ``model.compute_log_like_fn``
        (which may adjust the copied supplementals in place), accept per walker with
        ``factors + logP_new - logP_old > log(U)`` and merge. Ends with
        :meth:`~eryn.moves.tempering.TemperatureControl.temper_comps` when a
        ``temperature_control`` is set.

        Args:
            model (:class:`eryn.model.Model`): Sampler callables and ``random``.
            state (:class:`eryn.state.State`): Current state; updated in place.

        Returns:
            tuple[:class:`eryn.state.State`, np.ndarray]: ``(state, accepted)``;
            ``accepted`` is the boolean ``(ntemps, nwalkers)`` result of the LAST Gibbs split
            (all splits are added to :attr:`accepted`).
        """

        # Check that the dimensions are compatible.
        ndim_total = 0
        for branch in state.branches.values():
            ntemps, nwalkers, nleaves_, ndim_ = branch.shape
            ndim_total += ndim_ * nleaves_

        if self.nfriends is None:
            self.nfriends = nwalkers

        # Run any move-specific setup.
        self.setup(state.branches)

        update_friends = self.update_friends_now

        if update_friends:
            self.setup_friends(state.branches)

        if self.iter != 0 and update_friends:
            # store old values to maintain detailed balance when updating
            old_branches = deepcopy(state.branches)

        # fix any friends that may have come through rj
        if not update_friends:
            self.fix_friends(state.branches)

        # Split the ensemble in half and iterate over these two halves.
        accepted = np.zeros((ntemps, nwalkers), dtype=bool)

        all_branch_names = list(state.branches.keys())

        # get gibbs sampling information
        for branch_names_run, inds_run in self.gibbs_sampling_setup_iterator(
            all_branch_names
        ):

            if not np.all(
                np.asarray(list(state.branches_supplemental.values())) == None
            ):
                new_branch_supps = deepcopy(state.branches_supplemental)
            else:
                new_branch_supps = None

            if state.supplemental is not None:
                new_supps = deepcopy(state.supplemental)
            else:
                new_supps = None

            # setup proposals based on Gibbs sampling
            (
                coords_going_for_proposal,
                inds_going_for_proposal,
                at_least_one_proposal,
            ) = self.setup_proposals(
                branch_names_run, inds_run, state.branches_coords, state.branches_inds
            )

            if not at_least_one_proposal:
                continue

            # need to trick stretch proposal into using the dimenionality associated
            # with Gibbs sampling if it is being used
            # only the active leaves count, shape (ntemps, nwalkers)
            gibbs_ndim = self.get_gibbs_ndim(
                branch_names_run,
                inds_run,
                inds_going_for_proposal,
                {brn: state.branches[brn].shape[-1] for brn in branch_names_run},
            )

            self.current_model = model
            self.current_state = state
            # Get the move-specific proposal.
            q, factors = self.get_proposal(
                coords_going_for_proposal,
                model.random,
                gibbs_ndim=gibbs_ndim,
                s_inds_all=inds_going_for_proposal,
                branch_supps=new_branch_supps,
            )

            # account for gibbs sampling
            self.cleanup_proposals_gibbs(
                branch_names_run, inds_run, q, state.branches_coords
            )

            # order everything properly
            q, _, new_branch_supps = self.ensure_ordering(
                list(state.branches.keys()), q, state.branches_inds, new_branch_supps
            )

            # Compute prior of the proposed position
            # new_inds_prior is adjusted if product-space is used
            logp = model.compute_log_prior_fn(q, inds=state.branches_inds)

            self.fix_logp_gibbs(branch_names_run, inds_run, logp, state.branches_inds)

            # Can adjust supplementals in place
            logl, new_blobs = model.compute_log_like_fn(
                q,
                inds=state.branches_inds,
                logp=logp,
                supps=new_supps,
                branch_supps=new_branch_supps,
            )

            # get log posterior
            logP = self.compute_log_posterior(logl, logp)

            # get previous information
            prev_logl = state.log_like

            prev_logp = state.log_prior

            # takes care of tempering
            prev_logP = self.compute_log_posterior(prev_logl, prev_logp)

            # difference
            lnpdiff = factors + logP - prev_logP

            # draw against acceptance fraction
            accepted = lnpdiff > np.log(model.random.rand(ntemps, nwalkers))

            # Update the parameters
            new_state = State(
                q,
                log_like=logl,
                log_prior=logp,
                blobs=new_blobs,
                inds=state.branches_inds,
                supplemental=new_supps,
                branch_supplemental=new_branch_supps,
            )
            state = self.update(state, new_state, accepted)

            # add to move-specific accepted information
            self.accepted += accepted
            self.num_proposals += 1

        if self.temperature_control is not None:
            state = self.temperature_control.temper_comps(state)

        if self.iter != 0 and update_friends:
            # use old values to maintain detailed balance when updating nfriends
            self.setup_friends(old_branches)

        self.iter += 1
        return state, accepted
