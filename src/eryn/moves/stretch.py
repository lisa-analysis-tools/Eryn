# -*- coding: utf-8 -*-
"""Affine-invariant stretch move (Goodman & Weare 2010).

:class:`StretchMove` is the :class:`~eryn.moves.RedBlueMove` with the stretch proposal; it
is the default in-model move of :class:`~eryn.ensemble.EnsembleSampler`. Its
``choose_c_vals`` / ``get_new_points`` / ``adjust_factors`` pieces are reused by
:class:`~eryn.moves.GroupStretchMove` and by downstream moves.
"""
try:
    import cupy as cp
except (ModuleNotFoundError, ImportError):
    pass

import warnings

import numpy as np

from .red_blue import RedBlueMove

__all__ = ["StretchMove"]

# TODO: to be discussed: raise an error instead, and leave these branches to NearestGroupStretchMove?
# See "Code TODOs" in docs/source/general/todos.rst.
UNUSED_LEAVES = """

======================================================================
WARNING: StretchMove on a branch with unused leaves (reversible jump)

The move pairs leaf 1 of a walker with leaf 1 of another walker, leaf 2
with leaf 2, and so on. These can be different sources, or a leaf that
is not in use. Most proposals are then poor, and the chain mixes slowly.

Use eryn.moves.NearestGroupStretchMove. It needs the parameters that
tell your sources apart, and a scale for each, here for parameter 0:

    moves=NearestGroupStretchMove({"name of the branch": {0: 0.1}})

Check the results of this run with care.

Eryn 1.2.7 and earlier gave WRONG posteriors in this case (too wide, and
a biased number of leaves), with GroupStretchMove as well.
======================================================================
"""


class StretchMove(RedBlueMove):
    r"""Affine-invariant stretch proposal.

    A `Goodman & Weare (2010) <https://msp.org/camcos/2010/5-1/p04.xhtml>`_ "stretch move"
    with the split-ensemble parallelization of `Foreman-Mackey et al. (2013)
    <https://arxiv.org/abs/1202.3665>`_; originally implemented in ``emcee``.

    Each walker ``x`` is moved along the line through a randomly chosen complement walker
    ``c`` (drawn with replacement from the other sub-ensembles at the same temperature):

    .. math::

        y = c + z\,(x - c), \qquad g(z) \propto z^{-1/2} \text{ on } [1/a, a],

    with one ``z`` per walker shared by all branches, and log proposal factor
    ``(d - 1) log z`` where ``d`` is the number of parameters moved (``nleaves_max * ndim``
    summed over branches, rescaled to the Gibbs dimension when a Gibbs split is active).
    Differences and the result are wrapped when ``periodic`` is set.

    With births and deaths (reversible jump), or whenever a walker has unused leaves, use
    :class:`eryn.moves.NearestGroupStretchMove`: this move pairs leaves by their number, and these may
    be different sources. It warns about that once. The page :ref:`group-moves` says more.

    On a periodic parameter ``x - c`` is known only modulo the period ``P``. The move stretches a
    mathematical lift ``r = delta + k P`` of it (``delta`` the shortest difference, ``|k| <= lift_kmax``) 
    drawn with probability ``w(r)`` proportional to ``exp(-r^2 / 2 s^2)``, and multiplies the acceptance
    by ``w(z r) / w(r)``; ``s`` is ``lift_scale`` times the complements' circular standard
    deviation, per temperature and parameter. This keeps detailed balance with moves that
    pass ``c + P/2``.

    Args:
        a (float, optional): Stretch scale parameter, ``> 1``. Default ``2.0``.
        return_gpu (bool, optional): With ``use_gpu=True``, return proposals as ``cupy``
            arrays instead of copying them to the host. Default ``False``.
        random_seed (int, optional): If not ``None``, seed the global ``xp.random``
            generator. Default ``None``.
        lift_scale (float, optional): For periodic parameters: width of the lift weights, in units
            of the circular standard deviation of the complement. Default ``2.0``.
        lift_kmax (int, optional): For periodic parameters: most extra turns a lift may take.
            Default ``2``.
        **kwargs: Forwarded to :class:`~eryn.moves.RedBlueMove` (``nsplits``,
            ``randomize_split``, ``live_dangerously``) and on to
            :class:`~eryn.moves.Move` (``temperature_control``, ``periodic``,
            ``gibbs_sampling_setup``, ``use_gpu``, ...).

    Attributes:
        a (float): The stretch scale parameter.
        return_gpu (bool): Whether proposals are returned as ``cupy`` arrays.
        zz (xp.ndarray or None): Stretch factors ``z`` of the last proposal, shape
            ``(ntemps, nsub)``.

    Example:
        >>> from eryn.moves import StretchMove
        >>> move = StretchMove(a=2.0, nsplits=2)
        >>> move.a, move.nsplits
        (2.0, 2)

        Passed to the sampler as its in-model move:

        .. code-block:: python

            from eryn.ensemble import EnsembleSampler

            sampler = EnsembleSampler(nwalkers, ndim, log_like_fn, priors,
                                      moves=StretchMove(a=2.0))
    """

    # Defaults of the periodic lift, for a class that inherits the proposal without calling
    # this constructor (the galactic-binary moves of lisatools do).
    lift_scale = 2.0
    lift_kmax = 2
    _lift = None
    _last_log_norm = None
    _inds_run = {}

    def __init__(
        self,
        a=2.0,
        return_gpu=False,
        random_seed=None,
        *,
        lift_scale=2.0,
        lift_kmax=2,
        **kwargs
    ):
        # store scale factor
        self.a = a

        # periodic parameters: lift weights, and per-proposal state set in get_proposal
        self.lift_scale = lift_scale
        self.lift_kmax = int(lift_kmax)
        self._lift = None
        self._inds_run = {}
        self._last_log_norm = None

        # pass kwargs up
        RedBlueMove.__init__(self, **kwargs)


        # set the random seed of the library if desired
        if random_seed is not None:
            self.xp.random.seed(random_seed)

        self.return_gpu = return_gpu

    _warned_unused_leaves = False

    def warn_unused_leaves(self):
        """Say once that this move is a poor choice when walkers have unused leaves."""
        if not self._warned_unused_leaves:
            self._warned_unused_leaves = True
            warnings.warn(UNUSED_LEAVES, stacklevel=2)

    def adjust_factors(self, factors, ndims_old, ndims_new):
        """Rescale stretch factors ``(ndims_old - 1) log z`` to ``(ndims_new - 1) log z``.

        Used when a Gibbs split moves fewer parameters than the full coordinate block.
        ``factors`` is adjusted in place; nothing happens when the dimensions are equal.

        Args:
            factors (xp.ndarray): Stretch log factors, shape ``(ntemps, nsub)``. Modified in
                place.
            ndims_old (int): Dimension the factors were computed with.
            ndims_new (int or np.ndarray): Dimension to rescale to, a scalar or one per walker.
        """
        # adjusts in place
        if not isinstance(factors, np.ndarray):
            # factors on the GPU
            ndims_new = self.xp.asarray(ndims_new)
        if np.all(ndims_old == ndims_new):
            return
        # one parameter in total: a walker moves it (z^0 = 1) or does not move at all
        if np.all(ndims_old == 1):
            return
        logzz = factors / (ndims_old - 1.0)
        factors[:] = logzz * (ndims_new - 1.0)

    def gibbs_sampling_setup_iterator(self, all_branch_names):
        """Iterate through Gibbs splits while tracking active parameters for periodic lift ratios.

        Overrides :meth:`eryn.moves.move.Move.gibbs_sampling_setup_iterator` to record
        the active parameter mask for the current Gibbs split in ``self._inds_run``.
        This ensures that when a Gibbs proposal updates only a subset of coordinates,
        only the periodic parameters being updated contribute to the lift detailed
        balance correction factor :math:`\\sum \\log [w(z r) / w(r)]`.

        Args:
            all_branch_names (list of str): List of all branch names across the model.

        Yields:
            tuple of (list, list): A 2-tuple ``(branch_names_run, inds_run)`` where
                ``branch_names_run`` contains the names of branches active in this split,
                and ``inds_run`` contains boolean mask arrays indicating which parameters
                are updated in this split.

        """
        for branch_names_run, inds_run in super().gibbs_sampling_setup_iterator(
            all_branch_names
        ):
            self._inds_run = dict(zip(branch_names_run, inds_run))
            yield branch_names_run, inds_run

    @property
    def _turns(self):
        """The turns ``-lift_kmax ... lift_kmax``, on the array library in use."""
        turns = self.__dict__.get("_turns_cache")
        if turns is None:
            turns = self._turns_cache = self.xp.arange(-self.lift_kmax, self.lift_kmax + 1)
        return turns

    def _get_periodic_info(self, name):
        """Retrieve and cache periodic indices and periods as xp arrays for branch ``name``."""
        cache = self.__dict__.setdefault("_periodic_cache", {})
        info = cache.get(name)
        if info is None:
            inds = self.xp.asarray(self.periodic.inds_periodic[name])
            period = self.xp.asarray(self.periodic.periods[name])
            info = (inds, period)
            cache[name] = info
        return info

    def lift_widths(self, name, c):
        r"""Compute the adaptive lift scale :math:`s` from the complement ensemble.

        Calculates the circular standard deviation of the complement walkers across
        all active walkers and leaves for each periodic parameter, scaled by
        ``self.lift_scale``:

        .. math::

            \bar{R}_j = \sqrt{ \langle \cos(2\pi c_j / P_j) \rangle^2 + \langle \sin(2\pi c_j / P_j) \rangle^2 }

            \sigma_j = \frac{P_j}{2\pi} \sqrt{-2 \ln \bar{R}_j}

            s_j = \mathrm{clip}(\lambda \sigma_j, 10^{-3} P_j, 2 P_j)

        Because the complement ensemble remains fixed while the moving half proposes,
        both the forward proposal :math:`x \to y` and reverse proposal :math:`y \to x`
        share the exact same lift scale :math:`s`, satisfying detailed balance.
        ``nanmean`` is employed across walkers and leaves to safely support
        trans-dimensional models where inactive leaves contain NaNs.

        Args:
            name (str): Branch name containing periodic parameters.
            c (xp.ndarray): Complement coordinates with shape
                ``(ntemps, Nc, nleaves_max, ndim)``.

        Returns:
            xp.ndarray: Adaptive width array :math:`s` of shape ``(ntemps, nperiodic)``,
                clipped to :math:`[10^{-3} P, 2 P]`.

        """
        xp = self.xp
        inds, period = self._get_periodic_info(name)
        angle = 2.0 * np.pi * c[..., inds] / period
        rbar = xp.sqrt(
            xp.nanmean(xp.cos(angle), axis=(1, 2)) ** 2
            + xp.nanmean(xp.sin(angle), axis=(1, 2)) ** 2
        )
        rbar = xp.where(xp.isnan(rbar), 0.0, rbar)
        sigma = xp.sqrt(-2.0 * xp.log(xp.clip(rbar, 1e-12, 1.0))) * period / (2.0 * np.pi)
        return xp.clip(self.lift_scale * sigma, 1e-3 * period, 2.0 * period)

    def _lift_log_h(self, r, width):
        return -0.5 * (r / width) ** 2

    def lift_log_weight(self, r, period, width):
        r"""Compute :math:`\log w(r \mid \pi(r))` on the discrete fiber of lifts.

        Evaluates the normalized log-probability that lift :math:`r` is chosen
        among the finite candidate lifts :math:`\{\pi(r) + k P : |k| \le K\}`
        of its base projection :math:`\pi(r) = (r + P/2) \pmod P - P/2`:

        .. math::

            \log w(r \mid \pi(r)) = -\frac{r^2}{2 s^2} - \ln \sum_{k=-K}^K \exp\left( -\frac{(\pi(r) + k P)^2}{2 s^2} \right)

        Returns :math:`-\infty` for any lift where :math:`|k| = |(r - \pi(r))/P| > K`.

        Args:
            r (xp.ndarray): Lift coordinates with shape
                ``(ntemps, Ns, nleaves_max, nperiodic)``.
            period (xp.ndarray): 1-D array of period lengths for each periodic parameter,
                shape ``(nperiodic,)``.
            width (xp.ndarray): Lift scales :math:`s` broadcastable to ``r``,
                typically of shape ``(ntemps, 1, 1, nperiodic)``.

        Returns:
            xp.ndarray: Log-weights of shape ``(ntemps, Ns, nleaves_max, nperiodic)``,
                with :math:`-\infty` where :math:`|k| > \mathrm{lift\_kmax}`.

        """
        xp = self.xp
        base = (r + period / 2.0) % period - period / 2.0
        log_h = self._lift_log_h(base[..., None] + period[:, None] * self._turns, width[..., None])
        top = log_h.max(axis=-1, keepdims=True)
        log_norm = top[..., 0] + xp.log(xp.exp(log_h - top).sum(axis=-1))
        k = xp.rint((r - base) / period)
        return xp.where(
            xp.abs(k) <= self.lift_kmax, self._lift_log_h(r, width) - log_norm, -xp.inf
        )

    def draw_lift(self, delta, period, width, random_number_generator):
        r"""Draw a randomized lift :math:`r = \delta + k P` from the discrete fiber.

        For each shortest angular difference :math:`\delta \in [-P/2, P/2)`,
        evaluates candidate lifts :math:`r_k = \delta + k P` for integer turns
        :math:`|k| \le K` (``self.lift_kmax``). Computes the discrete categorical
        probability:

        .. math::

            P(k \mid \delta) = \frac{\exp(-(\delta + k P)^2 / 2s^2)}{\sum_{k'=-K}^K \exp(-(\delta + k' P)^2 / 2s^2)}

        and samples :math:`k` via inverse transform sampling on the cumulative
        distribution function (CDF).

        Also records the exact normalizer :math:`\ln Z(\delta)` on ``self._last_log_norm``
        so that the denominator :math:`\log w(r)` in the acceptance ratio can be evaluated
        in :math:`O(1)` time without recomputing the 5-D candidate tensor.

        Args:
            delta (xp.ndarray): Shortest periodic difference between walker and complement,
                wrapped to :math:`[-P/2, P/2)`, shape ``(ntemps, Ns, nleaves_max, nperiodic)``.
            period (xp.ndarray): 1-D array of period lengths, shape ``(nperiodic,)``.
            width (xp.ndarray): Lift scales :math:`s`, shape ``(ntemps, 1, 1, nperiodic)``.
            random_number_generator (object): Random state instance (NumPy or CuPy RNG).

        Returns:
            xp.ndarray: Sampled lift array :math:`r = \delta + k P` of shape
                ``(ntemps, Ns, nleaves_max, nperiodic)``.

        """
        xp = self.xp
        lifts = delta[..., None] + period[:, None] * self._turns
        log_h = self._lift_log_h(lifts, width[..., None])
        top = log_h.max(axis=-1, keepdims=True)
        exp_h = xp.exp(log_h - top)
        cdf = xp.cumsum(exp_h, axis=-1)
        u = random_number_generator.rand(*delta.shape)[..., None] * cdf[..., -1:]
        pick = xp.minimum((cdf < u).sum(axis=-1), 2 * self.lift_kmax)
        self._last_log_norm = top[..., 0] + xp.log(cdf[..., -1])
        return xp.take_along_axis(lifts, pick[..., None], axis=-1)[..., 0]

    def choose_c_vals(self, c, Nc, Ns, ntemps, random_number_generator, **kwargs):
        """Draw one complement point per moving walker, uniformly with replacement.

        The draw stays within each temperature row.

        Args:
            c (xp.ndarray): Candidate complement points, shape
                ``(ntemps, Nc, nleaves_max, ndim)``.
            Nc (int): Number of candidates per temperature (``c.shape[1]``).
            Ns (int): Number of walkers being moved (usually ``nwalkers / nsplits``).
            ntemps (int): Number of temperature rows (folded).
            random_number_generator (object): Random state with ``randint``.
            **kwargs: Ignored (for subclasses with richer signatures).

        Returns:
            xp.ndarray: Chosen complement points, shape ``(ntemps, Ns, nleaves_max, ndim)``.
        """

        rint = random_number_generator.randint(
            Nc,
            size=(
                ntemps,
                Ns,
            ),
        )
        c_temp = self.xp.take_along_axis(c, rint[:, :, None, None], axis=1)
        return c_temp

    def get_new_points(
        self, name, s, c_temp, Ns, branch_shape, branch_i, random_number_generator, s_inds=None
    ):
        r"""Compute new proposed points for walkers moving along branch ``name``.

        Computes affine stretch proposals :math:`y = c + z(s - c)` using complement
        points :math:`c`. For periodic parameters, draws randomized lifts
        :math:`r \sim w(r \mid s - c)` on the discrete fiber :math:`(s - c) + k P`
        via :meth:`draw_lift`, sets :math:`y = c + z r \pmod P`, and accumulates
        the log detailed balance correction factor :math:`\sum \log [w(z r) / w(r)]`
        into ``self._lift["log_ratio"]``. Uncorrected periodic wrapping is disallowed
        to guarantee detailed balance.

        Args:
            name (str): Branch name.
            s (xp.ndarray): Points to be moved with shape ``(ntemps, Ns, nleaves_max, ndim)``.
            c_temp (xp.ndarray): Complement points to move against, shape
                ``(ntemps, Ns, nleaves_max, ndim)``.
            Ns (int): Number of walkers proposing to move in this split.
            branch_shape (tuple): Full 4-tuple shape ``(ntemps, nwalkers, nleaves_max, ndim)``.
            branch_i (int): Index of current branch. On ``branch_i == 0``, draws
                stretch scale factors :math:`z \sim g(z)`.
            random_number_generator (object): Random state instance (NumPy or CuPy RNG).
            s_inds (xp.ndarray, optional): ``inds`` of ``s``, shape ``(ntemps, Ns, nleaves_max)``.
                Inactive leaves are not moved and add no lift weights. (default: ``None``)

        Returns:
            xp.ndarray: New proposed coordinates with shape ``(ntemps, Ns, nleaves_max, ndim)``.

        Raises:
            ValueError: If periodic parameters exist on ``name`` but ``self._lift``
                has not been initialized by :meth:`get_proposal`.

        """
        ntemps, nwalkers, nleaves_max, ndim_here = branch_shape
        if s_inds is not None:
            s_inds = self.xp.asarray(s_inds)[..., None]

        # only for the first branch do we draw for zz
        if branch_i == 0:
            self.zz = (
                (self.a - 1.0) * random_number_generator.rand(ntemps, Ns) + 1
            ) ** 2.0 / self.a

        # get proper distance

        lift = getattr(self, "_lift", None) or {}
        if (
            self.periodic is not None
            and name in self.periodic.periods
            and len(self.periodic.periods[name]) > 0
        ):
            if name not in lift:
                raise ValueError(
                    f"Periodic branch '{name}' requires lift setup in get_proposal. "
                    "Uncorrected periodic distance proposals violate detailed balance."
                )
            # periodic parameters: stretch a lift r of s - c drawn with probability w(r)
            diff = c_temp - s
            inds, period = self._get_periodic_info(name)
            width = lift[name][:, None, None, :]
            delta = (s[..., inds] - c_temp[..., inds] + period / 2.0) % period - period / 2.0
            r = self.draw_lift(delta, period, width, random_number_generator)
            diff[..., inds] = -r
            log_w_r = self._lift_log_h(r, width) - self._last_log_norm
            log_ratio = (
                self.lift_log_weight(self.zz[:, :, None, None] * r, period, width)
                - log_w_r
            )
            moved = self._inds_run.get(name)
            if moved is not None:  # Gibbs split: only the parameters it moves count
                log_ratio = self.xp.where(self.xp.asarray(moved)[:, inds], log_ratio, 0.0)
            if s_inds is not None:  # inactive leaves add no lift weights
                log_ratio = self.xp.where(s_inds, log_ratio, 0.0)
            lift["log_ratio"] = lift["log_ratio"] + log_ratio.sum(axis=(-2, -1))

        else:
            diff = c_temp - s

        temp = c_temp - (diff) * self.zz[:, :, None, None]

        # wrap periodic values
        if self.periodic is not None:
            temp = self.periodic.wrap(
                {name: temp.reshape(ntemps * nwalkers, nleaves_max, ndim_here)},
                xp=self.xp,
            )[name].reshape(ntemps, nwalkers, nleaves_max, ndim_here)

        # ! inactive leaves keep their values: no density, but they can be friends of others
        if s_inds is not None:
            temp = self.xp.where(s_inds, temp, s)

        # get from gpu or not
        if self.use_gpu and not self.return_gpu:
            temp = temp.get()
        return temp

    def get_proposal(self, s_all, c_all, random, gibbs_ndim=None, s_inds_all=None, **kwargs):
        """Generate a stretch proposal for one sub-ensemble.

        Args:
            s_all (dict): ``{branch_name: coords}`` of the walkers to move, shape
                ``(ntemps, Ns, nleaves_max, ndim)``.
            c_all (dict): ``{branch_name: list}`` of complement coordinate arrays
                ``(ntemps, Nc_j, nleaves_max, ndim)``; concatenated along the walker axis.
            random (object): Host random state (``model.random``); ``xp.random`` is used
                instead when ``use_gpu`` is set.
            gibbs_ndim (int or np.ndarray, optional): Number of parameters actually moved, a
                scalar or one value per walker, ``(ntemps, nsub)``. Default ``None``.
            s_inds_all (dict, optional): ``{branch_name: inds}`` of the walkers to move,
                boolean ``(ntemps, nsub, nleaves_max)``. Only these leaves move. Default
                ``None`` moves every leaf.
            **kwargs: Ignored.

        Returns:
            tuple[dict, np.ndarray]: ``(newpos, factors)``: proposed coordinates per branch,
            shape ``(ntemps, Ns, nleaves_max, ndim)``, and log factors
            ``(d - 1) log z``, shape ``(ntemps, Ns)``.

        Raises:
            ValueError: A ``c_all`` value is not a list, or branches have different walker
                counts.
        """

        if s_inds_all is not None and not self._warned_unused_leaves:
            if not all(bool(s_inds_all[name].all()) for name in s_all):
                self.warn_unused_leaves()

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

            if not isinstance(c_all[name], list):
                raise ValueError("c_all for each branch needs to be a list.")

            # get compliment possibilities
            c = [self.xp.asarray(c_tmp) for c_tmp in c_all[name]]

            ntemps, nwalkers, nleaves_max, ndim_here = s.shape
            c = self.xp.concatenate(c, axis=1)

            if (
                self.periodic is not None
                and name in self.periodic.periods
                and len(self.periodic.periods[name]) > 0
            ):
                self._lift[name] = self.lift_widths(name, c)

            Ns, Nc = s.shape[1], c.shape[1]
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

            # get actual compliment values
            c_temp = self.choose_c_vals(c, Nc, Ns, ntemps, random_number_generator)

            # use stretch to get new proposals
            newpos[name] = self.get_new_points(
                name, s, c_temp, Ns, s.shape, i, random_number_generator,
                s_inds=None if s_inds_all is None else s_inds_all[name],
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
