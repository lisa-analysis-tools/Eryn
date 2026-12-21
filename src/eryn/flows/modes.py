# -*- coding: utf-8 -*-
"""Modes of a cloud of rows, found from the empty gaps of each column. Numpy only.

A column is cut where two neighbouring clumps of values are separated by an empty gap wider than ``trim`` times
the spread of the wider clump. The cuts of all columns divide the space into cells; a cell that holds enough
rows is a mode. :class:`ModeTable` holds the cuts and tells, for any point, which mode it belongs to.

Used by :class:`eryn.flows.MultimodalWhiteningTransform`, which whitens every mode with its own map.
"""
from __future__ import annotations

import numpy as np

__all__ = ["gap_cuts", "ModeTable"]

#: ``1.4826 * MAD`` is the standard deviation of a normal distribution
_MAD_TO_SIGMA = 1.4826


def _cut_indices(s, trim, min_side):
    """Indices ``j`` of the cuts (between ``s[j]`` and ``s[j + 1]``) of the sorted values ``s``.

    In a slice, the candidate is the widest gap that leaves ``min_side`` values on both sides. Both sides are
    searched first, so that the gap is compared with the two clumps next to it and not with everything on either
    side (which would hide three or more modes in one column). An explicit stack stands in for the recursion.
    """
    gaps = np.diff(s)
    done = {}  # (a, b) -> cut indices inside s[a:b], until the slice above takes them
    stack = [(0, len(s))]
    while stack:
        a, b = stack[-1]
        if b - a < 2 * min_side:
            done[a, b] = []
            stack.pop()
            continue
        j = a + min_side - 1 + int(np.argmax(gaps[a + min_side - 1 : b - min_side]))
        if (a, j + 1) not in done:
            stack += [(a, j + 1), (j + 1, b)]
            continue
        left, right = done.pop((a, j + 1)), done.pop((j + 1, b))
        lo = left[-1] + 1 if left else a  # start of the clump just left of the gap
        hi = right[0] + 1 if right else b  # end of the clump just right of it
        if gaps[j] > trim * max(s[lo : j + 1].std(), s[j + 1 : hi].std()):
            left = left + [j]
        done[a, b] = left + right
        stack.pop()
    return done[0, len(s)]


def gap_cuts(x, period=None, trim=5.0, min_side=12, max_rows=6000):
    """Cuts of one column.

    The search runs on the distinct values. Rejected proposals repeat rows, and a walker that stays put for
    many snapshots would otherwise be a clump of no width, next to which any gap is wide.

    Args:
        x (np.ndarray): Values of the column.
        period (float, optional): Period of a periodic column. It is opened in the middle of its widest empty
            arc, and the cuts are measured from there.
        trim (float, optional): A gap is a cut when it is wider than ``trim`` times the standard deviation of
            the wider of the two clumps next to it.
        min_side (int, optional): Distinct values a cut must leave on each side.
        max_rows (int, optional): The search runs on at most this many distinct values, a random subset drawn
            with a fixed seed (not every k-th value: rows come ordered by snapshot and walker, and a stride that shares
            a factor with the number of walkers would keep only some walkers).

    Returns:
        tuple: ``(origin, cuts)``. ``origin`` is where a periodic column is opened (``0.0`` otherwise);
        ``cuts`` are the cut positions of ``(x - origin) % period`` (of ``x`` if not periodic), increasing.
    """
    x = np.asarray(x, dtype=float).ravel()
    min_side = int(min_side)
    if min_side < 1:
        raise ValueError(f"min_side must be at least 1; got {min_side}")
    origin = 0.0
    if period is not None and x.size:
        s = np.unique(x % period)
        arcs = np.diff(np.concatenate([s, [s[0] + period]]))
        i = int(np.argmax(arcs))
        origin = float((s[i] + 0.5 * arcs[i]) % period)
        x = (x - origin) % period
    s = np.unique(x)
    if len(s) > max_rows:
        s = s[np.sort(np.random.default_rng(0).choice(len(s), int(max_rows), replace=False))]
    return origin, np.array([0.5 * (s[j] + s[j + 1]) for j in _cut_indices(s, trim, min_side)], dtype=float)


class ModeTable:
    """The modes of a cloud of rows: which mode a point belongs to, and how much of the cloud each mode holds.

    Build it with :meth:`fit`. Modes are numbered by decreasing number of kept rows.

    Attributes:
        ndim (int): Number of columns.
        periodic (dict): ``{column: (lo, hi)}`` of the periodic columns.
        origins (np.ndarray): ``(ndim,)`` where each periodic column is opened, measured from its ``lo``.
        cuts (list): Per column, the increasing cut positions (of the folded column if it is periodic).
        cells (np.ndarray): ``(n_modes, ndim)`` the cell of each mode: per column, the number of cuts below it.
        centres (np.ndarray): ``(n_modes, ndim)`` median of each mode's rows (folded columns).
        radii (np.ndarray): ``(n_modes, ndim)`` half-width of each mode's core; ``inf`` puts no bound.
        log_weights (np.ndarray): ``(n_modes,)`` log of each mode's share of the kept rows.
        summary (dict): What the fit found: ``rows`` (all rows), ``modes`` (kept rows per mode), ``far`` (rows
            of each mode's cell outside its core), ``no_mode`` (rows in a cell without a mode), ``cuts``
            (``{column: number of cuts}`` in use, cut columns only), ``fallback`` (no cell held enough rows: one
            mode, no cuts in use), ``cuts_found`` (as ``cuts``, for the cuts the gap rule found: the same
            unless ``fallback``, where it tells "no gap" from "gaps, but cells still too small").
    """

    def __init__(self, ndim, periodic, origins, cuts, cells, centres, radii, log_weights, summary):
        self.ndim = ndim
        self.periodic = periodic
        self.origins = origins
        self.cuts = cuts
        self.cells = cells
        self.centres = centres
        self.radii = radii
        self.log_weights = log_weights
        self.summary = summary

    @property
    def n_modes(self):
        """Number of modes."""
        return len(self.log_weights)

    @classmethod
    def fit(cls, rows, periodic=None, trim=5.0, min_rows=None, min_side=12, max_gap_rows=6000):
        """Find the modes of ``rows``.

        Every column is cut with :func:`gap_cuts`. A cell of the cuts is a mode when its core holds at least
        ``min_rows`` distinct rows (rejected proposals repeat rows, and a few points have no covariance to whiten
        with). The core of a cell is what lies within ``trim * 1.4826 * MAD`` of the median of its rows in every
        column; a column whose MAD is zero puts no bound. Rows outside the core stay in the cell and are not
        *kept*: they count neither for the weights nor, in the transform built on this table, for the whitening.

        If no cell qualifies there is one mode, without cuts, and every row is kept.

        Args:
            rows (np.ndarray): ``(n, ndim)`` finite rows.
            periodic (dict, optional): ``{column: (lo, hi)}`` of the periodic columns.
            trim (float, optional): Gap threshold of :func:`gap_cuts` and half-width of the cores.
            min_rows (int, optional): Distinct rows a mode needs. Default ``10 * ndim``.
            min_side (int, optional): As in :func:`gap_cuts`.
            max_gap_rows (int, optional): ``max_rows`` of :func:`gap_cuts`.

        Raises:
            ValueError: ``rows`` is not ``(n, ndim)`` or holds non-finite values.
        """
        rows = np.asarray(rows, dtype=float)
        if rows.ndim != 2:
            raise ValueError(f"rows must be (n, ndim); got shape {rows.shape}")
        if not np.isfinite(rows).all():
            raise ValueError("non-finite rows")
        n, ndim = rows.shape
        periodic = {int(d): (float(lo), float(hi)) for d, (lo, hi) in (periodic or {}).items()}
        min_rows = 10 * ndim if min_rows is None else int(min_rows)

        origins, cuts = np.zeros(ndim), []
        for d in range(ndim):
            if d in periodic:
                lo, hi = periodic[d]
                origins[d], c = gap_cuts(rows[:, d] - lo, hi - lo, trim, min_side, max_gap_rows)
            else:
                c = gap_cuts(rows[:, d], None, trim, min_side, max_gap_rows)[1]
            cuts.append(c)
        cuts_found = {d: len(c) for d, c in enumerate(cuts) if len(c)}
        table = cls(ndim, periodic, origins, cuts, None, None, None, None, None)

        u = table._fold(rows)
        cells, label = np.unique(table._cell_index(u), axis=0, return_inverse=True)
        label = label.ravel()
        found = []  # (kept rows, cell, centre, radius, far rows)
        for c in range(len(cells)):
            in_cell = label == c
            if in_cell.sum() < min_rows:
                continue
            centre = np.median(u[in_cell], axis=0)
            mad = np.median(np.abs(u[in_cell] - centre), axis=0)
            radius = np.where(mad > 0, trim * _MAD_TO_SIGMA * mad, np.inf)
            core = in_cell & (np.abs(u - centre) <= radius).all(axis=1)
            if len(np.unique(rows[core], axis=0)) >= min_rows:
                found.append((int(core.sum()), cells[c], centre, radius, int(in_cell.sum() - core.sum())))

        if not found:
            table.cuts = [np.empty(0)] * ndim
            table.cells = np.zeros((1, ndim), dtype=np.int64)
            table.centres, table.radii = np.median(u, axis=0)[None], np.full((1, ndim), np.inf)
            table.log_weights = np.zeros(1)
            table.summary = {
                "rows": n, "modes": [n], "far": [0], "no_mode": 0, "cuts": {}, "fallback": True,
                "cuts_found": cuts_found,
            }
            return table

        found.sort(key=lambda mode: -mode[0])  # stable: equal sizes keep the order of their cells
        kept = np.array([mode[0] for mode in found])
        table.cells = np.array([mode[1] for mode in found], dtype=np.int64)
        table.centres = np.array([mode[2] for mode in found])
        table.radii = np.array([mode[3] for mode in found])
        table.log_weights = np.log(kept / kept.sum())
        far = [mode[4] for mode in found]
        table.summary = {
            "rows": n,
            "modes": kept.tolist(),
            "far": far,
            "no_mode": int(n - kept.sum() - sum(far)),
            "cuts": dict(cuts_found),
            "fallback": False,
            "cuts_found": cuts_found,
        }
        return table

    def _fold(self, x):
        """``x`` with every periodic column measured from where it is opened, in ``[0, period)``."""
        u = np.array(x, dtype=float, ndmin=2)
        for d, (lo, hi) in self.periodic.items():
            u[:, d] = (u[:, d] - lo - self.origins[d]) % (hi - lo)
        return u

    def _cell_index(self, u):
        """``(n, ndim)`` per column, the number of cuts at or below each folded value."""
        return np.stack([np.searchsorted(self.cuts[d], u[:, d], side="right") for d in range(self.ndim)], axis=1)

    def _modes_of_folded(self, u):
        match = (self._cell_index(u)[:, None, :] == self.cells[None]).all(axis=-1)  # (n, n_modes)
        return np.where(match.any(axis=1) & np.isfinite(u).all(axis=1), match.argmax(axis=1), -1)

    def mode_of(self, x):
        """Mode of each row of ``x``: ``(n,)`` integers, ``-1`` where the row's cell has no mode.

        A point on a cut belongs to the cell above it. A non-finite row has no mode.
        """
        return self._modes_of_folded(self._fold(x))

    def kept(self, x):
        """Whether each row of ``x`` has a mode and lies in its core: ``(n,)`` booleans."""
        u = self._fold(x)
        mode = self._modes_of_folded(u)
        with np.errstate(invalid="ignore"):
            inside = (np.abs(u - self.centres[mode]) <= self.radii[mode]).all(axis=1)
        return (mode >= 0) & inside
