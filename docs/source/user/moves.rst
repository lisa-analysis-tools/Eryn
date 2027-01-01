Moves
------------------------

Proposal distributions for MCMC.

Every move subclasses :class:`eryn.moves.Move` and implements
``propose(model, state) -> (state, accepted)``. ``model`` is the
:class:`~eryn.model.Model` namedtuple of sampler callables (see :doc:`utils`), ``state`` the
current :class:`~eryn.state.State`, and ``accepted`` a ``(ntemps, nwalkers)`` array that
the sampler adds to its acceptance counter. Most moves follow the three-tier layout from
``emcee``: the :class:`~eryn.moves.Move` base (Gibbs splits, tempered posterior,
:meth:`~eryn.moves.Move.update`), a "guide" class that implements ``propose``
(:class:`~eryn.moves.MHMove`, :class:`~eryn.moves.RedBlueMove`,
:class:`~eryn.moves.GroupMove`, :class:`~eryn.moves.ReversibleJumpMove`), and a concrete
move that implements ``get_proposal``.

Tempering and moves: the stock MH, red-blue, group and NUTS moves call
:meth:`~eryn.moves.tempering.TemperatureControl.temper_comps` at the end of ``propose``
when their ``temperature_control`` is set, so neighbouring rungs are swapped (and the
ladder adapted) after every proposal. :class:`~eryn.moves.ReversibleJumpMove` swaps
without adapting the ladder (and skips the swaps with ``prevent_swaps=True``).
:class:`~eryn.moves.CombineMove` does no swapping of its own; each sub-move swaps.
:class:`~eryn.moves.RidgeGibbsMove` makes no swaps. Untempered moves hold
``temperature_control = None``.

.. automodule:: eryn.moves

Move Parent Class
~~~~~~~~~~~~~~~~~~

.. autoclass:: eryn.moves.Move
    :members:
    :show-inheritance:
    :inherited-members:


Metropolis-Hastings Moves
~~~~~~~~~~~~~~~~~~~~~~~~~

MH Parent Class
^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: eryn.moves.MHMove
    :members:
    :show-inheritance:
    :inherited-members:

Implemented MH Moves
^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: eryn.moves.GaussianMove
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.moves.EigenAxisMove
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.moves.DistributionGenerate
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.moves.PriorDraw
    :members:
    :show-inheritance:

.. autoclass:: eryn.moves.InfoMatrixMove
    :members:
    :show-inheritance:

Eigen-Axis Helper Functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^

The axis and width tables of :class:`~eryn.moves.EigenAxisMove` are built by the caller
with these functions (module :mod:`eryn.moves.eigenaxis`); they follow the input's array
module (``numpy`` or ``cupy``).

.. autofunction:: eryn.moves.eigenaxis.eigen_axis_set

.. autofunction:: eryn.moves.eigenaxis.prior_box_scales

.. autofunction:: eryn.moves.eigenaxis.axis_prior_bounds

.. autofunction:: eryn.moves.eigenaxis.project_out_direction

.. autofunction:: eryn.moves.eigenaxis.draw_axis_step

Red-Blue Moves
~~~~~~~~~~~~~~~~~~

Red-Blue Parent Class
^^^^^^^^^^^^^^^^^^^^^^^
.. autoclass:: eryn.moves.RedBlueMove
    :members:
    :show-inheritance:
    :inherited-members:

Implemented Red-Blue Moves
^^^^^^^^^^^^^^^^^^^^^^^^^^^

:class:`~eryn.moves.StretchMove` is the default move of the sampler, and needs no settings. Use it
for a single source, or for a fixed number of sources that have the same order in every walker. With
births and deaths (reversible jump), or with sources in any order, use the group stretch of the next
section: :ref:`group-moves`.

.. autoclass:: eryn.moves.StretchMove
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.moves.DEMove
    :members:
    :show-inheritance:

.. autoclass:: eryn.moves.DESnookerMove
    :members:
    :show-inheritance:

.. _group-moves:

Group Moves
~~~~~~~~~~~

Each walker carries a model with several sources. Eryn calls a source of the model a *leaf*. The
plain stretch move pairs the leaves of two walkers by their number. With births and deaths (reversible
jump) leaf 1 can be one source in this walker and another source in the next one. The line through
both then leads nowhere useful, and the step is refused.

A group move keeps a copy of the leaves of all walkers, the *group*. The group stands still while the
walkers move on. Each leaf draws one member of the group, its *friend*, and jumps along the line through
the friend. :class:`~eryn.moves.NearestGroupStretchMove` draws friends that are near the leaf, so they
belong to the same source, whatever their number was.

.. list-table:: Which move for whom
   :header-rows: 1
   :widths: 40 30 30

   * - Your model
     - Move
     - What you have to give
   * - One source, or a fixed number of sources that have the same order in every walker
     - :class:`~eryn.moves.StretchMove`, the default
     - Nothing
   * - Births and deaths, or sources in any order
     - :class:`~eryn.moves.NearestGroupStretchMove`
     - The parameters that tell your sources apart, and a scale for each
   * - You need another rule for the friends
     - A class of your own, see the end of the :doc:`tutorial </Group_stretch_tutorial>`
     - The rule, and care that it leaves no bias

Here is a complete program, which runs in less than a minute. The data hold three pulses in noise, one
of them very faint. The program does not know how many there are:

.. code-block:: python

    import numpy as np
    from eryn.ensemble import EnsembleSampler
    from eryn.moves import NearestGroupStretchMove
    from eryn.priors import Gaussian, ProbDistContainer, UniformDistribution
    from eryn.state import State

    np.random.seed(2)
    t = np.linspace(0, 10, 101)

    def model(pulses):  # one row per pulse: amplitude (parameter 0), time (parameter 1)
        return sum(a * np.exp(-0.5 * ((t - t0) / 0.4) ** 2) for a, t0 in pulses)

    data = model([(5, 2), (4, 5), (1.2, 8)]) + np.random.randn(len(t))

    def log_like(pulses):
        return -0.5 * np.sum((data - model(pulses)) ** 2)

    priors = {"pulse": ProbDistContainer({0: Gaussian(0, 5), 1: UniformDistribution(0, 10)})}

    # friends are pulses with nearly the same time (parameter 1), within about 0.15
    move = NearestGroupStretchMove({"pulse": {1: 0.15}}, freeze_after=1000)

    nwalkers, most = 32, 3
    sampler = EnsembleSampler(
        nwalkers, 2, log_like, priors, branch_names=["pulse"],
        nleaves_min=1, nleaves_max=most, moves=move, rj_moves=True,  # births and deaths
    )

    # every walker starts with one pulse, drawn from the prior; the other places are empty
    coords = priors["pulse"].rvs(size=(1, nwalkers, most))  # 1 temperature
    in_use = np.tile([True, False, False], (1, nwalkers, 1))
    start = State({"pulse": coords}, inds={"pulse": in_use})
    last = sampler.run_mcmc(start, 2000, burn=1000)

    number = sampler.get_inds()["pulse"][:, 0].sum(axis=-1)  # pulses in use: (steps, walkers)
    for n in (1, 2, 3):
        print(f"{n} pulses in {np.mean(number == n):.2f} of the samples")

* **The scale**, here 0.15 for the time: take three times the width of the posterior of one source, if that
  is well below the distance between two sources. It changes the speed and not the result.
* ``freeze_after``: until this call the group is copied again every 100 calls, so that it follows the
  walkers to the sources. Then it stands still. Take the length of the burn-in, or less. The result is
  exact only for a group that stands still.
* **To continue a run** that has found its sources, make the move with ``freeze_after=0``. The calls are
  counted from zero in every new process.
* **An angle** is given to the sampler, for example ``periodic={"pulse": {2: 2 * np.pi}}`` for parameter 2.
* **The number of sources** is changed by births and deaths, not by this move. So look at it on its own:
  plot it against the step, and start a second run from somewhere else.

The tutorial :doc:`/Group_stretch_tutorial` explains all this with pictures. It compares the two moves on
the data of this program, shows why the result is right, and says when a group stretch is the wrong tool.

Group Parent Class
^^^^^^^^^^^^^^^^^^^^^^^
.. autoclass:: eryn.moves.GroupMove
    :members:
    :show-inheritance:
    :inherited-members:

Implemented Group Moves
^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: eryn.moves.NearestGroupStretchMove
    :members:
    :show-inheritance:

.. autoclass:: eryn.moves.GroupStretchMove
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.moves.GroupDEMove
    :members:
    :show-inheritance:

.. autoclass:: eryn.moves.GroupDESnookerMove
    :members:
    :show-inheritance:


Reversible Jump Moves
~~~~~~~~~~~~~~~~~~~~~~~

Reversible Jump Parent Class
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. autoclass:: eryn.moves.ReversibleJumpMove
    :members:
    :show-inheritance:
    :inherited-members:

Implemented Reversible Jump Moves
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: eryn.moves.DistributionGenerateRJ
    :members:
    :show-inheritance:
    :inherited-members:

Multiple Try Moves
~~~~~~~~~~~~~~~~~~~~~~~

Multiple Try Parent Classes
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
.. autoclass:: eryn.moves.MultipleTryMove
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.moves.multipletry.MultipleTryMoveRJ
    :members:
    :show-inheritance:

Implemented Multiple Try Moves
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: eryn.moves.MTDistGenMove
    :members:
    :show-inheritance:
    :inherited-members:

Implemented Multiple Try RJ Moves
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autoclass:: eryn.moves.MTDistGenMoveRJ
    :members:
    :show-inheritance:
    :inherited-members:

Multiple Try Helper Functions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

.. autofunction:: eryn.moves.multipletry.logsumexp

.. autofunction:: eryn.moves.multipletry.get_mt_computations


Gibbs Moves Along Likelihood Degeneracies
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: eryn.moves.RidgeGibbsMove
    :members:
    :show-inheritance:
    :inherited-members:


No-U-Turn Sampler
~~~~~~~~~~~~~~~~~

:class:`~eryn.moves.NUTSSampler` is a standalone vectorized NUTS (Hoffman & Gelman 2014)
that works on user-supplied gradient and log-posterior callables;
:class:`~eryn.moves.NUTSMove` plugs one NUTS step into the regular move schedule.

.. autoclass:: eryn.moves.NUTSSampler
    :members:
    :show-inheritance:

.. autoclass:: eryn.moves.NUTSMove
    :members:
    :show-inheritance:
    :inherited-members:


Utility Moves
~~~~~~~~~~~~~~~~~~~~~~~

.. autoclass:: eryn.moves.CombineMove
    :members:
    :show-inheritance:
    :inherited-members:
