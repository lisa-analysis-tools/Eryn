Ensemble
------------------------

:class:`eryn.ensemble.EnsembleSampler` is the main driver and container for MCMC runs. It
parses the branches (models), priors, in-model and reversible-jump moves, the tempering
setup and the storage backend, then advances the ensemble with
:meth:`~eryn.ensemble.EnsembleSampler.run_mcmc` (or the generator
:meth:`~eryn.ensemble.EnsembleSampler.sample`).

How one run proceeds:

* One sampler iteration (a "proposal iteration") runs ``num_repeats_in_model`` in-model
  proposals, each with a move drawn at random from ``moves`` (with ``weights``), and then,
  when reversible jump is on, ``num_repeats_rj`` proposals drawn from ``rj_moves``. The
  default in-model move is ``StretchMove(a=2.0)``. ``rj_moves=True`` (or one of the strings
  ``"together"``, ``"iterate_branches"``, ``"separate_branches"``) builds
  :class:`~eryn.moves.DistributionGenerateRJ` moves that draw births from the priors; the
  default ``rj_moves=None`` means no reversible jump. Any ``rj_moves`` other than ``None``
  requires ``moves`` to be given as well.
* The stock tempered moves swap neighbouring temperature rungs at the end of their own
  ``propose`` (see :doc:`temper` and :doc:`moves`); reversible-jump moves swap without
  adapting the ladder.
* Every ``thin_by`` proposal iterations the state is saved to the backend (``store=True``)
  and yielded, so ``run_mcmc(state, nsteps, thin_by=k)`` makes ``nsteps * k`` proposal
  iterations and stores ``nsteps`` states. ``burn`` proposal iterations run first, with
  ``store=False`` and ``thin_by=1``.
* ``update_fn`` runs inside :meth:`~eryn.ensemble.EnsembleSampler.sample` every
  ``update_iterations`` proposal iterations (also during burn-in). ``stopping_fn`` and the
  runtime plots run in :meth:`~eryn.ensemble.EnsembleSampler.run_mcmc` every
  ``stopping_iterations`` / ``plot_iterations`` yielded states.
* :meth:`~eryn.ensemble.EnsembleSampler.get_chain` returns ``{branch_name: array}`` with
  arrays of shape ``(nsteps, ntemps, nwalkers, nleaves_max, ndim)``. With ``nsamplers > 1``
  independent samplers a sampler axis follows the step axis.

**Further numbers.** A likelihood can return more than one number: first the log-likelihood, then others that
you want to keep for every step, called *blobs*. ``sampler.get_blobs()`` returns them with the shape
``(nsteps, ntemps, nwalkers, number of blobs)``.

Stop, and go on
~~~~~~~~~~~~~~~

Give the sampler the name of a file, and every step is stored in it. Start the same program again, and it
goes on from the last stored step:

.. code-block:: python

    import os

    import numpy as np
    from eryn.ensemble import EnsembleSampler
    from eryn.priors import ProbDistContainer, UniformDistribution

    def log_like(x):
        return -0.5 * np.sum(x**2)

    ndim, nwalkers, ntemps = 3, 16, 3
    priors = ProbDistContainer({i: UniformDistribution(-10, 10) for i in range(ndim)})
    new = not os.path.exists("run.h5")
    sampler = EnsembleSampler(
        nwalkers, ndim, log_like, priors, tempering_kwargs=dict(ntemps=ntemps), backend="run.h5"
    )
    if new:
        sampler.run_mcmc(priors.rvs(size=(ntemps, nwalkers)), 1000, burn=200)
    else:
        sampler.run_mcmc(None, 1000)  # None: from the last stored step
    print(sampler.iteration, "steps are stored")

The number of walkers, temperatures, leaves and parameters has to be the same as before, and so have the
moves (or write ``track_moves=False``). Eryn cannot see whether the likelihood is still the same. To read the
file without a sampler: ``eryn.backends.HDFBackend("run.h5").get_chain()``.

Has it converged?
~~~~~~~~~~~~~~~~~

No number can prove it. Look at three things.

1. **The log-likelihood of every walker,** ``sampler.get_log_like()[:, 0]`` with the shape (steps, walkers),
   plotted against the step. Leave out the steps until all walkers are at the same height. A walker that
   stays below the others has not found what they have found.

2. **The number of independent samples.** A step is close to the one before it. The *autocorrelation time* is
   the number of steps after which a walker has forgotten where it was:

   .. code-block:: python

       from eryn.utils.utility import get_integrated_act

       chain = sampler.get_chain()["model_0"][:, :1, :, 0]  # steps, cold chain, walkers, parameters
       tau = get_integrated_act(chain, window=100).max()    # of the slowest parameter
       print(f"{tau:.0f} steps, so {len(chain) * nwalkers / tau:.0f} independent samples")

   ``window`` has to be about five times the result. If it is shorter, the result is too small, without a
   warning: with the default of 50 it never comes out above 99. The run should be at least 50 times as long
   as the result.

3. **A second run from other starting points.** It has to give the same answer. This is the only one of the
   three that can find a solution that all walkers have missed.

With births and deaths, plot the number of sources as well: see :ref:`group-moves`.

.. automodule:: eryn.ensemble

Ensemble Sampler
~~~~~~~~~~~~~~~~

.. autoclass:: eryn.ensemble.EnsembleSampler
    :members:
    :show-inheritance:
    :inherited-members:

Helper Functions
~~~~~~~~~~~~~~~~

.. autofunction:: eryn.ensemble.walkers_independent

Deprecated: ParaEnsembleSampler
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

:class:`~eryn.paraensemble.ParaEnsembleSampler` runs ``ngroups`` independent single-branch
ensembles with one batched likelihood call per proposal. It is deprecated (it warns on
construction) and superseded by ``EnsembleSampler(nsamplers=...)``. It stores into
:class:`~eryn.backends.parabackend.ParaBackend` and works on
:class:`~eryn.state.ParaState` objects (see :doc:`backend` and :doc:`state`). It takes its
array module (``numpy`` or ``cupy``) from ``gpubackendtools``.

.. autoclass:: eryn.paraensemble.ParaEnsembleSampler
    :members:
    :show-inheritance:

.. autofunction:: eryn.paraensemble.shuffle_along_axis
