TODOs and Known Issues
======================

Code Projects
--------------------

* Implement Product-Space MCMC for direct model comparison.
    * Use supplimental objects to carry log-Likelihood for each model.
    * Perform tempering within each model.
* Produce image for tree metaphor.

Code TODOs
-----------

* :class:`eryn.moves.StretchMove`: add log proposal option used in ptemcee with a comparison.
* :mod:`eryn.moves.group`: Combine with red-blue where the stationary distribution is split in two according to two groups of walkers. Will guarantee detailed balance always.

Open questions
--------------

A list for developers. Each entry says where it is, what is known, what would settle it, and since when it is open. When you add a TODO to the code, add it here too, and name this page in the comment. When one is settled, remove both. Last reviewed: 30 December 2026.

**Finish delayed rejection, or remove it?**
``ReversibleJumpMove(dr=...)`` and ``EnsembleSampler(dr_moves=...)`` accept the option, and the first proposal then raises ``NotImplementedError`` (``moves/rj.py``, ``moves/delayedrejection.py``). Two things were left open: whether applying it to births only keeps detailed balance, and which proposal the second try should use.
*To settle it:* the maintainer decides. If it stays, derive the acceptance ratio for births and deaths, and test it on a known posterior. *Open since 2022.*

**Can these unused functions go?**
Nothing in Eryn, lisatools, GBGPU, BBHx or the tutorials calls them: ``does_hdf5_support_longdouble`` (``backends/hdfbackend.py``), ``TemperatureControl.do_swaps_indexing`` (``moves/tempering.py``), ``State.copy_into_self`` and ``ParaState.copy_into_self`` (``state.py``; both fail), ``ParaBackend.get_log_posterior``, ``ParaState.get_log_posterior`` and ``ParaBackend.get_gelman_rubin_convergence_diagnostic`` (wrong or failing). The last three belong to the deprecated ``ParaEnsembleSampler`` and can go with it.
*To settle it:* the maintainer decides. *Open since October 2026.*

**Old files next to the package.**
``CMakeLists.txt``, ``src/CMakeLists.txt``, ``src/eryn/CMakeLists.txt`` and ``src/eryn/git_version.py.in`` come from a template, and the build does not use them. ``requirements.txt`` has a misspelt name. ``dev_para.py``, ``examples/developing_*.py`` and ``examples/two_models_swap_test.py`` are trials from the development; the last one imports a move that does not exist.
*To settle it:* the maintainer decides which of them go. *Open since December 2026.*

**The page on group moves shows an old notebook.**
``docs/source/tutorial/Group_moves.ipynb`` is older than ``examples/eryn_group_moves.ipynb``, which explains why the friends of a leaf must not be chosen again at every step.
*To settle it:* show the newer one, by copying it in ``docs/source/conf.py`` as for the first tutorial. *Open since December 2026.*

**One tutorial does not run.**
``examples/more_tutorials.ipynb`` uses the interface that ChainConsumer had before version 1.0, for three figures. It needs the package ``spectral`` from https://github.com/karnesis/spectral, which has to be installed from a clone. One cell says itself that it does not work.
*To settle it:* use the present interface, as ``examples/eryn_group_moves.ipynb`` does, and repair or remove that cell. *Open since December 2026.*

**Blobs that are Python objects, and more than one blob.**
The sampler accepts one number per walker next to the log-likelihood (``EnsembleSampler.compute_log_like``). Objects raise an error.
*To settle it:* store the blobs with their own shape, in both backends. *Open since 2021.*

**Are supplemental objects copied, or shared?**
``RedBlueMove`` takes a new array, in which the Python objects of an array of objects are the same as before (``moves/red_blue.py``). ``ReversibleJumpMove`` copies everything (``moves/rj.py``), which costs time and memory with large objects.
*To settle it:* choose one rule, write it in the docstring of ``BranchSupplemental``, and test that a rejected proposal changes nothing. *Open since 2022.*

**The name** ``inds_keep`` **in a branch supplemental.**
If a branch supplemental has an entry with this name, the sampler sets it to ``False`` where the prior is zero (``EnsembleSampler.compute_log_like``). Nothing tells the user that the name is reserved.
*To settle it:* document it with ``BranchSupplemental``, or pass the flags in another way. *Open since 2022.*

**Loops and copies that could be faster.**
The prior is added up in a loop over all groups of leaves (``EnsembleSampler.compute_log_prior``), the births and deaths are chosen in a loop over all walkers (``moves/distgenrj.py``), and every temperature swap builds a new ``State`` (``moves/tempering.py``).
*To settle it:* ``numpy.bincount`` for the first. For the second, a new order of the random numbers changes every seeded result. Measure before changing. *Open since 2021.*

**The autocorrelation along another axis.**
``get_integrated_act`` works with ``axis=0`` only (``utils/utility.py``).
*To settle it:* implement it, or remove the argument. *Open since 2021.*

**A stopping function based on the autocorrelation length.**
``AutoCorrelationStop`` is in ``utils/stopping.py`` inside a string, so it cannot be used.
*To settle it:* test it on a chain with a known autocorrelation length, or delete it. *Open since 2022.*

Known Issues
------------

Defects found while documenting the current code (a selection, not a complete list); most are also described in the docstrings of the objects named.

* Delayed rejection (``EnsembleSampler(dr_moves=...)``, ``ReversibleJumpMove(dr=...)``) is not implemented: :meth:`eryn.moves.ReversibleJumpMove.propose` raises ``NotImplementedError`` when it is enabled.
* :class:`eryn.ensemble.EnsembleSampler`: resuming an untempered run (default ``tempering_kwargs={}``) from an initialized backend raises ``AttributeError`` (a run started with ``tempering_kwargs=dict(ntemps=1)`` stores ``betas`` and resumes); a likelihood can return at most one blob column; a bare ``ProbDistContainer`` prior is stored under ``"model_0"``, so a single branch with another name needs ``priors={name: container}``.
* :meth:`eryn.backends.Backend.get_info` raises ``ValueError`` for tempered, reversible-jump or ``nsamplers > 1`` runs (it calls ``get_autocorr_time`` unguarded).
* :class:`eryn.moves.ReversibleJumpMove`: the ``tune`` attribute shadows :meth:`eryn.moves.Move.tune`, so ``sample(tune=True)`` with reversible-jump moves raises ``TypeError``.
* :class:`eryn.moves.CombineMove`: reading ``accepted`` raises ``AttributeError`` (LISA Analysis Tools relies on that through ``hasattr``; read the docstring before changing it); pass bare moves, not ``(move, weight)`` tuples.
* :class:`eryn.backends.parabackend.ParaBackend`: ``get_gelman_rubin_convergence_diagnostic`` raises ``AttributeError``.
