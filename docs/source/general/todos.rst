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
* :class:`eryn.moves.StretchMove` with unused leaves (reversible jump): raise an error, and point to :class:`eryn.moves.NearestGroupStretchMove`? It warns for now. It pairs leaves by their position in the array, which may be different sources, so it is inefficient. Before 1.2.8 it also gave wrong posteriors, as :class:`eryn.moves.GroupStretchMove` did. Now a run with births and deaths agrees with the exact answer (variance 1.004 +- 0.004 where 1 is exact). What is missing is a proof for that case, because an unused leaf keeps the position of its last source. *Open since December 2026.*
* :mod:`eryn.moves.group`: Combine with red-blue where the stationary distribution is split in two according to two groups of walkers. Will guarantee detailed balance always.

Open questions
--------------

A list for developers. Each entry says where it is, what is known, what would settle it, and since when it is open. When you add a TODO to the code, add it here too, and name this page in the comment. When one is settled, remove both. Last reviewed: 30 December 2026.

**The group stretch has not run on a GPU.**
:class:`eryn.moves.NearestGroupStretchMove` uses the array library of the move throughout (``use_gpu=True``), but all its tests ran on a CPU.
*To settle it:* compare a run on a GPU with the CPU and with a known answer. *Open since December 2026.*

**A rule for friends in a branch without a scale.**
If a subclass of :class:`eryn.moves.NearestGroupStretchMove` overrides ``friend_log_prob``, but the branch has no entry in ``scales``, the friends are drawn with the new rule and the acceptance has no factor for it. The posterior is then wrong, without a warning. The docstring and the tutorial say that an entry is needed.
*To settle it:* leave the factor out only if ``friend_log_prob`` is the one of the class itself (``get_proposal`` in ``moves/groupstretch.py``). *Open since December 2026.*

**One tutorial does not run.**
``examples/more_tutorials.ipynb`` uses the interface that ChainConsumer had before version 1.0, for three figures. It needs the package ``spectral`` from https://github.com/karnesis/spectral, which has to be installed from a clone. One cell says itself that it does not work.
*To settle it:* use the present interface (``Chain``, ``PlotConfig`` and ``Truth`` of ``chainconsumer``; the notebook ``examples/eryn_group_moves.ipynb`` in the history of the repository, commit ``e92c321``, shows how), and repair or remove that cell. *Open since December 2026.*

**Blobs that are Python objects, and more than one blob.**
The sampler accepts one number per walker next to the log-likelihood (``EnsembleSampler.compute_log_like``). Objects raise an error.
*To settle it:* store the blobs with their own shape, in both backends. *Open since 2021.*

**Are supplemental objects copied, or shared?**
``RedBlueMove`` takes a new array, in which the Python objects of an array of objects are the same as before (``moves/red_blue.py``). ``ReversibleJumpMove`` copies everything (``moves/rj.py``), which costs time and memory with large objects.
*To settle it:* choose one rule, write it in the docstring of ``BranchSupplemental``, and test that a rejected proposal changes nothing. *Open since 2022.*

**The name** ``inds_keep`` **in a branch supplemental.**
If a branch supplemental has an entry with this name, the sampler sets it to ``False`` where the prior is zero (``EnsembleSampler.compute_log_like``). Nothing tells the user that the name is reserved.
*To settle it:* document it with ``BranchSupplemental``, or pass the flags in another way. *Open since 2022.*

**A misspelled argument of a move is ignored without a word.**
``Move.__init__`` takes ``**kwargs`` and drops them, because moves with two parents pass the same arguments to both. The tutorial had ``n_iters_update`` in place of ``n_iter_update`` for years.
*To settle it:* warn about a name that no ``__init__`` among the parents of the class knows. *Open since December 2026.*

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

* :class:`eryn.ensemble.EnsembleSampler`: resuming an untempered run (default ``tempering_kwargs={}``) from an initialized backend raises ``AttributeError`` (a run started with ``tempering_kwargs=dict(ntemps=1)`` stores ``betas`` and resumes); a likelihood can return at most one blob column; a bare ``ProbDistContainer`` prior is stored under ``"model_0"``, so a single branch with another name needs ``priors={name: container}``.
* :meth:`eryn.backends.Backend.get_info` raises ``ValueError`` for tempered, reversible-jump or ``nsamplers > 1`` runs (it calls ``get_autocorr_time`` unguarded).
* :class:`eryn.moves.ReversibleJumpMove`: the ``tune`` attribute shadows :meth:`eryn.moves.Move.tune`, so ``sample(tune=True)`` with reversible-jump moves raises ``TypeError``.
* :class:`eryn.moves.CombineMove`: reading ``accepted`` raises ``AttributeError`` (LISA Analysis Tools relies on that through ``hasattr``; read the docstring before changing it); pass bare moves, not ``(move, weight)`` tuples.
