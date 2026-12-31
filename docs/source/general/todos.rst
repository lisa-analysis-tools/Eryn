Code Projects
--------------------

* Implement Product-Space MCMC for direct model comparison. 
    * Use supplimental objects to carry log-Likelihood for each model. 
    * Perform tempering within each model. 
* Plotting Module to automatically produce a variety of plots.
* Produce image for tree metaphor.

Code TODOs
-----------

* :class:`eryn.moves.StretchMove`: add log proposal option used in ptemcee with a comparison.
* :class:`eryn.moves.StretchMove` with unused leaves (reversible jump): raise an error, and point to :class:`eryn.moves.GroupStretchMove`? It warns for now. It pairs leaves by their position in the array, which may be different sources, so it is inefficient. Before 1.2.8 it also gave wrong posteriors, as :class:`eryn.moves.GroupStretchMove` did. Now a run with births and deaths agrees with the exact answer (variance 1.004 +- 0.004 where 1 is exact). What is missing is a proof for that case, because an unused leaf keeps the position of its last source. *Open since December 2026.*
* :class:`eryn.moves.tempering`: add stepping-stone integration.
* :class:`eryn.moves.group`: Combine with red-blue where the stationary distribution is split in two according to two groups of walkers. Will guarantee detailed balance always.
