# Changelog

What changed for users of `eryn`, newest first. Add a line under "Unreleased" in the pull request
that makes the change. Write what a user will notice, not how it was done. The number in brackets is
the pull request or issue. The names are those of the people whose change it is, as on GitHub, where
it is not the first author of the package.

## Unreleased: 1.3.0

### Before you upgrade

- **Were unused leaf slots possible in your runs?** With reversible jump and a stretch move,
  posteriors came out too wide in every release so far, and the number of leaves was biased. Run them
  again. A unit Gaussian with one of four slots in use had the variance 2.54. This correction is in
  1.2.8 as well. (#56)
- **`StretchMove` now warns when a walker has unused leaves,** and names `NearestGroupStretchMove` as the
  move to use. It gives the right answer now, but it pairs leaves by their position, so it is slow
  there. (#56)
- **Did you write a `GroupStretchMove` of your own, with friends that a new leaf gets by where it was
  born?** With births and deaths the posterior then comes out too wide, also with `freeze_after`. It is a
  small effect when the friends cover the whole posterior of a source. In a test where they cover half of
  it, the variance was 1.13 instead of 1. `NearestGroupStretchMove` does not have it. (#62)
- **Every parameter needs a prior.** A branch with fewer priors than parameters is an error. The parameters without a
  prior were sampled without limits, and without a word. If you want that, give them a `UniformDistribution` with wide
  limits.
- **Autocorrelation times come out longer.** `get_autocorr_time` and `get_integrated_act` choose the window themselves,
  about five times the result, as `emcee` does. It was always 50 steps, so a result was never above 99. With
  `window=50` you get the old numbers.
- **Priors have moved to `eryn.priors`.** `eryn.prior` still works and gives a `DeprecationWarning`.
- **New HDF5 files have one more axis,** for the independent samplers. The getters of the backend
  give the same shapes as before. Files of 1.2 can be read and continued.

### Added

- `EnsembleSampler(nsamplers=...)` runs many independent samplers at once, with one call of the
  likelihood for all of them. It replaces `ParaEnsembleSampler` of the development versions.
- Moves: differential evolution (`DEMove`, `DESnookerMove` and the group forms), adaptive Metropolis,
  and steps from an information matrix (`InfoMatrixMove`) (#48, `asantini29`); draws from the prior
  (`PriorDraw`) (#46, `gabefreedman`); steps along the axes of a matrix (`EigenAxisMove`), along an
  exact degeneracy (`RidgeGibbsMove`), and with gradients (`NUTSMove`).
- `eryn.priors`: more distributions, joint priors and priors that depend on other parameters.
  (`coen-rondeel`)
- `NearestGroupStretchMove`: a stretch move for reversible jump that is ready to use. Name the parameters
  that tell your sources apart, with a scale for each. (#62)
- A new tutorial on the group stretch, `examples/Group_stretch_tutorial.ipynb`, which is also in the
  documentation: why the plain stretch fails with an unknown number of sources, a program to copy, how to
  choose the scale, and a comparison with the exact answer. It replaces `examples/eryn_group_moves.ipynb`
  and the older copy of it in the documentation. The example with a list of friends for each leaf comes
  from there (`karnesis`). (#63)
- `GroupStretchMove` can stop updating its groups after some time. (`karnesis`)
- `TransformContainer` can also go back, from the parameters of the likelihood to those of the
  sampler.
- Temperature swaps that compute the likelihood again, for a likelihood that depends on the walker.
- `CombineMove` accepts moves that count their acceptances in different types.
- `HDFBackend` waits when the file is locked, and says so in the log.

### Changed

- Errors say what to do: when the start, the file or the likelihood has another shape than the sampler needs, when
  walkers start outside of the prior, and when a branch has no prior.
- The documentation shows how to stop and go on, and how to tell whether a run has converged. It lists the new moves.
- Messages go to the loggers under `eryn`, not to the screen. Warnings are still shown.
  `logging.basicConfig(level="INFO")` shows the rest.
- `examples/more_tutorials.ipynb` runs again, without the package `spectral` and with ChainConsumer 1.0 or
  later. The knots of the spectrum may have any order now, and the likelihood has the right width.
  (`karnesis`)

### Deprecated

- `ParaEnsembleSampler`, `ParaBackend` and `ParaState`. Use `EnsembleSampler(nsamplers=...)`.
- The argument `blobs_dtype` of `EnsembleSampler`. It never had an effect.

### Removed

- Delayed rejection, which was never finished: a run with `EnsembleSampler(dr_moves=...)` or
  `ReversibleJumpMove(dr=...)` stopped at its first proposal. The arguments are still there, and a value
  raises an error at once. The code is in eryn before 1.3.
- Functions that nothing used: `does_hdf5_support_longdouble` of `eryn.backends.hdfbackend`,
  `TemperatureControl.do_swaps_indexing`, and `State.copy_into_self`, which failed.
- The files for CMake. Nothing is compiled in Eryn.

### Fixed

**Wrong results**

- Stretch moves: unused leaves, and different numbers of leaves in each walker, no longer enter the
  acceptance factor. (`karnesis`, `coen-rondeel`)
- Stretch moves with periodic parameters keep detailed balance. (#51, #52, `coen-rondeel`)
- `DistributionGenerate` counts every leaf in the acceptance factor. It counted one per walker.
- The stepping-stone estimate of the evidence mixed the temperatures and had a wrong normalisation.
  (`karnesis`)
- A rejected proposal with a likelihood of zero could leave a walker with `nan`. (`Majoburo`)

**Things that failed**

- A run without temperatures can be continued from its backend. It stopped with an `AttributeError`, or,
  when it was continued with `tempering_kwargs=dict(ntemps=1)`, sampled the prior. (#63)
- A likelihood can return further numbers next to the log-likelihood (blobs). Every run with them stopped at its
  first step. They are stored with all moves and temperatures, and with births and deaths.
- `AdjustStretchProposalScale` failed at every call.
- `State.get_log_posterior` of a run without temperatures, as in the tutorial.
- `sample(skip_initial_state_check=False)`, `GaussianMove` with a vector of variances, plots without
  a sampler, and `get_value(..., branch_names="name")` with a single name.
- NumPy 2. (#42, `mcoughlin`)
- Diagnostic plots without a LaTeX installation. (`asantini29`)
- With `scienceplots` installed and no LaTeX, every matplotlib figure failed after `import eryn`.

### Known issues

See the page "TODOs and Known Issues" of the documentation.

## 1.2.6 and earlier

See the [tags](https://github.com/lisa-analysis-tools/Eryn/tags).
