# Eryn: a multi-purpose MCMC sampler

Eryn is an advanced MCMC sampler. It has the capability to run with parallel tempering, multiple model types, and unknown counts within each model type using Reversible Jump MCMC techniques. It can also advance many fully independent sampler runs at once (the optional `nsamplers` axis on the Ensemble Sampler), batching their likelihood and prior evaluations into single calls to keep a GPU busy. Eryn is heavily based on [emcee](https://emcee.readthedocs.io/en/stable/). The `emcee` base structure with the Ensemble Sampler, State objects, proposal setup, and storage backends is carried over into Eryn with small changes to account for the increased complexity. In a simple sense, Eryn is an advanced (and slightly more complicated) version of `emcee`. 

If you use Eryn in your publication, please cite the paper [arXiv:2303.02164](https://arxiv.org/abs/2303.02164), its [zenodo](https://doi.org/10.5281/zenodo.7688361), and [emcee](https://emcee.readthedocs.io/en/stable/). The documentation for Eryn can be found here: [lisa-analysis-tools.github.io/Eryn](https://lisa-analysis-tools.github.io/Eryn). You will find the code on Github: [github.com/lisa-analysis-tools/Eryn](https://github.com/lisa-analysis-tools/Eryn). 

## Getting Started

Below is a quick set of instructions to get you started with `eryn`.

```
pip install eryn
```
To import eryn:

```
from eryn.ensemble import EnsembleSampler
```

A minimal run (a 3-dimensional Gaussian likelihood with uniform priors):

```python
import numpy as np
from eryn.ensemble import EnsembleSampler
from eryn.priors import ProbDistContainer, UniformDistribution

def log_like_fn(x, mu, invcov):
    diff = x - mu
    return -0.5 * diff @ invcov @ diff

ndim, nwalkers = 3, 16
priors = ProbDistContainer({f"x{i}": UniformDistribution(-5.0, 5.0) for i in range(ndim)})
sampler = EnsembleSampler(nwalkers, ndim, log_like_fn, priors, args=[np.zeros(ndim), np.eye(ndim)])

start = priors.rvs(size=(nwalkers,))
state = sampler.run_mcmc(start, 100, progress=False)

# chain shape: (nsteps, ntemps, nwalkers, nleaves_max, ndim) = (100, 1, 16, 1, 3)
chain = sampler.get_chain()["model_0"]
```

See [examples notebook](https://github.com/lisa-analysis-tools/Eryn/blob/main/examples/Eryn_tutorial.ipynb) for more info. If you do not know the number of sources in your data, go on with the [group stretch tutorial](https://github.com/lisa-analysis-tools/Eryn/blob/main/examples/Group_stretch_tutorial.ipynb). You can also navigate the [Documentation](https://lisa-analysis-tools.github.io/Eryn/index.html) pages: the page "Ensemble" shows how to store a run and go on with it, and how to tell whether it has converged.


### Prerequisites

Eryn is pure Python (it ships no compiled code). Its main dependencies are `numpy`, `scipy`, `h5py` (for the HDF5 backend), `tqdm`, `matplotlib`, `corner`, `pandas` and `seaborn` (the plotting utilities, imported with the sampler), and `gpubackendtools` (the array backend of the deprecated `ParaEnsembleSampler`). The full list is in `pyproject.toml`. `cupy` is optional: when it is installed, some classes can keep their arrays on the GPU.

### Installing

If you are not planning to develop the code, you can just install the latest version with the pip installation technique given above. Otherwise, you can just clone the repo and run `pip install .` inside of the Eryn directory. To run tests on Eryn during development, you can run the following in the main Eryn directory:
```
python -m unittest discover
```


## Running the Tests

In the main directory of the package run in the terminal:
```
python -m unittest discover
```


## The packages

You can use Eryn on its own, for any kind of data. It is also the sampler of a family of packages for the analysis of data from LISA. For those, install `lisaanalysistools` with a few extras, and you get the others with it.

| Package | Import | What it is for | Install it yourself? |
|---|---|---|---|
| [lisaanalysistools](https://lisa-analysis-tools.github.io/lisa-analysis-tools/) | `lisatools` | detector, noise, signals, likelihoods, global fit | **yes** |
| [gbgpu](https://lisa-analysis-tools.github.io/GBGPU/) | `gbgpu` | waveforms of galactic binaries | comes with the extra `gb` |
| [bbhx](https://lisa-analysis-tools.github.io/BBHx/) | `bbhx` | waveforms of black hole binaries | comes with the extra `mbhb` |
| **eryn** (this one) | `eryn` | the sampler: tempering, changing numbers of sources | comes along. Useful on its own, also outside LISA |
| [gpubackendtools](https://lisa-analysis-tools.github.io/GPUBackendTools/) | `gpubackendtools` | the CPU and GPU code that all of them share | comes along |
| [FastEMRIWaveforms](https://github.com/BlackHolePerturbationToolkit/FastEMRIWaveforms) | `few` | waveforms of extreme mass-ratio inspirals; a separate project | only for EMRIs |
| [LATW](https://github.com/lisa-analysis-tools/LATW) | | the tutorials, as notebooks | to work through them |


## Contributing

Please read [CONTRIBUTING](https://github.com/lisa-analysis-tools/Eryn/blob/main/CONTRIBUTING.md) for details on our code of conduct, and the process for submitting pull requests to us. See [CONTRIBUTORS](https://github.com/lisa-analysis-tools/Eryn/blob/main/CONTRIBUTORS.md) for those that have authored code for and contributed to Eryn.

## Versioning

We use [SemVer](http://semver.org/) for versioning. For the versions available, see the [tags on this repository](https://github.com/lisa-analysis-tools/Eryn/tags).

## Citation

When using this package, please cite at minimum the following sources:

```
@article{Karnesis:2023ras,
    author = "Karnesis, Nikolaos and Katz, Michael L. and Korsakova, Natalia and Gair, Jonathan R. and Stergioulas, Nikolaos",
    title = "{Eryn : A multi-purpose sampler for Bayesian inference}",
    eprint = "2303.02164",
    archivePrefix = "arXiv",
    primaryClass = "astro-ph.IM",
    month = "3",
    year = "2023"
}

@software{michael_katz_2023_7705496,
  author       = {Michael Katz and
                  Nikolaos Karnesis and
                  Natalia Korsakova},
  title        = {lisa-analysis-tools/Eryn: first full release},
  month        = mar,
  year         = 2023,
  publisher    = {Zenodo},
  version      = {v1.0.0},
  doi          = {10.5281/zenodo.7705496},
  url          = {https://doi.org/10.5281/zenodo.7705496}
}

@ARTICLE{2013PASP..125..306F,
       author = {{Foreman-Mackey}, Daniel and {Hogg}, David W. and {Lang}, Dustin and {Goodman}, Jonathan},
        title = "{emcee: The MCMC Hammer}",
      journal = {\pasp},
     keywords = {Astrophysics - Instrumentation and Methods for Astrophysics, Physics - Computational Physics, Statistics - Computation},
         year = 2013,
        month = mar,
       volume = {125},
       number = {925},
        pages = {306},
          doi = {10.1086/670067},
archivePrefix = {arXiv},
       eprint = {1202.3665},
 primaryClass = {astro-ph.IM},
       adsurl = {https://ui.adsabs.harvard.edu/abs/2013PASP..125..306F},
      adsnote = {Provided by the SAO/NASA Astrophysics Data System}
}

```

Depending on which proposals are used, you may be required to cite more sources. Please make sure you do this properly. 

## License

This project is licensed under the Apache License 2.0 - see the [LICENSE](https://github.com/lisa-analysis-tools/Eryn/blob/main/LICENSE) file for details.

## Acknowledgments

* We wish to thank S. Babak, M. Le Jeune, S. Marsat, T. Littenberg, and N. Cornish for their useful comments and very fruitful discussions. 
* N Stergioulas and N Karnesis acknowledge  support from the Gr-PRODEX 2019 funding program (PEA 4000132310).
