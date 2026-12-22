Normalizing-Flow Proposals
==========================

The ``eryn.flows`` subpackage provides backend-agnostic infrastructure for
normalizing-flow MCMC proposals.  A flow is trained on samples that approximate
the target (offline, from a prior run, or online, harvested from the live cold
chain) and is then used as an independence proposal: it draws candidate points
from the learned density with the exact log-density required for a valid
Metropolis-Hastings correction.

Installation
------------

The pure-Python core of ``eryn.flows`` (the :class:`~eryn.flows.Flow` ABC,
transforms, conditioning, and executors) ships with Eryn and imports no heavy
dependencies.  The PyTorch backend (:class:`~eryn.flows.ZukoFlow`,
:class:`~eryn.flows.WhiteningTransform`) requires the optional ``flow`` extra,
which installs ``torch`` and ``zuko``::

    pip install eryn[flow]

Importing ``eryn.flows`` never triggers a torch import; the backend is loaded
lazily on first use (see :func:`~eryn.flows.get_flow_wrapper`).

Architecture
------------

The subpackage is organised around a small set of seams:

- **Flow ABC and backends.**  :class:`~eryn.flows.Flow` is the abstract base
  class.  Concrete backends subclass it; :class:`~eryn.flows.ZukoFlow` (the
  ``zuko`` backend) is the implementation available today, and a ``jax`` /
  ``flowjax`` backend is planned.  :func:`~eryn.flows.get_flow_wrapper` is the
  lazy factory that returns a backend flow class without importing torch at
  module load time.
- **Data transforms.**  :class:`~eryn.flows.DataTransform` is an invertible
  preprocessing transform that exposes its exact log-determinant Jacobian term,
  which is required for a correct MH acceptance factor.
  :class:`~eryn.flows.IdentityTransform` is the no-op default;
  :class:`~eryn.flows.WhiteningTransform` is a periodic-aware per-condition
  whitening preprocessor;
  :class:`~eryn.flows.MultimodalWhiteningTransform` whitens every mode of a
  condition with its own map (see `Multimodal posteriors`_).
- **Conditioning.**  :class:`~eryn.flows.ConditioningStrategy` is the protocol
  for encoding discrete condition ids (e.g. reversible-jump leaf counts) as
  context vectors; :class:`~eryn.flows.OneHotLeafConditioning` is the default
  one-hot implementation.
- **Trainer executors.**  :class:`~eryn.flows.TrainerExecutor` is the seam
  between sampling and training.  :class:`~eryn.flows.InlineExecutor` fits in the
  sampler process, while :class:`~eryn.flows.ProcessExecutor` trains a clone of
  the flow in a spawned worker process so sampling is never blocked.
- **Moves.**  The proposals themselves live in ``eryn.moves``:
  :class:`~eryn.moves.ConditionalFlowMove` (online or offline flow proposal),
  :class:`~eryn.moves.FlowGaussianMove` (a flow on a subset of the parameters
  and a Gaussian random walk on the rest, in one proposal) and
  :class:`~eryn.moves.IndependentProposalMove` (a generic independence proposal
  used as a baseline, e.g. with a GMM).

Quickstart
----------

**Offline** — fit a flow on existing samples, then propose with it::

    import numpy as np
    from eryn.flows import ZukoFlow
    from eryn.moves import ConditionalFlowMove

    flow = ZukoFlow(dims=4, device="cpu", seed=0)
    flow.fit({0: training_samples}, n_epochs=100, batch_size=512)

    fmove = ConditionalFlowMove(flow, branch_name="x")
    fmove.active_condition = 0
    # pass fmove into EnsembleSampler(..., moves=[(fmove, weight), ...])

**Online** — train in a background process while sampling, hot-loading new
weights as they land::

    from eryn.flows import ProcessExecutor
    from eryn.moves import ConditionalFlowMove, StretchMove

    with ProcessExecutor(flow, epochs_per_round=15, min_train_samples=2000) as ex:
        flow_move = ConditionalFlowMove(flow, "x", executor=ex, harvest_every=5)
        # mix with StretchMove to stay ergodic while the flow learns:
        # moves = [(StretchMove(), 0.7), (flow_move, 0.3)]
        # run the sampler inside the `with` block; ConditionalFlowMove harvests the cold
        # chain into the executor and polls for new versioned weights.

**Restarting a run** — give the executor a ``save_path`` and it writes the
latest fit there after every round.  An executor built on a ``save_path`` that
already holds a checkpoint picks up from it: the move proposes from the saved
flow from its first step, the version counter continues, and the data
transform stays frozen::

    ex = ProcessExecutor(flow, save_path="flow_ckpt.h5", min_train_samples=2000)

The flow passed in must have the architecture that wrote the checkpoint (a
mismatch raises).  The training samples are not saved, so the first fit after
a restart sees only what was harvested since: ``min_train_samples`` sets how
many samples that is.  Pass ``resume=False`` to ignore the file and start from
the given flow.

**Training rounds that start anew** — by default each round goes on from the
weights of the round before.  The harvested rows are correlated snapshots of a
few walkers, and over many rounds a large network learns those tracks instead
of the distribution: its density is high on the rows it has seen and low where
the walkers are now, and the move stops being accepted.  The early stopping
inside a round cannot undo what earlier rounds did.  The sign is in the
diagnostics: the best epoch of every round is the first, and the validation
loss stays above what a unit Gaussian gives in the latent space
(``0.5 * ndim * (1 + log(2 * pi))``).  ``restart_network_every=K`` makes every
``K``-th round (``1``: every round) start from the network as it was
constructed; the data transform and the buffer are kept::

    ex = ProcessExecutor(flow, restart_network_every=1, epochs_per_round=150,
                         fit_kwargs=dict(patience=30, val_split="temporal"))

A round that starts anew has to learn everything in that round, so give it
enough epochs, with ``patience`` to stop it; it costs a full training per
round.  The setting can be changed during a run with
``executor.tune(restart_network_every=...)``.

Multimodal posteriors
---------------------

One mean and one covariance per condition describe a multimodal posterior
badly: after whitening, its modes are thin slivers far apart in the latent
space, and the flow fits them poorly.
:class:`~eryn.flows.MultimodalWhiteningTransform` replaces
:class:`~eryn.flows.WhiteningTransform` for such cases, with the same
constructor arguments::

    from eryn.flows import MultimodalWhiteningTransform, ZukoFlow

    transform = MultimodalWhiteningTransform(ndim=11, periodic={5: (0.0, 2 * np.pi)})
    flow = ZukoFlow(dims=11, data_transform=transform, conditioning=...)

At every fit it finds the modes of each condition and whitens each mode with
its own map:

- A column is cut where two neighbouring clumps of values are separated by an
  empty gap wider than ``trim`` (default 5) times the spread of the wider
  clump.  The cuts of all columns divide the space into cells.  Nothing is
  assumed about which columns are multimodal, or how.
- A cell is a mode when it holds at least ``min_rows`` distinct rows (default
  ``10 * ndim``).  Rows farther than ``trim`` robust standard deviations from
  the median of their mode are left out of its map.
- The flow is then a mixture over the modes of one network density: a point
  has the weight of the mode whose cell it lies in times the density through
  that mode's map, and zero density in a cell without a mode.

Two consequences are worth knowing when reading a run:

- A draw is made for one mode.  If it lands outside the cell of that mode it is
  **void**: :meth:`~eryn.flows.ZukoFlow.sample_and_log_prob` returns it with
  ``log_prob = NaN`` and the Metropolis-Hastings step rejects it.  This keeps
  the proposal exact; the cost is the share of void draws, which is small when
  the modes are well separated and grows for the tempered (wider) proposals of
  hot chains.
- A walker in a cell without a mode (a mode not yet populated enough) has zero
  proposal density, so the flow move never moves it; the other moves do.  Once
  the trainer's buffer holds ``min_rows`` distinct rows there, the next refit
  makes it a mode.

``transform.fit_summary`` gives, per condition, the rows of each mode, the rows
left out and the columns that were cut.

Things to set and to expect:

- **Refit the transform with the flow.**  The modes are those of the rows of
  the last fit, and the flow trains only on rows that lie in them.  Give the
  executor ``refit_transform_every`` (``1`` refits at every round); its default
  fits the transform once and keeps it, which loses the rows of a chain that
  still moves.
- **What counts as two modes.**  The gap between two clumps must be empty and
  wider than ``trim`` times their spread.  With a few thousand rows, two
  Gaussian clumps have to be more than about 12 widths apart, centre to
  centre, for that; closer ones stay one mode.
- **Cost.**  A proposal makes one network pass per mode of the condition
  (measured on 11 parameters: 1.4 times a plain proposal with two modes, 2
  times with four).  Fitting the transform takes about 0.1 s per condition on
  6000 rows and 1.4 s on 200000.
- **Restarting.**  A checkpoint written with another data transform is refused
  at start (a checkpoint carries its transform, and would silently replace the
  one you configured): start in a new folder, or pass ``resume=False``.  The
  same holds for the settings of the transform: a resumed run keeps the
  ``trim``, ``min_rows`` and ``min_side`` its checkpoint was written with.
- Gradients (:meth:`~eryn.flows.ZukoFlow.log_prob_and_grad`, hence
  :class:`~eryn.moves.FlowNUTSMove`) are not available with this transform.

Examples
--------

Two runnable scripts demonstrate the full workflow:

- ``examples/flow_proposal_benchmark.py`` — offline go/no-go gate comparing a
  frozen flow against ``StretchMove`` and a GMM baseline on
  ESS-per-likelihood-eval.
- ``examples/flow_online_training_toy.py`` — the smallest end-to-end online
  loop (harvest cold chain, train in a second process, hot-load weights).

API Reference
-------------

Flow Base Classes
~~~~~~~~~~~~~~~~~~

.. autoclass:: eryn.flows.Flow
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.flows.FlowHistory
    :members:
    :show-inheritance:

.. autoclass:: eryn.flows.FlowProposalDistribution
    :members:
    :show-inheritance:
    :inherited-members:

Backend Factory
~~~~~~~~~~~~~~~

.. autofunction:: eryn.flows.get_flow_wrapper

Torch Backend
~~~~~~~~~~~~~

Requires the ``flow`` extra (``pip install eryn[flow]``).

.. autoclass:: eryn.flows.ZukoFlow
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.flows.WhiteningTransform
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.flows.MultimodalWhiteningTransform
    :members:
    :show-inheritance:
    :inherited-members:

.. autofunction:: eryn.flows.modes.gap_cuts

.. autoclass:: eryn.flows.modes.ModeTable
    :members:

Data Transforms
~~~~~~~~~~~~~~~

.. autoclass:: eryn.flows.DataTransform
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.flows.IdentityTransform
    :members:
    :show-inheritance:
    :inherited-members:

Conditioning
~~~~~~~~~~~~

.. autoclass:: eryn.flows.ConditioningStrategy
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.flows.OneHotLeafConditioning
    :members:
    :show-inheritance:
    :inherited-members:

Trainer Executors
~~~~~~~~~~~~~~~~~~

.. autoclass:: eryn.flows.TrainerExecutor
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.flows.InlineExecutor
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.flows.ProcessExecutor
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.flows.FlowSpec
    :members:
    :show-inheritance:

.. autoclass:: eryn.flows.WorkerConfig
    :members:
    :show-inheritance:

.. autoexception:: eryn.flows.TrainerError
    :members:
    :show-inheritance:

Flow Moves
~~~~~~~~~~

.. autoclass:: eryn.moves.ConditionalFlowMove
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.moves.FlowGaussianMove
    :members:
    :show-inheritance:

.. autoclass:: eryn.moves.FlowNUTSMove
    :members:
    :show-inheritance:
    :inherited-members:

.. autoclass:: eryn.moves.IndependentProposalMove
    :members:
    :show-inheritance:
    :inherited-members:
