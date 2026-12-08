Running simulations
===================

Multimaxplus uses the ``mumaxplus`` Python API. Existing scripts run on one GPU
by default. Set up the build and library paths as described in :doc:`install`.

A small example
---------------

Save this as ``simulation.py``:

.. code-block:: python

   from mumaxplus import World, Grid, Ferromagnet

   world = World(cellsize=(2e-9, 2e-9, 2e-9))
   magnet = Ferromagnet(world, Grid((64, 64, 8)))
   magnet.msat = 800e3
   magnet.aex = 13e-12
   magnet.alpha = 0.02
   magnet.magnetization = (1, 0.1, 0)
   world.bias_magnetic_field = (0, 0, 0.01)

   solver = world.timesolver
   solver.set_method("Fehlberg")
   solver.adaptive_timestep = False
   solver.timestep = 0.05e-12
   solver.run(1e-12)
   print(magnet.magnetization.average())

Exact demag
-----------

On one GPU:

.. code-block:: bash

   python simulation.py

On two GPUs:

.. code-block:: bash

   mpirun --bind-to none -n 2 python simulation.py --multigpu

Exact demag is the default in both cases. The multi-GPU path distributes the
FFT calculation and, where supported, exchange and Runge–Kutta work. Pruned
FFTs and local RK updates are enabled automatically for eligible layouts.
Other layouts use the existing general paths.

The current MPI setup uses one server and one process per GPU. Every process
must see the same ordered GPU list: rank 0 selects visible device 0, rank 1
selects device 1. For example, set ``CUDA_VISIBLE_DEVICES=2,3`` for the whole job
to use those two devices. Do not expose just one different GPU to each rank.
Testing has concentrated on two GPUs; more ranks have not been validated.

All ranks must construct the same model and execute collective simulation and
field-evaluation calls in the same order. Use identical initial arrays or random
seeds. Evaluate a field on all ranks, then restrict file writing to one rank.
Launching two processes without ``--multigpu`` runs two independent simulations.
Scripts with their own argument parser must accept the flag too.

Checked polynomial demag
------------------------

To enable prediction, add this before advancing the solver:

.. code-block:: python

   solver.configure_demag_extrapolation(True, atol=1e-6, rtol=1e-4)

Or leave the script unchanged and use:

.. code-block:: bash

   MUMAXPLUS_EXTRAPOLATE_DEMAG=1 mpirun --bind-to none -n 2 \
       python simulation.py --multigpu

Prediction also works on one GPU. Explicit solver configuration takes priority
over the environment. Pass ``False`` to disable it.

The polynomial uses six exact boundary samples. It evaluates the self-cell
field directly and predicts the remaining field at RK stages. An exact endpoint
check accepts the step only when

.. math::

   \max_i |B_{\mathrm{pred},i}-B_{\mathrm{exact},i}|
   \leq \mathrm{atol}+\mathrm{rtol}\max_i |B_{\mathrm{exact},i}|.

A failed check repeats the step with exact demag at the same timestep. An
accepted check field can be reused at the next step. Compatible consecutive
``steps()`` and ``run()`` calls retain history, including across read-only
snapshots. Public field evaluations still return exact fields.

Supported prediction cases use fixed-step Fehlberg or Tsit5, one ordinary ferromagnet,
static saturation magnetization, no periodic boundaries and no coupled elastic
motion. Anisotropy, DMI and spatial or time-dependent applied fields are supported.
Adaptive stepping, after-step callbacks and unsupported models use exact demag.
This restriction applies to prediction; the exact solver can still use adaptive
stepping, including coordinated decisions in the supported local RK path.

The tolerances control an endpoint field comparison, not accumulated
magnetization error or switching time. Compare against finer exact trajectories
for a new problem. Double precision is recommended for strict accuracy work;
see :doc:`validation` for the tested scope and single-precision limitations.

Choosing Tsit5
--------------

``solver.set_method("Tsit5")`` selects the Tsitouras 5(4) method. Fehlberg remains
the default. Tsit5 uses FSAL reuse for deterministic ordinary-ferromagnet
stepping with exact fields. State or parameter edits invalidate the cached
starting derivative. Stochastic, custom-equation and after-step callback paths
compute every stage. Data captured by a Python function require explicit
invalidation after an external edit, as for predictor history.

With checked polynomial prediction, Tsit5's final stage evaluates exact demag
and uses it for both the endpoint check and the cached derivative. Only accepted
endpoints enter history. A failed check rolls back and repeats the step with
exact fields. Unchecked polynomial and source-space prediction still evaluate
all seven stages without FSAL reuse. In step profiles, the shared endpoint FFT
is part of the final RHS timing; the check does not run another FFT.

History and counters
--------------------

Model and state changes invalidate predictor history. After changing external
data captured by a Python field function, also call:

.. code-block:: python

   solver.invalidate_demag_history()

``solver.demag_extrapolation`` reports settings on this rank.
``solver.demag_stats`` reports cumulative exact evaluations, predictions,
checks, retries and reused endpoint evaluations. Subtract snapshots of these counters to
measure an interval. A check includes an exact evaluation; the counters are
not separate costs to add together.

See :doc:`configuration` for all settings, including experimental predictors.
