Performance and validation
==========================

Exact multi-GPU execution and checked prediction are measured separately.
Prediction changes how the demag field is evaluated, so a speedup alone is
not an accuracy result. Hardware, precision, grid and timestep must match when
comparing runs.

Full dynamics
-------------

.. image:: diagrams/plots/01_timestep_time.png
   :alt: Full dynamics timings on one and two A100 GPUs

The plotted relaxation run uses a 512×512×32 grid, 2 nm cubic cells, DOUBLE,
fixed-step Fehlberg at 0.05 ps, and two A100 SXM4 80 GB GPUs with NVLink.
It uses three batches of 20 steps after 10 warmup steps. Timings include GPU
completion and the span across ranks, excluding setup and state downloads.
Checked prediction uses ``atol=1e-6 T`` and ``rtol=1e-4``.

.. list-table:: Median time per full timestep
   :header-rows: 1

   * - Mode
     - ms/step
     - Speedup
   * - Fork, exact, one GPU
     - 122.91
     - 1.00×
   * - Fork, exact, two GPUs
     - 71.17
     - 1.73×
   * - Fork, checked polynomial, two GPUs
     - 22.94
     - 5.36×

This figure compares modes of the fork, not an upstream build. Its inputs and
settings are recorded in ``diagrams/plots/plot_data.csv`` and
``diagrams/plots/plot_sources.json``. Small grids and thin films can be slower
on two GPUs. Results from different runs or precisions should not be combined
into one speedup ratio.

A separate DOUBLE comparison against upstream mumax⁺ used two 512×512×8
models with 2 nm cells, fixed 0.05 ps steps, and 150 ps of evolution:

.. list-table:: Complex dynamics comparison
   :header-rows: 1

   * - Model
     - Upstream, one GPU (ms/step)
     - Checked polynomial, two GPUs (ms/step)
     - Speedup
     - Final maximum vector error in m
   * - Spin waves
     - 45.44
     - 10.36
     - 4.39×
     - 4.62e-9
   * - Nine skyrmion tubes
     - 51.69
     - 15.48
     - 3.34×
     - 1.29e-9

The saved report is ``benchmarks/data/complex_dynamics_double.json``.
These runs use identical initial arrays and timesteps. Timings include first-step
lazy setup but exclude snapshot downloads, unlike the warmed figure above.
Five sampled states gave maximum vector differences of 2.02e-8 and 7.13e-8,
respectively. This checks agreement at the same timestep; it is not an
independent timestep-convergence result. Revisions were upstream
``20d8980f3edfddfb1952f0f4bdfad92478d3ba0d`` and fork
``9a68e862011a24b9d512f69d0b3426e88317fb3c``.

Accuracy scope
--------------

The prediction validation suite compares exact and predicted trajectories at
matched times, against both a finer exact reference and exact demag at the same
timestep. It samples intermediate states as well as endpoints, and checks
history resets, exact retries and agreement between MPI ranks.

The tested DOUBLE cases passed a maximum magnetization-vector error limit of
1e-4 for both predictors. They include 3D dynamics and Standard Problem 4a/4b,
with a 1 ns switching trajectory. The largest error against a finer exact
reference was 2.72e-5. Source-space tests also checked skipped fields against
exact evaluations; no field audit failed. Its assumed floating-point response
margin remains an assumption, not a formal certificate.

SINGLE has not passed the complete strict suite. In the 1 ns SP4b case,
maximum sampled errors against the finer exact reference reached 6.12e-4
with exact demag, 4.10e-4 with polynomial prediction and 5.99e-4 with
source-space prediction. Predictor differences from same-timestep exact runs
also exceeded 1e-4. Endpoint-only comparisons missed these larger transient
errors. Use DOUBLE for this accuracy scope.

The supplied Standard Problem 4 tests use the
`NIST problem specification <https://www.ctcms.nist.gov/~rdm/std4/spec4.html>`_
and a shared relaxed initial state. They compare solver trajectories;
they do not certify agreement with every published reference solution.

Checking a new simulation
-------------------------

1. Save one initial state and use it for all runs.
2. Run exact demag at the intended timestep and at smaller timesteps.
3. Compare prediction with exact demag at the same timestep and against the
   converged reference, at several times along the trajectory.
4. Tighten field tolerances and check observables such as phase, wall position
   or switching time as appropriate for the problem.
5. Measure performance with profiling and source audits disabled, recording
   precision, model settings and predictor counters.

A small field error at a checked endpoint does not bound the full trajectory.
Exact retries also cannot make an unstable fixed timestep accurate.
See :doc:`development` for the validation and comparison scripts.
