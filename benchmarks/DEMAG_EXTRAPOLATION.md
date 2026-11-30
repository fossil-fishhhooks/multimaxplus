# Checked demag extrapolation

Enable with `MUMAXPLUS_EXTRAPOLATE_DEMAG=1`. Exact demag remains the default.
The predictor is limited to the existing fixed-step Fehlberg, single ordinary
ferromagnet, deterministic case with static Ms, no PBC, and no magnetoelastic or
cross-magnet fields. Anisotropy, DMI, and spatial/time-dependent bias use the
existing general field assembly: only self-demag is predicted, while the other
fields are evaluated normally at each RK stage. The simple fused path remains
available when those extra terms are absent.
Configure a single solver with
`solver.configure_demag_extrapolation(True, atol=1e-6, rtol=1e-4)`.
Pass `False` to disable it. Read `solver.demag_extrapolation` for the settings
on this rank. Explicit configuration overrides the environment.
Compatible consecutive `steps(n)` and `run(duration)` calls reuse history,
including across read-only snapshots. Edits to magnetization, material parameters,
the demag operator or timestep restart warmup. After changing external data
captured by a Python field function, call `solver.invalidate_demag_history()`.
Callbacks registered after each step and adaptive timestepping use exact demag. This change does not add adaptive dt.

Six exact step-boundary samples prime a degree-five residual predictor. The
self-cell term is evaluated from the current magnetization at every stage.
Once primed, every candidate step gets an additional exact demag evaluation at
its final state. Accept the prediction only when

`max_cell |B_pred - B_exact| <= atol + rtol * max_cell |B_exact|`.

Only magnetic cells participate. Slab maxima are reduced across MPI ranks;
all ranks use the same decision. Settings that differ between ranks use the
smallest tolerances, and checking is enabled if any rank enables it.

An accepted check retains its exact field for stage 0 of the next step at the
same time and unchanged revision. Moving the field transfers its buffers without
a GPU copy. History invalidation and rejected steps discard this cache.
The `reused` counter reports saved solves; `exact` counts actual evaluations.

A failed check restores the starting magnetization and time, retains exact boundary samples,
and repeats the entire step at the SAME dt using exact demag at every stage.
This exact retry is not checked again, preventing a retry loop. The next step can predict again immediately from the retained samples. It does not fix an unstable exact-RK dt.

Settings (read when an advance creates its predictor):

| Variable | Default | Meaning |
| --- | --- | --- |
| `MUMAXPLUS_DEMAG_ATOL` | `1e-6` | Absolute B-field tolerance, tesla |
| `MUMAXPLUS_DEMAG_RTOL` | `1e-4` | Relative field tolerance |
| `MUMAXPLUS_DEMAG_CHECK` | `1` | Set `0` for original unchecked prediction |

These are provisional field tolerances, not certified magnetization-error
bounds. The endpoint check cannot bound all intermediate-stage errors or
accumulated trajectory error. Keep using finer exact references to validate a
particular problem. No automatic timestep or check-interval adaptation is added.
The check requires another FFT solve; it is not a free parallel error estimate.

With step profiling enabled, `demag-checks`, `demag-retries`, and
`demag-check-ratio` report checks, exact retries, and the largest error/limit
ratio for that step. A ratio above one rejects the candidate. `demag-check`
is inclusive of its exact/predicted evaluations, not an additional independent
cost to add to the nested demag timings.

## Experimental nearby-cell correction

Pass `near=True` to `configure_demag_extrapolation`, or set
`MUMAXPLUS_DEMAG_NEAR=1` for environment-controlled solvers. Both benchmark
scripts accept `--near`. This precomputes the 27 Newell tensors and evaluates
their contribution inside the residual-save and prediction kernels.
Each source uses its own Ms; cells outside the grid or geometry contribute zero.
History memory and the endpoint-check schedule are unchanged. Switching this
setting restarts history. MPI ranks use the stencil if any rank requests it.

Compare otherwise identical runs with and without `--near`, inspecting timings,
retry counts, and magnetization errors. Accuracy improvements and speed depend
on the problem and the cost of the stencil.

## Accuracy and regression coverage

After building, run `bash benchmarks/check_demag_control.sh OUTPUT_DIRECTORY`.
It checks activation, forces rollback/retry with zero tolerances, compares exact
references, exercises single-GPU and two-GPU thin/uneven layouts, samples reversal,
a domain-wall initial state, low-damping spin-wave initial state, two materials,
an elliptical mask, anisotropy plus DMI, spatial/time-dependent bias, a different
cell size, and a longer reversal trajectory.
Rank counts/check/retry agreement is checked after MPI jobs finish. Runtime
assertions test control flow; inspect each `errors.csv` for physical accuracy.
No general accuracy threshold is assumed.

Individual accuracy runs accept `--case`, `--cellsize-nm`, `--atol`, `--rtol`,
`--unchecked`, and `--expect-retry`. `--max-error` optionally limits maximum
magnetization difference against the finest exact reference. The zero-tolerance
case tests fallback even when ordinary single-precision rounding sets the floor.

## Performance

Run `python benchmarks/benchmark_extrapolation.py --output OUTPUT_DIRECTORY`
directly, not through MPI. It launches exact one-GPU, exact two-GPU, unchecked
extrapolation two-GPU, and checked extrapolation two-GPU jobs. `--case`,
`--cellsize-nm`, `--atol`, and `--rtol` select the same model and tolerances.
The untimed probe verifies activation using `solver.demag_stats`, a per-rank
snapshot of cumulative exact self-field evaluations, predictions, endpoint checks
and retries during solver steps. Checks include one prediction and one exact
evaluation. Take the difference of two snapshots to measure an interval.
Timed batches continue from warmup with profiling off. The CSV records counter
deltas, and timings include CUDA completion and the single-host span across ranks.
