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

## Final collection and Standard Problem 4

Run `bash benchmarks/collect_final.sh OUTPUT /workspace/mumaxplus-original`
from the configured SDK environment after building both checkouts.
It prepares one shared relaxed state using the repository's SP4 initialization,
then uses that state for all implementations and both applied fields.
The 128×32×1 grid represents a 500×125×3 nm film, Ms=800 kA/m,
A=13 pJ/m, alpha=0.02, and gamma=2.211e5/mu0.
Specification: https://www.ctcms.nist.gov/~rdm/std4/spec4.html

Accuracy uses exact references at dt/4 and dt/2 and sampled states at 100 ps
and 1 ns. A provisional maximum magnetization vector-error limit of 1e-4
is enforced against dt/4. Inspect convergence too; this is an internal solver
comparison starting from an S-state prepared as in the existing example.
Published NIST reference trajectories are not part of this comparison.
Performance collection runs after accuracy validation and includes an
upstream one-GPU build on the large 3D workloads. SP4 contributes accuracy results to the public figures.
A failed SP4 accuracy check is recorded in validation.txt; independent jobs
continue and diagnostic data are archived. Any failed accuracy check stops
performance collection and returns a nonzero exit code. The threshold remains 1e-4. Upstream counters are
unavailable and appear empty. Setup, minimization, and state downloads are
excluded from per-step timings. Batches continue along one trajectory.
Large 512×512×32 and 1024×1024×32 runs retain the synthetic relaxation model.

The collection is archived as OUTPUT.tar.gz. Extract it locally and run
`python docs/diagrams/plots/make_plots.py EXTRACTED_DIRECTORY` to replace
the runtime/speedup figures and add a standard-problem accuracy figure plus a source table.
The user-facing collection includes upstream, exact one/two GPU execution, and
checked extrapolation. Experimental nearby-cell runs and unchecked prediction
are excluded from these figures.
Existing local-RK and breakdown figures remain historical until new profiling
data are collected for them.

## Investigating a reference discrepancy

Use `--exact-only --dt-ps 0.05 --times-ps 1000` with the same shared initial
state to test exact dt=0.0125, 0.025, and 0.05 ps. Repeat on one and two GPUs.
Compare saved states with `python benchmarks/compare_snapshots.py DIR [DIR ...]`.
The report compares all states at matching endpoints and checks grid, cell size,
geometry, model and initial-state identity before reporting vector errors.
It also reports magnetization normalization error and worst-error cell indices.
A finer timestep is a candidate reference until convergence is demonstrated.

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


## Initial precision audit

Run `python benchmarks/initial_precision.py --initial-state STATE.npy --output AUDIT_DIR`
to compare the loaded SP4 field-2 state, represented parameters, demag/exchange
fields, effective field and torque in SINGLE and DOUBLE builds. The default
build directories are build-a100 and build-a100-double. The audit advances no
timesteps and writes the fields, initial-errors.csv, and per-precision summaries.
Relative field errors use the maximum double-precision vector magnitude as
their scale. The CPU LLG check uses each run's own stored magnetization,
effective field, alpha and gamma; it diagnoses torque arithmetic consistency.

Timing runs accept `--precision DOUBLE --build-dir build-a100-double`.
An upstream comparison at that precision also requires an upstream double build
selected with --original-build-dir. Reports and plots record the precision.

## Source-space experiment

Set `MUMAXPLUS_DEMAG_SUBSPACE=1` before creating the world, and enable demag
extrapolation through the usual solver setting. This selects a source-space
basis instead of the time polynomial. Existing eligibility restrictions apply:
one deterministic ordinary ferromagnet, fixed-step Fehlberg, static Ms, no PBC
or magnetoelastic coupling. This version supports one or two GPUs and the
self-cell correction only. Changing the environment requires a new world.

The predictor stores an exact reference and up to six orthonormal changes in
physical magnetization, with their matching far-field responses. Fitting and
basis arithmetic use double precision. Each stage checks the maximum source
residual using an offset-sum Frobenius-norm bound from the actual demag kernel.
Failed stages are solved exactly and extend the basis. A full basis restarts
at the current exact state on its next miss. There is no scheduled endpoint
FFT, and public field evaluations remain exact.

Source-space defaults are atol=1e-8 T and rtol=1e-6, tighter than the polynomial
defaults of 1e-6 T and 1e-4. The original shared defaults passed individual
field checks but exceeded 1e-4 magnetization error on a 1 ns SP4b trajectory.
Explicit tolerances still override these defaults. Very strict budgets can
force all stages to use exact demag, especially in single precision.

The floating-point allowance is provisional. `MUMAXPLUS_SUBSPACE_RESPONSE_MARGIN`
sets the assumed maximum error per stored exact response in tesla (default
1e-7 for single, 1e-12 for double). Its amplification through basis updates is
included in acceptance. These assumptions are not a rigorous FFT error bound.
`MUMAXPLUS_SUBSPACE_AUDIT=1` solves would-be skipped stages exactly too, checks
their field errors against both the bound and tolerance, and falls back to the
exact field on a failure. Audits therefore cannot measure speed.

Run `benchmarks/subspace_demag_smoke.py` on one GPU or through two-rank MPI with
`--multigpu`; it audits field errors, compares trajectories, forces exact
fallback, and checks history reset. It accepts `--precision DOUBLE` and
`--build-dir build-a100-double`. After correctness checks pass, use
`benchmarks/benchmark_extrapolation.py --modes exact2 extrapolated2 subspace2
--output OUTPUT_DIRECTORY` directly with Python. The new mode is not part of
the default timing sweep. In subspace mode, stats `checks` counts stage
queries and `retries` counts audit failures, not repeated timesteps. With
audits disabled, `exact + predicted` equals the number of RK-stage queries.

## Accuracy gates before release

`bash benchmarks/validate_demag.sh OUTPUT_DIRECTORY [SP4_INITIAL.npy]` checks both
predictors in DOUBLE and SINGLE, including standard problems 4a/4b, a 1 ns
switching trajectory, and several 3D models. Both builds must already exist.
`PRECISIONS=DOUBLE` selects only the double-precision part for a first run.
Results and failed job names are recorded in `validation.json`; a failed job
stops the suite. It does not run performance benchmarks.
Counters use the solver API without detailed GPU profiling by default; set
`MUMAXPLUS_PROFILE_STEPS=1` to also collect diagnostic check ratios.

The gates require maximum magnetization-vector error below 1e-4 against both
the finer exact reference and the exact solver at the same timestep. Exact
controls must pass the fine-reference gate too. Sixty-four matched checkpoints
per trajectory check transient errors as well as endpoints, and full states
are saved in `*-trajectory.npy`. Norm errors, field audits, exact fallback,
history invalidation and agreement of rank decisions are checked separately.
The smoke tests also compare audited and unaudited source trajectories and
exercise switching each predictor off and back on. A pinned-host-memory test
checks that upload buffers can be reused immediately after a copy returns.

These limits define this validation suite, not a universal accuracy guarantee.
The two-A100 validation passed this limit in DOUBLE for both predictors across
the tested 3D cases and standard problems 4a/4b. The largest trajectory error
against a finer exact reference was 2.72e-5; source-space error against the
same-timestep exact solver reached 1.87e-5. No source field audit failed.

SINGLE passed the other tested cases, but failed 1 ns SP4b. Maximum checkpoint
errors against the finer exact reference were 6.12e-4 for exact demag, 4.10e-4
for polynomial prediction and 5.99e-4 for source-space prediction. Predictor
errors against the same-timestep exact solver also exceeded the gate: 2.15e-4
and 1.32e-4 respectively. Endpoint-only comparisons hid these transient errors.
DOUBLE is the validated precision for this strict scope; SINGLE has not passed
the complete suite. This is not an unrestricted release accuracy claim.
Passing these tests does not turn the assumed subspace response margin into
a formal floating-point certificate, or make field tolerances bounds on
arbitrary switching times or accumulated trajectory errors.
Check both timestep and field-tolerance convergence for each new problem.
