# Demag prediction tests and benchmarks

For solver usage, supported models and settings, see the
[running guide](../docs/running.rst) and
[configuration reference](../docs/configuration.rst).
[Performance and validation](../docs/validation.rst) describes the tested scope.

These notes cover test commands and experimental diagnostics. Default build
directories used by the scripts are `build-a100` and `build-a100-double`;
use their `--build-dir` options when following the installation guide's
`build-single` / `build-double` layout. Run `--help` before launching a suite.
Shell suites may assume the default build names; check their variables first.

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

See the configuration reference for activation, tolerances and response-margin
assumptions. Set `MUMAXPLUS_DEMAG_SUBSPACE=1` before creating a new world and
enable prediction. This experiment is not part of the public performance plots.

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
See the [validation page](../docs/validation.rst) for recorded results and known
single-precision limitations. Check timestep and field-tolerance convergence
for each new problem.
