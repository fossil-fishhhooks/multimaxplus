"""Save and compare exact/extrapolated fixed-step Fehlberg trajectories.

Single GPU: python benchmarks/demag_extrapolation.py
Two GPUs: mpirun -n 2 python benchmarks/demag_extrapolation.py --multigpu
Times and dt are in picoseconds. This is an accuracy experiment, not a benchmark.
Each endpoint starts afresh. Optional matched checkpoints use steps(n) calls
that preserve predictor history, without post-step callbacks.
"""

import argparse
import hashlib
import csv
import json
import os
import re
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np


def errors(actual, reference, geometry):
    """Maximum/RMS vector error over magnetic cells, accumulated in double."""
    delta = actual.astype(np.float64) - reference.astype(np.float64)
    squared = np.sum(delta * delta, axis=0)[geometry]
    if squared.size == 0 or not np.isfinite(squared).all():
        raise RuntimeError("Empty geometry or nonfinite magnetization difference")
    return float(np.sqrt(squared.max())), float(np.sqrt(squared.mean()))


def advance(solver, count, details=False):
    """Collect activation counters without flooding the terminal with profiles."""
    before = solver.demag_stats
    text = ""
    if os.environ.get("MUMAXPLUS_PROFILE_STEPS", "0") != "0":
        with tempfile.TemporaryFile(mode="w+b") as log:
            saved = os.dup(2)
            try:
                os.dup2(log.fileno(), 2)
                solver.steps(count)
            finally:
                os.dup2(saved, 2)
                os.close(saved)
            log.seek(0)
            text = log.read().decode(errors="replace")
    else:
        solver.steps(count)
    stats = {key: value-before[key] for key, value in solver.demag_stats.items()}
    ratios = list(map(float, re.findall(r"demag-check-ratio=([^ ]+)", text)))
    stats["check_ratio"] = max(ratios) if ratios else None
    if details:
        return stats
    return stats["exact"], stats["predicted"]


def advance_trace(solver, magnet, count, refinement, points):
    if not points:
        return advance(solver, count, details=True), None
    targets = np.unique(np.linspace(0, count // refinement, points + 1, dtype=int))[1:] * refinement
    totals = dict(exact=0, predicted=0, checks=0, retries=0, reused=0, check_ratio=None)
    states = []
    previous = 0
    for target in targets:
        stats = advance(solver, int(target)-previous, details=True)
        for key, value in stats.items():
            if key == "check_ratio":
                if value is not None:
                    totals[key] = value if totals[key] is None else max(totals[key], value)
            else:
                totals[key] += value
        states.append(magnet.magnetization.eval())
        previous = int(target)
    return totals, np.asarray(states)



CASES = ("relaxation", "reversal", "domain_wall", "spin_wave", "material", "shaped", "anisotropy_dmi", "dynamic_bias", "standard4a", "standard4b")


def demag_tolerances(predictor, atol=None, rtol=None):
    source = predictor in ("subspace", "subspace2")
    return (atol if atol is not None else (1e-8 if source else 1e-6),
            rtol if rtol is not None else (1e-6 if source else 1e-4))


def make_case(shape, case="relaxation", cellsize_nm=2.0, initial_state=None):
    """Construct a model, with a shared relaxed state for Standard Problem 4."""
    from mumaxplus import Ferromagnet, Grid, World

    nx, ny, nz = shape
    standard = case.startswith("standard4")
    cellsize = (500e-9 / nx, 125e-9 / ny, 3e-9 / nz) if standard else (cellsize_nm * 1e-9,) * 3
    world = World(cellsize)
    geometry = None
    if case == "shaped":
        yy, xx = np.ogrid[:ny, :nx]
        ellipse = ((xx + 0.5 - nx / 2) / (nx / 2))**2 + ((yy + 0.5 - ny / 2) / (ny / 2))**2 < 1
        geometry = np.broadcast_to(ellipse, (nz, ny, nx)).copy()
    magnet = Ferromagnet(world, Grid(tuple(shape)), geometry=geometry)
    magnet.msat = 8e5
    magnet.aex = 13e-12
    magnet.alpha = 0.1
    magnet.temperature = 0
    bias = (-0.15, 0.03, 0.005) if case == "reversal" else (-0.0246, 0.0043, 0.002)
    magnet.bias_magnetic_field = bias
    # Broadcasting keeps temporary arrays small on the performance grids.
    x = np.arange(nx)[None, None, :]
    y = np.arange(ny)[None, :, None]
    z = np.arange(nz)[:, None, None]
    initial = np.empty((3, nz, ny, nx))
    if case == "reversal":
        initial[0] = 1
        initial[1] = 0.02 + 0.01 * np.cos(2 * np.pi * y / ny)
        initial[2] = 0.01 + 0.01 * np.sin(2 * np.pi * x / nx)
    else:
        initial[0] = 1 + 0.1 * np.sin(2 * np.pi * x / nx)
        initial[1] = 0.2 + 0.1 * np.cos(2 * np.pi * y / ny)
        initial[2] = 0.1 + 0.1 * np.sin(2 * np.pi * z / nz)
    if case == "domain_wall":
        wall = (x - (nx - 1) / 2) / 4
        initial[0] = np.tanh(wall)
        initial[1] = 1 / np.cosh(wall)
        initial[2] = 0
        magnet.bias_magnetic_field = (0.02, 0.003, 0)
    elif case == "spin_wave":
        initial[0] = 1
        initial[1] = 0.05 * np.sin(8 * np.pi * x / nx)
        initial[2] = 0.02 * np.cos(8 * np.pi * x / nx)
        magnet.alpha = 0.005
        magnet.bias_magnetic_field = (0.1, 0, 0)
    elif case == "material":
        magnet.msat = np.broadcast_to(np.where(x < nx // 2, 6e5, 9e5), (nz, ny, nx))[None, ...].copy()
        magnet.aex = np.broadcast_to(np.where(x < nx // 2, 8e-12, 16e-12), (nz, ny, nx))[None, ...].copy()
        magnet.alpha = 0.03
    if case == "anisotropy_dmi":
        magnet.ku1 = 2e4
        magnet.anisU = (0, 0, 1)
        magnet.dmi_tensor.set_interfacial_dmi(0.5e-3)
    elif case == "dynamic_bias":
        # Also exercise a spatial bias on top of its time-dependent term.
        bias_field = np.empty_like(initial)
        bias_field[0] = -0.0246
        bias_field[1] = 0.0043 + 0.002 * np.cos(2 * np.pi * x / nx)
        bias_field[2] = 0.002
        magnet.bias_magnetic_field = bias_field
        magnet.bias_magnetic_field.add_time_term(
            lambda t: (0, 0.01 * np.sin(2 * np.pi * t / 20e-12), 0))
    if standard:
        magnet.alpha = 0.02
        magnet.gamma = 2.211e5 / (4 * np.pi * 1e-7)
        magnet.bias_magnetic_field = (0, 0, 0)
        if initial_state is None:
            # Preparation only, matching the repository's standard-problem example.
            magnet.magnetization = (1, 0.1, 0)
            magnet.minimize()
        else:
            state = np.load(initial_state, allow_pickle=False)
            if state.shape != (3, nz, ny, nx) or not np.isfinite(state).all():
                raise ValueError("Initial state has invalid shape or values")
            magnet.magnetization = state
        magnet.bias_magnetic_field = (-0.0246, 0.0043, 0) if case == "standard4a" else (-0.0355, -0.0063, 0)
    else:
        magnet.magnetization = initial
    solver = world.timesolver
    solver.set_method("Fehlberg")
    solver.adaptive_timestep = False
    return world, magnet, solver


def check_lifecycle(near=False):
    # Fixed dt and loose field tolerance isolate cache lifecycle from rejection.
    def setup():
        world, magnet, solver = make_case((8, 6, 4))
        solver.timestep = 0.05e-12
        solver.configure_demag_extrapolation(atol=1.0, near=near)
        assert solver.demag_extrapolation == dict(enabled=True, checked=True, atol=1., rtol=1e-4, near=near)
        return world, magnet, solver

    world, magnet, solver = setup()
    solver.steps(10)
    expected = magnet.magnetization.eval()
    counts = solver.demag_stats
    del solver, magnet, world
    world, magnet, solver = setup()
    solver.steps(6)
    magnet.magnetization.eval()
    solver.run(2 * solver.timestep)
    solver.steps(2)
    assert solver.demag_stats == counts and counts["checks"] == 5 and counts["reused"] == 4
    # run() may shorten its final dt by one rounding unit to reach its endpoint.
    np.testing.assert_allclose(magnet.magnetization.eval(), expected,
                               rtol=0, atol=2*np.finfo(expected.dtype).eps)

    for edit in (lambda: setattr(magnet, "msat", 7e5),
                 lambda: setattr(magnet, "magnetization", (1, 0, 0)),
                 lambda: setattr(solver, "timestep", 0.04e-12),
                 # A rank-local invalidation must re-prime both peers.
                 lambda: solver.invalidate_demag_history() if
                 int(os.environ.get("OMPI_COMM_WORLD_RANK", "0")) == 0 else None):
        before = solver.demag_stats
        edit()
        solver.steps(5)
        assert solver.demag_stats["predicted"] == before["predicted"]
        assert solver.demag_stats["exact"] == before["exact"] + 30
        assert solver.demag_stats["reused"] == before["reused"]
        solver.steps(1)
        assert solver.demag_stats["checks"] == before["checks"] + 1

    # Repeated run() calls must neither add a rounding-sized step nor re-prime.
    before = solver.demag_stats
    for _ in range(3):
        solver.run(10 * solver.timestep)
    assert solver.demag_stats["checks"] == before["checks"] + 30

    solver.configure_demag_extrapolation(False)
    for method in ("Fehlberg", "Heun"):
        if method == "Heun":
            solver.configure_demag_extrapolation()
            solver.set_method(method)
        before = solver.demag_stats
        solver.steps(8)
        assert solver.demag_stats["exact"] > before["exact"]
        assert solver.demag_stats["predicted"] == before["predicted"]



def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--build-dir", default="build-a100")
    parser.add_argument("--initial-state", type=Path, help="Shared relaxed SP4 state (.npy)")
    parser.add_argument("--prepare-sp4", type=Path, help="Minimize and save an SP4 initial state, then exit")
    parser.add_argument("--lifecycle", action="store_true", help="Also check history reuse and invalidation")
    parser.add_argument("--multigpu", action="store_true")
    parser.add_argument("--case", choices=CASES, default="relaxation")
    parser.add_argument("--grid", type=int, nargs=3, default=(32, 32, 8), metavar=("NX", "NY", "NZ"))
    parser.add_argument("--times-ps", type=float, nargs="+", default=(1, 10, 100))
    parser.add_argument("--dt-ps", type=float, default=0.1)
    parser.add_argument("--cellsize-nm", type=float, default=2.0)
    parser.add_argument("--atol", type=float, help="Override absolute B-field tolerance in tesla for both predictors")
    parser.add_argument("--rtol", type=float, help="Override relative B-field tolerance for both predictors")
    parser.add_argument("--near", action="store_true", help="Use the exact 3x3x3 demag correction")
    parser.add_argument("--exact-only", action="store_true", help="Run the three exact timestep refinements only")
    parser.add_argument("--unchecked", action="store_true", help="Compare against the original unchecked predictor")
    parser.add_argument("--expect-retry", action="store_true", help="Require retry coverage (use with zero tolerances)")
    parser.add_argument("--max-error", type=float, help="Optional maximum vector-error limit against the fine reference")
    parser.add_argument("--max-predictor-error", type=float, help="Maximum vector error against exact demag at the same dt")
    parser.add_argument("--predictors", nargs="+", choices=("polynomial", "subspace"), default=("polynomial",))
    parser.add_argument("--audit-subspace", action="store_true", help="Check every skipped subspace field against an exact solve")
    parser.add_argument("--trace-points", type=int, default=0, help="Save full states at this many matched checkpoints along each trajectory")
    parser.add_argument("--output", type=Path, default=Path("/tmp/demag-extrapolation-" + datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")))
    args = parser.parse_args()
    if min(args.grid) < 1 or not np.isfinite(args.dt_ps) or args.dt_ps <= 0:
        parser.error("Grid dimensions and dt must be positive")
    if args.trace_points < 0:
        parser.error("trace-points must be nonnegative")
    for limit in (args.max_error, args.max_predictor_error):
        if limit is not None and (not np.isfinite(limit) or limit < 0):
            parser.error("Error limits must be finite and nonnegative")
    if "subspace" in args.predictors and (args.near or args.unchecked or args.expect_retry):
        parser.error("Subspace validation uses self-cell correction and per-stage checks, without step retries")
    for time in args.times_ps:
        steps = time / args.dt_ps
        if not np.isfinite(steps) or steps < 6 or not np.isclose(steps, round(steps), rtol=0, atol=1e-8):
            parser.error("Each time must be an integer multiple of dt and at least six steps")
    if any(v is not None and (not np.isfinite(v) or v < 0) for v in (args.atol, args.rtol)) or not (0 < args.cellsize_nm < float("inf")):
        parser.error("Tolerances must be finite and nonnegative; cellsize must be positive")
    if args.expect_retry and args.exact_only:
        parser.error("--expect-retry requires extrapolation")
    if args.expect_retry and args.unchecked:
        parser.error("--expect-retry requires checks")
    os.environ["MUMAXPLUS_DEMAG_NEAR"] = str(int(args.near))
    os.environ["MUMAXPLUS_DEMAG_CHECK"] = "0" if args.unchecked else "1"
    rank = int(os.environ.get("OMPI_COMM_WORLD_RANK", "0"))
    if args.multigpu and int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) != 2:
        parser.error("Use two MPI ranks with --multigpu")
    if not args.multigpu and int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) != 1:
        parser.error("MPI launches need --multigpu")
    root = Path(__file__).resolve().parents[1]
    build = Path(args.build_dir)
    if not build.is_absolute():
        build = root / build
    sys.path[:0] = [str(root), str(build / "src/bindings")]
    from mumaxplus import _cpp, FP_PRECISION

    if not Path(_cpp.__file__).resolve().is_relative_to(build.resolve()):
        raise RuntimeError(f"Wrong backend: {_cpp.__file__}")
    if args.prepare_sp4:
        if args.multigpu:
            parser.error("Prepare the shared initial state on one GPU")
        world, magnet, solver = make_case(args.grid, "standard4a")
        args.prepare_sp4.parent.mkdir(parents=True, exist_ok=True)
        np.save(args.prepare_sp4, magnet.magnetization.eval())
        print(f"Saved shared relaxed SP4 initial state: {args.prepare_sp4}")
        return
    if args.case.startswith("standard4") and not args.initial_state:
        parser.error("Standard Problem 4 requires --initial-state from --prepare-sp4")
    os.environ.setdefault("MUMAXPLUS_PROFILE_STEPS", "0")
    nx, ny, nz = args.grid
    geometry = np.ones((nz, ny, nx), dtype=bool)
    cellsize = (500e-9 / nx, 125e-9 / ny, 3e-9 / nz) if args.case.startswith("standard4") else (args.cellsize_nm * 1e-9,) * 3
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=True)
        metadata = dict(grid=args.grid, cellsize=cellsize, times_ps=args.times_ps,
                        base_dt_ps=args.dt_ps, multigpu=args.multigpu,
                        backend=str(_cpp.__file__), precision=FP_PRECISION, exact_only=args.exact_only, method="Fehlberg", msat=8e5,
                        aex=13e-12, case=args.case, initial_state=str(args.initial_state),
                        initial_sha256=hashlib.sha256(args.initial_state.read_bytes()).hexdigest() if args.initial_state else None,
                        bias={"standard4a": (-0.0246, 0.0043, 0), "standard4b": (-0.0355, -0.0063, 0), "reversal": (-0.15, 0.03, 0.005), "domain_wall": (0.02, 0.003, 0), "spin_wave": (0.1, 0, 0)}.get(args.case, (-0.0246, 0.0043, 0.002)),
                        max_error=args.max_error, checked=not args.unchecked,
                        max_predictor_error=args.max_predictor_error,
                        predictors=args.predictors, audit_subspace=args.audit_subspace,
                        trace_points=args.trace_points,
                        profiling=os.environ["MUMAXPLUS_PROFILE_STEPS"] != "0",
                        atol=args.atol, rtol=args.rtol, near=args.near,
                        tolerances={p: demag_tolerances(p, args.atol, args.rtol) for p in args.predictors},
                        materials="two materials" if args.case == "material" else "uniform",
                        alpha=0.02 if args.case.startswith("standard4") else 0.005 if args.case == "spin_wave" else (0.03 if args.case == "material" else 0.1))
        (args.output / "settings.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Snapshots and errors: {args.output}", flush=True)
    if args.lifecycle:
        os.environ["MUMAXPLUS_DEMAG_SUBSPACE"] = "0"
        profiling = os.environ["MUMAXPLUS_PROFILE_STEPS"]
        os.environ["MUMAXPLUS_PROFILE_STEPS"] = "0"
        check_lifecycle(args.near)
        os.environ["MUMAXPLUS_PROFILE_STEPS"] = profiling
        print(f"rank={rank} history lifecycle: PASS", flush=True)
    rows = []
    rank_records = []
    failures = []
    for endpoint, time_ps in enumerate(sorted(set(args.times_ps))):
        states = {}
        traces = {}
        # Fine reference first; all remaining comparisons use this same state.
        predictors = ["extrapolated" if p == "polynomial" else p for p in dict.fromkeys(args.predictors)]
        runs = [("exact", 4), ("exact", 2), ("exact", 1)]
        runs += [(mode, refinement) for mode in predictors for refinement in (2, 1)]
        for mode, refinement in runs:
            enabled = mode != "exact"
            if enabled and args.exact_only:
                continue
            os.environ["MUMAXPLUS_EXTRAPOLATE_DEMAG"] = str(int(enabled))
            atol, rtol = demag_tolerances(mode, args.atol, args.rtol)
            os.environ["MUMAXPLUS_DEMAG_ATOL"] = str(atol)
            os.environ["MUMAXPLUS_DEMAG_RTOL"] = str(rtol)
            os.environ["MUMAXPLUS_DEMAG_SUBSPACE"] = str(int(mode == "subspace"))
            os.environ["MUMAXPLUS_SUBSPACE_AUDIT"] = str(int(mode == "subspace" and args.audit_subspace))
            world, magnet, solver = make_case(args.grid, args.case, args.cellsize_nm, args.initial_state)
            solver.timestep = args.dt_ps * 1e-12 / refinement
            count = round(time_ps / args.dt_ps) * refinement
            stats, trace = advance_trace(solver, magnet, count, refinement, args.trace_points)
            exact, predicted = stats["exact"], stats["predicted"]
            checks, retries = stats["checks"], stats["retries"]
            expected = 6 * (count + retries) + 2 * checks
            if mode == "subspace":
                correct_count = exact == 6*count if args.audit_subspace else exact+predicted == 6*count
                if not correct_count or checks != 6*count or retries:
                    raise RuntimeError(f"rank={rank}: subspace activation or field audit failed: {stats}")
            elif enabled and (predicted == 0 or exact + predicted + stats["reused"] != expected or
                            (not args.unchecked and checks == 0)):
                raise RuntimeError(f"rank={rank}: predictor did not activate; rebuild/check eligibility")
            if enabled and args.expect_retry and retries == 0:
                raise RuntimeError("Expected at least one rejected prediction and exact retry")
            rank_records.append(dict(reused=stats["reused"], endpoint=endpoint, mode=mode, refinement=refinement,
                                     exact=exact, predicted=predicted, checks=checks, retries=retries))
            if not enabled and predicted:
                raise RuntimeError("Exact control unexpectedly used prediction")
            geometry = np.asarray(magnet.geometry, dtype=bool)
            m = magnet.magnetization.eval()
            if not np.isfinite(m).all():
                raise RuntimeError(f"Nonfinite state: {mode}, {time_ps} ps")
            norm_states = m[None] if trace is None else trace
            norm_error = float(np.max(np.abs(np.linalg.norm(norm_states.astype(np.float64), axis=1)[:, geometry]-1)))
            if not np.isfinite(norm_error) or norm_error > (2e-6 if FP_PRECISION == "SINGLE" else 1e-12):
                raise RuntimeError(f"Magnetization normalization failed: {norm_error}")
            actual_time = float(solver.time)
            clock_time = count * float(solver.timestep)
            clock_tolerance = 64*np.finfo(float).eps*count*max(abs(clock_time), float(solver.timestep))
            if abs(actual_time-clock_time) > clock_tolerance:
                raise RuntimeError(f"Integration clock differs from requested step count: {actual_time} vs {clock_time}")
            if not np.isclose(actual_time, time_ps * 1e-12, rtol=1e-4, atol=1e-20):
                raise RuntimeError(f"Endpoint mismatch: {actual_time} versus {time_ps * 1e-12}")
            if rank == 0:
                label = f"{endpoint:02d}-{mode}-dt{refinement}"
                np.savez(args.output / f"{label}.npz", m=m, geometry=geometry,
                         time=actual_time, target_time=time_ps * 1e-12, steps=count, precision=FP_PRECISION,
                         dt=solver.timestep, grid=args.grid, cellsize=cellsize,
                         case=args.case, extrapolated=enabled, exact_evaluations=exact,
                         predicted_evaluations=predicted, checks=checks, retries=retries,
                         check_ratio=np.nan if stats["check_ratio"] is None else stats["check_ratio"])
                mean_m = m.astype(np.float64)[:, geometry].mean(axis=1)
                states[mode, refinement] = m
                traces[mode, refinement] = trace
                if trace is not None:
                    np.save(args.output / f"{label}-trajectory.npy", trace)
                comparisons = [("fine_reference", states["exact", 4])]
                if enabled:
                    comparisons.append(("exact_same_dt", states["exact", refinement]))
                for comparison, reference in comparisons:
                    maximum, rms = errors(m, reference, geometry)
                    trace_max, trace_rms = maximum, rms
                    if trace is not None:
                        reference_trace = traces["exact", 4 if comparison == "fine_reference" else refinement]
                        trace_errors = [errors(a, b, geometry) for a, b in zip(trace, reference_trace)]
                        trace_max = max(value[0] for value in trace_errors)
                        trace_rms = float(np.sqrt(np.mean([value[1]**2 for value in trace_errors])))
                    if args.expect_retry and comparison == "exact_same_dt" and maximum > 2e-6:
                        raise RuntimeError("Zero-tolerance retry diverged from exact same-dt control")
                    rows.append(dict(time_ps=time_ps, actual_time_s=actual_time,
                                     mode=mode, dt_ps=args.dt_ps / refinement,
                                     mean_mx=mean_m[0], mean_my=mean_m[1], mean_mz=mean_m[2],
                                     comparison=comparison, max_error=maximum,
                                     rms_error=rms, exact_evaluations=exact,
                                     trajectory_max_error=trace_max, trajectory_rms_error=trace_rms,
                                     norm_error=norm_error,
                                     predicted_evaluations=predicted, checks=checks, retries=retries, check_ratio=stats["check_ratio"]))
                    limit = args.max_error if comparison == "fine_reference" else args.max_predictor_error
                    if limit is not None and max(maximum, trace_max) > limit:
                        failures.append(dict(time_ps=time_ps, mode=mode, dt_ps=args.dt_ps/refinement,
                                             comparison=comparison, max_error=max(maximum, trace_max), limit=limit))
                    print(f"{time_ps:g} ps {mode} dt={args.dt_ps / refinement:g} ps "
                          f"vs {comparison}: max={maximum:.3e} rms={rms:.3e} "
                          f"exact/predicted={exact}/{predicted} checks/retries={checks}/{retries} mean_mx={mean_m[0]:.5f}", flush=True)
                with (args.output / "errors.csv").open("w", newline="") as output:
                    writer = csv.DictWriter(output, fieldnames=list(rows[0]))
                    writer.writeheader()
                    writer.writerows(rows)
            del solver, magnet, world
    (args.output / f"rank-{rank}-stats.json").write_text(json.dumps(rank_records, indent=2) + "\n")
    if rank == 0:
        validation = dict(predictors=args.predictors, audit_subspace=args.audit_subspace,
                          max_error=args.max_error, max_predictor_error=args.max_predictor_error,
                          failures=failures, passed=not failures,
                          accuracy_gated=not args.exact_only and args.max_error is not None and args.max_predictor_error is not None)
        (args.output / "validation.json").write_text(json.dumps(validation, indent=2)+"\n")
        if failures:
            raise SystemExit("FAIL: requested error limit exceeded; see errors.csv")
        print("State capture and comparisons complete. " +
              ("Error limits PASS." if args.max_error is not None or args.max_predictor_error is not None else
               "No accuracy threshold imposed; inspect convergence in errors.csv."))


if __name__ == "__main__":
    main()
