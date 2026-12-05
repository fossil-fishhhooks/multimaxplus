"""Compare exact and source-space demag trajectories, auditing skipped fields.

mpirun --allow-run-as-root --bind-to none -n 2 python benchmarks/subspace_demag_smoke.py --multigpu
Use benchmark_extrapolation.py --modes exact2 extrapolated2 subspace2 for timings.
"""

import argparse
import os
from pathlib import Path
import sys

import numpy as np

from demag_extrapolation import errors, make_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-a100"))
    parser.add_argument("--precision", choices=("SINGLE", "DOUBLE"), default="SINGLE")
    parser.add_argument("--multigpu", action="store_true")
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--grid", type=int, nargs=3, help="Check just this relaxation grid")
    parser.add_argument("--max-error", type=float, default=1e-4)
    args = parser.parse_args()
    if args.steps < 6 or not 0 < args.max_error < float("inf"):
        parser.error("Use at least six steps and a positive finite error threshold")
    if args.grid and min(args.grid) < 1:
        parser.error("Grid dimensions must be positive")
    root = Path(__file__).resolve().parents[1]
    build = (root / args.build_dir).resolve()
    os.environ["MUMAXPLUS_FP_PRECISION"] = args.precision
    os.environ["MUMAXPLUS_PRUNE_DEMAG"] = "1"
    os.environ["MUMAXPLUS_LOCAL_RK"] = "1"
    os.environ["MUMAXPLUS_PROFILE_STEPS"] = "0"
    os.environ["MUMAXPLUS_SUBSPACE_AUDIT"] = "1"
    sys.path[:0] = [str(root), str(build / "src/bindings")]
    from mumaxplus import FP_PRECISION, _cpp
    if FP_PRECISION != args.precision or not Path(_cpp.__file__).resolve().is_relative_to(build):
        raise RuntimeError(f"Wrong backend: {_cpp.__file__}")
    rank = int(os.environ.get("OMPI_COMM_WORLD_RANK", "0"))
    if int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) != (2 if args.multigpu else 1):
        parser.error("Use one rank, or two ranks with --multigpu")
    cases = [("relaxation", (8,6,4)), ("relaxation", (17,19,3)),
             ("relaxation", (8,6,1)), ("relaxation", (2,2,1) if args.multigpu else (1,1,1)),
             ("material", (17,19,8)), ("shaped", (8,6,4))]
    if args.grid:
        cases = [("relaxation", tuple(args.grid))]
    for case, shape in cases:
        reference = None
        audited = None
        audited_stats = None
        for mode in ("exact", "polynomial", "subspace", "subspace-no-audit", "forced-exact"):
            os.environ["MUMAXPLUS_DEMAG_SUBSPACE"] = str(int(mode not in ("exact", "polynomial")))
            os.environ["MUMAXPLUS_SUBSPACE_AUDIT"] = str(int(mode == "subspace"))
            world, magnet, solver = make_case(shape, case)
            solver.timestep = .05e-12
            solver.configure_demag_extrapolation(mode != "exact", atol=0. if mode == "forced-exact" else None,
                                                 rtol=0. if mode == "forced-exact" else None)
            solver.steps(args.steps)
            stats = solver.demag_stats
            state = magnet.magnetization.eval()
            if mode == "exact":
                reference = state
                continue
            if mode == "polynomial":
                if not stats["checks"] or not stats["predicted"]:
                    raise AssertionError(f"Polynomial did not activate: {stats}")
            elif stats["checks"] != 6 * args.steps or stats["retries"]:
                raise AssertionError(f"Stage checks or field audit failed: {stats}")
            maximum, _ = errors(state, reference, magnet.geometry)
            if maximum > args.max_error or (mode == "forced-exact" and (maximum != 0 or stats["predicted"])):
                raise AssertionError(f"Trajectory mismatch: error={maximum}, {stats}")
            if mode == "subspace":
                audited, audited_stats = state, stats
            elif mode == "subspace-no-audit":
                np.testing.assert_allclose(state, audited, rtol=0, atol=32*np.finfo(state.dtype).eps)
                assert stats["predicted"] == audited_stats["predicted"]
                assert stats["exact"] + stats["predicted"] == 6 * args.steps
            # An external state edit must discard the old basis on the next call.
            magnet.magnetization = reference
            before = solver.demag_stats
            solver.steps(1)
            after = solver.demag_stats
            cold_checks = 0 if mode == "polynomial" else 6
            if after["exact"] <= before["exact"] or after["checks"]-before["checks"] != cold_checks or after["retries"] != before["retries"]:
                raise AssertionError("Subspace history was not reset after a state edit")
            settings = solver.demag_extrapolation
            solver.configure_demag_extrapolation(False)
            before = solver.demag_stats
            solver.steps(1)
            after = solver.demag_stats
            assert after["exact"]-before["exact"] == 6
            assert after["checks"] == before["checks"] and after["predicted"] == before["predicted"]
            solver.configure_demag_extrapolation(**settings)
            before = solver.demag_stats
            solver.steps(1)
            assert solver.demag_stats["checks"]-before["checks"] == cold_checks
            print(f"rank={rank} {case} {shape} {mode}: PASS max_m_error={maximum:.3e} stats={stats}", flush=True)
    print(f"rank={rank}: all subspace checks passed", flush=True)


if __name__ == "__main__":
    main()
