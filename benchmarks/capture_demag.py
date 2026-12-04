"""Capture exact Fehlberg stages for CPU replay; run with Python, not mpirun.

Example: python benchmarks/capture_demag.py --output /workspace/capture-3d
These runs include extra demag solves and disk writes and must not be timed.
"""

import argparse
import json
import os
from pathlib import Path
import sys

import numpy as np

from demag_extrapolation import make_case


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--build-dir", type=Path, default=Path("build-a100"))
    parser.add_argument("--precision", choices=("SINGLE", "DOUBLE"), default="SINGLE")
    parser.add_argument("--case", choices=("relaxation", "spin_wave", "domain_wall", "standard4b"), default="relaxation")
    parser.add_argument("--grid", type=int, nargs=3, default=(128, 128, 8))
    parser.add_argument("--cellsize-nm", type=float, default=2.)
    parser.add_argument("--initial-state", type=Path)
    parser.add_argument("--dt-ps", type=float, default=.1)
    parser.add_argument("--start-ps", type=float, default=0.)
    parser.add_argument("--steps", type=int, default=24)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if min(args.grid) < 1 or args.steps < 6 or args.dt_ps <= 0 or args.start_ps < 0:
        parser.error("Use positive grid/dt, at least six steps, and nonnegative start time")
    if args.case == "standard4b" and args.initial_state is None:
        parser.error("standard4b requires the shared relaxed --initial-state")
    if int(os.environ.get("OMPI_COMM_WORLD_SIZE", "1")) != 1 or "--multigpu" in sys.argv:
        parser.error("Capture runs on one GPU")
    if os.environ.get("MUMAXPLUS_CAPTURE_DEMAG"):
        parser.error("Let this script set MUMAXPLUS_CAPTURE_DEMAG after preparation")
    root = Path(__file__).resolve().parents[1]
    build = (root / args.build_dir).resolve()
    os.environ["MUMAXPLUS_FP_PRECISION"] = args.precision
    sys.path[:0] = [str(root), str(build / "src/bindings")]
    from mumaxplus import FP_PRECISION, _cpp

    if FP_PRECISION != args.precision or not Path(_cpp.__file__).resolve().is_relative_to(build):
        raise RuntimeError(f"Wrong backend: {_cpp.__file__}")
    args.output.mkdir(parents=True, exist_ok=False)
    world, magnet, solver = make_case(args.grid, args.case, args.cellsize_nm, args.initial_state)
    solver.configure_demag_extrapolation(False)
    solver.timestep = args.dt_ps * 1e-12
    solver.steps(round(args.start_ps / args.dt_ps))
    start_time = float(solver.time)
    dtype = np.dtype("float32" if FP_PRECISION == "SINGLE" else "float64")
    cells = int(np.prod(args.grid))
    print(f"Stage files: about {args.steps * 6 * (16 + 6*cells*dtype.itemsize) / 2**20:.0f} MiB; not a timing run.", flush=True)
    np.save(args.output / "msat.npy", magnet.msat.eval())
    np.save(args.output / "geometry.npy", magnet.geometry)
    # Export the actual kernel used by the solver, including its asymptotic tail.
    kernel = magnet.demag_field.kernel
    np.save(args.output / "kernel.npy", kernel)
    os.environ["MUMAXPLUS_CAPTURE_DEMAG"] = str(args.output.resolve())
    try:
        solver.steps(args.steps)
    finally:
        os.environ.pop("MUMAXPLUS_CAPTURE_DEMAG", None)
    if len(list(args.output.glob("stage-*.bin"))) != 6 * args.steps:
        raise RuntimeError("Stage capture is missing; rebuild the backend with the capture hook")
    # Final accepted state supplies the last polynomial endpoint check.
    np.savez(args.output / "endpoint.npz", m=magnet.magnetization.eval(),
             field=magnet.demag_field.eval(), time=solver.time)
    metadata = dict(case=args.case, grid=list(args.grid), cellsize=list(world.cellsize),
                    dtype=dtype.str, steps=args.steps, dt=float(solver.timestep),
                    start_time=start_time,
                    backend=str(_cpp.__file__), precision=FP_PRECISION,
                    kernel_origin=[1-n for n in args.grid],
                    format="two float64 values (time, stage), then m and B in component,z,y,x order")
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Captured {6 * args.steps} stages in {args.output}")


if __name__ == "__main__":
    main()
