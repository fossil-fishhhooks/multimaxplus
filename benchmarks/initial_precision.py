"""Compare SP4 initialization and field evaluation in single and double precision.

Run directly with Python, outside MPI. Each precision uses its own subprocess.
"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np


UNITS = {
    "cellsize": "m", "msat": "A/m", "aex": "J/m", "alpha": "1",
    "gamma": "rad/(T s)", "bias": "T", "m": "1", "demag": "T",
    "exchange": "T", "effective": "T", "torque": "rad/s",
}


def metric(actual, reference, vector=False):
    actual, reference = np.asarray(actual, dtype=np.float64), np.asarray(reference, dtype=np.float64)
    if actual.shape != reference.shape or not np.isfinite(actual).all() or not np.isfinite(reference).all():
        raise ValueError("Incompatible or nonfinite audit arrays")
    delta = actual - reference
    squared = np.sum(delta * delta, axis=0) if vector else delta * delta
    ref_squared = np.sum(reference * reference, axis=0) if vector else reference * reference
    maximum, scale = float(np.sqrt(squared.max())), float(np.sqrt(ref_squared.max()))
    return dict(max_abs=maximum, rms=float(np.sqrt(squared.mean())),
                reference_scale=scale, relative_max=maximum / scale if scale else None)


def cpu_torque(state):
    m = np.moveaxis(state["m"].astype(np.float64), 0, -1)
    h = np.moveaxis(state["effective"].astype(np.float64), 0, -1)
    cross = np.cross(m, h)
    alpha, gamma = float(state["alpha"]), float(state["gamma"])
    return np.moveaxis(-gamma / (1 + alpha * alpha) *
                       (cross + alpha * np.cross(m, cross)), -1, 0)


def worker(args):
    root = Path(__file__).resolve().parents[1]
    precision = args.worker
    build = (root / (args.single_build if precision == "SINGLE" else args.double_build)).resolve()
    sys.path[:0] = [str(root), str(build / "src/bindings")]
    from mumaxplus import FP_PRECISION, _cpp
    from demag_extrapolation import make_case

    if FP_PRECISION != precision or not Path(_cpp.__file__).resolve().is_relative_to(build):
        raise RuntimeError(f"Wrong backend or precision: {_cpp.__file__}, {FP_PRECISION}")
    world, magnet, solver = make_case((128, 32, 1), args.case, initial_state=args.initial_state)
    solver.configure_demag_extrapolation(False)
    state = {name: np.asarray(getattr(magnet, name).uniform_value)
             for name in ("msat", "aex", "alpha", "gamma")}
    state.update(cellsize=np.asarray(world.cellsize), bias=np.asarray(magnet.bias_magnetic_field.uniform_value),
                 m=magnet.magnetization.eval(), demag=magnet.demag_field.eval(),
                 exchange=magnet.exchange_field.eval(), effective=magnet.effective_field.eval(),
                 torque=magnet.llg_torque.eval())
    for name, values in state.items():
        if not np.isfinite(values).all():
            raise RuntimeError(f"Nonfinite initial {name}")
    path = args.output / f"initial-{precision.lower()}.npz"
    np.savez(path, **state)
    normalization = float(np.max(np.abs(np.linalg.norm(state["m"].astype(np.float64), axis=0) - 1)))
    assembly = state["exchange"].astype(np.float64) + state["demag"] + state["bias"][:, None, None, None]
    details = dict(precision=precision, backend=str(_cpp.__file__),
                   initial_sha256=hashlib.sha256(args.initial_state.read_bytes()).hexdigest(),
                   normalization_error=normalization,
                   torque_arithmetic=metric(state["torque"], cpu_torque(state), vector=True),
                   field_assembly=metric(state["effective"], assembly, vector=True),
                   m_vs_saved=metric(state["m"], np.load(args.initial_state, allow_pickle=False), vector=True))
    path.with_suffix(".json").write_text(json.dumps(details, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-state", type=Path, required=True)
    parser.add_argument("--case", choices=("standard4a", "standard4b"), default="standard4b")
    parser.add_argument("--single-build", type=Path, default=Path("build-a100"))
    parser.add_argument("--double-build", type=Path, default=Path("build-a100-double"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--worker", choices=("SINGLE", "DOUBLE"), help=argparse.SUPPRESS)
    args = parser.parse_args()
    if "OMPI_COMM_WORLD_RANK" in os.environ:
        parser.error("Run directly with Python, outside MPI")
    args.initial_state = args.initial_state.resolve()
    args.output = args.output.resolve()
    if args.worker:
        worker(args)
        return
    args.output.mkdir(parents=True, exist_ok=False)
    for precision in ("SINGLE", "DOUBLE"):
        env = dict(os.environ, MUMAXPLUS_FP_PRECISION=precision,
                   MUMAXPLUS_PROFILE_STEPS="0", MUMAXPLUS_EXTRAPOLATE_DEMAG="0")
        command = [sys.executable, str(Path(__file__).resolve()), "--worker", precision,
                   "--initial-state", str(args.initial_state), "--case", args.case,
                   "--single-build", str(args.single_build), "--double-build", str(args.double_build),
                   "--output", str(args.output)]
        subprocess.run(command, env=env, check=True)
    with np.load(args.output / "initial-single.npz") as single, np.load(args.output / "initial-double.npz") as double:
        rows = [dict(quantity=name, unit=unit, **metric(single[name], double[name],
                       vector=name in ("m", "demag", "exchange", "effective", "torque")))
                for name, unit in UNITS.items()]
    with (args.output / "initial-errors.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        relative = row["relative_max"]
        print(f"{row['quantity']:10s} max={row['max_abs']:.6e} {row['unit']:10s} "
              f"relative={relative:.6e}" if relative is not None else
              f"{row['quantity']:10s} max={row['max_abs']:.6e} {row['unit']:10s} relative=undefined")
    for precision in ("single", "double"):
        details = json.loads((args.output / f"initial-{precision}.json").read_text())
        print(f"{precision}: normalization={details['normalization_error']:.6e}; "
              f"LLG arithmetic relative error={details['torque_arithmetic']['relative_max']:.6e}")
    print(f"Initial-state audit: {args.output}")


if __name__ == "__main__":
    main()
