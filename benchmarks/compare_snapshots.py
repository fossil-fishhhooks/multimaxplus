"""Compare saved magnetization states at matching times, including across GPU counts.

Usage: python benchmarks/compare_snapshots.py DIR [DIR ...] --output comparisons.csv
"""
import argparse
import csv
import itertools
import json
from pathlib import Path

import numpy as np


def load(path):
    with np.load(path, allow_pickle=False) as archive:
        state = {key: archive[key].copy() for key in archive.files}
    settings = path.with_name("settings.json")
    state["settings"] = json.loads(settings.read_text()) if settings.exists() else {}
    return state


def compare(a, b):
    for key in ("grid", "cellsize", "geometry", "case"):
        if not np.array_equal(a[key], b[key]):
            raise ValueError(f"Different {key} in the compared states")
    keys = ("initial_sha256", "msat", "aex", "alpha", "bias")
    for key in keys:
        left, right = a["settings"].get(key), b["settings"].get(key)
        if left is not None and right is not None and left != right:
            raise ValueError(f"Different {key} in the compared runs")
    target = float(a["target_time"])
    tolerance = max(1e-20, abs(target) * 1e-8)
    if any(abs(float(s["time"]) - target) > tolerance for s in (a, b)):
        raise ValueError("Actual integration time differs from the comparison endpoint")
    if a["m"].shape != b["m"].shape or not np.isfinite(a["m"]).all() or not np.isfinite(b["m"]).all():
        raise ValueError("Incompatible shapes or nonfinite magnetization")
    mask = a["geometry"].astype(bool)
    if not mask.any():
        raise ValueError("Empty magnetic geometry")
    delta = a["m"].astype(np.float64) - b["m"].astype(np.float64)
    squared = np.sum(delta * delta, axis=0)
    selected = squared[mask]
    worst = np.unravel_index(np.where(mask, squared, -1).argmax(), mask.shape)
    normalization = [float(np.max(np.abs(np.linalg.norm(s["m"].astype(np.float64), axis=0)[mask] - 1))) for s in (a, b)]
    return dict(max_error=float(np.sqrt(selected.max())), rms_error=float(np.sqrt(selected.mean())),
                mean_vector_error=float(np.linalg.norm(delta[:, mask].mean(axis=1))),
                worst_x=int(worst[2]), worst_y=int(worst[1]), worst_z=int(worst[0]),
                norm_error_a=normalization[0], norm_error_b=normalization[1])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, default=Path("comparisons.csv"))
    args = parser.parse_args()
    paths = sorted({path.resolve() for directory in args.directories for path in directory.glob("*.npz")})
    rows = []
    for left, right in itertools.combinations(paths, 2):
        a, b = load(left), load(right)
        if not np.isclose(float(a["target_time"]), float(b["target_time"]), rtol=1e-10, atol=1e-20):
            continue
        result = compare(a, b)
        rows.append(dict(a=str(left), b=str(right), time_ps=float(a["target_time"]) * 1e12,
                         dt_a_ps=float(a["dt"]) * 1e12, dt_b_ps=float(b["dt"]) * 1e12,
                         dtype_a=str(a["m"].dtype), dtype_b=str(b["m"].dtype), **result))
        print(f"{left.parent.name}/{left.name} vs {right.parent.name}/{right.name}: "
              f"max={result['max_error']:.3e} rms={result['rms_error']:.3e}")
    if not rows:
        parser.error("Need at least two saved states at matching endpoints")
    with args.output.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"Pairwise state errors: {args.output}")


if __name__ == "__main__":
    main()
