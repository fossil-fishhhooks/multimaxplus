"""CPU replay of exact stages from capture_demag.py; no simulator import needed.

OPENBLAS_NUM_THREADS=1 python benchmarks/replay_demag.py /path/to/capture
Reports field accuracy and solve counts, not GPU speed or trajectory accuracy.
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def maxnorm(field):
    return float(np.linalg.norm(field, axis=0).max())


def load_capture(path):
    metadata = json.loads((path / "metadata.json").read_text())
    dtype = np.dtype(metadata["dtype"])
    nx, ny, nz = metadata["grid"]
    cells = nx * ny * nz
    msat = np.load(path / "msat.npy", allow_pickle=False).reshape(1, cells)
    geometry = np.load(path / "geometry.npy", allow_pickle=False).reshape(cells).astype(bool)
    files = sorted(path.glob("stage-*.bin"))
    if len(files) != 6 * metadata["steps"]:
        raise ValueError("Incomplete capture")
    for index, file in enumerate(files):
        if file.stat().st_size != 16 + 6*cells*dtype.itemsize:
            raise ValueError(f"Wrong capture size: {file}")
        with file.open("rb") as stream:
            time, stage = np.fromfile(stream, dtype=np.float64, count=2)
            values = np.fromfile(stream, dtype=dtype).astype(np.float64).reshape(2, 3, cells)
        if stage != index % 6 or not np.isfinite(values).all() or not np.isfinite(time):
            raise ValueError(f"Invalid stage: {file}")
        node = (0., .25, .375, 12/13, 1., .5)[index % 6]
        expected = metadata["start_time"]+(index//6+node)*metadata["dt"]
        if abs(time-expected) > 32*np.finfo(dtype).eps*(abs(expected)+metadata["dt"]):
            raise ValueError(f"Wrong stage time: {file}")
        yield time, int(stage), values[0]*msat*geometry, values[1]


def kernel_bound(path):
    metadata = json.loads((path / "metadata.json").read_text())
    nx, ny, nz = metadata["grid"]
    if metadata["kernel_origin"] != [1-nx, 1-ny, 1-nz]:
        raise ValueError("Unsupported kernel origin")
    kernel = np.load(path / "kernel.npy", mmap_mode="r")
    self_tensor = None
    constant = 0.
    for z in range(2*nz-1):
        layer = -4e-7*np.pi*kernel[:, z, :2*ny-1, :2*nx-1].astype(np.float64)
        matrices = np.empty((*layer.shape[1:], 3, 3))
        for c, (a, b) in enumerate(((0,0), (1,1), (2,2), (0,1), (0,2), (1,2))):
            matrices[..., a, b] = matrices[..., b, a] = layer[c]
        if z == nz-1:
            self_tensor = matrices[ny-1, nx-1].copy()
            matrices[ny-1, nx-1] = 0
        constant += np.linalg.norm(matrices, ord=2, axis=(-2,-1)).sum()
    if not np.isfinite(constant) or self_tensor is None:
        raise ValueError("Invalid kernel")
    return float(constant), self_tensor


class Basis:
    def __init__(self, capacity, constant, local, atol, rtol, response_margin):
        self.capacity, self.constant, self.local = capacity, constant, local
        self.atol, self.rtol, self.response_margin = atol, rtol, response_margin
        self.reference = self.response = None
        self.patterns, self.responses = [], []
        self.Q = self.F = self.uncertainty = None

    def query(self, M, exact):
        far = exact-self.local @ M
        if self.reference is None:
            self.reference, self.response = M.copy(), far.copy()
            return False, 0., 0.
        difference = (M-self.reference).ravel()
        coeff = self.Q.T @ difference if self.Q is not None else np.empty(0)
        residual = difference.copy()
        predicted = self.local @ M+self.response
        margin = self.response_margin
        if self.Q is not None:
            residual -= self.Q @ coeff
            predicted += (self.F @ coeff).reshape(M.shape)
            margin += float(np.abs(coeff) @ self.uncertainty)
        delta = self.constant*maxnorm(residual.reshape(M.shape))+margin
        # This covers float64 algebra heuristically, not FFT response errors.
        delta += 128*np.finfo(float).eps*self.constant*(maxnorm(M)+maxnorm(self.reference))
        passed = (1+self.rtol)*delta <= self.atol+self.rtol*maxnorm(predicted)
        error = maxnorm(predicted-exact)
        if not passed:
            self.patterns.append(difference)
            self.responses.append((far-self.response).ravel())
            self.patterns = self.patterns[-self.capacity:]
            self.responses = self.responses[-self.capacity:]
            u, s, vt = np.linalg.svd(np.array(self.patterns).T, full_matrices=False)
            keep = s > max(1e-8, s[0]*1e-10)
            transform = vt[keep].T/s[keep]
            self.Q = u[:, keep]
            self.F = np.array(self.responses).T @ transform
            self.uncertainty = 2*self.response_margin*np.abs(transform).sum(axis=0)
        return bool(passed), error, delta


def replay(path, capacities, atol, rtol, response_margin):
    constant, local = kernel_bound(path)
    bases = {n: Basis(n, constant, local, atol, rtol, response_margin) for n in capacities}
    records, times, history = [], [], []
    def polynomial(time):
        weights = np.ones(len(times))
        for j in range(len(times)):
            for k in range(len(times)):
                if j != k:
                    weights[j] *= (time-times[k])/(times[j]-times[k])
        return sum(w*f for w, f in zip(weights, history))
    for query, (time, stage, M, exact) in enumerate(load_capture(path)):
        limit = atol+rtol*maxnorm(exact)
        for size, basis in bases.items():
            passed, error, delta = basis.query(M, exact)
            records.append(dict(query=query, time=time, stage=stage, method=f"basis{size}",
                                passed=passed, error_T=error, bound_T=delta,
                                limit_T=limit, bound_violation=error > delta,
                                tolerance_violation=passed and error > limit))
        if len(times) == 6:
            estimate = local @ M+polynomial(time)
            error = maxnorm(estimate-exact)
            records.append(dict(query=query, time=time, stage=stage,
                                method="polynomial-endpoint" if stage == 0 else "polynomial-stage",
                                error_T=error, limit_T=limit, passed=error <= limit))
        if stage == 0:
            times.append(time)
            history.append(exact-local @ M)
            times, history = times[-6:], history[-6:]
    endpoint = np.load(path / "endpoint.npz", allow_pickle=False)
    metadata = json.loads((path / "metadata.json").read_text())
    expected = metadata["start_time"]+metadata["steps"]*metadata["dt"]
    if abs(float(endpoint["time"])-expected) > 32*np.finfo(float).eps*(abs(expected)+metadata["dt"]):
        raise ValueError("Wrong endpoint time")
    msat = np.load(path / "msat.npy", allow_pickle=False).reshape(1,-1)
    geometry = np.load(path / "geometry.npy", allow_pickle=False).reshape(-1)
    M = endpoint["m"].reshape(3,-1)*msat*geometry
    exact = endpoint["field"].reshape(3,-1)
    error = maxnorm(local @ M+polynomial(float(endpoint["time"]))-exact)
    limit = atol+rtol*maxnorm(exact)
    records.append(dict(query=query+1, time=float(endpoint["time"]), stage=0,
                        method="polynomial-endpoint", error_T=error, limit_T=limit, passed=error <= limit))
    summaries = []
    steps = (query+1)//6
    for method in dict.fromkeys(r["method"] for r in records):
        subset = [r for r in records if r["method"] == method]
        passed = [r for r in subset if r["passed"]]
        row = dict(method=method, queries=len(subset), pass_fraction=len(passed)/len(subset),
                   max_field_error_T=max(r["error_T"] for r in subset),
                   max_accepted_error_T=max((r["error_T"] for r in passed), default=0.),
                   accepted_tolerance_violations=int(sum(r.get("tolerance_violation", False) for r in subset)),
                   bound_violations=int(sum(r.get("bound_violation", False) for r in subset)))
        if method.startswith("basis"):
            row["exact_solves_per_step"] = (len(subset)-len(passed))/steps
        summaries.append(row)
        print(json.dumps(row))
    return dict(C_infinity=constant, atol_T=atol, rtol=rtol,
                response_margin_T=response_margin, results=summaries,
                note="Exact-trajectory replay only. Polynomial failures are not retried. Response margin is assumed, not proven."), records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("--basis", type=int, nargs="+", default=(3,6,12))
    parser.add_argument("--atol", type=float, default=1e-6)
    parser.add_argument("--rtol", type=float, default=1e-4)
    parser.add_argument("--response-margin", type=float, default=0., help="Assumed error bound per stored exact field, in tesla")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if min(args.basis) < 1 or min(args.atol, args.rtol, args.response_margin) < 0:
        parser.error("Use positive basis sizes and nonnegative tolerances")
    report, records = replay(args.capture, args.basis, args.atol, args.rtol, args.response_margin)
    output = args.output or args.capture / "replay"
    output.mkdir(parents=True, exist_ok=True)
    (output / "report.json").write_text(json.dumps(report, indent=2)+"\n")
    with (output / "queries.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(dict.fromkeys(k for r in records for k in r)))
        writer.writeheader()
        writer.writerows(records)


if __name__ == "__main__":
    main()
