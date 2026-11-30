#!/usr/bin/env bash
# Run from the active SDK/Python environment, outside mpirun.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
output=${1:?Usage: bash benchmarks/collect_final.sh OUTPUT ORIGINAL_REPO}
original=${2:?Supply the unmodified mumax+ checkout}
build=${BUILD_DIR:-build-a100}
command -v mpirun >/dev/null
compgen -G "$original/build/src/bindings/_mumaxpluscpp_single*.so" >/dev/null
export MUMAXPLUS_FP_PRECISION=SINGLE
mkdir -p "$output"
output=$(realpath "$output")

mpirun --allow-run-as-root --bind-to none -n 2 \
  python benchmarks/demag_extrapolation.py --build-dir "$build" --multigpu \
  --lifecycle --grid 8 6 4 --times-ps 2 \
  --atol 0 --rtol 0 --expect-retry --output "$output/smoke"

python benchmarks/demag_extrapolation.py --build-dir "$build" \
  --grid 128 32 1 --prepare-sp4 "$output/sp4-initial.npy"

for problem in standard4a standard4b; do
  mpirun --allow-run-as-root --bind-to none -n 2 \
    python benchmarks/demag_extrapolation.py --build-dir "$build" --multigpu \
  --case "$problem" --initial-state "$output/sp4-initial.npy" \
  --grid 128 32 1 --times-ps 100 1000 --dt-ps 0.1 \
  --max-error 1e-4 --output "$output/$problem-accuracy"
  python benchmarks/benchmark_extrapolation.py --build-dir "$build" \
  --original-repo "$original" --original-build-dir build \
  --modes original normal exact2 extrapolated2 \
  --case "$problem" --initial-state "$output/sp4-initial.npy" \
  --sizes 128x32x1 --steps 2000 --batches 5 \
  --output "$output/$problem-timing"
done

# Re-measure large synthetic workloads on the same hardware/revisions.
python benchmarks/benchmark_extrapolation.py --build-dir "$build" \
  --original-repo "$original" --original-build-dir build \
  --modes original normal exact2 extrapolated2 \
  --sizes 512x512x32 1024x1024x32 --steps 200 --batches 3 \
  --output "$output/scaling"

python - "$output" <<'CHECK'
import json
from pathlib import Path
import sys
for path in Path(sys.argv[1]).glob("*/rank-1-stats.json"):
    assert json.loads(path.read_text()) == json.loads(path.with_name("rank-0-stats.json").read_text()), path
print("Accuracy rank counters agree")
CHECK
tar -czf "$output.tar.gz" -C "$(dirname "$output")" "$(basename "$output")"
echo "Collected $output.tar.gz"
