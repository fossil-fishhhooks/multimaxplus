#!/usr/bin/env bash
# Accuracy gates for both predictors. Run outside MPI; timings are separate.
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
output=${1:?Usage: bash benchmarks/validate_demag.sh OUTPUT_DIRECTORY [SP4_INITIAL.npy]}
initial=${2:-$output/sp4-initial.npy}
double_build=${DOUBLE_BUILD_DIR:-build-a100-double}
single_build=${SINGLE_BUILD_DIR:-build-a100}
mkdir "$output"
unset MUMAXPLUS_DEMAG_SUBSPACE MUMAXPLUS_SUBSPACE_AUDIT

run() {
  local name=$1
  shift
  echo "Checking $name ..."
  if "$@" > "$output/$name.log" 2>&1; then
    tail -n 3 "$output/$name.log"
  else
    tail -n 20 "$output/$name.log"
    echo "FAIL: $name; see $output/$name.log"
    python - "$output" "$name" <<'PY'
import json
from pathlib import Path
import sys
(Path(sys.argv[1]) / 'validation.json').write_text(json.dumps(
    dict(passed=False, failed_job=sys.argv[2]), indent=2)+'\n')
PY
    return 1
  fi
}

if [[ ! -f "$initial" ]]; then
  run prepare env MUMAXPLUS_FP_PRECISION=DOUBLE python benchmarks/demag_extrapolation.py \
    --build-dir "$double_build" --grid 128 32 1 --prepare-sp4 "$initial"
fi

run host-copies-build "${CUDACXX:-nvcc}" -std=c++14 -Isrc/cudautil \
  benchmarks/check_host_copies.cu src/cudautil/gpumemorypool.cu \
  src/cudautil/cudastream.cu -o "$output/check-host-copies"
run host-copies "$output/check-host-copies"

for precision in ${PRECISIONS:-DOUBLE SINGLE}; do
  case "$precision" in
    DOUBLE) build=$double_build ;;
    SINGLE) build=$single_build ;;
    *) echo "Unknown precision: $precision"; exit 1 ;;
  esac
  export MUMAXPLUS_FP_PRECISION=$precision
  run "$precision-subspace-one" python benchmarks/subspace_demag_smoke.py \
    --precision "$precision" --build-dir "$build"
  run "$precision-subspace-two" mpirun --allow-run-as-root --bind-to none -n 2 \
    python benchmarks/subspace_demag_smoke.py --multigpu --precision "$precision" --build-dir "$build"
  run "$precision-retry" mpirun --allow-run-as-root --bind-to none -n 2 \
    python benchmarks/demag_extrapolation.py --multigpu --build-dir "$build" \
    --grid 8 6 4 --times-ps 2 --atol 0 --rtol 0 --expect-retry --lifecycle \
    --max-error 1e-4 --max-predictor-error 1e-4 --output "$output/$precision-retry"
  for scenario in relaxation reversal domain_wall spin_wave material shaped anisotropy_dmi dynamic_bias; do
    run "$precision-$scenario" mpirun --allow-run-as-root --bind-to none -n 2 \
      python benchmarks/demag_extrapolation.py --multigpu --build-dir "$build" \
      --case "$scenario" --grid 32 16 4 --times-ps 10 100 \
      --predictors polynomial subspace --audit-subspace \
      --trace-points 64 \
      --max-error 1e-4 --max-predictor-error 1e-4 --output "$output/$precision-$scenario"
  done
  for scenario in standard4a standard4b; do
    times=(100)
    if [[ "$scenario" == standard4b ]]; then times+=(1000); fi
    run "$precision-$scenario" mpirun --allow-run-as-root --bind-to none -n 2 \
      python benchmarks/demag_extrapolation.py --multigpu --build-dir "$build" \
      --case "$scenario" --grid 128 32 1 --times-ps "${times[@]}" --initial-state "$initial" \
      --predictors polynomial subspace --audit-subspace \
      --trace-points 64 \
      --max-error 1e-4 --max-predictor-error 1e-4 --output "$output/$precision-$scenario"
  done
done

python - "$output" <<'PY'
import json
from pathlib import Path
import sys
root = Path(sys.argv[1])
reports = sorted(root.glob('*/validation.json'))
assert reports, 'No trajectory reports found'
for path in reports:
    report = json.loads(path.read_text())
    assert report['passed'] and report['accuracy_gated'], f'Accuracy gate failed: {path}'
    a = json.loads(path.with_name('rank-0-stats.json').read_text())
    b = json.loads(path.with_name('rank-1-stats.json').read_text())
    assert a == b, f'Rank decisions differ: {path.parent}'
(root / 'validation.json').write_text(json.dumps(dict(
    passed=True, max_vector_error=1e-4, cases=[p.parent.name for p in reports],
    scope='Fixed-step Fehlberg; deterministic single ferromagnet; one/two GPUs; no PBC.',
    note='Tested cases only. Field tolerances do not bound arbitrary trajectory errors.'
), indent=2)+'\n')
print('PASS: requested accuracy limits, field audits, fallback and rank decisions.')
PY
