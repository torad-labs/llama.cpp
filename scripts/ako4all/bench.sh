#!/usr/bin/env bash
# AKO4ALL bench for the dense K-quant MMQ path (test-inkling-kquant-tile --bench-dense).
# Builds on the rented CloudRift RTX 5090 lab box via on-box (tree as-is), then runs the bench.
# Usage: scripts/ako4all/bench.sh <iter-label> [iters]
set -uo pipefail
cd "$(git rev-parse --show-toplevel)"
label="${1:?usage: bench.sh <iter-label> [iters]}"
iters="${2:-30}"
out="_bench_output_${label}.txt"
ON_MAC_HOST=rift5090 on-box sh -c "cmake --build build-ako --target test-inkling-kquant-tile -j\$(nproc) > /tmp/ako-build-${label}.log 2>&1 && ./build-ako/bin/test-inkling-kquant-tile --bench-dense $iters" > "$out" 2>&1
rc=$?
cat "$out"
n=$(grep -c '^DENSE' "$out" || true)
if [ $rc -ne 0 ] || [ "$n" -ne 16 ] || grep -qE 'FAIL|CUDA error|Aborted' "$out"; then
  echo "BENCH INVALID for $label (rc=$rc dense_lines=$n)" >&2
  exit 3
fi
