#!/usr/bin/env bash
# AKO4ALL bench for the dense K-quant MMQ path (test-inkling-kquant-tile --bench-dense).
# Builds on the rented CloudRift RTX 5090 lab box via on-box (tree as-is), then runs the bench.
# Usage: scripts/ako4all/bench.sh <iter-label> [iters]
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
label="${1:?usage: bench.sh <iter-label> [iters]}"
iters="${2:-30}"
ON_MAC_HOST=rift5090 on-box sh -c "cmake --build build-ako --target test-inkling-kquant-tile -j\$(nproc) > /tmp/ako-build-${label}.log 2>&1 && ./build-ako/bin/test-inkling-kquant-tile --bench-dense $iters" 2>&1 | tee "_bench_output_${label}.txt"
