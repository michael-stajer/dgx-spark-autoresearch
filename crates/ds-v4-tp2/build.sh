#!/usr/bin/env bash
set -euo pipefail

# Build spark-v4-tp2 on DGX Spark (aarch64 GB10 SM_121)
DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$DIR/build}"
mkdir -p "$OUT"

NVCC="${NVCC:-/usr/local/cuda/bin/nvcc}"
if [ -d "$HOME/spark-models/rust-canary/rustup" ]; then
    export RUSTUP_HOME="${RUSTUP_HOME:-$HOME/spark-models/rust-canary/rustup}"
    export CARGO_HOME="${CARGO_HOME:-$HOME/spark-models/rust-canary/cargo}"
fi
RUSTC="${RUSTC:-$HOME/spark-models/rust-canary/cargo/bin/rustc}"
if [ ! -x "$RUSTC" ]; then
    RUSTC="$(command -v rustc)"
fi

gcc -O3 -fPIC -I"$DIR/csrc" -I/usr/local/cuda/include -c "$DIR/csrc/roce_tp2.c" -o "$OUT/roce_tp2.o"
"$NVCC" -O3 --use_fast_math -std=c++17 -lineinfo -gencode arch=compute_121a,code=sm_121a -Xcompiler -fPIC,-O3 -I"$DIR/csrc" -c "$DIR/csrc/v4_kernels.cu" -o "$OUT/v4_kernels.o"
ar rcs "$OUT/libds_v4_tp2_native.a" "$OUT/roce_tp2.o" "$OUT/v4_kernels.o"
"$RUSTC" --edition 2021 -O "$DIR/src/main.rs" -o "$OUT/spark-v4-tp2" -L native="$OUT" -L native=/usr/local/cuda/lib64 -l static=ds_v4_tp2_native -l cudart -l ibverbs -l stdc++ -l pthread

echo "Built $OUT/spark-v4-tp2"
