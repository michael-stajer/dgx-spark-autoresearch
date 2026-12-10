#!/usr/bin/env bash
set -euo pipefail
# Run through scripts/run_test_cycle.sh --command. No GPU or NIC is initialized.
repo_root="$(cd "$(dirname "$0")/.." && pwd)"
trial_dir="$(mktemp -d)"
trap 'rm -rf "$trial_dir"' EXIT
cuda_root="${CUDA_HOME:-/usr/local/cuda}"
source_file="$repo_root/crates/ds-v4-tp2/csrc/roce_tp2.c"
for test_name in roce_mailbox_test roce_mailbox_threaded; do
  gcc -O2 -pthread -I"$cuda_root/include" -I"$(dirname "$source_file")" \
    "-DROCE_SOURCE=\"$source_file\"" "$repo_root/crates/ds-v4-tp2/tests/$test_name.c" \
    -L"$cuda_root/lib64" -lcudart -libverbs -o "$trial_dir/$test_name"
done
"$trial_dir/roce_mailbox_test"
"${RUSTC:-rustc}" --test "$repo_root/crates/ds-v4-tp2/tests/roce_mailbox_conform.rs" -o "$trial_dir/conform"
ROCE_TEST_BIN="$trial_dir/roce_mailbox_threaded" ROCE_SPEC_DIR="$repo_root/specs" \
  EVERYSTATE_BIN="$(command -v everystate)" "$trial_dir/conform" --nocapture
