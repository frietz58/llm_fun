#!/usr/bin/env bash
# Run the whole benchmark suite on one model at one size, then rebuild evals/SUMMARY.md.
#
# Usage:
#   ./run_benchmarks.sh                                   # MODEL and SIZE below
#   ./run_benchmarks.sh Qwen/Qwen3-1.7B-Base small
#   ./run_benchmarks.sh checkpoints/sft smoke --chat-template   # extra args go to `benchmark`
#
# Sizes: smoke | small | medium | full (see `uv run benchmark --help`).

set -euo pipefail

MODEL="${1:-Qwen/Qwen3-0.6B-Base}"
SIZE="${2:-smoke}"
shift $(( $# < 2 ? $# : 2 ))          # everything after MODEL and SIZE is passed through

cd "$(dirname "$0")"
start=$SECONDS

echo "=== Benchmarking $MODEL (size: $SIZE) ==="
status=0
uv run benchmark --model "$MODEL" --size "$SIZE" "$@" || status=$?

# Summarize the same directory the benchmark wrote to (honours a passed-through --out-dir).
evals_dir="evals"
args=("$@")
for i in "${!args[@]}"; do
    [[ "${args[$i]}" == "--out-dir" ]] && evals_dir="${args[$((i + 1))]}"
done

# Rebuild the summary even if a benchmark failed, so finished runs still show up.
uv run eval-summary --evals-dir "$evals_dir"

echo "Total: $(( (SECONDS - start) / 60 )) min $(( (SECONDS - start) % 60 )) s"
exit $status
