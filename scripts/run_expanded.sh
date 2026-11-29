#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

: "${MODEL_PATH:?Set MODEL_PATH to the pinned local Qwen snapshot}"
: "${MBPP_SOURCE:?Set MBPP_SOURCE to the pinned sanitized-mbpp.json}"
python_bin="${PYTHON:-python}"
study_root="${EVAL_ROOT:-artifacts/expanded}"
splits=("$@")
if (( ${#splits[@]} == 0 )); then
    splits=(test_clean test_seen test_ood)
fi
for split in "${splits[@]}"; do
    case "$split" in
        test_clean|test_seen|test_ood) ;;
        *) echo "Unknown test partition: $split" >&2; exit 2 ;;
    esac
done
export HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
mkdir -p "$study_root"
out=$(mktemp -d "$study_root/run-XXXXXXXX")
echo "Writing results to $out"
cli=("$python_bin" -m code_review_security.cli)
settings=(--config configs/eval_expanded.yaml --model-path "$MODEL_PATH" --seed 11
          --prediction-cache-dir "$study_root/batches")
"${cli[@]}" mbpp-cohort --source "$MBPP_SOURCE" > "$out/mbpp-cohort.json"

for arm in C0 A0; do
    case "$arm" in
        C0) adapter=artifacts/pilot/runs/20261125T202703-train-C0-11-5e0f5b86/adapter ;;
        A0) adapter=artifacts/pilot/runs/20261125T202703-train-A0-11-ec893094/adapter ;;
    esac
    for split in "${splits[@]}"; do
        "${cli[@]}" evaluate --arm "$arm" --split "$split" "${settings[@]}" \
            --adapter-dir "$adapter" --artifacts-dir "$out/synthetic"
    done
    "${cli[@]}" evaluate-mbpp --arm "$arm" --source "$MBPP_SOURCE" "${settings[@]}" \
        --adapter-dir "$adapter" --artifacts-dir "$out/mbpp"
done
"$python_bin" -m code_review_security.exposure --model-path "$MODEL_PATH" \
    --validation-loss --out "$out/training-exposure.json"
"$python_bin" scripts/expanded_results.py --runs "$out/synthetic" --splits "${splits[@]}" \
    --mbpp-runs "$out/mbpp" --mbpp-source "$MBPP_SOURCE" --out "$out/results.json"
echo "Verified results: $out/results.json"
