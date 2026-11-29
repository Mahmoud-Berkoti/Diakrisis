#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
python_bin="${PYTHON:-python}"
cli=("$python_bin" -m code_review_security.cli)
model_args=()
if [[ -n "${MODEL_PATH:-}" ]]; then model_args+=(--model-path "$MODEL_PATH"); fi
read -ra seeds <<< "${SEEDS:-11 22 33}"
"${cli[@]}" doctor --require-model "${model_args[@]}"
"${cli[@]}" generate
"${cli[@]}" validate
"${cli[@]}" split-audit
"$python_bin" -m pytest -q
for seed in "${seeds[@]}"; do
    for arm in C0 A0; do
        "${cli[@]}" train --arm "$arm" --seed "$seed" "${model_args[@]}"
    done
    for split in test_clean test_seen test_ood; do
        for arm in B0 C0 A0 S0 AS0; do
            "${cli[@]}" evaluate --arm "$arm" --split "$split" --seed "$seed" "${model_args[@]}"
        done
    done
done
for split in test_clean test_seen test_ood; do
    "${cli[@]}" compare --arms C0,A0 --split "$split" --out "artifacts/comparisons/$split"
done
"${cli[@]}" report
