#!/usr/bin/env bash
# Run the frozen, single-seed CPU experiment from research/cpu-pilot.md.
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
python_bin="${PYTHON:-python}"
cli=("$python_bin" -m code_review_security.cli)
pilot_root="${ARTIFACTS_DIR:-artifacts/pilot}"
if [[ -z "${ARTIFACTS_DIR:-}" && -d "$pilot_root/runs" ]]; then
    mkdir -p artifacts/reproductions
    pilot_root="$(mktemp -d artifacts/reproductions/pilot-XXXXXXXX)"
fi
echo "Pilot artifacts: $pilot_root"
smoke_root="${SMOKE_ARTIFACTS_DIR:-artifacts/smoke}"
model_args=()
if [[ -n "${MODEL_PATH:-}" ]]; then model_args+=(--model-path "$MODEL_PATH"); fi
"${cli[@]}" doctor --require-model "${model_args[@]}"
"${cli[@]}" generate
"${cli[@]}" validate
"${cli[@]}" split-audit
"$python_bin" -m pytest -q
"${cli[@]}" train --arm C0 --smoke --seed 11 --artifacts-dir "$smoke_root" "${model_args[@]}"
pilot_args=(--profile pilot --seed 11 --artifacts-dir "$pilot_root" "${model_args[@]}")
for arm in C0 A0; do
    "${cli[@]}" train --arm "$arm" --limit 96 --validation-limit 24 "${pilot_args[@]}"
done
for split in test_clean test_seen test_ood; do
    limit=48
    if [[ "$split" == test_ood ]]; then limit=60; fi
    for arm in B0 C0 A0 S0 AS0; do
        "${cli[@]}" evaluate --arm "$arm" --split "$split" --limit "$limit" "${pilot_args[@]}"
    done
    "${cli[@]}" compare --arms C0,A0 --split "$split" --runs "$pilot_root/runs" --out "$pilot_root/comparisons/$split"
done
"${cli[@]}" report --runs "$pilot_root/runs" --out "$pilot_root/report"
