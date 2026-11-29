#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1
export TOKENIZERS_PARALLELISM=false
python_bin="${PYTHON:-python}"
cli=("$python_bin" -m code_review_security.cli)
smoke_root="${SMOKE_ARTIFACTS_DIR:-artifacts/smoke}"
model_args=()
if [[ -n "${MODEL_PATH:-}" ]]; then model_args+=(--model-path "$MODEL_PATH"); fi
"${cli[@]}" generate --config configs/data.yaml
"${cli[@]}" validate
"${cli[@]}" split-audit
"$python_bin" -m pytest -q
"${cli[@]}" doctor --require-model "${model_args[@]}"
"${cli[@]}" evaluate --arm B0 --split val --profile pilot --limit 4 --artifacts-dir "$smoke_root" "${model_args[@]}"
"${cli[@]}" train --arm C0 --smoke --artifacts-dir "$smoke_root" "${model_args[@]}"
