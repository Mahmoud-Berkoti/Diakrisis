# Reproduce Diakrisis

Run commands from the project root. Install uv 0.13.9 and use Python 3.11. The lock contains the Python dependencies, hashes, and CPU and CUDA wheel sources. On Linux x86-64, install one hardware profile per environment.

## Setup

```bash
uv python install 3.11
uv sync --locked --extra cpu --python 3.11
source .venv/bin/activate
```

For a compatible NVIDIA GPU and driver, replace `--extra cpu` with `--extra cuda` to install the CUDA 12.6 build. For data preparation and the offline scoring tests alone, use `uv sync --locked --python 3.11`. The latter environment omits the model libraries. Dependencies require an initial download unless already cached.

## Stage the base checkpoint

The download below requests the official Qwen repository at the immutable Git revision used in all arms. Run once with Internet access in the ML environment. Store the path outside the repository. Local loading validates the weight checksum and model/tokenizer files. Model runs load safetensors and turn off remote model code.

```bash
export MODEL_PATH="$PWD/../qwen2.5-0.5b-instruct"
python - <<'PYCODE'
import os
from huggingface_hub import snapshot_download

snapshot_download(
    repo_id="Qwen/Qwen2.5-0.5B-Instruct",
    revision="7ae557604adf67be50417f59c2c2f167def9a775",
    local_dir=os.environ["MODEL_PATH"],
    allow_patterns=[
        "config.json", "generation_config.json", "tokenizer.json",
        "tokenizer_config.json", "merges.txt", "vocab.json",
        "model.safetensors", "LICENSE",
    ],
)
PYCODE
export HF_HUB_OFFLINE=1
diakrisis doctor --require-model --model-path "$MODEL_PATH"
```

Checkpoint revision `7ae557604adf67be50417f59c2c2f167def9a775`. Weights SHA-256 `fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe`.

## Run the checks and experiment

```bash
ruff check src tests
mypy src/code_review_security/cli.py src/code_review_security/doctor.py
pytest -q
scripts/run_minimal.sh
scripts/run_pilot.sh
```

The minimal script generates, validates and audits the dataset, exercises the original model on validation examples and runs a small LoRA overfit check. Its predictions and adapter sit under `artifacts/smoke`. The original development smoke run used `artifacts/runs`. Smoke records do not count toward the pilot.

The pilot script repeats the smoke check, then trains both matched arms for two epochs at seed 11. Each arm uses 96 underlying clean examples. Validation uses up to 24 rows. Evaluation selects whole groups with caps of 48 clean, 48 seen and 60 held-out rows. Selection can yield fewer rows than a cap. The five conditions share test inputs and decoding settings. See `research/cpu-pilot.md` for the frozen design. Pilot raw predictions, manifests and adapters go under `artifacts/pilot/runs`. Tables and plots go under `artifacts/pilot/report`.

For a new pilot repetition, set `ARTIFACTS_DIR` to an empty directory, for example `ARTIFACTS_DIR=artifacts/pilot-rep2 scripts/run_pilot.sh`. This keeps repeated runs of the same arm and seed from entering one comparison. Use `SMOKE_ARTIFACTS_DIR` to change the smoke destination. Set `PYTHON` to the absolute path to the experiment interpreter if you use a different environment.

```bash
scripts/run_full.sh
```

The full script trains C0 and A0 on the full partitions at seeds 11, 22 and 33, evaluates B0, C0, A0, S0 and AS0, then writes comparisons and the report. The full run takes more compute than the CPU pilot. Run from a fresh artifact tree to keep pilot and full profiles independent.

To inspect the synthetic data and run the mock tests without a checkpoint, run:

```bash
diakrisis generate
diakrisis validate
diakrisis split-audit
pytest -q
```

## Recover a stopped training process

A failed training attempt has a separate run directory. After confirmed host loss, record the old manifest status as `interrupted` and preserve the directory. The dedicated final adapter uses safetensors. Epoch checkpoints also store optimizer, scheduler and RNG state for training recovery. Use only checkpoints produced by your local training run.

To continue, copy the original training YAML, preserving its contents, and add `resume_run: PREVIOUS_RUN_ID`. Use the original command, artifact root, profile, seed, data selection and other overrides with the new YAML. The trainer checks the previous run's base revision, data, training sources, target labels, validation rows, dtype and optimizer settings. A successful resume writes a fresh run manifest linking the source checkpoint and its hashes. Earlier model-only checkpoints require a fresh run from the same seed.

When the delivered pilot already exists, the pilot script writes a new run under `artifacts/reproductions/`. The terminal prints the output path. Set `ARTIFACTS_DIR` to an empty directory to select a specific destination.
