"""Read-only environment diagnostics for the research CLI."""

from __future__ import annotations

import hashlib
import os
import shutil
import sys
import tempfile
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path


PACKAGES = (
    "pydantic", "PyYAML", "numpy", "matplotlib", "pandas", "scipy", "scikit-learn",
    "torch", "transformers", "datasets", "peft", "trl", "accelerate", "tokenizers",
    "safetensors", "pytest", "ruff",
)


def _writable_parent(path: Path) -> bool:
    while not path.exists() and path != path.parent:
        path = path.parent
    try:
        with tempfile.TemporaryFile(dir=path):
            return True
    except OSError:
        return False


def diagnose(config: str, model_path: str | None = None) -> dict:
    """Try the same local model loader as training; report missing prerequisites."""
    packages: dict[str, str | None] = {}
    for package in PACKAGES:
        try:
            packages[package] = version(package)
        except PackageNotFoundError:
            packages[package] = None

    gpu: dict = {"available": False, "devices": []}
    if packages["torch"] is not None:
        try:
            import torch

            gpu["available"] = torch.cuda.is_available()
            for index in range(torch.cuda.device_count()):
                props = torch.cuda.get_device_properties(index)
                gpu["devices"].append({"name": props.name, "memory_bytes": props.total_memory})
        except (ImportError, OSError, RuntimeError) as exc:
            gpu["error"] = str(exc)

    model_check: dict = {"loaded": False}
    try:
        from .model_loader import load_components, resolve_config

        cfg = resolve_config(config, **({"model_path": model_path} if model_path else {}))
        model, tokenizer, device = load_components(cfg)
        model_check.update(
            loaded=True, device=str(device), tokenizer=type(tokenizer).__name__,
            model=type(model).__name__,
        )
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        model_check["detail"] = str(exc)

    lock = Path("uv.lock")
    writable = {path: _writable_parent(Path(path)) for path in ("data", "artifacts")}
    python_ok = (3, 11) <= sys.version_info[:2] < (3, 13)
    return {
        "python": sys.version.split()[0],
        "executable": sys.executable,
        "packages": packages,
        "python_supported": python_ok,
        "disk_free_bytes": shutil.disk_usage(os.getcwd()).free,
        "writable_paths": writable,
        "lock_sha256": hashlib.sha256(lock.read_bytes()).hexdigest() if lock.is_file() else None,
        "cuda": gpu,
        "model_check": model_check,
        "data_ready": python_ok and all(writable.values()) and all(
            packages[p] for p in ("pydantic", "PyYAML", "numpy")
        ),
        "training_feasibility": (
            "Stage the pinned checkpoint and install the ML dependencies."
            if not model_check["loaded"]
            else "Run the training smoke test to measure memory and throughput."
            if gpu["available"]
            else "CPU execution available. Measure a smoke run before scheduling full training."
        ),
    }
