"""Verified local model loading and immutable, retry-safe experiment records."""

import hashlib
import importlib.metadata
import json
import platform
import subprocess
import time
import uuid
from contextlib import contextmanager
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

import yaml

from .prompt_serializer import VERSION

MODEL_ID = "Qwen/Qwen2.5-0.5B-Instruct"
REVISION = "7ae557604adf67be50417f59c2c2f167def9a775"
WEIGHTS_SHA256 = "fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe"
BLOBS = {
    "config.json": "0dbb161213629a23f0fc00ef286e6b1e366d180f",
    "generation_config.json": "dfc11073787daf1b0f9c0f1499487ab5f4c93738",
    "tokenizer.json": "443909a61d429dff23010e5bddd28ff530edda00",
    "tokenizer_config.json": "07bfe0640cb5a0037f9322287fbfc682806cf672",
    "merges.txt": "20024bfe7c83998e9aeaf98a0cd6a2ce6306c2f0",
    "vocab.json": "4783fe10ac3adce15ac8f358ef5462739852c569",
}
DEFAULT_CONFIG = {
    "model_id": MODEL_ID,
    "model_revision": REVISION,
    "model_license": "Apache-2.0",
    "local_files_only": True,
    "device": "auto",
    "cpu_threads": 4,
    "cpu_precision": "bfloat16",
    "max_length": 1536,
    "max_new_tokens": 80,
    "inference_batch_size": 4,
    "data_dir": "data/synthetic",
    "artifacts_dir": "artifacts",
    "profile": "full",
}


def resolve_config(config=None, **overrides):
    cfg = DEFAULT_CONFIG.copy()
    model_config = Path("configs/model.yaml")
    if model_config.is_file():
        cfg.update(yaml.safe_load(model_config.read_text()) or {})
    if config is not None:
        cfg.update(
            config if isinstance(config, dict) else yaml.safe_load(Path(config).read_text()) or {}
        )
    cfg.update({key: value for key, value in overrides.items() if value is not None})
    if (cfg["model_id"], cfg["model_revision"]) != (MODEL_ID, REVISION):
        raise ValueError("This experiment pins Qwen2.5-0.5B-Instruct at its audited revision")
    return cfg


def sha256(path):
    with Path(path).open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@lru_cache(maxsize=8)
def _weight_hash(path, size, mtime_ns):
    return sha256(path)


def checked_model_path(cfg):
    from huggingface_hub import snapshot_download

    if cfg.get("model_path"):
        path = Path(cfg["model_path"])
    else:
        path = Path(
            snapshot_download(
                repo_id=MODEL_ID,
                revision=REVISION,
                local_files_only=cfg["local_files_only"],
                allow_patterns=[*BLOBS, "model.safetensors", "LICENSE"],
            )
        )
    weights = path / "model.safetensors"
    stat = weights.stat()
    if _weight_hash(weights.resolve(), stat.st_size, stat.st_mtime_ns) != WEIGHTS_SHA256:
        raise ValueError("Base checkpoint checksum differs from the pinned Qwen weights")
    for filename, expected in BLOBS.items():
        data = (path / filename).read_bytes()
        actual = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
        if actual != expected:
            raise ValueError(f"Pinned model file mismatch: {filename}")
    return path


def load_components(config=None):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    cfg = resolve_config(config)
    path = checked_model_path(cfg)
    requested = cfg["device"]
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if requested == "auto" else requested
    )
    if device.type == "cuda":
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    elif device.type == "cpu":
        torch.set_num_threads(int(cfg["cpu_threads"]))
        dtype = {"bfloat16": torch.bfloat16, "float32": torch.float32}[cfg["cpu_precision"]]
    else:
        raise ValueError("Supported device values are auto, cpu, and cuda")
    kwargs = {"trust_remote_code": False, "local_files_only": True}
    tokenizer = AutoTokenizer.from_pretrained(path, **kwargs)
    model = AutoModelForCausalLM.from_pretrained(
        path, torch_dtype=dtype, use_safetensors=True, **kwargs
    )
    return model.to(device), tokenizer, device


def write_json(path, obj):
    path = Path(path)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False, default=str) + "\n")
    temp.replace(path)


def data_identity(cfg, split):
    data = Path(cfg["data_dir"])
    manifest = data.parent / "manifests" / "manifest.json"
    actual = sha256(data / (split + ".jsonl"))
    record = json.loads(manifest.read_text())
    if record["sha256"][split] != actual:
        raise ValueError(f"Split {split} failed frozen dataset digest validation")
    return {"dataset_manifest_sha256": sha256(manifest), "dataset_sha256": actual}


@contextmanager
def experiment(cfg, kind, arm, seed, **metadata):
    import torch

    runs = Path(cfg["artifacts_dir"]) / "runs"
    stamp = datetime.now(timezone.utc)
    run_id = f"{stamp:%Y%m%dT%H%M%S}-{kind}-{arm}-{seed}-{uuid.uuid4().hex[:8]}"
    folder = runs / run_id
    folder.mkdir(parents=True, exist_ok=False)
    try:
        git = subprocess.run(
            ["git", "rev-parse", "HEAD"], check=True, capture_output=True, text=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        git = None
    lock = Path("uv.lock")
    manifest = {
        "run_id": run_id,
        "timestamp": stamp.isoformat(),
        "kind": kind,
        "arm": arm,
        "seed": seed,
        "profile": cfg["profile"],
        "backend": "transformers",
        "status": "running",
        "resolved_config": cfg,
        "model_id": MODEL_ID,
        "model_revision": REVISION,
        "tokenizer_revision": REVISION,
        "model_license": cfg["model_license"],
        "base_weights_sha256": WEIGHTS_SHA256,
        "serializer_version": VERSION,
        "git_commit": git,
        "lock_sha256": sha256(lock) if lock.is_file() else None,
        "packages": {
            p: importlib.metadata.version(p)
            for p in (
                "torch",
                "transformers",
                "tokenizers",
                "datasets",
                "peft",
                "trl",
                "accelerate",
                "safetensors",
            )
        },
        "python": platform.python_version(),
        "platform": platform.platform(),
        "cpu": platform.processor() or platform.machine(),
        **metadata,
    }
    gpu = torch.cuda.is_available() and cfg["device"] != "cpu"
    manifest["gpu"] = torch.cuda.get_device_name(0) if gpu else None
    manifest["gpu_total_bytes"] = torch.cuda.get_device_properties(0).total_memory if gpu else None
    if gpu:
        torch.cuda.reset_peak_memory_stats()
    path = folder / "run_manifest.json"
    write_json(path, manifest)
    start = time.monotonic()
    try:
        yield folder, manifest
    except BaseException as exc:
        manifest.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    else:
        manifest["status"] = "complete"
    finally:
        manifest.update(
            wall_seconds=time.monotonic() - start,
            peak_vram_bytes=torch.cuda.max_memory_allocated() if gpu else None,
        )
        write_json(path, manifest)


def verify_adapter(path, model_config, arm, seed):
    cfg = resolve_config(model_config)
    path = Path(path)
    m = json.loads((path.parent / "run_manifest.json").read_text())
    required = {
        "arm": arm,
        "seed": seed,
        "kind": "train",
        "backend": "transformers",
        "status": "complete",
        "model_revision": cfg["model_revision"],
        "profile": cfg.get("adapter_profile") or cfg["profile"],
    }
    if any(m.get(k) != v for k, v in required.items()):
        raise ValueError("Adapter does not match the requested training run")
    provenance = {
        "model_id": cfg["model_id"],
        "tokenizer_revision": REVISION,
        "base_weights_sha256": WEIGHTS_SHA256,
        "serializer_version": VERSION,
    }
    for field, expected in provenance.items():
        if field in m and m[field] != expected:
            raise ValueError(f"Adapter training manifest has an incompatible {field}")
    hashes = m["adapter_file_sha256"]
    if "checkpoint_sha256" in m and m["checkpoint_sha256"] != hashes["adapter_model.safetensors"]:
        raise ValueError("Declared checkpoint checksum differs from the adapter weights checksum")
    for name in ("adapter_model.safetensors", "adapter_config.json"):
        if sha256(path / name) != hashes[name]:
            raise ValueError(f"Adapter checksum mismatch: {name}")
    return m


def find_adapter(cfg, arm, seed):
    if cfg.get("adapter_dir"):
        candidate = Path(cfg["adapter_dir"])
        return candidate, verify_adapter(candidate, cfg, arm, seed)
    matches = []
    for p in (Path(cfg["artifacts_dir"]) / "runs").glob("*/run_manifest.json"):
        m = json.loads(p.read_text())
        if (m.get("status"), m.get("kind"), m.get("arm"), m.get("seed"), m.get("profile")) == (
            "complete",
            "train",
            arm,
            seed,
            cfg.get("adapter_profile") or cfg["profile"],
        ):
            matches.append(p.parent / "adapter")
    if len(matches) != 1:
        raise ValueError(
            f"Found {len(matches)} matching {arm} adapters; select one with adapter_dir"
        )
    return matches[0], verify_adapter(matches[0], cfg, arm, seed)
