"""Recover completed greedy inference batches from a local, checksum-verified journal."""

import hashlib
import json
import os
import tempfile
from pathlib import Path

from .prompt_serializer import prompt, prompt_digest


def _encode(value, *, sort_keys=True):
    return json.dumps(value, sort_keys=sort_keys, ensure_ascii=False, separators=(",", ":"),
                      allow_nan=False).encode("utf8")


def _digest(value, *, sort_keys=True):
    return hashlib.sha256(_encode(value, sort_keys=sort_keys)).hexdigest()


def _runtime(session):
    import torch

    cpu = {}
    cpuinfo = Path("/proc/cpuinfo")
    if cpuinfo.is_file():
        for line in cpuinfo.read_text().split("\n\n", 1)[0].splitlines():
            key, sep, value = line.partition(":")
            if sep and key.strip() in ("model name", "flags", "Features", "CPU part"):
                cpu[key.strip()] = value.strip()
    gpu = None
    if session.device.type == "cuda":
        gpu = [
            torch.cuda.get_device_name(session.device), torch.cuda.get_device_capability(session.device),
            torch.version.cuda, torch.backends.cudnn.version(),
            torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
        ]
    return {
        "device": str(session.device), "dtype": str(session.model.dtype),
        "cpu": cpu, "cpu_capability": torch.backends.cpu.get_cpu_capability(), "gpu": gpu,
        "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
        "torch_build": torch.__config__.show(), "mkldnn": torch.backends.mkldnn.enabled,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "attention": session.model.config._attn_implementation,
    }


def _publish(path, content):
    # link() publishes an already-fsynced inode without clobbering a concurrent writer.
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
        temporary = Path(f.name)
        try:
            f.write(content)
            f.flush()
            os.fsync(f.fileno())
            try:
                os.link(temporary, path)
            except FileExistsError:
                if path.read_bytes() != content:
                    raise ValueError(f"Conflicting journal entry: {path}")
        finally:
            temporary.unlink(missing_ok=True)


def predict_batches(session, rows, batch_size, run):
    """Yield (source batch, raw predictions) and save only complete, bound batches when enabled."""
    cfg = run["resolved_config"]
    cache = cfg.get("prediction_cache_dir")
    if not cache:
        for start in range(0, len(rows), batch_size):
            inputs = rows[start:start + batch_size]
            yield inputs, session.predict_many(inputs)
        return

    provenance = {k: run[k] for k in (
        "kind", "arm", "seed", "model_id", "model_revision", "tokenizer_revision",
        "base_weights_sha256", "serializer_version", "packages", "platform", "python",
        "inference_source_sha256",
    )}
    source = {k: run[k] for k in ("split", "dataset_sha256", "dataset_manifest_sha256",
                                   "source_sha256", "cohort_sha256") if k in run}
    if not ("dataset_sha256" in source or "cohort_sha256" in source):
        raise ValueError("Journal requires a verified frozen dataset or cohort digest")
    training = session.adapter_manifest
    structured = session.arm in ("S0", "AS0")
    protocol = {
        "version": 1, "provenance": provenance, "source": source, "runtime": _runtime(session),
        "adapter": None if training is None else {
            k: training[k] for k in ("run_id", "profile", "checkpoint_sha256", "adapter_file_sha256")
        },
        "ordered_rows_sha256": _digest(rows, sort_keys=False), "structured": structured, "batch_size": batch_size,
        "max_length": cfg["max_length"], "max_new_tokens": cfg["max_new_tokens"],
        "pad": session.tokenizer.pad_token_id, "eos": session.tokenizer.eos_token_id,
    }
    namespace = _digest(protocol)
    folder = Path(cache) / namespace
    folder.mkdir(parents=True, exist_ok=True)
    _publish(folder / "protocol.json", _encode(protocol))
    journal = {"protocol_sha256": namespace, "reused_batches": 0, "generated_batches": 0}
    run["prediction_journal"] = journal
    for start in range(0, len(rows), batch_size):
        inputs = rows[start:start + batch_size]
        prompts = [prompt(session.tokenizer, case, structured) for case in inputs]
        prompt_info = [(prompt_digest(text), len(ids), _digest(ids)) for text, ids in prompts]
        batch_key = _digest([namespace, start, [r["id"] for r in inputs], prompt_info])
        path = folder / f"{start:08d}.json"
        reused = path.exists()
        if reused:
            envelope = json.loads(path.read_bytes())
            predictions = envelope["predictions"]
            digest = _digest([batch_key, predictions], sort_keys=False)
            if envelope.get("key") != batch_key or envelope.get("sha256") != digest:
                raise ValueError(f"Batch journal checksum or identity mismatch: {path}")
        else:
            predictions = session.predict_many(inputs)
        for case, prediction, (expected_prompt, input_tokens, _) in zip(
            inputs, predictions, prompt_info, strict=True
        ):
            if (not isinstance(prediction, dict)
                    or any(prediction.get(k) != v for k, v in case.items())
                    or (prediction.get("arm"), prediction.get("seed")) != (session.arm, session.seed)
                    or prediction.get("prompt_sha256") != expected_prompt
                    or prediction.get("input_tokens") != input_tokens
                    or not isinstance(prediction.get("raw_output"), str)):
                raise ValueError(f"Batch journal prediction differs from frozen input {case['id']}")
        if not reused:
            envelope = {"key": batch_key, "predictions": predictions,
                        "sha256": _digest([batch_key, predictions], sort_keys=False)}
            # Keep field order so resumed prediction JSONL retains its uninterrupted byte digest.
            _publish(path, _encode(envelope, sort_keys=False))
        journal["reused_batches" if reused else "generated_batches"] += 1
        yield inputs, predictions
