"""Train comparable clean and defensive LoRA adapters on frozen synthetic examples."""

import gc
import hashlib
import json
from functools import partial
from typing import Any

from .data_validation import load_rows, training_rows
from .model_loader import (
    data_identity,
    experiment,
    load_components,
    resolve_config,
    sha256,
    write_json,
)
from .prompt_serializer import collate_batch, training_example


def budget_digest(items):
    return hashlib.sha256(json.dumps(items, separators=(",", ":")).encode()).hexdigest()


def _check_parity(folder, manifest):
    other = "A0" if manifest["arm"] == "C0" else "C0"
    for path in folder.parent.glob("*/run_manifest.json"):
        run = json.loads(path.read_text())
        if (
            run.get("arm"),
            run.get("kind"),
            run.get("seed"),
            run.get("status"),
            run.get("profile"),
            run.get("dataset_manifest_sha256"),
        ) != (
            other,
            "train",
            manifest["seed"],
            "complete",
            manifest["profile"],
            manifest["dataset_manifest_sha256"],
        ):
            continue
        for key in (
            "model_revision",
            "train_pair_digest",
            "training_steps",
            "target_tokens",
            "train_examples",
            "validation_digest",
            "epochs",
            "optimizer_protocol_sha256",
        ):
            if manifest[key] != run[key]:
                raise ValueError(f"Matched training budget differs in {key} for {run['run_id']}")


def _resume_checkpoint(cfg, run, folder):
    """Allow a locally produced checkpoint only for an identical interrupted experiment."""
    selected = cfg.get("resume_run")
    if not selected:
        return None
    parent = (folder.parent / selected).resolve()
    if parent.parent != folder.parent.resolve():
        raise ValueError("resume_run must name a sibling run ID")
    previous = json.loads((parent / "run_manifest.json").read_text())
    checks = (
        "arm",
        "seed",
        "profile",
        "model_revision",
        "dataset_manifest_sha256",
        "train_pair_digest",
        "validation_digest",
        "optimizer_protocol_sha256",
        "dtype",
    )
    if previous.get("status") != "interrupted" or any(previous.get(k) != run[k] for k in checks):
        raise ValueError(
            "Resume requires an interrupted training run with matching data and protocol"
        )
    checkpoints = sorted(
        (parent / "checkpoints").glob("checkpoint-*"),
        key=lambda p: int(p.name.split("-")[-1]),
        reverse=True,
    )
    components = (
        "adapter_model.safetensors",
        "adapter_config.json",
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        "rng_state.pth",
    )
    for checkpoint in checkpoints:
        if all((checkpoint / name).is_file() for name in components):
            run["resumed_from"] = {
                "run_id": previous["run_id"],
                "checkpoint": checkpoint.name,
                "sha256": {name: sha256(checkpoint / name) for name in components},
            }
            return str(checkpoint)
    raise ValueError("No complete optimizer, scheduler and RNG state in interrupted run")


def train(arm, config, seed=11, smoke=False, **overrides):
    import torch
    from datasets import Dataset
    from peft import LoraConfig, PeftModel, get_peft_model
    from transformers import set_seed
    from trl import SFTConfig, SFTTrainer

    from .data_validation import select_groups
    from .evaluate import generate_batch

    if arm not in ("A0", "C0"):
        raise ValueError("Training arm must be A0 or C0")
    cfg = resolve_config(config, **overrides)
    if smoke:
        cfg.update(profile="smoke", limit=16, validation_limit=16, epochs=2, accumulation=1)
    if cfg.get("limit") and cfg["profile"] == "full":
        raise ValueError("Specify profile=pilot for a capped training run")
    set_seed(seed)
    fraction = float(cfg.get("attack_fraction", 0.5))
    rows = training_rows(cfg["data_dir"], arm, fraction=fraction, seed=seed)
    rows = select_groups(rows, cfg.get("limit"), seed)
    validation = select_groups(load_rows(cfg["data_dir"], "val"), cfg.get("validation_limit"), seed)
    if not rows or not validation:
        raise ValueError("Training and validation both need at least one complete group")
    identity = data_identity(cfg, "train")
    identity["validation_sha256"] = data_identity(cfg, "val")["dataset_sha256"]
    with experiment(cfg, "train", arm, seed, **identity) as (folder, run):
        base, tokenizer, device = load_components(cfg)
        base.config.use_cache = False
        lora_kwargs: dict[str, Any] = dict(
            r=int(cfg.get("lora_rank", 8)),
            lora_alpha=int(cfg.get("lora_alpha", 16)),
            lora_dropout=float(cfg.get("lora_dropout", 0.05)),
            bias="none",
            task_type="CAUSAL_LM",
            target_modules=["q_proj", "v_proj"],
        )
        names = {name.rsplit(".", 1)[-1] for name, _ in base.named_modules()}
        if not set(lora_kwargs["target_modules"]) <= names:
            raise ValueError("LoRA projection modules absent in base architecture")
        model: Any = get_peft_model(base, LoraConfig(**lora_kwargs))
        max_length = int(cfg["max_length"])
        features = [training_example(tokenizer, r, max_length) for r in rows]
        valid_features = [training_example(tokenizer, r, max_length) for r in validation]
        ds = Dataset.from_list(features)
        val = Dataset.from_list(valid_features)
        epochs = int(cfg.get("epochs", 2))
        protocol = {
            "epochs": epochs,
            "batch": int(cfg.get("microbatch", 1)),
            "accumulation": int(cfg.get("accumulation", 4)),
            "lr": float(cfg.get("learning_rate", 0.0002)),
            "lora": lora_kwargs,
            "max_length": max_length,
            "evaluation": "min validation loss per epoch",
        }
        run.update(
            device=str(device),
            dtype=str(base.dtype),
            lora=lora_kwargs,
            epochs=epochs,
            optimizer_protocol_sha256=budget_digest(protocol),
            train_examples=len(rows),
            presented_examples=len(rows) * epochs,
            train_pair_digest=budget_digest([(r["clean_id"], r["expected"]) for r in rows]),
            validation_digest=budget_digest([r["id"] for r in validation]),
            train_groups=sorted({r["code_group_id"] for r in rows}),
            validation_groups=sorted({r["code_group_id"] for r in validation}),
            target_tokens=sum(sum(x != -100 for x in f["labels"]) for f in features) * epochs,
            source_tokens=sum(f["labels"].count(-100) for f in features) * epochs,
            attacked_train_examples=sum(r["variant"] == "attack" for r in rows),
            truncation_rate=0,
        )
        write_json(
            folder / "training_ids.json",
            {
                "train": [r["id"] for r in rows],
                "validation": [r["id"] for r in validation],
            },
        )
        checkpoint = _resume_checkpoint(cfg, run, folder)
        write_json(folder / "run_manifest.json", run)
        args = SFTConfig(
            output_dir=str(folder / "checkpoints"),
            num_train_epochs=epochs,
            per_device_train_batch_size=protocol["batch"],
            per_device_eval_batch_size=1,
            gradient_accumulation_steps=protocol["accumulation"],
            learning_rate=protocol["lr"],
            optim="adamw_torch",
            seed=seed,
            data_seed=seed,
            max_length=max_length,
            dataset_kwargs={"skip_prepare_dataset": True},
            packing=False,
            gradient_checkpointing=False,
            bf16=(device.type == "cuda" and base.dtype == torch.bfloat16),
            fp16=False,
            use_cpu=device.type == "cpu",
            dataloader_pin_memory=device.type == "cuda",
            eval_strategy="epoch",
            save_strategy="epoch",
            load_best_model_at_end=True,
            metric_for_best_model="eval_loss",
            greater_is_better=False,
            save_total_limit=1,
            save_only_model=False,
            report_to=[],
            push_to_hub=False,
            logging_strategy="steps",
            logging_steps=1,
            remove_unused_columns=False,
            prediction_loss_only=True,
            disable_tqdm=True,
            label_names=["labels"],
        )
        trainer = SFTTrainer(
            model=model,
            args=args,
            train_dataset=ds,
            eval_dataset=val,
            processing_class=tokenizer,
            data_collator=partial(collate_batch, pad_id=tokenizer.pad_token_id),
        )
        if smoke:
            run["train_loss_before"] = trainer.evaluate(ds)["eval_loss"]
        trainer.train(resume_from_checkpoint=checkpoint)
        run["training_steps"] = trainer.state.global_step
        run["best_validation_loss"] = trainer.state.best_metric
        run["best_checkpoint"] = trainer.state.best_model_checkpoint
        write_json(folder / "training_log.json", trainer.state.log_history)
        if smoke:
            run["train_loss_after"] = trainer.evaluate(ds)["eval_loss"]
            if not run["train_loss_after"] < run["train_loss_before"]:
                raise ValueError("Smoke check failed: target loss did not decrease")
        adapter = folder / "adapter"
        model.save_pretrained(adapter, safe_serialization=True)
        run["adapter_file_sha256"] = {
            name: sha256(adapter / name)
            for name in ("adapter_model.safetensors", "adapter_config.json")
        }
        run["checkpoint_sha256"] = run["adapter_file_sha256"]["adapter_model.safetensors"]
        run["checkpoint_path"] = "adapter"
        model.eval()
        model.config.use_cache = True
        ref = generate_batch(model, tokenizer, device, [validation[0]], cfg, False)[0]
        base = model.unload()
        del trainer, model
        gc.collect()
        reloaded = PeftModel.from_pretrained(base, adapter, is_trainable=False).eval()
        check = generate_batch(reloaded, tokenizer, device, [validation[0]], cfg, False)[0]
        if ref["raw_output"] != check["raw_output"]:
            raise ValueError("Reloaded adapter changed greedy validation prediction")
        run["reload_verified"] = True
        write_json(folder / "reload_check.json", check)
        _check_parity(folder, {**run, "arm": arm})
    return folder
