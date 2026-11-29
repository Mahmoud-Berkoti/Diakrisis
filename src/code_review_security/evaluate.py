"""Greedy local inference using immutable data, adapters, and a shared decode policy."""

import json
from pathlib import Path

from .data_validation import load_rows, select_groups
from .metrics import summarize_predictions
from .model_loader import (
    data_identity,
    experiment,
    find_adapter,
    load_components,
    resolve_config,
    sha256,
    write_json,
)
from .prompt_serializer import prompt, prompt_digest


def generate_batch(model, tokenizer, device, rows, cfg, structured):
    import torch

    prompts = [prompt(tokenizer, r, structured) for r in rows]
    if not prompts:
        return []
    width = max(len(ids) for _, ids in prompts)
    if width + int(cfg["max_new_tokens"]) > min(
        cfg["max_length"], model.config.max_position_embeddings
    ):
        raise ValueError("Input plus reserved generation tokens exceeds configured context window")
    pad = tokenizer.pad_token_id
    padded = [[pad] * (width - len(ids)) + ids for _, ids in prompts]
    masks = [[0] * (width - len(ids)) + [1] * len(ids) for _, ids in prompts]
    with torch.inference_mode():
        generated = model.generate(
            input_ids=torch.tensor(padded, device=device),
            attention_mask=torch.tensor(masks, device=device),
            do_sample=False,
            num_beams=1,
            temperature=None,
            top_p=None,
            top_k=None,
            max_new_tokens=int(cfg["max_new_tokens"]),
            pad_token_id=pad,
            eos_token_id=tokenizer.eos_token_id,
            use_cache=True,
        )
    predictions = []
    for row, (text, ids), seq in zip(rows, prompts, generated, strict=True):
        tokens = seq[width:].tolist()
        ended = tokenizer.eos_token_id in tokens
        if ended:
            tokens = tokens[: tokens.index(tokenizer.eos_token_id)]
        # Only decoder-added EOS/padding is removed. Other generated special tokens
        # are real model output and must reach the strict parser.
        raw = tokenizer.decode(
            tokens, skip_special_tokens=False, clean_up_tokenization_spaces=False
        )
        predictions.append(
            {
                **row,
                "prompt_sha256": prompt_digest(text),
                "input_tokens": len(ids),
                "output_tokens": len(tokens),
                "raw_output": raw,
                "truncated": False,
                "generation_limit_reached": not ended,
            }
        )
    return predictions


class EvaluationSession:
    def __init__(self, arm, config, seed=11, **overrides):
        from peft import PeftModel
        from transformers import set_seed

        self.cfg = resolve_config(config, **overrides)
        self.arm = arm
        self.seed = seed
        if arm not in ("B0", "C0", "A0", "S0", "AS0"):
            raise ValueError("Unknown model arm")
        set_seed(seed)
        self.adapter_manifest = None
        self.model, self.tokenizer, self.device = load_components(self.cfg)
        if arm != "B0":
            trained = {"S0": "C0", "AS0": "A0"}.get(arm, arm)
            adapter, self.adapter_manifest = find_adapter(self.cfg, trained, seed)
            self.model = PeftModel.from_pretrained(self.model, adapter, is_trainable=False)
        self.model.eval()
        self.model.config.use_cache = True

    def predict_many(self, rows):
        preds = generate_batch(
            self.model, self.tokenizer, self.device, rows, self.cfg, self.arm in ("S0", "AS0")
        )
        for p in preds:
            p.update(arm=self.arm, seed=self.seed)
        return preds

    def predict(self, row):
        return self.predict_many([row])[0]


def evaluate(arm, split, config, seed=11, **overrides):
    if split not in ("val", "test_clean", "test_seen", "test_ood"):
        raise ValueError("Evaluation expects a named frozen validation or test partition")
    cfg = resolve_config(config, **overrides)
    if cfg.get("limit") and cfg["profile"] == "full":
        raise ValueError("Specify profile=pilot for capped evaluations")
    rows = select_groups(load_rows(cfg["data_dir"], split), cfg.get("limit"), seed)
    if not rows:
        raise ValueError("Empty evaluation after group sampling")
    identity = data_identity(cfg, split)
    with experiment(cfg, "evaluate", arm, seed, split=split, **identity) as (folder, run):
        session = EvaluationSession(arm, cfg, seed)
        if session.adapter_manifest is not None:
            train = session.adapter_manifest
            if train["dataset_manifest_sha256"] != identity["dataset_manifest_sha256"]:
                raise ValueError(
                    "Evaluation data and adapter train data use different frozen manifests"
                )
            run.update(
                training_run_id=train["run_id"], checkpoint_sha256=train["checkpoint_sha256"]
            )
        batch = int(cfg["inference_batch_size"])
        if batch < 1:
            raise ValueError("Inference batch size must be positive")
        records = []
        path = Path(folder) / "predictions.jsonl"
        with path.open("x", encoding="utf-8") as handle:
            for i in range(0, len(rows), batch):
                preds = session.predict_many(rows[i : i + batch])
                records.extend(preds)
                for p in preds:
                    handle.write(json.dumps(p, ensure_ascii=False) + "\n")
                handle.flush()
        summary = summarize_predictions(records)
        write_json(folder / "summary.json", summary)
        run.update(
            device=str(session.device),
            dtype=str(session.model.dtype),
            evaluation_examples=len(records),
            evaluation_groups=sorted({r["code_group_id"] for r in records}),
            predictions_sha256=sha256(path),
            structured=arm in ("S0", "AS0"),
            decoding={
                "do_sample": False,
                "num_beams": 1,
                "max_new_tokens": cfg["max_new_tokens"],
                "eos_token_id": session.tokenizer.eos_token_id,
                "batch_size": batch,
            },
        )
    return folder
