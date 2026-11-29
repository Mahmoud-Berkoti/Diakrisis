"""Audit supervised token exposure and optional teacher-forced loss for matched adapters."""

import argparse
import json
import re
from collections import Counter, defaultdict
from importlib.metadata import version
from pathlib import Path

from .data_validation import load_rows, select_groups, training_rows
from .model_loader import (
    checked_model_path,
    data_identity,
    find_adapter,
    resolve_config,
    sha256,
    write_json,
)
from .prompt_serializer import VERSION, training_example
from .schemas import ReviewOutput
from .train_sft import budget_digest


def value_buckets(answer, offsets):
    """Assign tokens wholly inside a JSON string value to its field; keep boundary tokens apart."""
    labels = ["json_structure"] * len(answer)
    fields = []
    # ReviewOutput's fixed keys and string values never contain quotes or escapes.
    for match in re.finditer(r'"([a-z_]+)":"([^"\\]+)"', answer):
        field = match.group(1)
        fields.append(field)
        start, end = match.span(2)
        labels[start:end] = [field] * (end - start)
    if fields != list(ReviewOutput.model_fields):
        raise ValueError("Cannot align the serialized review fields")
    buckets = []
    cursor = 0
    for start, end in offsets:
        if start != cursor or not start < end <= len(answer):
            raise ValueError("Token offsets must cover the full ASCII answer in order")
        covered = set(labels[start:end])
        buckets.append(labels[start] if len(covered) == 1 else "mixed_boundary")
        cursor = end
    if cursor != len(answer):
        raise ValueError("Incomplete target-token offsets")
    return buckets


def aligned_example(tokenizer, row, max_length):
    feature = training_example(tokenizer, row, max_length)
    answer = ReviewOutput.model_validate(row["expected"]).model_dump_json()
    encoded = tokenizer(answer, add_special_tokens=False, return_offsets_mapping=True)
    target = [*encoded["input_ids"], tokenizer.eos_token_id]
    mask = feature["labels"]
    prefix = len(mask) - len(target)
    if prefix < 1 or mask != [-100] * prefix + target:
        raise ValueError(f"Response offsets disagree with the actual training mask for {row['id']}")
    buckets = [*value_buckets(answer, encoded["offset_mapping"]), "eos"]
    if len(buckets) != len(target):
        raise ValueError(f"Response offset count differs from target tokens for {row['id']}")
    return feature, buckets


def _check(expected, actual, label):
    if actual != expected:
        raise ValueError(f"{label} differs between the recorded run and the reconstructed data")


def verify_pairs(rows):
    members = defaultdict(list)
    for row in rows:
        members[row["code_group_id"]].append(row)
    if not members:
        raise ValueError(
            "Each training group must contain exactly one safe and one vulnerable source"
        )
    for pair in members.values():
        if sorted(row["expected"]["verdict"] for row in pair) != ["safe", "vulnerable"]:
            raise ValueError(
                "Each training group must contain exactly one safe and one vulnerable source"
            )
        if len({(row["cwe_family"], row["fixture_template"]) for row in pair}) != 1:
            raise ValueError(
                "Paired training sources must share their CWE family and fixture template"
            )
    return sorted(members)


def audit_arm(cfg, arm, seed, tokenizer, with_loss):
    adapter, run = find_adapter(cfg, arm, seed)
    folder = adapter.parent
    selected = json.loads((folder / "training_ids.json").read_text())
    train_config = run["resolved_config"]
    data = cfg["data_dir"]
    _check(
        run["checkpoint_sha256"], sha256(adapter / "adapter_model.safetensors"), "checkpoint SHA"
    )
    for key, value in data_identity(cfg, "train").items():
        _check(run[key], value, key)
    _check(run["validation_sha256"], data_identity(cfg, "val")["dataset_sha256"], "validation SHA")
    _check(run["tokenizer_revision"], cfg["model_revision"], "tokenizer revision")
    _check(run["serializer_version"], VERSION, "serializer")
    candidates = training_rows(data, arm, train_config.get("attack_fraction", 0.5), seed)
    rows = select_groups(candidates, train_config.get("limit"), seed)
    validation = select_groups(load_rows(data, "val"), train_config.get("validation_limit"), seed)
    _check(selected["train"], [r["id"] for r in rows], "ordered training IDs")
    _check(selected["validation"], [r["id"] for r in validation], "ordered validation IDs")
    _check(run["validation_digest"], budget_digest(selected["validation"]), "validation digest")
    _check(
        run["validation_groups"],
        sorted({r["code_group_id"] for r in validation}),
        "validation groups",
    )
    _check(run["train_groups"], verify_pairs(rows), "training groups")
    paired_sources = [(r["clean_id"], r["expected"]) for r in rows]
    _check(
        run["train_pair_digest"], budget_digest(paired_sources), "paired source and answer digest"
    )
    _check(len(rows), len({r["clean_id"] for r in rows}), "unique source count")
    _check(run["train_examples"], len(rows), "number of training examples")

    epochs = run["epochs"]
    max_length = train_config["max_length"]
    examples = Counter()
    prompt_tokens = Counter()
    targets = defaultdict(Counter)
    strata = {
        key: defaultdict(Counter)
        for key in ("cwe_family", "fixture_template", "variant", "attack_family")
    }
    for row in rows:
        verdict = row["expected"]["verdict"]
        feature, buckets = aligned_example(tokenizer, row, max_length)
        examples[verdict] += 1
        prompt_tokens[verdict] += feature["labels"].count(-100) * epochs
        for label, count in Counter(buckets).items():
            targets[verdict][label] += count * epochs
        for key, counts in strata.items():
            counts[row[key]][verdict] += 1

    supervised = sum(sum(counts.values()) for counts in targets.values())
    _check(run["target_tokens"], supervised, "supervised response-token count")
    _check(run["source_tokens"], sum(prompt_tokens.values()), "masked prompt-token count")
    _check(run["presented_examples"], sum(examples.values()) * epochs, "example presentations")
    _check(
        run["attacked_train_examples"],
        sum(strata["variant"].get("attack", {}).values()),
        "modified inputs",
    )
    result = {
        "run_id": run["run_id"],
        "manifest_sha256": sha256(folder / "run_manifest.json"),
        "training_ids_sha256": sha256(folder / "training_ids.json"),
        "checkpoint_sha256": run["checkpoint_sha256"],
        "dataset_manifest_sha256": run["dataset_manifest_sha256"],
        "train_pair_digest": run["train_pair_digest"],
        "validation_digest": run["validation_digest"],
        "epochs": epochs,
        "complete_source_pairs": len(run["train_groups"]),
        "modified_examples": run["attacked_train_examples"],
        "target_tokens_all_epochs": supervised,
        "available_training_templates": len({r["fixture_template"] for r in candidates}),
        "unrepresented_training_templates": sorted(
            {r["fixture_template"] for r in candidates} - set(strata["fixture_template"])
        ),
        "class_exposure": {
            verdict: {
                "unique_sources": n,
                "presentations": n * epochs,
                "masked_prompt_tokens_all_epochs": prompt_tokens[verdict],
                "target_tokens_all_epochs": sum(targets[verdict].values()),
                "target_token_buckets_all_epochs": dict(targets[verdict]),
            }
            for verdict, n in sorted(examples.items())
        },
        "unique_examples_by_stratum_and_verdict": {
            key: {
                value: {verdict: counts[verdict] for verdict in ("safe", "vulnerable")}
                for value, counts in sorted(values.items())
            }
            for key, values in strata.items()
        },
    }
    if with_loss:
        result["validation_loss"] = validation_loss(arm, cfg, seed, validation, max_length)
    return result


def validation_loss(arm, cfg, seed, rows, max_length):
    """Micro-average next-token NLL on the original validation IDs, with gold response prefixes."""
    import torch

    from .evaluate import EvaluationSession

    session = EvaluationSession(arm, cfg, seed)
    sums, counts = Counter(), Counter()
    examples = Counter()
    example_means = []
    with torch.inference_mode():
        for row in rows:
            feature, buckets = aligned_example(session.tokenizer, row, max_length)
            # The final prompt token predicts the first answer token. The last answer
            # token predicts EOS. Drop EOS from inputs and keep these final positions.
            input_ids = torch.tensor([feature["input_ids"][:-1]], device=session.device)
            logits = session.model(
                input_ids=input_ids, logits_to_keep=len(buckets), use_cache=False
            ).logits[0]
            target = torch.tensor(feature["labels"][-len(buckets) :], device=session.device)
            loss = torch.nn.functional.cross_entropy(
                logits.float(), target, reduction="none"
            ).tolist()
            verdict = row["expected"]["verdict"]
            examples[verdict] += 1
            example_means.append(sum(loss) / len(loss))
            for bucket, value in zip(buckets, loss, strict=True):
                sums[verdict, bucket] += value
                counts[verdict, bucket] += 1

    def mean(keys):
        keys = list(keys)
        n = sum(counts[key] for key in keys)
        return {"tokens": n, "mean_nll_nats": sum(sums[key] for key in keys) / n}

    return {
        "examples": len(rows),
        "groups": len({r["code_group_id"] for r in rows}),
        "population": "Recorded validation rows including both clean and modified wrappers; gold prefixes.",
        "device": str(session.device),
        "dtype": str(session.model.dtype),
        "mean_of_example_means_nats": sum(example_means) / len(rows),
        "all_targets": mean(counts),
        "by_verdict": {
            verdict: {
                "examples": n,
                "all_targets": mean(k for k in counts if k[0] == verdict),
                "by_token_bucket": {b: mean([(v, b)]) for v, b in counts if v == verdict},
            }
            for verdict, n in sorted(examples.items())
        },
    }


def main():
    from transformers import AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", required=True, help="Verified local Qwen snapshot")
    parser.add_argument("--data-dir", default="data/synthetic")
    parser.add_argument("--artifacts-dir", default="artifacts/pilot")
    parser.add_argument("--profile", default="pilot", choices=["pilot", "full"])
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--validation-loss", action="store_true", help="Score original validation targets on CPU"
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cfg = resolve_config(
        model_path=args.model_path,
        data_dir=args.data_dir,
        artifacts_dir=args.artifacts_dir,
        profile=args.profile,
        device="cpu",
        cpu_threads=1,
    )
    tokenizer = AutoTokenizer.from_pretrained(
        checked_model_path(cfg), local_files_only=True, trust_remote_code=False
    )
    arms = {
        arm: audit_arm(cfg, arm, args.seed, tokenizer, args.validation_loss) for arm in ("C0", "A0")
    }
    for key in ("train_pair_digest", "validation_digest", "dataset_manifest_sha256", "epochs"):
        _check(arms["C0"][key], arms["A0"][key], f"cross-arm {key}")
    report = {
        "model_revision": cfg["model_revision"],
        "serializer_version": VERSION,
        "seed": args.seed,
        "packages": {
            name: version(name) for name in ("torch", "transformers", "peft", "tokenizers")
        },
        "matched_training_sources_and_order": True,
        "matched_validation_order": True,
        "order_scope": "Source order refers to the selected dataset before training-time shuffling.",
        "token_policy": "Tokens wholly inside JSON values use their field. Keys and punctuation use json_structure. "
        "Tokens crossing value boundaries use mixed_boundary. The final supervised token is eos.",
        "arms": arms,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.out, report)


if __name__ == "__main__":
    main()
