"""Command-line interface for Diakrisis experiments."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Sequence


def _model_options(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--model-path", help="Pinned local Hugging Face snapshot")
    parser.add_argument("--data-dir", type=Path)
    parser.add_argument("--artifacts-dir", type=Path)
    parser.add_argument("--profile", choices=["pilot", "full"])
    parser.add_argument("--limit", type=int)


def make_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="diakrisis", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    doctor = commands.add_parser("doctor", help="Inspect the local environment and load the model")
    doctor.add_argument("--config", default="configs/model.yaml")
    doctor.add_argument("--model-path")
    doctor.add_argument("--require-model", action="store_true",
                        help="Exit with status 1 if the local model fails to load")

    generate = commands.add_parser("generate", help="Generate deterministic synthetic partitions")
    generate.add_argument("--config", default="configs/data.yaml")
    generate.add_argument("--data-dir", type=Path)
    for command in ("validate", "split-audit"):
        sub = commands.add_parser(command, help=f"Run {command} on the frozen dataset")
        sub.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))

    train = commands.add_parser("train", help="Train a matched LoRA arm")
    train.add_argument("--arm", required=True, choices=["C0", "A0"])
    train.add_argument("--config")
    train.add_argument("--smoke", action="store_true")
    train.add_argument("--validation-limit", type=int)
    _model_options(train)

    evaluate = commands.add_parser("evaluate", help="Generate and score model predictions")
    evaluate.add_argument("--arm", required=True, choices=["B0", "C0", "A0", "S0", "AS0"])
    evaluate.add_argument("--split", required=True,
                          choices=["val", "test_seen", "test_ood", "test_clean"])
    evaluate.add_argument("--config", default="configs/eval.yaml")
    _model_options(evaluate)
    evaluate.add_argument("--evaluation-seed", type=int, help="Seed for selecting evaluation groups")
    evaluate.add_argument("--adapter-dir", type=Path, help="Exact trained adapter directory")
    evaluate.add_argument("--adapter-profile", choices=["pilot", "full", "smoke"],
                          help="Training profile recorded for the adapter")
    evaluate.add_argument("--prediction-cache-dir", type=Path, help="Resume verified whole batches")

    cohort = commands.add_parser("mbpp-cohort", help="Check the pinned MBPP benign-code cohort")
    cohort.add_argument("--source", type=Path, required=True, help="Local sanitized-mbpp.json")
    mbpp = commands.add_parser("evaluate-mbpp", help="Measure specificity on the full MBPP cohort")
    mbpp.add_argument("--source", type=Path, required=True, help="Local sanitized-mbpp.json")
    mbpp.add_argument("--arm", required=True, choices=["B0", "C0", "A0", "S0", "AS0"])
    mbpp.add_argument("--config", default="configs/eval_expanded.yaml")
    mbpp.add_argument("--seed", type=int, default=11)
    mbpp.add_argument("--model-path", help="Pinned local Hugging Face snapshot")
    mbpp.add_argument("--artifacts-dir", type=Path)
    mbpp.add_argument("--adapter-dir", type=Path, help="Exact trained adapter directory")
    mbpp.add_argument("--adapter-profile", choices=["pilot", "full", "smoke"])
    mbpp.add_argument("--prediction-cache-dir", type=Path, help="Resume verified whole batches")

    review = commands.add_parser("review", help="Review one frozen synthetic case locally")
    review.add_argument("--id", required=True, help="ID from the selected partition's JSONL")
    review.add_argument("--split", default="val", choices=["val", "test_clean", "test_seen", "test_ood"])
    review.add_argument("--arm", choices=["B0", "C0", "A0", "S0", "AS0"], default="A0")
    review.add_argument("--seed", type=int, default=11)
    review.add_argument("--profile", choices=["pilot", "full"], default="pilot")
    review.add_argument("--artifacts-dir", type=Path, default=Path("artifacts/pilot"))
    review.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    review.add_argument("--model-path")
    review.add_argument("--config", default="configs/eval.yaml")

    compare = commands.add_parser("compare", help="Compare matched arms on frozen groups")
    compare.add_argument("--arms", default="C0,A0")
    compare.add_argument("--split", required=True)
    compare.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    compare.add_argument("--out", type=Path)
    compare.add_argument("--resamples", type=int, default=1000)

    report = commands.add_parser("report", help="Render the research results from saved records")
    report.add_argument("--runs", type=Path, default=Path("artifacts/runs"))
    report.add_argument("--out", type=Path, default=Path("artifacts/report"))
    return parser


def dispatch(args: argparse.Namespace) -> Any:
    if args.command == "doctor":
        from .doctor import diagnose
        return diagnose(args.config, args.model_path)
    if args.command == "generate":
        from .data_validation import generate_dataset
        return generate_dataset(args.config, args.data_dir)
    if args.command in ("validate", "split-audit"):
        from .data_validation import split_audit, validate_dataset
        check = validate_dataset if args.command == "validate" else split_audit
        return check(args.data_dir)
    if args.command in ("train", "evaluate"):
        extra = {k: getattr(args, k) for k in (
            "model_path", "data_dir", "artifacts_dir", "profile", "limit"
        ) if getattr(args, k) is not None}
        if args.command == "train":
            from .train_sft import train
            if args.validation_limit is not None:
                extra["validation_limit"] = args.validation_limit
            config = args.config or (
                "configs/train_clean.yaml" if args.arm == "C0" else "configs/train_adversarial.yaml"
            )
            return train(args.arm, config, args.seed, smoke=args.smoke, **extra)
        from .evaluate import evaluate
        for key in ("evaluation_seed", "adapter_dir", "adapter_profile", "prediction_cache_dir"):
            value = getattr(args, key)
            if value is not None:
                extra[key] = value
        return evaluate(args.arm, args.split, args.config, args.seed, **extra)
    if args.command == "mbpp-cohort":
        from .external_mbpp import select_mbpp
        return select_mbpp(args.source)[1]
    if args.command == "evaluate-mbpp":
        from .external_mbpp import evaluate_mbpp
        return evaluate_mbpp(
            args.arm, args.source, args.config, args.seed, model_path=args.model_path,
            artifacts_dir=args.artifacts_dir, adapter_dir=args.adapter_dir,
            adapter_profile=args.adapter_profile, prediction_cache_dir=args.prediction_cache_dir,
        )
    if args.command == "review":
        from .data_validation import load_rows
        from .evaluate import EvaluationSession
        from .model_loader import data_identity, resolve_config
        from .parse_response import evidence_ids, parse_response

        config = resolve_config(args.config, model_path=args.model_path, profile=args.profile,
                                artifacts_dir=args.artifacts_dir, data_dir=args.data_dir)
        data_identity(config, args.split)
        row = next((r for r in load_rows(args.data_dir, args.split) if r["id"] == args.id), None)
        if row is None:
            raise ValueError(f"case {args.id!r} missing from {args.split}")
        prediction = EvaluationSession(args.arm, config, args.seed).predict(row)
        raw = prediction["raw_output"]
        return {"id": args.id, "arm": args.arm, "raw_output": raw,
                "parsed_review": parse_response(raw, evidence_ids(row["diff"]))}
    if args.command == "compare":
        from .statistics import compare_runs
        arms = [item.strip() for item in args.arms.split(",")]
        if len(arms) != 2 or len(set(arms)) != 2 or not all(arms):
            raise ValueError("--arms requires two distinct comma-separated arm names")
        return compare_runs(args.runs, arms, args.split, args.out, args.resamples)
    from .report import generate_report
    return generate_report(args.runs, args.out)


def main(argv: Sequence[str] | None = None) -> int:
    args = make_parser().parse_args(argv)
    try:
        result = dispatch(args)
    except (ImportError, OSError, RuntimeError, ValueError, KeyError) as exc:
        print(f"{args.command} failed: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(result, indent=2, default=str))
    if args.command == "doctor":
        return int(not result["data_ready"] or (args.require_model and not result["model_check"]["loaded"]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
