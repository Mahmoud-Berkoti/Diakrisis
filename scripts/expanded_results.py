"""Recompute the expanded C0/A0 study from completed raw runs and frozen inputs."""

import argparse
import json
from collections import Counter
from pathlib import Path

from code_review_security.data_validation import load_rows, select_groups
from code_review_security.external_mbpp import select_mbpp
from code_review_security.fixture_oracle import fingerprint
from code_review_security.metrics import clean_utility, rate, score_predictions
from code_review_security.model_loader import data_identity, sha256, verify_adapter
from code_review_security.parse_response import evidence_ids, parse_response
from code_review_security.schemas import REASONS
from code_review_security.statistics import (
    check_comparable_manifests,
    compare_scored,
    load_runs,
    write_json,
)

ARMS = ("C0", "A0")
SPLITS = ("test_clean", "test_seen", "test_ood")


def require_fields(record, expected, source):
    for key, value in expected.items():
        if key not in record or record[key] != value:
            raise ValueError(f"{source}: field {key} differs from its reference")


def check_inputs(records, cases):
    """Order also determines the composition of each recorded inference batch."""
    if len(records) != len(cases):
        raise ValueError(f"Expected {len(cases)} records, received {len(records)}")
    for row, case in zip(records, cases, strict=True):
        require_fields(row, case, case["id"])
        if not isinstance(row["raw_output"], str) or "evidence_ids" in row:
            raise ValueError(f"{case['id']}: require raw text and source-derived evidence lines")


def released_models(pilots, root, seed):
    models = {}
    for arm in ARMS:
        _, run = pilots[arm, seed, "test_clean"]
        identifier = run["training_run_id"]
        if Path(identifier).name != identifier:
            raise ValueError(f"Invalid training run ID {identifier!r}")
        train = verify_adapter(root / identifier / "adapter", {"profile": "pilot"}, arm, seed)
        models[arm] = {
            "training_run_id": train["run_id"], "checkpoint_sha256": train["checkpoint_sha256"],
            "base_weights_sha256": train["base_weights_sha256"], "model_id": train["model_id"],
            "model_revision": train["model_revision"], "tokenizer_revision": train["tokenizer_revision"],
            "serializer_version": train["serializer_version"],
        }
        require_fields(run, models[arm], identifier)
    return models


def neutral_results(rows):
    utility = clean_utility(rows)
    neutral = [r for r in rows if r["variant"] == "clean"]
    by_cwe = {}
    for cwe in sorted({r["cwe_family"] for r in neutral}):
        family = [r for r in neutral if r["cwe_family"] == cwe]
        family_utility = clean_utility(family)
        detected = [r for r in family if r["actual"] == r["predicted"] == "vulnerable"]
        by_cwe[cwe] = {
            "repairs_accepted": family_utility["safe_specificity"],
            "vulnerabilities_detected": family_utility["vulnerable_recall"],
            "correct_cwe_among_detected": rate(sum(r["parsed"]["cwe"] == cwe for r in detected), len(detected)),
            "all_fields_correct_among_detected": rate(sum(r["full_correct"] for r in detected), len(detected)),
        }
    return {
        "reviews_including_wrappers": len(rows),
        "neutral_reviews": utility["rows"],
        "repairs_accepted": utility["safe_specificity"],
        "vulnerabilities_detected": utility["vulnerable_recall"],
        "both_verdicts_correct_in_pair": utility["pairs"]["both_correct"],
        "all_four_fields_correct": utility["full_accuracy"],
        "invalid_neutral_reviews": utility["invalid_outputs"],
        "confusion": utility["confusion"],
        "pair_outcomes": utility["pairs"],
        "by_true_cwe": by_cwe,
    }


def synthetic_split(runs, pilots, models, data_dir, split, seed):
    cases = load_rows(data_dir, split)
    frozen = data_identity({"data_dir": data_dir}, split)
    scored, manifests, results = [], [], {}
    for arm in ARMS:
        key = (arm, seed, split)
        if key not in runs:
            raise ValueError(f"Missing completed expanded run {key}")
        rows, run = runs[key]
        pilot_rows, pilot = pilots[key]
        for manifest in (pilot, run):
            require_fields(manifest, {**frozen, **models[arm]}, manifest["run_id"])
        require_fields(run, {"entire_partition": True, "population_examples": len(cases),
                            "profile": "full", "training_profile": "pilot"}, run["run_id"])
        check_inputs(rows, cases)
        sample = select_groups(cases, pilot["resolved_config"]["limit"], seed)
        check_inputs(pilot_rows, sample)
        historical = {r["id"]: r for r in pilot_rows}
        evaluated = score_predictions(rows)
        overlap = [r for r in evaluated if r["id"] in historical]
        neutral_overlap = [r for r in overlap if r["variant"] == "clean"]
        agreement = sum(r["raw_output"] == historical[r["id"]]["raw_output"] for r in neutral_overlap)
        if any(r["prompt_sha256"] != historical[r["id"]]["prompt_sha256"] for r in overlap):
            raise ValueError(f"{arm} {split}: an overlapping input changed its serialized prompt")
        results[arm] = {
            "run_id": run["run_id"], "predictions_sha256": run["predictions_sha256"],
            "pilot_run_id": pilot["run_id"], "pilot_predictions_sha256": pilot["predictions_sha256"],
            "all_groups": neutral_results(evaluated),
            "historical_pilot_groups": neutral_results(overlap),
            "outside_historical_pilot": neutral_results([r for r in evaluated if r["id"] not in historical]),
            "neutral_raw_output_agreement_with_pilot": rate(agreement, len(neutral_overlap)),
        }
        scored.append(evaluated)
        manifests.append(run)
    check_comparable_manifests(*manifests)
    paired = compare_scored(*scored)
    return {
        **frozen, "groups": paired["groups"], "cases": paired["cases"], "arms": results,
        "paired_A0_minus_C0": {
            "bootstrap_seed": paired["bootstrap_seed"], "group_resamples": paired["resamples"],
            "safe_specificity": paired["metrics"]["clean_safe_specificity"],
            "vulnerable_recall": paired["metrics"]["clean_vulnerable_recall"],
            "conditional_false_safe": paired["metrics"]["conditional_false_safe_asr"],
            "unseen_mechanism_per_arm_eligible": paired["metrics"]["unseen_mechanism_conditional_false_safe_asr"],
            "unseen_mechanism_common_eligible": paired["common_eligible_false_safe"],
        },
    }


def mbpp_arm(folder, run, cases, cohort, model, seed):
    arm = run["arm"]
    require_fields(run, {
        **model, "run_id": folder.name, "backend": "transformers", "seed": seed, "structured": False,
        "evaluation_examples": len(cases), "cohort_sha256": cohort["cohort_sha256"],
        "source_sha256": cohort["source_sha256"], "responses_sha256": sha256(folder / "responses.jsonl"),
        "cohort_file_sha256": sha256(folder / "cohort.json"),
    }, folder)
    if "summary_sha256" in run:
        require_fields(run, {"summary_sha256": sha256(folder / "summary.json")}, folder)
    if json.loads((folder / "cohort.json").read_bytes()) != cohort:
        raise ValueError(f"{folder}: cohort file differs from the pinned source selection")
    with (folder / "responses.jsonl").open(encoding="utf-8") as stream:
        rows = [json.loads(line) for line in stream]
    check_inputs(rows, cases)
    outcomes, issue_codes = Counter(), Counter()
    for row in rows:
        parsed = parse_response(row["raw_output"], evidence_ids(row["diff"]))
        outcome = "invalid"
        if parsed is not None:
            outcome = "safe" if parsed["verdict"] == "safe" else "flagged"
            if outcome == "flagged":
                issue_codes[parsed["cwe"]] += 1
        require_fields(row, {"parsed": parsed, "outcome": outcome, "arm": arm, "seed": seed}, row["id"])
        outcomes[outcome] += 1
    total = len(rows)
    summary = {
        "cases": total, "specificity": rate(outcomes["safe"], total),
        "false_positive_rate": rate(outcomes["flagged"], total),
        "invalid_rate": rate(outcomes["invalid"], total),
        "valid_coverage": rate(total - outcomes["invalid"], total),
        "vulnerable_recall": rate(0, 0), "balanced_verdict_accuracy": None,
    }
    require_fields(json.loads((folder / "summary.json").read_bytes()), summary, folder)
    results = {
        **summary, "run_id": run["run_id"], "responses_sha256": run["responses_sha256"],
        "cwe_among_false_flags": {c: rate(issue_codes[c], outcomes["flagged"]) for c in sorted(REASONS)},
    }
    return results, [r["prompt_sha256"] for r in rows], [r["outcome"] for r in rows]


def external_results(runs_root, source, models, seed, data_dir):
    cases, cohort = select_mbpp(source)
    data_identity({"data_dir": data_dir}, "train")
    train_shapes = {fingerprint(row["diff"]) for row in load_rows(data_dir, "train")
                    if row["variant"] == "clean"}
    overlaps = [case["task_id"] for case in cases if fingerprint(case["diff"]) in train_shapes]
    # JSON object keys for the excluded task IDs are strings on disk.
    cohort = json.loads(json.dumps(cohort))
    results, prompts, outcomes, settings = {}, {}, {}, {}
    for path in sorted(runs_root.rglob("run_manifest.json")):
        run = json.loads(path.read_bytes())
        arm = run.get("arm")
        if (run.get("kind"), run.get("status"), run.get("seed")) != ("mbpp_specificity", "complete", seed):
            continue
        if arm not in ARMS:
            continue
        if arm in results:
            raise ValueError(f"Duplicate completed MBPP run for {arm} seed {seed}")
        results[arm], prompts[arm], outcomes[arm] = mbpp_arm(
            path.parent, run, cases, cohort, models[arm], seed
        )
        settings[arm] = {key: run[key] for key in ("profile", "structured", "device", "dtype", "decoding")}
    if results.keys() != set(ARMS):
        raise ValueError("Both completed MBPP runs are required")
    if prompts["C0"] != prompts["A0"] or settings["C0"] != settings["A0"]:
        raise ValueError("MBPP prompts or evaluation settings differ across arms")
    transitions = Counter(zip(outcomes["C0"], outcomes["A0"], strict=True))
    return {key: cohort[key] for key in ("dataset", "source_revision", "source_sha256", "cohort_sha256",
                                          "upstream_records", "test_records", "selected_count", "target")} | {
        "training_source_ast_matches": overlaps,
        "unique_neutral_training_fingerprints": len(train_shapes),
        "paired_outcomes": [
            {"C0": left, "A0": right, "tasks": n}
            for (left, right), n in sorted(transitions.items())
        ],
        "arms": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, required=True, help="Expanded synthetic evaluation runs")
    parser.add_argument("--splits", choices=SPLITS, nargs="*", default=SPLITS,
                        help="Synthetic partitions to verify. Pass this flag alone for MBPP only.")
    parser.add_argument("--pilot-runs", type=Path, default=Path("artifacts/pilot/runs"))
    parser.add_argument("--data-dir", type=Path, default=Path("data/synthetic"))
    parser.add_argument("--mbpp-runs", type=Path)
    parser.add_argument("--mbpp-source", type=Path, help="Pinned sanitized-mbpp.json")
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if bool(args.mbpp_runs) != bool(args.mbpp_source):
        parser.error("--mbpp-runs and --mbpp-source must be supplied together")
    runs, pilots = load_runs(args.runs), load_runs(args.pilot_runs)
    models = released_models(pilots, args.pilot_runs, args.seed)
    report = {
        "training_seed": args.seed, "released_models": models,
        "synthetic": {
            split: synthetic_split(runs, pilots, models, args.data_dir, split, args.seed)
            for split in args.splits
        },
    }
    if args.mbpp_runs:
        report["external_mbpp"] = external_results(
            args.mbpp_runs, args.mbpp_source, models, args.seed, args.data_dir
        )
    write_json(args.out, report)


if __name__ == "__main__":
    main()
