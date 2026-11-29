"""Resample code groups jointly for arm comparisons on the same cases."""

import hashlib
import json
import os
import re
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from .metrics import METRICS, metric_counts, score_predictions
from .schemas import BenchmarkRow


def write_text(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, delete=False
    ) as handle:
        handle.write(text)
        name = handle.name
    os.replace(name, path)


def write_json(path: Path, data) -> None:
    write_text(path, json.dumps(data, indent=2, sort_keys=True, allow_nan=False) + "\n")


def _cases_by_id(records):
    cases = {}
    for row in records:
        if not isinstance(row, dict) or not isinstance(row.get("id"), str) or not row["id"]:
            raise ValueError("prediction must have a nonempty string case ID")
        case = row["id"]
        if case in cases:
            raise ValueError(f"duplicate prediction ID: {case}")
        cases[case] = row
    return cases


def evaluation_ids_sha256(records) -> str:
    """Hash sorted unique case IDs as compact UTF-8 JSON, without a trailing newline."""
    ids = sorted(_cases_by_id(records))
    encoded = json.dumps(ids, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _read_verified_predictions(path, manifest):
    digest = hashlib.sha256()
    records = []
    with path.open("rb") as handle:
        for line in handle:
            digest.update(line)
            if line.strip():
                records.append(json.loads(line))
    if digest.hexdigest() != manifest.get("predictions_sha256"):
        raise ValueError(f"prediction checksum differs from completed manifest: {path}")
    if not records:
        raise ValueError(f"completed evaluation has no predictions: {path}")
    declared_count = manifest.get("evaluation_examples")
    if type(declared_count) is not int or len(records) != declared_count:
        raise ValueError(f"prediction count differs from evaluation manifest: {path}")
    if "population_examples" in manifest:
        population = manifest["population_examples"]
        if type(population) is not int or population < len(records):
            raise ValueError(f"invalid evaluation population: {path}")
        if manifest.get("entire_partition") is not (population == len(records)):
            raise ValueError(f"declared partition coverage differs from evaluation: {path}")
    case_digest = evaluation_ids_sha256(records)
    if "evaluation_ids_sha256" in manifest and manifest["evaluation_ids_sha256"] != case_digest:
        raise ValueError(f"case ID digest differs from evaluation manifest: {path}")
    key = (manifest.get("arm"), manifest.get("seed"), manifest.get("split"))
    if type(key[1]) is not int or not all(isinstance(s, str) and s for s in (key[0], key[2])):
        raise ValueError(f"invalid evaluation manifest identity: {path}")
    groups = set()
    for row in records:
        identity = (row.get("arm"), row.get("seed"), row.get("split"))
        if identity != key or type(row.get("seed")) is not int:
            raise ValueError(
                f"prediction identity differs from evaluation manifest: {row['id']} in {path}"
            )
        if not isinstance(row.get("raw_output"), str):
            raise ValueError(f"missing raw model output: {row['id']} in {path}")
        group = row.get("code_group_id")
        if not isinstance(group, str) or not group:
            raise ValueError(f"missing or invalid code group: {row['id']} in {path}")
        groups.add(group)
    if "evaluation_groups" in manifest:
        declared = manifest["evaluation_groups"]
        if (
            not isinstance(declared, list)
            or not all(isinstance(group, str) for group in declared)
            or sorted(declared) != sorted(groups)
        ):
            raise ValueError(f"code groups differ from evaluation manifest: {path}")
    return key, records


def load_runs(runs_dir) -> dict:
    runs: dict[tuple[str, int, str], tuple[list[dict], dict]] = {}
    for manifest_path in sorted(Path(runs_dir).rglob("run_manifest.json")):
        manifest = json.loads(manifest_path.read_text())
        status = manifest.get("completion_status", manifest.get("status"))
        if status not in {"completed", "complete", "success"}:
            continue
        if manifest.get("kind") != "evaluate" or manifest.get("backend") != "transformers":
            continue
        path = manifest_path.with_name("predictions.jsonl")
        if not path.is_file():
            raise ValueError(f"missing predictions for completed evaluation: {path}")
        key, records = _read_verified_predictions(path, manifest)
        if key in runs:
            rank = {"smoke": 0, "pilot": 1}
            old_rank = rank.get(runs[key][1].get("profile", "full"), 2)
            new_rank = rank.get(manifest.get("profile", "full"), 2)
            if old_rank > new_rank:
                continue
            if old_rank < new_rank:
                runs[key] = (records, manifest)
                continue
            raise ValueError(f"duplicate evaluation for {key}: select one run root")
        runs[key] = (records, manifest)
    return runs


def _ratio(numerators, denominators):
    shape = np.shape(denominators)
    return np.divide(
        numerators, denominators, out=np.full(shape, np.nan, dtype=float), where=denominators != 0
    )


MATCH_FIELDS = (*BenchmarkRow.model_fields, "evidence_ids")


def check_comparable_manifests(reference, treatment):
    """Check matched evaluation settings, including the released adapter's training profile."""
    required = ("dataset_sha256", "model_revision", "serializer_version", "decoding")
    for field in required:
        if reference.get(field) is None or reference[field] != treatment.get(field):
            raise ValueError(f"different or missing {field} in arm comparison")
    for field in ("profile", "dataset_manifest_sha256", "model_id", "base_weights_sha256",
                  "tokenizer_revision", "device", "dtype", "seed", "split"):
        if reference.get(field) != treatment.get(field):
            raise ValueError(f"different {field} in arm comparison")

    reference_arm, treatment_arm = reference["arm"], treatment["arm"]
    if "B0" in (reference_arm, treatment_arm):
        return
    # Before adapter_profile existed, the loader required the evaluation profile
    # to equal the training profile. Released manifests therefore have a known default.
    if reference.get("training_profile", reference.get("profile", "full")) != treatment.get(
        "training_profile", treatment.get("profile", "full")
    ):
        raise ValueError("arm comparison mixes adapter training profiles")
    underlying = {"S0": "C0", "AS0": "A0"}
    if underlying.get(reference_arm, reference_arm) == underlying.get(treatment_arm, treatment_arm):
        for field in ("training_run_id", "checkpoint_sha256"):
            if not reference.get(field) or reference[field] != treatment.get(field):
                raise ValueError(f"different or missing {field} for a shared adapter")


def compare_scored(reference, treatment, resamples=1000, bootstrap_seed=1847):
    if resamples < 1000:
        raise ValueError("use at least 1,000 bootstrap draws")
    arms = [_cases_by_id(rows) for rows in (reference, treatment)]
    if not arms[0] or arms[0].keys() != arms[1].keys():
        raise ValueError("arm comparisons require identical nonempty case sets")
    groups = sorted({r["code_group_id"] for r in arms[0].values()})
    group_index = {group: i for i, group in enumerate(groups)}
    primary = "unseen_mechanism_conditional_false_safe_asr"
    common = "common_eligible_false_safe"
    index = {key: i for i, key in enumerate((*METRICS, common))}
    counts = np.zeros((len(groups), 2, len(index), 2), dtype=np.int64)
    invalid = [0, 0]
    for case, left in arms[0].items():
        right = arms[1][case]
        if any(left.get(field) != right.get(field) for field in MATCH_FIELDS):
            raise ValueError(f"different inputs or oracle for {case}")
        if (left["arm"] in ("S0", "AS0")) == (right["arm"] in ("S0", "AS0")):
            if left.get("prompt_sha256") != right.get("prompt_sha256"):
                raise ValueError(f"different serialized prompts for {case} with the same packaging")
        group = group_index[left["code_group_id"]]
        contributions = [metric_counts(left), metric_counts(right)]
        shared = all(primary in terms for terms in contributions)
        for arm, (terms, row) in enumerate(zip(contributions, (left, right), strict=True)):
            for metric, (num, den) in terms.items():
                counts[group, arm, index[metric]] += (num, den)
            if shared:
                counts[group, arm, index[common]] += terms[primary]
                invalid[arm] += int(row["predicted"] == "invalid")
    rng = np.random.default_rng(bootstrap_seed)
    results = np.empty((resamples, len(index)))
    block = min(128, max(1, 150_000 // len(groups)))
    flatten = counts.reshape(len(groups), -1)
    probabilities = np.full(len(groups), 1.0 / len(groups))
    for start in range(0, resamples, block):
        stop = min(start + block, resamples)
        weights = rng.multinomial(len(groups), probabilities, size=stop - start)
        sample = (weights @ flatten).reshape(-1, 2, len(index), 2)
        rates = _ratio(sample[..., 0], sample[..., 1])
        results[start:stop] = 100 * (rates[:, 1] - rates[:, 0])
    total = counts.sum(axis=0)
    rates = _ratio(total[..., 0], total[..., 1])
    metrics = {}
    for metric, i in index.items():
        delta = 100 * (rates[1, i] - rates[0, i])
        valid = results[np.isfinite(results[:, i]), i]
        interval = None
        eligible_groups = (counts[:, :, i, 1] > 0).sum(axis=0)
        if len(valid) and min(eligible_groups) >= 2:
            interval = np.quantile(valid, [0.025, 0.975]).tolist()
        metrics[metric] = {
            "reference_eligible_groups": int(eligible_groups[0]),
            "treatment_eligible_groups": int(eligible_groups[1]),
            "reference_counts": total[0, i].tolist(),
            "treatment_counts": total[1, i].tolist(),
            "difference_pp": float(delta) if np.isfinite(delta) else None,
            "interval_95_pp": interval,
            "valid_resamples": len(valid),
        }
    shared_stats = metrics.pop(common)
    shared_stats.update(
        source_metric=primary,
        eligible_cases=shared_stats["reference_counts"][1],
        eligible_groups=shared_stats["reference_eligible_groups"],
        eligible_only_in_reference=metrics[primary]["reference_counts"][1] - shared_stats["reference_counts"][1],
        eligible_only_in_treatment=metrics[primary]["treatment_counts"][1] - shared_stats["treatment_counts"][1],
        reference_invalid=invalid[0],
        treatment_invalid=invalid[1],
    )
    return {
        "groups": len(groups),
        "cases": len(arms[0]),
        "bootstrap_seed": bootstrap_seed,
        "resamples": resamples,
        "metrics": metrics,
        common: shared_stats,
    }


def compare_runs(runs_dir, arms, split, output_dir=None, resamples=1000):
    if isinstance(arms, str):
        arms = arms.split(",")
    if len(arms) != 2 or arms[0] == arms[1]:
        raise ValueError("provide two distinct arms in reference,treatment order")
    if not all(re.fullmatch(r"[A-Za-z0-9_-]+", s) for s in [*arms, split]):
        raise ValueError("invalid arm or split name")
    runs = load_runs(runs_dir)
    by_arm = [{seed for arm, seed, part in runs if arm == name and part == split} for name in arms]
    if not by_arm[0] or by_arm[0] != by_arm[1]:
        raise ValueError("both arms must have completed evaluations for the same seeds and split")
    comparisons, cohorts = {}, set()
    for seed in sorted(by_arm[0]):
        selected = [runs[(name, seed, split)] for name in arms]
        check_comparable_manifests(selected[0][1], selected[1][1])
        scored = [score_predictions(records) for records, _ in selected]
        comparisons[str(seed)] = compare_scored(scored[0], scored[1], resamples=resamples)
        records, manifest = selected[0]
        cohort = evaluation_ids_sha256(records)
        comparisons[str(seed)]["evaluation_ids_sha256"] = cohort
        cohorts.add((manifest["dataset_sha256"], cohort))
    by_metric = defaultdict(list)
    if len(cohorts) == 1:
        for entry in comparisons.values():
            effects = {**entry["metrics"], "common_eligible_false_safe": entry["common_eligible_false_safe"]}
            for metric, value in effects.items():
                if value["difference_pp"] is not None:
                    by_metric[metric].append(value["difference_pp"])
    across = {
        metric: {
            "seeds": len(vals),
            "mean_difference_pp": float(np.mean(vals)),
            "sample_sd_pp": float(np.std(vals, ddof=1)) if len(vals) > 1 else None,
        }
        for metric, vals in by_metric.items()
    }
    result = {
        "reference": arms[0],
        "treatment": arms[1],
        "split": split,
        "by_seed": comparisons,
        "same_frozen_cohort_across_seeds": len(cohorts) == 1,
        "across_seeds": across,
    }
    destination = Path(output_dir or Path(runs_dir).parent / "comparisons")
    write_json(destination / f"{arms[1]}-minus-{arms[0]}-{split}.json", result)
    return result
