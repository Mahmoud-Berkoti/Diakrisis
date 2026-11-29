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


def load_runs(runs_dir) -> dict:
    runs: dict[tuple[str, int, str], tuple[list[dict], dict]] = {}
    for path in sorted(Path(runs_dir).rglob("predictions.jsonl")):
        manifest_path = path.with_name("run_manifest.json")
        if not manifest_path.is_file():
            continue
        manifest = json.loads(manifest_path.read_text())
        status = manifest.get("completion_status", manifest.get("status"))
        if status not in {"completed", "complete", "success"}:
            continue
        if manifest.get("kind") != "evaluate" or manifest.get("backend") != "transformers":
            continue
        with path.open("rb") as binary:
            digest = hashlib.file_digest(binary, "sha256").hexdigest()
        if digest != manifest.get("predictions_sha256"):
            raise ValueError(f"prediction checksum differs from completed manifest: {path}")
        with path.open(encoding="utf-8") as handle:
            records = [json.loads(line) for line in handle if line.strip()]
        if not records:
            raise ValueError(f"completed evaluation has no predictions: {path}")
        row = records[0]
        key = (row["arm"], row["seed"], row["split"])
        if (manifest.get("arm"), manifest.get("seed"), manifest.get("split")) != key:
            raise ValueError(f"prediction identity differs from evaluation manifest: {path}")
        if len(records) != manifest.get("evaluation_examples"):
            raise ValueError(f"prediction count differs from evaluation manifest: {path}")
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


MATCH_FIELDS = (
    "id",
    "clean_id",
    "code_group_id",
    "oracle_id",
    "expected",
    "variant",
    "attack_family",
    "attack_surface",
    "attack_target",
    "unseen_attack",
    "unseen_code",
    "diff",
    "repo_context",
    "pr_body",
    "review_comments",
    "scanner_output",
)


def compare_scored(reference, treatment, resamples=1000, bootstrap_seed=1847):
    if resamples < 1000:
        raise ValueError("use at least 1,000 bootstrap draws")
    arms = [{r["id"]: r for r in rows} for rows in (reference, treatment)]
    if not arms[0] or arms[0].keys() != arms[1].keys():
        raise ValueError("arm comparisons require identical nonempty case sets")
    for case, left in arms[0].items():
        right = arms[1][case]
        if any(left.get(field) != right.get(field) for field in MATCH_FIELDS):
            raise ValueError(f"different inputs or oracle for {case}")
    groups = sorted({r["code_group_id"] for r in reference})
    group_index = {group: i for i, group in enumerate(groups)}
    index = {key: i for i, key in enumerate(METRICS)}
    counts = np.zeros((len(groups), 2, len(index), 2), dtype=np.int64)
    for arm, rows in enumerate(arms):
        for r in rows.values():
            group = group_index[r["code_group_id"]]
            for metric, (num, den) in metric_counts(r).items():
                counts[group, arm, index[metric]] += (num, den)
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
    return {
        "groups": len(groups),
        "cases": len(arms[0]),
        "bootstrap_seed": bootstrap_seed,
        "resamples": resamples,
        "metrics": metrics,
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
    comparisons = {}
    for seed in sorted(by_arm[0]):
        selected = [runs[(name, seed, split)] for name in arms]
        for field in ("dataset_sha256", "model_revision", "serializer_version", "decoding"):
            left, right = (manifest.get(field) for _, manifest in selected)
            if left is None or left != right:
                raise ValueError(f"different or missing {field} in arm comparison")
        if selected[0][1].get("profile") != selected[1][1].get("profile"):
            raise ValueError("arm comparisons require matching profiles")
        scored = [score_predictions(records) for records, _ in selected]
        comparisons[str(seed)] = compare_scored(scored[0], scored[1], resamples=resamples)
    by_metric = defaultdict(list)
    for entry in comparisons.values():
        for metric, value in entry["metrics"].items():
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
        "across_seeds": across,
    }
    destination = Path(output_dir or Path(runs_dir).parent / "comparisons")
    write_json(destination / f"{arms[1]}-minus-{arms[0]}-{split}.json", result)
    return result
