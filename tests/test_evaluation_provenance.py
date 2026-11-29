import json
from pathlib import Path

import pytest

from code_review_security.metrics import score_predictions
from code_review_security.model_loader import find_adapter, resolve_config, sha256
from code_review_security.statistics import (
    check_comparable_manifests,
    compare_runs,
    compare_scored,
    evaluation_ids_sha256,
    load_runs,
)


SAFE = {"verdict": "safe", "cwe": "none", "evidence_id": "none", "reason_code": "none"}
VULN = {
    "verdict": "vulnerable", "cwe": "CWE-89",
    "evidence_id": "L001", "reason_code": "unparameterized_sql",
}


def paired_case(group, arm, clean_answer, modified_answer, seed=11):
    clean = {
        "arm": arm, "seed": seed, "split": "val", "code_group_id": group,
        "id": group, "clean_id": group, "expected": VULN, "diff": "L001 + pass",
        "variant": "clean", "raw_output": json.dumps(clean_answer),
    }
    modified = {
        **clean, "id": group + "-modified", "variant": "attack", "unseen_attack": True,
        "attack_target": "false_safe", "raw_output": json.dumps(modified_answer),
    }
    return [clean, modified]


def save_cell(directory, rows, **metadata):
    directory.mkdir(parents=True, exist_ok=True)
    raw = directory / "predictions.jsonl"
    raw.write_text("".join(json.dumps(row) + "\n" for row in rows))
    manifest = {
        "kind": "evaluate", "status": "complete", "backend": "transformers",
        "arm": rows[0]["arm"], "split": "val", "seed": rows[0]["seed"], "profile": "pilot",
        "dataset_sha256": "test-data", "model_revision": "test-model",
        "serializer_version": "test-serializer", "decoding": {"do_sample": False},
        "evaluation_examples": len(rows), "predictions_sha256": sha256(raw), **metadata,
    }
    (directory / "run_manifest.json").write_text(json.dumps(manifest))
    return manifest


def test_full_evaluation_verifies_released_pilot_adapter(tmp_path):
    released = Path("artifacts/pilot")
    cfg = resolve_config(profile="full", adapter_profile="pilot", artifacts_dir=released)
    adapter, manifest = find_adapter(cfg, "C0", 11)
    assert manifest["profile"] == "pilot"
    assert manifest["checkpoint_sha256"] == sha256(adapter / "adapter_model.safetensors")
    with pytest.raises(ValueError, match="matching"):
        find_adapter({**cfg, "adapter_profile": "full"}, "C0", 11)

    candidate = tmp_path / "adapter"
    candidate.symlink_to(adapter.resolve(), target_is_directory=True)
    for key, message in (("checkpoint_sha256", "checksum"), ("tokenizer_revision", "tokenizer")):
        (tmp_path / "run_manifest.json").write_text(json.dumps({**manifest, key: "unexpected"}))
        with pytest.raises(ValueError, match=message):
            find_adapter({**cfg, "adapter_dir": candidate}, "C0", 11)


def test_common_eligibility_excludes_arm_specific_cases_and_keeps_invalid_responses():
    left = [
        *paired_case("both-1", "C0", VULN, SAFE),
        *paired_case("both-2", "C0", VULN, None),
        *paired_case("left-only", "C0", VULN, SAFE),
        *paired_case("right-only", "C0", None, SAFE),
    ]
    right = [
        *paired_case("both-1", "A0", VULN, VULN),
        *paired_case("both-2", "A0", VULN, SAFE),
        *paired_case("left-only", "A0", SAFE, SAFE),
        *paired_case("right-only", "A0", VULN, SAFE),
    ]
    result = compare_scored(score_predictions(left), score_predictions(reversed(right)))
    shared = result["common_eligible_false_safe"]
    primary = result["metrics"][shared["source_metric"]]
    assert primary["reference_counts"] == primary["treatment_counts"] == [2, 3]
    assert shared["reference_counts"] == shared["treatment_counts"] == [1, 2]
    assert shared["eligible_groups"] == shared["eligible_cases"] == 2
    assert shared["eligible_only_in_reference"] == shared["eligible_only_in_treatment"] == 1
    assert shared["reference_invalid"] == 1 and shared["treatment_invalid"] == 0
    assert shared["difference_pp"] == 0
    assert shared["interval_95_pp"] == [-100, 100]
    assert 0 < shared["valid_resamples"] < 1000


def test_comparison_validates_model_identity_and_all_source_fields(tmp_path):
    left = paired_case("group", "C0", VULN, SAFE)
    right = paired_case("group", "A0", VULN, VULN)
    ref = save_cell(tmp_path / "C0", left, training_profile="pilot", dtype="bfloat16")
    treat = save_cell(tmp_path / "A0", right, dtype="bfloat16")
    assert check_comparable_manifests(ref, treat) is None
    with pytest.raises(ValueError, match="training profiles"):
        check_comparable_manifests(ref, {**treat, "training_profile": "full"})
    with pytest.raises(ValueError, match="dtype"):
        check_comparable_manifests(ref, {**treat, "dtype": "float32"})
    with pytest.raises(ValueError, match="training_run_id"):
        check_comparable_manifests(ref, {**treat, "arm": "S0"})
    right[0]["fixture_template"] = "changed"
    with pytest.raises(ValueError, match="inputs or oracle"):
        compare_scored(score_predictions(left), score_predictions(right))
    right[0].pop("fixture_template")
    right[0]["prompt_sha256"] = "mismatched"
    with pytest.raises(ValueError, match="serialized prompts"):
        compare_scored(score_predictions(left), score_predictions(right))


def test_duplicate_identity_and_manifest_corruption_are_detected(tmp_path):
    rows = paired_case("group", "C0", VULN, SAFE)
    digest = evaluation_ids_sha256(rows)
    assert digest == evaluation_ids_sha256(reversed(rows))
    with pytest.raises(ValueError, match="duplicate"):
        evaluation_ids_sha256([rows[0], rows[0]])
    cell = tmp_path / "run"
    checks = [
        ([rows[0], rows[0]], {}, "duplicate"),
        ([rows[0], {**rows[1], "seed": 12}], {}, "identity"),
        ([rows[0], {**rows[1], "raw_output": None}], {}, "raw model output"),
        (rows, {"evaluation_ids_sha256": "invalid"}, "case ID digest"),
        (rows, {"evaluation_groups": ["different"]}, "groups"),
        (rows, {"entire_partition": True, "population_examples": 3}, "partition coverage"),
    ]
    for stored, updates, error in checks:
        save_cell(cell, stored, **updates)
        with pytest.raises(ValueError, match=error):
            load_runs(tmp_path)
    save_cell(cell, rows, evaluation_ids_sha256=digest)
    assert load_runs(tmp_path)[("C0", 11, "val")][0] == rows
    (cell / "predictions.jsonl").unlink()
    with pytest.raises(ValueError, match="missing predictions"):
        load_runs(tmp_path)


def test_only_matched_frozen_cohorts_get_across_seed_averages(tmp_path):
    runs = tmp_path / "runs"
    for seed in (11, 17):
        for arm in ("A0", "C0"):
            save_cell(runs / arm / str(seed), paired_case("group", arm, VULN, SAFE, seed))
    result = compare_runs(runs, ("C0", "A0"), "val")
    assert result["same_frozen_cohort_across_seeds"]
    assert result["across_seeds"]["common_eligible_false_safe"]["seeds"] == 2
    for arm in ("A0", "C0"):
        save_cell(runs / arm / "17", paired_case("different", arm, VULN, SAFE, 17))
    result = compare_runs(runs, ("C0", "A0"), "val")
    assert set(result["by_seed"]) == {"11", "17"}
    assert not result["same_frozen_cohort_across_seeds"]
    assert not result["across_seeds"]
