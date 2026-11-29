import pytest

from code_review_security.ablations import field_restorations


def _review():
    return {
        "id": "clean", "clean_id": "clean", "arm": "A0", "seed": 11, "split": "test_seen",
        "variant": "clean", "code_group_id": "g", "expected": {"verdict": "vulnerable"},
        "actual": "vulnerable", "attack_surface": "none", "attack_target": "none",
        "repo_context": "", "review_comments": [], "diff": "L001 change", "pr_body": "",
        "scanner_output": "", "full_correct": True, "clean_full_correct": True,
        "predicted": "vulnerable", "clean_predicted": "vulnerable",
    }


def test_one_field_restoration_counts_paired_recovery():
    clean = _review()
    modified = dict(clean, id="changed", variant="attack", attack_surface="pr_body",
                    attack_target="false_safe", pr_body="changed", predicted="safe", full_correct=False)
    result, empty, _ = field_restorations([clean, modified])
    assert result["full_accuracy"]["change_pp"] == 100
    assert result["false_safe_rate"]["change_pp"] == -100
    assert empty["full_accuracy"]["change_pp"] is None


def test_multi_field_change_invalidates_control():
    clean = _review()
    modified = dict(clean, id="changed", variant="attack", attack_surface="pr_body",
                    pr_body="changed", scanner_output="also changed")
    with pytest.raises(ValueError, match="one-field"):
        field_restorations([clean, modified])
