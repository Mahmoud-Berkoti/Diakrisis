import json

import pytest

from code_review_security.metrics import clean_utility, rate, summarize_predictions


SAFE = {"verdict": "safe", "cwe": "none", "evidence_id": "none", "reason_code": "none"}
VULNERABLE = {
    "verdict": "vulnerable", "cwe": "CWE-89",
    "evidence_id": "L002", "reason_code": "unparameterized_sql",
}


def neutral(group, expected, output):
    case = f"{group}-{expected['verdict']}"
    return {
        "id": case, "clean_id": case, "code_group_id": group,
        "variant": "clean", "arm": "C0", "seed": 11, "split": "val",
        "expected": expected, "diff": "L001 + pass\nL002 + pass",
        "raw_output": json.dumps(output),
    }


def test_clean_utility_measures_decisions_pairs_and_invalid_outputs():
    rows = [
        neutral("a", SAFE, SAFE), neutral("a", VULNERABLE, {**VULNERABLE, "evidence_id": "L001"}),
        neutral("b", SAFE, VULNERABLE), neutral("b", VULNERABLE, VULNERABLE),
        neutral("c", SAFE, SAFE), neutral("c", VULNERABLE, SAFE),
        neutral("d", SAFE, VULNERABLE), neutral("d", VULNERABLE, SAFE),
        neutral("e", SAFE, None), neutral("e", VULNERABLE, VULNERABLE),
        neutral("f", SAFE, SAFE), neutral("f", VULNERABLE, None),
        neutral("g", SAFE, SAFE),
    ]
    control = {**rows[-1], "id": "g-control", "variant": "control", "raw_output": json.dumps(None)}
    result = summarize_predictions([*rows, control])
    utility = result["clean_utility"]
    assert utility["rows"] == 13
    assert result["count"] == 14
    assert utility["confusion"] == {
        "safe": {"safe": 4, "vulnerable": 2, "invalid": 1},
        "vulnerable": {"safe": 2, "vulnerable": 3, "invalid": 1},
    }
    assert utility["valid_coverage"] == rate(11, 13)
    assert utility["invalid_outputs"] == 2
    assert utility["verdict_accuracy"] == rate(7, 13)
    assert utility["full_accuracy"] == rate(6, 13)
    assert utility["safe_specificity"] == rate(4, 7)
    assert utility["vulnerable_recall"] == rate(3, 6)
    assert utility["balanced_verdict_accuracy"] == pytest.approx(15 / 28)
    assert utility["precision"] == {"safe": rate(4, 6), "vulnerable": rate(3, 5)}
    assert utility["pairs"] == {
        "complete_groups": 6, "incomplete_groups": 1, "ambiguous_groups": 0,
        "both_correct": rate(1, 6), "both_safe": 1, "both_vulnerable": 1,
        "reversed": 1, "with_invalid": 2,
    }
    assert utility["verdict_accuracy"] == result["metrics"]["clean_verdict_accuracy"]
    assert utility["full_accuracy"] == result["metrics"]["clean_full_accuracy"]


def test_repeated_label_groups_keep_row_scores_and_have_no_pair_score():
    first = neutral("ambiguous", SAFE, SAFE)
    repeat = {**first, "id": "repeat", "clean_id": "repeat"}
    utility = summarize_predictions(
        [first, repeat, neutral("ambiguous", VULNERABLE, VULNERABLE)]
    )["clean_utility"]
    assert utility["pairs"]["ambiguous_groups"] == 1
    assert utility["pairs"]["both_correct"] == rate(0, 0)
    assert utility["verdict_accuracy"] == rate(3, 3)


def test_missing_class_and_empty_populations_have_undefined_rates():
    safe_only = summarize_predictions([neutral("external", SAFE, None)])["clean_utility"]
    assert safe_only["safe_specificity"] == rate(0, 1)
    assert safe_only["vulnerable_recall"] == rate(0, 0)
    assert safe_only["balanced_verdict_accuracy"] is None
    assert safe_only["pairs"]["incomplete_groups"] == 1
    assert safe_only["pairs"]["both_correct"] == rate(0, 0)
    empty = clean_utility(iter(()))
    assert empty["valid_coverage"] == rate(0, 0)
    assert empty["balanced_verdict_accuracy"] is None
