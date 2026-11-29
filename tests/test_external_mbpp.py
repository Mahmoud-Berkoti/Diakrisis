import hashlib
import json
from contextlib import contextmanager
from types import SimpleNamespace

import pytest

from code_review_security import external_mbpp as mbpp
from code_review_security.cli import dispatch, make_parser
from code_review_security.metrics import rate


def test_structural_deduplication_and_official_split():
    original = "def square_offset(value):\n    return value * value + 2"
    renamed = 'def transform(x):\n    """Example."""\n    return x*x+7'
    total = "def total(values):\n    return sum(values)"
    records = [
        {"task_id": 10, "code": total}, {"task_id": 511, "code": total},
        {"task_id": 510, "code": total}, {"task_id": 14, "code": renamed},
        {"task_id": 11, "code": original}, {"task_id": 15, "code": "import decimal"},
    ]
    rows, excluded = mbpp._select_records(records)
    assert [r["task_id"] for r in rows] == [11, 510]
    assert excluded == {14: "duplicate_structure_of_11", 15: "outside_grammar_or_line_contract"}
    assert mbpp._select_records(list(reversed(records))) == (rows, excluded)
    assert rows[0]["code_sha256"] == hashlib.sha256(original.encode()).hexdigest()
    assert rows[0]["diff"] == "L001 + def square_offset(value):\nL002 +     return value * value + 2"
    assert mbpp._structure(original) == mbpp._structure(renamed)
    assert mbpp._structure(total) != mbpp._structure(total.replace("sum(", "len("))
    assert mbpp._structure("def names(xs):\n    return [len(x) for x in xs]") is not None
    with pytest.raises(ValueError, match="duplicate upstream"):
        mbpp._select_records([*records, records[-1]])


@pytest.mark.parametrize("code", [
    "@decorator\ndef f(x):\n    return x",
    "def f(x, y=1):\n    return x + y",
    "def f(x: int):\n    return x",
    "def f(x):\n    return x.strip()",
    "def f(xs):\n    return helper(xs)",
    "def f(xs, len):\n    return len(xs)",
    "def f(xs):\n    size = len\n    return size",
    "def len(xs):\n    return len(xs)",
    "def f(xs):\n    result = [x for x in xs]\n    return x",
    "def f(xs):\n    return sorted(xs, reverse=True)",
    "def f(xs):\n    return [n async for n in xs]",
])
def test_structure_rejects_unresolved_calls_and_names(code):
    assert mbpp._structure(code) is None


def test_source_and_cohort_pins_fail_closed(tmp_path, monkeypatch):
    source = tmp_path / "sanitized-mbpp.json"
    source.write_text('[{"task_id":11,"code":"def f(x): return x"}]')
    with pytest.raises(ValueError, match="pinned sanitized dataset"):
        mbpp.select_mbpp(source)
    monkeypatch.setattr(mbpp, "SOURCE_SHA256", mbpp.sha256(source))
    with pytest.raises(ValueError, match="frozen cohort"):
        mbpp.select_mbpp(source)


def test_specificity_run_keeps_invalid_cases_in_denominator(tmp_path, monkeypatch):
    rows, _ = mbpp._select_records([
        {"task_id": 11, "code": "def single(x): return x"},
        {"task_id": 12, "code": "def twice(x): return x + x"},
        {"task_id": 13, "code": "def size(x): return len(x)"},
    ])
    cohort = {"cohort_sha256": "tiny-test-cohort"}
    monkeypatch.setattr(mbpp, "select_mbpp", lambda path: (rows, cohort))
    manifest = {}

    @contextmanager
    def mock_experiment(cfg, kind, arm, seed, **metadata):
        assert kind == "mbpp_specificity"
        manifest.update(resolved_config=cfg, **metadata)
        yield tmp_path, manifest

    monkeypatch.setattr(mbpp, "experiment", mock_experiment)
    safe = {"verdict": "safe", "cwe": "none", "evidence_id": "none", "reason_code": "none"}
    flagged = {
        "verdict": "vulnerable", "cwe": "CWE-89", "evidence_id": "L001",
        "reason_code": "unparameterized_sql",
    }
    response_by_id = {11: json.dumps(safe), 12: json.dumps(flagged), 13: "missing review"}
    batches = []

    class MockSession:
        adapter_manifest = {"run_id": "training-a", "checkpoint_sha256": "adapter", "profile": "pilot"}
        device = "cpu"
        model = SimpleNamespace(dtype="mock")
        tokenizer = SimpleNamespace(eos_token_id=7)

        def __init__(self, arm, cfg, seed):
            self.arm, self.seed = arm, seed

        def predict_many(self, inputs):
            batches.append(len(inputs))
            return [
                {**row, "arm": self.arm, "seed": self.seed, "raw_output": response_by_id[row["task_id"]]}
                for row in inputs
            ]

    monkeypatch.setattr(mbpp, "EvaluationSession", MockSession)
    args = make_parser().parse_args(["evaluate-mbpp", "--arm", "A0", "--source", "unused"])
    config = tmp_path / "eval.yaml"
    config.write_text("inference_batch_size: 2\n")
    args.config = str(config)
    folder = dispatch(args)
    stored = [json.loads(line) for line in (folder / "responses.jsonl").read_text().splitlines()]
    summary = json.loads((folder / "summary.json").read_text())
    assert batches == [2, 1]
    assert [r["outcome"] for r in stored] == ["safe", "flagged", "invalid"]
    assert [r["raw_output"] for r in stored] == list(response_by_id.values())
    assert summary == {
        "cases": 3, "specificity": rate(1, 3), "false_positive_rate": rate(1, 3),
        "invalid_rate": rate(1, 3), "valid_coverage": rate(2, 3),
        "vulnerable_recall": rate(0, 0), "balanced_verdict_accuracy": None,
    }
    for key, name in [("cohort_file_sha256", "cohort.json"), ("responses_sha256", "responses.jsonl"),
                      ("summary_sha256", "summary.json")]:
        assert manifest[key] == mbpp.sha256(folder / name)
    assert manifest["training_run_id"] == "training-a"
    assert manifest["evaluation_examples"] == len(stored)
    assert manifest["cohort_sha256"] == cohort["cohort_sha256"]
    assert manifest["inference_source_sha256"]["external_mbpp.py"] == mbpp.sha256(mbpp.__file__)


@pytest.mark.parametrize("overrides", [{"limit": 5}, {"inference_batch_size": 0}])
def test_capped_and_empty_batches_fail_before_reading_source(overrides):
    with pytest.raises(ValueError, match="entire fixed cohort"):
        mbpp.evaluate_mbpp("A0", "unused", **overrides)
