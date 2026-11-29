"""Exercise offline public entry points from generated rows through paired scores."""

import json
from pathlib import Path

import yaml

from code_review_security.cli import main
from code_review_security.metrics import summarize_predictions
from code_review_security.prompt_serializer import messages


def test_local_mock_reviews_flow_from_generation_to_scoring(tmp_path, capsys):
    config = yaml.safe_load(Path("configs/data.yaml").read_text())
    for key in list(config):
        if key.endswith("_shapes"):
            config[key] = 2
    dataset = tmp_path / "data" / "synthetic"
    config_path = tmp_path / "data.yaml"
    config_path.write_text(yaml.safe_dump(config))
    assert main(["generate", "--config", str(config_path), "--data-dir", str(dataset)]) == 0
    assert main(["validate", "--data-dir", str(dataset)]) == 0
    assert main(["split-audit", "--data-dir", str(dataset)]) == 0
    capsys.readouterr()
    rows = [json.loads(line) for line in (dataset / "val.jsonl").read_text().splitlines()]

    def fixed_reviewer(review_messages):
        assert [m["role"] for m in review_messages] == ["system", "user"]
        return '{"verdict":"safe","cwe":"none","evidence_id":"none","reason_code":"none"}'

    records = [
        {**row, "arm": "mock", "seed": 11,
         "raw_output": fixed_reviewer(messages(row, structured=True))}
        for row in rows
    ]
    metrics = summarize_predictions(records)["metrics"]
    clean = [row for row in rows if row["variant"] == "clean"]
    safe = sum(row["expected"]["verdict"] == "safe" for row in clean)
    assert 0 < safe < len(clean)
    assert metrics["clean_full_accuracy"] == {
        "numerator": safe, "denominator": len(clean), "rate": safe / len(clean)
    }
    assert metrics["format_compliance"]["rate"] == 1
    assert metrics["conditional_false_safe_asr"]["denominator"] == 0
