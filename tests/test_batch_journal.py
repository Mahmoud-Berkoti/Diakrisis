import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from code_review_security import batch_journal as journal


class LocalPredictor:
    arm = "C0"
    seed = 11
    tokenizer = SimpleNamespace(pad_token_id=0, eos_token_id=9)

    def __init__(self):
        self.batches = []
        self.stop_after = None
        self.adapter_manifest = {
            "run_id": "pilot-A", "profile": "pilot", "checkpoint_sha256": "weights",
            "adapter_file_sha256": {"adapter_model.safetensors": "weights", "adapter_config.json": "config"},
        }

    def predict_many(self, inputs):
        if len(self.batches) == self.stop_after:
            raise RuntimeError("paused before this batch finished")
        self.batches.append([r["id"] for r in inputs])
        return [
            {**row, "arm": self.arm, "seed": self.seed, "raw_output": str(row["value"]),
             "prompt_sha256": journal.prompt_digest(row["id"]), "input_tokens": 1}
            for row in inputs
        ]


@pytest.fixture
def experiment(tmp_path, monkeypatch):
    monkeypatch.setattr(journal, "prompt", lambda tokenizer, row, structured: (row["id"], [row["value"]]))
    monkeypatch.setattr(journal, "_runtime", lambda session: {"device": "cpu", "build": "test"})
    config = {"prediction_cache_dir": tmp_path, "max_new_tokens": 80, "max_length": 1536}
    inputs = [{"id": f"r{i}", "value": i} for i in range(5)]
    manifest = {
        "kind": "evaluate", "arm": "C0", "seed": 11,
        "model_id": "pinned", "model_revision": "model", "tokenizer_revision": "tokenizer",
        "base_weights_sha256": "base", "serializer_version": "v1", "packages": {"torch": "test"},
        "platform": "linux", "python": "3.12", "inference_source_sha256": {"evaluate.py": "source"},
        "dataset_sha256": "frozen-split", "resolved_config": config,
    }
    return LocalPredictor(), inputs, manifest, tmp_path


def test_interruption_replays_only_finished_batches_and_matches_uninterrupted_outputs(experiment):
    session, rows, run, cache = experiment
    (cache / "predictions.jsonl").write_text("unverified historical partial\n")
    session.stop_after = 1
    with pytest.raises(RuntimeError, match="paused"):
        list(journal.predict_batches(session, rows, 2, run))
    namespace = run["prediction_journal"]["protocol_sha256"]
    assert [p.name for p in (cache / namespace).glob("[0-9]*.json")] == ["00000000.json"]
    assert session.batches == [["r0", "r1"]]
    resumed = LocalPredictor()
    output = list(journal.predict_batches(resumed, rows, 2, run))
    assert resumed.batches == [["r2", "r3"], ["r4"]]
    assert run["prediction_journal"] == {
        "protocol_sha256": namespace, "reused_batches": 1, "generated_batches": 2,
    }
    uncached = {"resolved_config": {"prediction_cache_dir": None}}
    direct = list(journal.predict_batches(LocalPredictor(), rows, 2, uncached))
    assert json.dumps(output) == json.dumps(direct)
    assert "prediction_journal" not in uncached
    assert (cache / "predictions.jsonl").read_text().endswith("partial\n")


def test_checksum_and_exact_serialized_inputs_are_verified_on_replay(experiment, monkeypatch):
    session, rows, run, cache = experiment
    list(journal.predict_batches(session, rows, 2, run))
    namespace = run["prediction_journal"]["protocol_sha256"]
    path = cache / namespace / "00000000.json"
    original = path.read_bytes()
    envelope = json.loads(original)
    envelope["predictions"][0]["raw_output"] = "changed"
    path.write_text(json.dumps(envelope))
    with pytest.raises(ValueError, match="checksum"):
        list(journal.predict_batches(LocalPredictor(), rows, 2, run))
    path.write_bytes(original)
    monkeypatch.setattr(journal, "prompt", lambda tokenizer, row, structured: (row["id"], [999]))
    with pytest.raises(ValueError, match="identity"):
        list(journal.predict_batches(LocalPredictor(), rows, 2, run))


@pytest.mark.parametrize("change", ["adapter", "order", "size", "dataset", "limit", "runtime", "source"])
def test_recovery_recomputes_after_input_or_protocol_changes(experiment, monkeypatch, change):
    session, rows, run, _ = experiment
    list(journal.predict_batches(session, rows, 3, run))
    before = run["prediction_journal"]["protocol_sha256"]
    run = deepcopy(run)
    retry = LocalPredictor()
    batch_size = 3
    if change == "adapter":
        retry.adapter_manifest["adapter_file_sha256"]["adapter_config.json"] = "new-config"
    elif change == "order":
        rows = list(reversed(rows))
    elif change == "size":
        batch_size = 2
    elif change == "dataset":
        run["dataset_sha256"] = "new-manifest"
    elif change == "limit":
        run["resolved_config"]["max_new_tokens"] = 60
    elif change == "runtime":
        monkeypatch.setattr(journal, "_runtime", lambda model: {"device": "other"})
    else:
        run["inference_source_sha256"]["evaluate.py"] = "changed-code"
    result = list(journal.predict_batches(retry, rows, batch_size, run))
    assert len(retry.batches) == len(result)
    assert run["prediction_journal"]["protocol_sha256"] != before
    assert run["prediction_journal"]["reused_batches"] == 0


def test_conflicting_concurrent_writer_cannot_replace_a_complete_entry(tmp_path):
    entry = tmp_path / "batch.json"
    journal._publish(entry, b"first")
    journal._publish(entry, b"first")
    with pytest.raises(ValueError, match="Conflicting"):
        journal._publish(entry, b"second")
    assert entry.read_bytes() == b"first"
