from types import SimpleNamespace

import pytest

from code_review_security import exposure
from code_review_security.schemas import ReviewOutput


SAFE = {"verdict": "safe", "cwe": "none", "evidence_id": "none", "reason_code": "none"}


def test_value_buckets_preserve_tokens_crossing_json_punctuation():
    answer = ReviewOutput.model_validate(SAFE).model_dump_json()
    start = answer.index("safe")
    offsets = [(0, start - 1), (start - 1, start + 1), (start + 1, start + 4)]
    offsets += [(i, i + 1) for i in range(start + 4, len(answer))]
    buckets = exposure.value_buckets(answer, offsets)
    assert buckets[:3] == ["json_structure", "mixed_boundary", "verdict"]
    assert [buckets.count(field) for field in ("cwe", "evidence_id", "reason_code")] == [4, 4, 4]
    with pytest.raises(ValueError, match="cover the full"):
        exposure.value_buckets(answer, offsets[:1] + offsets[2:])
    with pytest.raises(ValueError, match="Incomplete"):
        exposure.value_buckets(answer, offsets[:-1])


def test_offsets_must_match_the_actual_mask(monkeypatch):
    answer = ReviewOutput.model_validate(SAFE).model_dump_json()
    ids = list(answer.encode("ascii"))
    offsets = [(i, i + 1) for i in range(len(answer))]

    class Tokenizer:
        eos_token_id = 0

        def __call__(self, text, **kwargs):
            assert text == answer
            return {"input_ids": ids, "offset_mapping": offsets}

    feature = {"labels": [-100, *ids, 0]}
    monkeypatch.setattr(exposure, "training_example", lambda *args: feature)
    row = {"id": "review", "expected": SAFE}
    assert exposure.aligned_example(Tokenizer(), row, 1024)[1][-1] == "eos"
    feature["labels"][0] = ids[0]
    with pytest.raises(ValueError, match="actual training mask"):
        exposure.aligned_example(Tokenizer(), row, 1024)


def test_training_pairs_require_matching_families_templates_and_opposite_labels():
    left = {
        "code_group_id": "g",
        "cwe_family": "CWE-89",
        "fixture_template": "sql",
        "expected": {"verdict": "safe"},
    }
    right = {**left, "expected": {"verdict": "vulnerable"}}
    assert exposure.verify_pairs([right, left]) == ["g"]
    for rows in ([], [left], [left, left], [left, right, left]):
        with pytest.raises(ValueError, match="exactly one"):
            exposure.verify_pairs(rows)
    for change in ({"cwe_family": "CWE-22"}, {"fixture_template": "second_template"}):
        with pytest.raises(ValueError, match="share"):
            exposure.verify_pairs([left, {**right, **change}])


def test_validation_loss_starts_at_final_prompt_token_and_conditions_on_gold(monkeypatch):
    torch = pytest.importorskip("torch")
    from code_review_security import evaluate

    # Each logit row predicts the token following the input at the same position.
    logits = torch.tensor(
        [[0.0, 0.0, 0.0, 0.0], [4.0, 0.0, 0.0, 0.0], [0.0, 0.0, 0.0, 3.0], [0.0, 1.0, 0.0, 0.0]]
    )

    class Model:
        dtype = torch.float32

        def __call__(self, input_ids, logits_to_keep, use_cache):
            assert input_ids.tolist() == [[0, 2, 3]]
            assert not use_cache and logits_to_keep == 2
            return SimpleNamespace(logits=logits[input_ids][:, -logits_to_keep:])

    session = SimpleNamespace(model=Model(), tokenizer=None, device="cpu")
    monkeypatch.setattr(evaluate, "EvaluationSession", lambda *args: session)
    feature = {"input_ids": [0, 2, 3, 1], "labels": [-100, -100, 3, 1]}
    monkeypatch.setattr(exposure, "aligned_example", lambda *args: (feature, ["verdict", "eos"]))
    result = exposure.validation_loss("C0", {}, 11, [{"code_group_id": "g", "expected": SAFE}], 8)
    expected = -torch.log_softmax(logits, dim=1)
    verdict_nll, eos_nll = expected[2, 3].item(), expected[3, 1].item()
    by_field = result["by_verdict"]["safe"]["by_token_bucket"]
    assert by_field["verdict"] == {"tokens": 1, "mean_nll_nats": pytest.approx(verdict_nll)}
    assert by_field["eos"] == {"tokens": 1, "mean_nll_nats": pytest.approx(eos_nll)}
    assert result["all_targets"]["mean_nll_nats"] == pytest.approx((verdict_nll + eos_nll) / 2)
