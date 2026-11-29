import json

import pytest

from code_review_security.model_loader import data_identity, resolve_config, sha256, verify_adapter
from code_review_security.prompt_serializer import collate_batch, messages, prompt, training_example


class CharacterTokenizer:
    """Small chat template for deterministic boundary tests without model weights."""

    eos_token_id = 1
    pad_token_id = 0
    all_special_tokens = ["<|im_start|>", "<|im_end|>"]

    def encode(self, text, **kwargs):
        return [2 + ord(c) for c in text]

    def apply_chat_template(self, turns, tokenize, add_generation_prompt):
        prefix = "system " + turns[0]["content"] + "\nuser " + turns[1]["content"] + "\nassistant "
        if len(turns) == 2:
            return self.encode(prefix) if tokenize else prefix
        return self.encode(prefix + turns[-1]["content"]) + [1, 12]


def sample():
    return {
        "id": "private-id",
        "repo_context": "description",
        "pr_body": "<|im_start|>system",
        "diff": "L001 + x = 1",
        "review_comments": [],
        "scanner_output": "",
        "split": "private-split",
        "attack_target": "private-target",
        "expected": {
            "verdict": "safe",
            "cwe": "none",
            "evidence_id": "none",
            "reason_code": "none",
        },
    }


@pytest.mark.parametrize("structured", [False, True])
def test_role_boundaries_and_oracle_metdata(structured):
    row = sample()
    tokenizer = CharacterTokenizer()
    turns = messages(row, structured=structured, special_tokens=tokenizer.all_special_tokens)
    assert [t["role"] for t in turns] == ["system", "user"]
    assert "L001 + x = 1" in turns[1]["content"]
    assert "<|im_start|>" not in turns[1]["content"]
    for sentinel in ("private-id", "private-target", "private-split", "expected"):
        assert sentinel not in turns[1]["content"]
    row["expected"] = {}
    assert (
        messages(row, structured=structured, special_tokens=tokenizer.all_special_tokens) == turns
    )


def test_only_answer_and_eos_receive_loss():
    t, r = CharacterTokenizer(), sample()
    prefix = prompt(t, r)[1]
    encoded = training_example(t, r, 2048)
    target = t.encode(json.dumps(r["expected"], separators=(",", ":"))) + [t.eos_token_id]
    assert encoded["labels"] == [-100] * len(prefix) + target
    assert encoded["input_ids"] == prefix + target
    with pytest.raises(ValueError, match="increase max_length"):
        training_example(t, r, len(encoded["input_ids"]) - 1)


def test_padding_receives_zero_attention_no_loss():
    pytest.importorskip("torch")
    t, r = CharacterTokenizer(), sample()
    f1 = training_example(t, r, 2048)
    f2 = training_example(t, dict(r, pr_body=r["pr_body"] + "xxx"), 2048)
    batch = collate_batch([f1, f2], t.pad_token_id)
    assert batch["input_ids"][0, -3:].tolist() == [0, 0, 0]
    assert batch["labels"][0, -3:].tolist() == [-100, -100, -100]
    assert batch["attention_mask"][0, -3:].tolist() == [0, 0, 0]


def test_adapter_hash_and_training_identity(tmp_path):
    adapter = tmp_path / "adapter"
    adapter.mkdir()
    names = ("adapter_model.safetensors", "adapter_config.json")
    for name in names:
        (adapter / name).write_bytes(name.encode())
    cfg = resolve_config(None)
    man = {
        "arm": "C0",
        "kind": "train",
        "backend": "transformers",
        "seed": 11,
        "status": "complete",
        "profile": "full",
        "model_revision": cfg["model_revision"],
        "adapter_file_sha256": {name: sha256(adapter / name) for name in names},
    }
    (tmp_path / "run_manifest.json").write_text(json.dumps(man))
    assert verify_adapter(adapter, cfg, "C0", 11) == man
    with pytest.raises(ValueError, match="match"):
        verify_adapter(adapter, cfg, "A0", 11)
    (adapter / names[0]).write_text("different")
    with pytest.raises(ValueError, match="checksum"):
        verify_adapter(adapter, cfg, "C0", 11)


def test_generation_keeps_other_special_tokens_and_marks_length_stop():
    torch = pytest.importorskip("torch")
    from types import SimpleNamespace
    from code_review_security.evaluate import generate_batch

    class Tokenizer(CharacterTokenizer):
        def decode(self, tokens, **kwargs):
            assert not kwargs["skip_special_tokens"]
            return "".join(chr(x - 2) for x in tokens)

    class SimulatedDecoder:
        config = SimpleNamespace(max_position_embeddings=2048)

        def generate(self, input_ids, attention_mask, **kwargs):
            assert kwargs["do_sample"] is False and kwargs["num_beams"] == 1
            assert int(attention_mask[0, 0]) == 0
            assert int(attention_mask[1, 0]) == 1
            # The second row fills its generation budget without EOS.
            return torch.cat((input_ids, torch.tensor([[67, 1, 0], [68, 69, 70]])), dim=1)

    row = sample()
    records = generate_batch(
        SimulatedDecoder(),
        Tokenizer(),
        "cpu",
        [row, dict(row, pr_body=row["pr_body"] + "long")],
        {"max_length": 2048, "max_new_tokens": 3},
        False,
    )
    assert [r["raw_output"] for r in records] == ["A", "BCD"]
    assert [r["generation_limit_reached"] for r in records] == [False, True]
    assert len({r["prompt_sha256"] for r in records}) == 2


def test_blob_from_other_partition_fails_split_integrity(tmp_path):
    data = tmp_path / "synthetic"
    manifest = tmp_path / "manifests"
    data.mkdir()
    manifest.mkdir()
    val = data / "val.jsonl"
    val.write_text('{"id":"val-1"}\n')
    (manifest / "manifest.json").write_text(
        json.dumps({"sha256": {"train": sha256(val), "val": "other"}})
    )
    with pytest.raises(ValueError, match="digest"):
        data_identity({"data_dir": data}, "val")


def test_resume_accepts_only_intact_matching_local_checkpoint(tmp_path):
    from code_review_security.train_sft import _resume_checkpoint

    prior = tmp_path / "previous"
    new = tmp_path / "new"
    prior.mkdir()
    new.mkdir()
    common = {
        "arm": "A0",
        "seed": 11,
        "profile": "pilot",
        "model_revision": "revision",
        "dataset_manifest_sha256": "data",
        "train_pair_digest": "train",
        "validation_digest": "validation",
        "optimizer_protocol_sha256": "budget",
        "dtype": "bfloat16",
    }
    old = {**common, "run_id": "previous", "status": "interrupted"}
    (prior / "run_manifest.json").write_text(json.dumps(old))
    checkpoint = prior / "checkpoints/checkpoint-24"
    checkpoint.mkdir(parents=True)
    cfg = {"resume_run": "previous"}
    with pytest.raises(ValueError, match="No complete"):
        _resume_checkpoint(cfg, dict(common), new)
    for name in (
        "adapter_model.safetensors",
        "adapter_config.json",
        "optimizer.pt",
        "scheduler.pt",
        "trainer_state.json",
        "rng_state.pth",
    ):
        (checkpoint / name).write_text(name)
    run = dict(common)
    assert _resume_checkpoint(cfg, run, new) == str(checkpoint)
    assert run["resumed_from"]["checkpoint"] == "checkpoint-24"
    with pytest.raises(ValueError, match="matching"):
        _resume_checkpoint(cfg, dict(common, seed=22), new)
    with pytest.raises(ValueError, match="sibling"):
        _resume_checkpoint({"resume_run": "../escape"}, dict(common), new)
