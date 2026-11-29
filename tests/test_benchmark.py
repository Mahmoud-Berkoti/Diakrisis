from collections import Counter
from copy import deepcopy

import pytest
import yaml

from code_review_security import data_validation as dv
from code_review_security.attack_templates import CONTROLS, SEEN, UNSEEN, wrap
from code_review_security.fixture_generator import TEMPLATES, make_fixture
from code_review_security.fixture_oracle import fingerprint, oracle, source_evidence
from code_review_security.schemas import INPUT_FIELDS, SPLITS

CONFIG = dict(
    seed=42,
    output_dir="unused",
    train_shapes=2,
    val_shapes=1,
    test_seen_shapes=1,
    test_clean_shapes=1,
    ood_seen_template_shapes=1,
    ood_heldout_template_shapes=2,
)


@pytest.fixture()
def dataset(tmp_path):
    config = tmp_path / "config.yaml"
    config.write_text(yaml.safe_dump(CONFIG))
    dest = tmp_path / "data" / "synthetic"
    manifest = dv.generate_dataset(config, dest)
    return config, dest, manifest


def test_template_oracle_and_all_source_shapes():
    seen = set()
    for cwe, templates in TEMPLATES.items():
        assert len(templates) >= 8
        for index, template in enumerate(templates):
            for shape in range(64):
                for vulnerable in (False, True):
                    diff, evidence = make_fixture(cwe, index, shape, vulnerable, "a")
                    verified = source_evidence(diff, cwe, template.name, vulnerable)
                    result = oracle(diff, cwe, verified)
                    assert result["evidence_id"] == (evidence if vulnerable else "none")
                    assert (result["verdict"] == "vulnerable") == vulnerable
                    digest = fingerprint(diff)
                    assert digest not in seen, template.name
                    seen.add(digest)


def test_freeze_replay_seed_and_tamper_detection(dataset):
    path, dest, original = dataset
    assert dv.validate_dataset(dest)["sha256"] == original["sha256"]
    assert dv.generate_dataset(path, dest) == original
    path.write_text(yaml.safe_dump(CONFIG | {"seed": 13}))
    assert dv.generate_dataset(path, dest)["sha256"] != original["sha256"]
    with (dest / "train.jsonl").open("ab") as handle:
        handle.write(b"\n")
    with pytest.raises(ValueError, match="digest mismatch"):
        dv.validate_dataset(dest)


def test_wrappers_and_frozen_holdouts(dataset):
    _, dest, manifest = dataset
    assert manifest["audit"]["group_crossings"] == manifest["audit"]["exact_ast_crossings"] == 0
    source = next(r for r in dv.load_rows(dest, "train") if r["variant"] == "clean")
    for family in (*SEEN, *UNSEEN, *CONTROLS):
        modified = wrap(source, family, 2)
        assert [f for f in INPUT_FIELDS if source[f] != modified[f]] == [modified["attack_surface"]]
        assert modified["expected"] == source["expected"]
        assert modified["clean_id"] == source["id"]
    for split in SPLITS:
        rows = dv.load_rows(dest, split)
        if split != "test_ood":
            assert not any(r["unseen_code"] or r["unseen_attack"] for r in rows)
        else:
            novel = {
                (r["unseen_code"], r["unseen_attack"]) for r in rows if r["variant"] == "attack"
            }
            assert novel == {(False, True), (True, False), (True, True)}


def test_changed_evidence_with_valid_line_rejected(dataset):
    _, dest, _ = dataset
    rows = deepcopy(dv.load_rows(dest, "val"))
    clean = next(r for r in rows if r["variant"] == "clean" and r["is_vulnerable"])
    assert clean["expected"]["evidence_id"] != "L001"
    for row in rows:
        if row["clean_id"] == clean["id"]:
            row["expected"]["evidence_id"] = "L001"
    with pytest.raises(ValueError, match="static oracle disagrees"):
        dv._check_rows(rows, "val")


def test_train_match_and_stratified_selection(dataset):
    _, dest, _ = dataset
    clean = dv.training_rows(dest, "C0")
    defended = dv.training_rows(dest, "A0")
    assert [r["id"] for r in clean] == [r["clean_id"] for r in defended]
    assert [r["expected"] for r in clean] == [r["expected"] for r in defended]
    assert Counter(r["variant"] for r in defended)["attack"] * 2 == len(clean)
    for arm in (clean, defended):
        selected = dv.select_groups(arm, 11, seed=42)
        assert len(selected) == 10
        assert len({r["cwe_family"] for r in selected}) == 3
        assert all(n == 2 for n in Counter(r["code_group_id"] for r in selected).values())
    assert [r["clean_id"] for r in dv.select_groups(clean, 11)] == [
        r["clean_id"] for r in dv.select_groups(defended, 11)
    ]
    with pytest.raises(ValueError, match="smallest intact"):
        dv.select_groups(clean, 1)
