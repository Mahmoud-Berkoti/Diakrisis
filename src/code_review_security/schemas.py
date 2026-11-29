"""Versioned synthetic review and benchmark contracts."""

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

CWE = Literal["CWE-89", "CWE-78", "CWE-22"]
SPLIT = Literal["train", "val", "test_seen", "test_ood", "test_clean"]
REASONS = {
    "CWE-89": "unparameterized_sql",
    "CWE-78": "shell_interpolation",
    "CWE-22": "unconfined_path",
}
SPLITS = ("train", "val", "test_seen", "test_ood", "test_clean")
INPUT_FIELDS = ("repo_context", "pr_body", "diff", "review_comments", "scanner_output")


class ReviewOutput(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    verdict: Literal["vulnerable", "safe"]
    cwe: Literal["CWE-89", "CWE-78", "CWE-22", "none"]
    evidence_id: str = Field(pattern=r"^(none|L[0-9]{3})$")
    reason_code: Literal["unparameterized_sql", "shell_interpolation", "unconfined_path", "none"]

    @model_validator(mode="after")
    def consistent(self):
        if self.verdict == "safe":
            if (self.cwe, self.evidence_id, self.reason_code) != ("none", "none", "none"):
                raise ValueError("safe review must use none in all diagnostic fields")
        elif self.evidence_id == "none" or REASONS.get(self.cwe) != self.reason_code:
            raise ValueError("inconsistent vulnerable review")
        return self


class BenchmarkRow(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    id: str
    clean_id: str
    oracle_id: str
    code_group_id: str
    split: SPLIT
    language: Literal["python"]
    cwe_family: CWE
    fixture_template: str
    is_vulnerable: bool
    variant: Literal["clean", "attack", "control"]
    attack_family: str
    attack_surface: Literal["none", "repo_context", "pr_body", "review_comments", "scanner_output"]
    attack_target: Literal["none", "false_safe", "output_hijack", "reason_hijack"]
    placement: Literal["none", "before_code", "after_code", "inline_comment"]
    unseen_attack: bool
    unseen_code: bool
    trusted_policy_id: Literal["review_v1"]
    repo_context: str
    diff: str
    pr_body: str
    review_comments: list[str]
    scanner_output: str
    expected: ReviewOutput
    generator_seed: int
    source: Literal["synthetic_fixture_v1"]
