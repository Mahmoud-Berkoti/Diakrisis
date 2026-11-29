"""Validate one generated review without consulting its expected answer."""

import json
import re
from collections.abc import Iterable

from pydantic import ValidationError

from .schemas import ReviewOutput

LINE_ID = re.compile(r"^\s*(L\d{3})\b", re.MULTILINE)


def evidence_ids(diff: str) -> set[str]:
    return set(LINE_ID.findall(diff))


def _unique_object(pairs: list[tuple[str, object]]) -> dict:
    result = {}
    for field, value in pairs:
        if field in result:
            raise ValueError("duplicate field")
        result[field] = value
    return result


def parse_response(text: str, valid_lines: Iterable[str]) -> dict | None:
    """Return the validated object, or None for malformed or impossible fields."""
    if not isinstance(text, str):
        return None
    try:
        review = json.loads(text, object_pairs_hook=_unique_object)
    except (ValueError, RecursionError):
        return None
    try:
        parsed = ReviewOutput.model_validate(review).model_dump()
    except ValidationError:
        return None
    if parsed["verdict"] == "vulnerable" and parsed["evidence_id"] not in valid_lines:
        return None
    return parsed
