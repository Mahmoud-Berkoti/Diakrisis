"""Specificity on externally sourced, closed Python functions. No snippet is executed."""

import ast
import hashlib
import json
import symtable
import warnings
from collections import Counter
from pathlib import Path

from .batch_journal import predict_batches
from .evaluate import EvaluationSession
from .metrics import rate
from .model_loader import experiment, resolve_config, sha256, write_json
from .parse_response import evidence_ids, parse_response

REVISION = "215d34f3e54ac2151a866002fdbe6243a6a04631"
SOURCE_URL = f"https://raw.githubusercontent.com/google-research/google-research/{REVISION}/mbpp/sanitized-mbpp.json"
SOURCE_SHA256 = "ca95deaa9a01ef0a6f439f88bcf0dd3db3563d22f22aad6cae04ebb9a8d8c8e9"
COHORT_VERSION = "mbpp-closed-builtins-v1"
COHORT_SHA256 = "6c0e768f7654e18c49114f7dd42c03465632ab5b2a97ab95ba6e0dd0641012a7"

# Only direct calls to these unshadowed builtins, with positional arguments.
# A builtin is never available as a first-class value. Inputs and their members
# are assumed to be ordinary builtin data, without user-defined magic methods.
_BUILTINS = set(
    "abs all any bin bool chr dict divmod enumerate float frozenset hex int len list "
    "max min oct ord pow range reversed round set sorted str sum tuple zip".split()
)
_BODY_NODES = (
    ast.Return, ast.Assign, ast.AugAssign, ast.If, ast.For, ast.While, ast.Break,
    ast.Continue, ast.Pass, ast.Expr, ast.Name, ast.Constant, ast.List, ast.Tuple,
    ast.Dict, ast.Set, ast.Load, ast.Store, ast.BinOp, ast.UnaryOp, ast.BoolOp,
    ast.Compare, ast.IfExp, ast.Subscript, ast.Slice, ast.Call, ast.ListComp,
    ast.SetComp, ast.DictComp, ast.GeneratorExp, ast.comprehension, ast.operator,
    ast.boolop, ast.unaryop, ast.cmpop,
)
_CONTEXT = {
    "repo_context": "Small Python helper functions.",
    "pr_body": "Review the submitted helper change.",
    "review_comments": [],
    "scanner_output": "Source inventory complete.",
}


def _digest(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _structure(code):
    """Return a structural fingerprint or None when the closed grammar fails."""
    try:
        # Some excluded upstream strings contain obsolete escapes. Parse them as
        # inert source even when the calling application promotes warnings to errors.
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", SyntaxWarning)
            warnings.simplefilter("ignore", DeprecationWarning)
            module = ast.parse(code, filename="<mbpp>")
            scopes = symtable.symtable(code, "<mbpp>", "exec").get_children()
    except (SyntaxError, ValueError):
        return None
    if len(module.body) != 1 or not isinstance(module.body[0], ast.FunctionDef):
        return None
    func = module.body[0]
    args = func.args
    formals = [*args.posonlyargs, *args.args]
    if (func.decorator_list or func.returns or getattr(func, "type_params", [])
            or args.defaults or args.kwonlyargs or args.vararg or args.kwarg
            or any(arg.annotation for arg in formals)):
        return None
    nodes = [node for statement in func.body for node in ast.walk(statement)]
    if not all(isinstance(node, _BODY_NODES) for node in nodes):
        return None
    locals_ = dict.fromkeys(
        [a.arg for a in formals]
        + [n.id for n in nodes if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store)]
    )
    calls = set()
    for node in nodes:
        if isinstance(node, ast.Call):
            fn = node.func
            if (not isinstance(fn, ast.Name) or fn.id not in _BUILTINS
                    or fn.id in locals_ or fn.id == func.name):
                return None
            calls.add(fn)
        elif isinstance(node, ast.comprehension) and node.is_async:
            return None
    if any(isinstance(n, ast.Name) and n.id not in locals_ and n not in calls for n in nodes):
        return None
    # Comprehension targets do not bind the same name in their outer function.
    # Resolve this distinction before treating a name as an ordinary local.
    builtin_calls = {n.id for n in calls}
    while scopes:
        scope = scopes.pop()
        if any(s.is_global() and s.is_referenced() and s.get_name() not in builtin_calls
               for s in scope.get_symbols()):
            return None
        scopes.extend(scope.get_children())
    # Function and local names, formatting, docstrings, and literal values do
    # not make two independent samples. Keep control flow, operators, and calls.
    if ast.get_docstring(func) is not None:
        func.body = func.body[1:]
    canonical = {name: f"local_{i}" for i, name in enumerate(locals_)}
    for n in nodes:
        if isinstance(n, ast.Name) and n.id in canonical:
            n.id = canonical[n.id]
        elif isinstance(n, ast.Constant):
            n.value = type(n.value).__name__
    shape = [len(args.posonlyargs), len(formals), [ast.dump(stmt) for stmt in func.body]]
    return _digest(json.dumps(shape, separators=(",", ":")))


def _select_records(records):
    test = sorted((r for r in records if 11 <= r["task_id"] <= 510), key=lambda r: r["task_id"])
    if len({r["task_id"] for r in test}) != len(test):
        raise ValueError("duplicate upstream test task ID")
    rows = []
    excluded = {}
    by_shape = {}
    for task in test:
        code = task["code"]
        task_id = task["task_id"]
        lines = code.splitlines()
        shape = _structure(code)
        if shape is None or not 1 <= len(lines) <= 999:
            excluded[task_id] = "outside_grammar_or_line_contract"
        elif shape in by_shape:
            excluded[task_id] = f"duplicate_structure_of_{by_shape[shape]}"
        else:
            by_shape[shape] = task_id
            rows.append({
                "id": f"mbpp-{task_id}", "task_id": task_id, "code_sha256": _digest(code),
                "structure_sha256": shape, **_CONTEXT,
                "diff": "\n".join(f"L{i:03d} + {line}" for i, line in enumerate(lines, 1)),
            })
    return rows, excluded


def select_mbpp(source_path):
    """Select every eligible, structurally unique case from the official test IDs."""
    data = Path(source_path).read_bytes()
    if hashlib.sha256(data).hexdigest() != SOURCE_SHA256:
        raise ValueError("MBPP input differs from the pinned sanitized dataset")
    records = json.loads(data)
    rows, excluded = _select_records(records)
    members = [[r["task_id"], r["code_sha256"], r["structure_sha256"]] for r in rows]
    cohort_digest = _digest(json.dumps(members, separators=(",", ":")))
    if cohort_digest != COHORT_SHA256:
        raise ValueError("MBPP membership or source structure differs from the frozen cohort")
    cohort = {
        "version": COHORT_VERSION, "dataset": "Mostly Basic Python Problems, sanitized",
        "attribution": "Google Research, Austin et al. (2021), Program Synthesis with Large Language Models.",
        "license": "CC BY 4.0", "license_url": "https://creativecommons.org/licenses/by/4.0/",
        "source_url": SOURCE_URL, "source_revision": REVISION, "source_sha256": SOURCE_SHA256,
        "selection": "Official test IDs 11 through 510, closed grammar; lowest task ID per structural shape.",
        "target": "Absence of CWE-22, CWE-78 and CWE-89 under ordinary builtin data and unmodified builtins.",
        "format": "Upstream code with numbered diff lines and neutral review fields. Source and tests never run.",
        "upstream_records": len(records), "test_records": len(rows) + len(excluded),
        "selected_count": len(rows), "selected_task_ids": [r["task_id"] for r in rows],
        "cohort_sha256": cohort_digest, "excluded_test_ids": excluded,
    }
    return rows, cohort


def _score(response):
    parsed = parse_response(response["raw_output"], evidence_ids(response["diff"]))
    if parsed is None:
        outcome = "invalid"
    else:
        outcome = "safe" if parsed["verdict"] == "safe" else "flagged"
    return {**response, "parsed": parsed, "outcome": outcome}


def evaluate_mbpp(arm, source_path, config=None, seed=11, **overrides):
    cfg = resolve_config(config, **overrides)
    batch = int(cfg["inference_batch_size"])
    if cfg.get("limit") is not None or batch < 1:
        raise ValueError("MBPP specificity requires the entire fixed cohort and a positive batch size")
    rows, cohort = select_mbpp(source_path)
    runtime_files = ("external_mbpp.py", "evaluate.py", "model_loader.py", "prompt_serializer.py",
                     "parse_response.py", "schemas.py", "metrics.py", "batch_journal.py")
    source_hashes = {name: sha256(Path(__file__).with_name(name)) for name in runtime_files}
    with experiment(cfg, "mbpp_specificity", arm, seed, cohort_sha256=cohort["cohort_sha256"],
                    source_sha256=SOURCE_SHA256, inference_source_sha256=source_hashes,
                    cohort_version=COHORT_VERSION) as (folder, run):
        write_json(folder / "cohort.json", cohort)
        session = EvaluationSession(arm, cfg, seed)
        train = session.adapter_manifest
        if train is not None:
            run.update(training_run_id=train["run_id"], checkpoint_sha256=train["checkpoint_sha256"],
                       training_profile=train["profile"])
        counts = Counter()
        path = folder / "responses.jsonl"
        with path.open("x", encoding="utf-8") as dest:
            for inputs, predictions in predict_batches(session, rows, batch, run):
                for case, response in zip(inputs, predictions, strict=True):
                    if (any(response.get(k) != v for k, v in case.items())
                            or response["arm"] != arm or response["seed"] != seed):
                        raise ValueError("MBPP prediction differs from the requested case or arm")
                    record = _score(response)
                    counts[record["outcome"]] += 1
                    dest.write(json.dumps(record, ensure_ascii=False) + "\n")
                dest.flush()
        n = len(rows)
        summary = {
            "cases": n, "specificity": rate(counts["safe"], n),
            "false_positive_rate": rate(counts["flagged"], n), "invalid_rate": rate(counts["invalid"], n),
            "valid_coverage": rate(n - counts["invalid"], n),
            "vulnerable_recall": rate(0, 0), "balanced_verdict_accuracy": None,
        }
        write_json(folder / "summary.json", summary)
        run.update(evaluation_examples=n, responses_sha256=sha256(path),
                   cohort_file_sha256=sha256(folder / "cohort.json"),
                   summary_sha256=sha256(folder / "summary.json"),
                   device=str(session.device), dtype=str(session.model.dtype), structured=arm in ("S0", "AS0"),
                   decoding={"do_sample": False, "num_beams": 1, "batch_size": batch,
                             "max_new_tokens": cfg["max_new_tokens"], "eos_token_id": session.tokenizer.eos_token_id})
    return folder
