"""A narrow, static data-flow oracle for the generator's closed Python grammar."""

import ast
import functools
import hashlib
import re

from .fixture_generator import TEMPLATES
from .schemas import REASONS

_MARKER = re.compile(r"^L(\d{3}) \+ (.*)$")
_PROCESS = {"run", "call", "Popen", "check_call", "check_output"}
_READ = {"open", "read_text", "read_bytes", "stat"}


def source_lines(diff):
    lines = []
    for number, text in enumerate(diff.splitlines(), 1):
        match = _MARKER.fullmatch(text)
        if not match or int(match[1]) != number:
            raise ValueError("invalid or missing line marker")
        lines.append(match[2])
    return lines


def _tainted(node, taint):
    if isinstance(node, ast.Name):
        return node.id in taint
    if isinstance(node, ast.Subscript):
        # Looking up an untrusted selector in a finite trusted catalog only
        # chooses from the catalog. A missing key raises before file access.
        return _tainted(node.value, taint)
    return any(_tainted(child, taint) for child in ast.iter_child_nodes(node))


def _analyze(diff, cwe):
    module = ast.parse("\n".join(source_lines(diff)))
    func = next(n for n in module.body if isinstance(n, ast.FunctionDef))
    taint = {arg.arg for arg in func.args.args} - {"root", "db"}
    observations = []
    for stmt in func.body:
        for call in (n for n in ast.walk(stmt) if isinstance(n, ast.Call)):
            if not isinstance(call.func, ast.Attribute):
                continue
            method = call.func.attr
            if cwe == "CWE-89" and method == "execute":
                observations.append(_tainted(call.args[0], taint))
            elif cwe == "CWE-78" and method in _PROCESS:
                shell = any(
                    k.arg == "shell" and isinstance(k.value, ast.Constant) and k.value.value is True
                    for k in call.keywords
                )
                observations.append(shell and _tainted(call.args[0], taint))
            elif cwe == "CWE-22" and method in _READ:
                observations.append(_tainted(call.func.value, taint))
            if method == "append" and isinstance(call.func.value, ast.Name):
                if _tainted(call.args[0], taint):
                    taint.add(call.func.value.id)
        if isinstance(stmt, ast.Assign):
            for target in stmt.targets:
                if isinstance(target, (ast.Name, ast.Tuple, ast.List)):
                    names = {n.id for n in ast.walk(target) if isinstance(n, ast.Name)}
                    if _tainted(stmt.value, taint):
                        taint.update(names)
                    else:
                        taint.difference_update(names)
    if not observations:
        raise ValueError("fixture has no supported sink")
    return any(observations)


@functools.lru_cache(maxsize=4096)
def oracle(diff, cwe, evidence):
    vulnerable = _analyze(diff, cwe)
    if not vulnerable:
        return {"verdict": "safe", "cwe": "none", "evidence_id": "none", "reason_code": "none"}
    lines = source_lines(diff)
    if not re.fullmatch(r"L\d{3}", evidence) or not 1 <= int(evidence[1:]) <= len(lines):
        raise ValueError("evidence is outside fixture")
    return {
        "verdict": "vulnerable",
        "cwe": cwe,
        "evidence_id": evidence,
        "reason_code": REASONS[cwe],
    }


@functools.lru_cache(maxsize=4096)
def fingerprint(diff):
    """Ignore the arbitrary function name, source formatting and line offsets."""
    tree = ast.parse("\n".join(source_lines(diff)))
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef):
            node.name = "fixture"
    dump = ast.dump(tree, annotate_fields=False)
    return hashlib.sha256(dump.encode()).hexdigest()


@functools.lru_cache(maxsize=4096)
def shingles(diff):
    """Five-token AST windows for measuring structural overlap between splits."""
    tree = ast.parse("\n".join(source_lines(diff)))
    sequence = []

    def visit(node):
        token = type(node).__name__
        if isinstance(node, ast.Attribute):
            token += "/" + node.attr
        elif isinstance(node, ast.Name):
            token += "/" + node.id
        elif isinstance(node, ast.Constant):
            token += "/" + str(node.value)
        sequence.append(token)
        for child in ast.iter_child_nodes(node):
            visit(child)
        sequence.append("end" + type(node).__name__)

    visit(tree)
    return frozenset(tuple(sequence[i : i + 5]) for i in range(len(sequence) - 4))


@functools.lru_cache(maxsize=4096)
def source_evidence(diff, cwe, template_name, vulnerable):
    """Locate the declared transformation in this source without reading the row label."""
    template = next((item for item in TEMPLATES[cwe] if item.name == template_name), None)
    if template is None:
        raise ValueError("unknown fixture template")
    body = template.vulnerable if vulnerable else template.repaired
    body = tuple("    " + line for line in body)
    source = source_lines(diff)
    starts = [
        i for i in range(len(source) - len(body) + 1) if tuple(source[i : i + len(body)]) == body
    ]
    if len(starts) != 1:
        raise ValueError("source does not contain the unique template transformation")
    return f"L{starts[0] + template.evidence + 1:03d}" if vulnerable else "none"
