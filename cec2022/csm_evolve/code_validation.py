from __future__ import annotations

import ast
import re
from dataclasses import dataclass


ALLOWED_IMPORTS = {"numpy", "math", "random"}
BLOCKED_CALLS = {"eval", "exec", "open", "input", "compile", "__import__"}
BLOCKED_NAMES = {"globals", "locals", "vars", "breakpoint"}
BLOCKED_ATTRIBUTES = {"__dict__", "__class__", "__globals__", "__subclasses__", "__builtins__"}


@dataclass
class CandidateSource:
    name: str
    code: str


def parse_candidate_response(response: str, fallback_name: str) -> CandidateSource:
    name_match = re.search(r"^Algorithm\s+name\s*:\s*(.+)$", response, re.IGNORECASE | re.MULTILINE)
    blocks = re.findall(r"```(?:python)?\s*(.*?)```", response, re.IGNORECASE | re.DOTALL)
    code = blocks[-1].strip() if blocks else response.strip()
    return CandidateSource(
        name=sanitize_name(name_match.group(1) if name_match else fallback_name),
        code=code,
    )


def sanitize_name(value: str) -> str:
    normalized = re.sub(r"[^a-zA-Z0-9]+", "_", value.strip().lower()).strip("_")
    return (normalized or "generated_optimizer")[:48]


def validate_candidate_code(code: str) -> tuple[bool, str]:
    if not isinstance(code, str) or not code.strip():
        return False, "candidate code is empty"
    try:
        tree = ast.parse(code)
        compile(tree, "<candidate>", "exec")
    except (SyntaxError, ValueError) as exc:
        return False, f"invalid Python syntax: {exc}"

    optimize_functions = [
        node for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name == "optimize"
    ]
    if len(optimize_functions) != 1:
        return False, "code must define exactly one top-level optimize(problem, seed) function"
    function = optimize_functions[0]
    if isinstance(function, ast.AsyncFunctionDef) or [arg.arg for arg in function.args.args[:2]] != ["problem", "seed"]:
        return False, "optimize must be a synchronous function whose first arguments are problem and seed"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name.split(".", 1)[0] not in ALLOWED_IMPORTS:
                    return False, f"import is not allowed: {alias.name}"
        elif isinstance(node, ast.ImportFrom):
            if not node.module or node.module.split(".", 1)[0] not in ALLOWED_IMPORTS:
                return False, f"import is not allowed: {node.module}"
        elif isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS | BLOCKED_NAMES:
                return False, f"call is not allowed: {node.func.id}"
        elif isinstance(node, ast.Name) and node.id in BLOCKED_NAMES:
            return False, f"name is not allowed: {node.id}"
        elif isinstance(node, ast.Attribute) and (
            node.attr in BLOCKED_ATTRIBUTES or node.attr.startswith("_")
        ):
            return False, f"private attribute access is not allowed: {node.attr}"

    return True, ""
