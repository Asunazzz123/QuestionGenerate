"""Deterministic grader for the v1 integer-vector answer contract."""

import json
import re


def grade(problem: dict, completion: str) -> bool:
    """Grade the one FINAL line in a completion, leaving reasoning unscored."""
    lines = completion.strip().splitlines()
    if not lines or len(lines[-1]) > 1024:
        return False
    final_lines = [line for line in lines if re.match(r"^\s*FINAL\s*:", line)]
    if len(final_lines) != 1 or final_lines[0] != lines[-1]:
        return False
    payload = final_lines[0].split(":", 1)[1].strip()
    if not re.fullmatch(r"\[\s*(?:-?[0-9]+\s*(?:,\s*-?[0-9]+\s*)*)?\]", payload):
        return False
    specification = problem["answer_spec"]
    if specification["type"] != "integer_vector_v1":
        raise ValueError(f"unsupported answer contract: {specification['type']}")
    try:
        answer = json.loads(payload)
    except ValueError:
        return False
    return len(answer) == specification["arity"] and answer == problem["answer"]
