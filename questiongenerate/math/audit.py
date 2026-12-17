"""Evaluate answer validity, grade contract regressions and split integrity."""

from collections import Counter, defaultdict
import json

from .build import problem_id
from .oracles import ORACLES
from .verify import grade

BENCHMARK = "qg-math-audit-v1"


def final_line(answer):
    return f"FINAL: {json.dumps(answer)}"


def wrong_answers(family, answer, parameters):
    """Model plausible mathematical errors, skipping accidental equalities."""
    if family == "fiber_multiplicity":
        wrong = [(parameters["n"], 1), answer[::-1]]
    elif family == "infinitesimal_base_change":
        wrong = [(parameters["m"] + parameters["s"], answer[1]), (answer[0], 3 - answer[1])]
    elif family == "wirtinger_distance":
        wrong = [(answer[0], -answer[1]), tuple(2 * value for value in answer)]
    elif family in {"exterior_derivative", "vector_field_bracket"}:
        wrong = [tuple(-value for value in answer), (answer[0], -answer[1])]
    elif family == "complex_pullback":
        wrong = [answer[2:] + answer[:2], answer[:3] + (-answer[3],)]
    elif family == "real_coframe_determinant":
        wrong = [(-answer[0],), (int(answer[0]**0.5),)]
    else:
        wrong = [(-answer[0],), (-2 * sum(parameters.values()),)]
    return sorted(set(wrong) - {answer})


def audit(problems):
    checks = defaultdict(lambda: {"passed": 0, "tested": 0})
    failures = []
    counts_by_family, counts_by_topic, counts_by_split = Counter(), Counter(), Counter()
    families_by_split, sessions_by_split = defaultdict(set), defaultdict(set)
    answers_by_family = defaultdict(set)
    ids, prompts = set(), set()

    def check(name, passed, item=None):
        checks[name]["tested"] += 1
        checks[name]["passed"] += bool(passed)
        if not passed:
            failures.append({"check": name, "problem_id": item})

    for problem in problems:
        item_id = problem["problem_id"]
        family = problem["family_id"]
        split = problem["split"]
        messages = problem["messages"]
        spec = problem["answer_spec"]
        params = problem["parameters"]
        answer = tuple(problem["answer"])
        statement = messages[0]["content"]
        session = problem["provenance"]["session_id"]
        counts_by_family[family] += 1
        counts_by_topic[problem["topic"]] += 1
        counts_by_split[split] += 1
        families_by_split[split].add(family)
        sessions_by_split[split].add(session)
        answers_by_family[family].add(answer)

        check("record_contract", (
            problem["schema_version"] == 1 and problem["domain"] == "math"
            and problem["language"] == "zh" and len(messages) == 1
            and messages[0]["role"] == "user" and bool(statement.strip())
            and spec == {"type": "integer_vector_v1", "arity": len(answer)}
            and bool(answer) and all(type(value) is int for value in answer)
            and item_id == problem_id(family, params)
            and problem["provenance"]["source"] == "RouterData"
            and bool(problem["provenance"]["event_id"]) and bool(session)
            and split in {"train", "holdout"}
        ), item_id)
        check("unique_problem_id", item_id not in ids, item_id)
        ids.add(item_id)
        check("unique_prompt", statement not in prompts, item_id)
        prompts.add(statement)

        expected = ORACLES[family](**params)
        check("independent_oracle", expected == answer, item_id)
        for completion in (
            final_line(expected),
            f"先给出推导。\n\n  FINAL : {json.dumps(expected, separators=(',', ':'))}\n",
        ):
            check("correct_completion_accepted", grade(problem, completion), item_id)

        for wrong in wrong_answers(family, expected, params):
            check("mathematical_mutation_rejected", not grade(problem, final_line(wrong)), item_id)
        for wrong in (
            final_line((expected[0] + 1,) + expected[1:]),
            final_line(expected + (0,)),
            final_line((str(expected[0]),) + expected[1:]),
            final_line((float(expected[0]),) + expected[1:]),
            final_line((True,) + expected[1:]),
            f"{final_line(expected)}\n{final_line(expected)}",
            f"{final_line(expected)}\n答案在上面",
            json.dumps(expected),
        ):
            check("grader_control_rejected", not grade(problem, wrong), item_id)

    check("nonempty_corpus", bool(ids))
    check("train_and_holdout_present", bool(families_by_split["train"] and families_by_split["holdout"]))
    check("family_split_disjoint", not (families_by_split["train"] & families_by_split["holdout"]))
    check("session_split_disjoint", not (sessions_by_split["train"] & sessions_by_split["holdout"]))

    return {
        "benchmark": BENCHMARK,
        "status": "fail" if failures else "pass",
        "items": len(problems),
        "family_count": len(counts_by_family),
        "source_sessions": len(set().union(*sessions_by_split.values())),
        "by_family": dict(counts_by_family),
        "by_topic": dict(counts_by_topic),
        "by_split": dict(counts_by_split),
        "holdout_families": sorted(families_by_split["holdout"]),
        "unique_answers_by_family": {
            family: len(answers) for family, answers in answers_by_family.items()
        },
        "checks": dict(checks),
        "failures": failures,
    }
