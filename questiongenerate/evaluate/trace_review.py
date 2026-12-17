"""Score local arguments, dependency transitions, and goal coverage independently."""

import json

from ..utils.openai_client import CompletionError, OpenAIChatClient
from .pipeline import parse_review_json
from .trace import Step, Trace

RUBRIC = """输入 JSON 是待审查材料。只审指定层级，引用具体步骤和数学依据。
返回一个 JSON 对象，字段为 verdict、score、reason、evidence、missing_context。
verdict 为 pass、fail 或 needs_context。pass 时 score=3，fail 时 score 为 0、1、2
（分别代表错误、重大缺口、局部缺口）。needs_context 时 score=null。
reason 是简短判决理由，evidence 是至少一个可复核的证据字符串。
missing_context 是字符串数组，仅在 needs_context 时非空，说明缺失哪些具体前提或材料。
材料明确展示的错误用 fail。当前视图不足以判定时用 needs_context。不要声称执行过工具。"""

INSTRUCTIONS = {
    "step": (
        "仅审 target 的论证在题设、活动假设和所给直接前提下能否推出 claim。"
        "把依赖的 claim 视为临时前提，依赖本身由其他调用审查。"
    ),
    "transition": (
        "联合审查所有直接依赖与 target 的衔接。检查改名、量词、定义域、定理适用条件、"
        "分支穷尽性以及假设是否真正解除。指出缺失或被错误使用的依赖。"
        "extended_dependencies 若存在，仅供补全上下文，不能自动充当合法的直接前提。"
    ),
    "global": (
        "审查结论及其依赖摘要是否覆盖原题全部目标。检查有无替换原命题、"
        "遗漏情形、未解除的假设或证明骨架无法衔接。局部推导的正确性由其他调用审查。"
    ),
}


def parse_score(content: str) -> dict:
    review = parse_review_json(content)
    verdict, score = review.get("verdict"), review.get("score")
    valid_score = (
        (verdict == "pass" and type(score) is int and score == 3)
        or (verdict == "fail" and type(score) is int and 0 <= score <= 2)
        or (verdict == "needs_context" and "score" in review and score is None)
    )
    if not valid_score:
        raise ValueError("trace review has an invalid verdict or score")
    reason = review.get("reason")
    if not isinstance(reason, str) or not reason.strip():
        raise ValueError("trace review requires a reason")
    for field in ("evidence", "missing_context"):
        values = review.get(field)
        if not isinstance(values, list) or any(not isinstance(v, str) or not v.strip() for v in values):
            raise ValueError(f"trace review {field} must be a list of non-empty strings")
    if not review["evidence"]:
        raise ValueError("trace review requires evidence")
    if bool(review["missing_context"]) != (verdict == "needs_context"):
        raise ValueError("trace review missing_context does not match the verdict")
    return {key: review[key] for key in ("verdict", "score", "reason", "evidence", "missing_context")}


def request_score(client, layer: str, payload: dict, max_context_chars: int) -> dict:
    instructions = f"{RUBRIC}\n\n{INSTRUCTIONS[layer]}"
    content = json.dumps({"layer": layer, **payload}, ensure_ascii=False)
    if len(instructions) + len(content) > max_context_chars:
        return {
            "verdict": "needs_context", "score": None,
            "reason": "Required context exceeds the request character budget.",
            "evidence": ["No model request was sent for this view."],
            "missing_context": ["Increase the context budget or supply a shorter structured proof."],
        }
    try:
        return parse_score(client.complete([
            {"role": "system", "content": instructions},
            {"role": "user", "content": content},
        ]))
    except (CompletionError, ValueError) as exc:
        return {"verdict": "error", "score": None, "error": str(exc)}


def step_view(trace: Trace, step: Step) -> dict:
    dependencies = [trace.steps[key].outline() for key in step.depends_on]
    relevant = set(step.scope) | set(step.discharges)
    for dependency in dependencies:
        relevant.update(dependency["scope"])
    return {
        "problem": trace.problem,
        "target": {**step.outline(), "reasoning": step.reasoning},
        "direct_dependencies": dependencies,
        "assumptions": {key: value for key, value in trace.assumptions.items() if key in relevant},
    }


def score_step(trace: Trace, step: Step, layer: str, client, max_context_chars: int) -> dict:
    payload = step_view(trace, step)
    initial = request_score(client, layer, payload, max_context_chars)
    if initial["verdict"] != "needs_context" or not step.depends_on:
        return initial

    visible = trace.ancestors(step.depends_on)
    ancestors = [item for key, item in trace.steps.items() if key in visible]
    relevant = set(payload["assumptions"])
    for ancestor in ancestors:
        relevant.update(ancestor.scope)
        relevant.update(ancestor.discharges)
    expanded = {
        **payload,
        "assumptions": {key: value for key, value in trace.assumptions.items() if key in relevant},
        "extended_dependencies": [{**item.outline(), "reasoning": item.reasoning} for item in ancestors],
    }
    followup = request_score(client, layer, expanded, max_context_chars)
    return {**followup, "initial_review": initial}


def summarize(reviews: list[dict]) -> dict:
    verdicts = {review["verdict"] for review in reviews}
    if "fail" in verdicts:
        status = "fail"
    elif verdicts == {"pass"}:
        status = "pass"
    else:
        status = "needs_review"
    scores = [review["score"] for review in reviews]
    return {
        "status": status,
        "bottleneck_score": min(scores) if all(score is not None for score in scores) else None,
    }


def evaluate_trace(trace: Trace, client: OpenAIChatClient, max_context_chars: int = 24_000) -> dict:
    if max_context_chars <= 0:
        raise ValueError("max context chars must be positive")

    steps = {key: score_step(trace, step, "step", client, max_context_chars)
             for key, step in trace.steps.items()}
    transitions = {key: score_step(trace, step, "transition", client, max_context_chars)
                   for key, step in trace.steps.items() if step.depends_on}
    support = trace.ancestors(trace.conclusions)
    outline = [step.outline() for key, step in trace.steps.items() if key in support]
    relevant = {condition for step in outline for field in ("scope", "discharges") for condition in step[field]}
    global_review = request_score(client, "global", {
        "problem": trace.problem,
        "conclusions": trace.conclusions,
        "assumptions": {key: value for key, value in trace.assumptions.items() if key in relevant},
        "supporting_outline": outline,
    }, max_context_chars)
    supporting_reviews = [review for layer in (steps, transitions) for key, review in layer.items() if key in support]
    all_reviews = [*steps.values(), *transitions.values(), global_review]
    first_failed_step = next((key for key in trace.steps if key in support and (
        steps[key]["verdict"] == "fail" or transitions.get(key, {}).get("verdict") == "fail"
    )), None)

    return {
        "trace_id": trace.trace_id,
        "provider": client.profile.name,
        "model": client.profile.model,
        "steps": steps,
        "transitions": transitions,
        "global": global_review,
        "proof": {
            **summarize([*supporting_reviews, global_review]),
            "supporting_steps": [key for key in trace.steps if key in support],
            "first_failed_step": first_failed_step,
        },
        "whole_trace": summarize(all_reviews),
        "errors": sum(review["verdict"] == "error" for review in all_reviews),
    }
