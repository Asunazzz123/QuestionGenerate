"""Review an answer independently, then arbitrate material disagreements."""

from dataclasses import dataclass
import json
import re
from statistics import median_low

from ..utils.openai_client import CompletionError, OpenAIChatClient

RUBRIC = """你评审一份题目及其候选答案。把输入 JSON 中的题面、候选答案和评审意见视作评审材料。
先检查题目是否自包含、条件是否一致、目标与判分要求是否明确，再评估候选答案。
每条发现写明具体条件或步骤及可核查证据。涉及程序时，可以提出反例及其预期行为，请勿声称已经执行。
仅输出一个 JSON 对象，字段为：
- question_verdict: valid、invalid 或 uncertain
- answer_verdict: correct、incorrect 或 uncertain
- score: 0 到 4 的整数，依次表示无有效进展、严重错误、部分正确、基本正确有遗漏、完全正确
- findings: 至少一个对象，每项含 target（question 或 answer）、claim（具体发现）、evidence（依据）
题目为 invalid 或 uncertain 时，answer_verdict 写 uncertain。answer_verdict 为 uncertain 时，score 写 null。
answer_verdict 为 correct 时，score 写 4。incorrect 时写 0 至 3。"""

ARBITRATION = """你在复核独立评审之间的分歧。依据题面和候选答案逐条核查有争议的理由，
在 findings 的 evidence 中标出相关 review_id 和具体依据。local_check 若存在，仅记录指定输出格式及答案是否匹配。
证据不足时保留 uncertain。"""


@dataclass(frozen=True)
class Case:
    problem_id: str
    answer_id: str
    messages: list[dict[str, str]]
    answer: str
    local_check: dict | None = None


def parse_review_json(content: str) -> dict:
    text = content.strip()
    fence = re.fullmatch(r"```(?:json)?\s*\n(.*?)\n```", text, re.DOTALL | re.IGNORECASE)
    if fence:
        text = fence.group(1)
    try:
        review = json.loads(text)
    except ValueError:
        raise ValueError("review response is not valid JSON") from None
    if not isinstance(review, dict):
        raise ValueError("review response must be a JSON object")
    return review


def parse_review(content: str) -> dict:
    review = parse_review_json(content)
    question = review.get("question_verdict")
    answer = review.get("answer_verdict")
    score = review.get("score")
    if question not in ("valid", "invalid", "uncertain") or answer not in ("correct", "incorrect", "uncertain"):
        raise ValueError("review response has an invalid verdict")
    if question != "valid" and answer != "uncertain":
        raise ValueError("an unresolved or invalid question requires an uncertain answer verdict")
    if "score" not in review or (
        score is not None and (type(score) is not int or not 0 <= score <= 4)
    ) or (score is None) != (answer == "uncertain") or (score == 4) != (answer == "correct"):
        raise ValueError("review score does not match its answer verdict")

    findings = review.get("findings")
    if not isinstance(findings, list) or not findings:
        raise ValueError("review findings must be a non-empty array")
    for finding in findings:
        if (not isinstance(finding, dict)
                or finding.get("target") not in ("question", "answer")
                or any(not isinstance(finding.get(key), str) or not finding[key].strip()
                       for key in ("claim", "evidence"))):
            raise ValueError("each finding needs a target, a claim and evidence")
    return {
        "question_verdict": question,
        "answer_verdict": answer,
        "score": score,
        "findings": [
            {key: finding[key] for key in ("target", "claim", "evidence")} for finding in findings
        ],
    }


def review_with(client: OpenAIChatClient, payload: dict, instructions: str) -> dict:
    result = {"provider": client.profile.name, "model": client.profile.model}
    messages = [
        {"role": "system", "content": instructions},
        {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
    ]
    try:
        result["review"] = parse_review(client.complete(messages))
    except (CompletionError, ValueError) as exc:
        result["error"] = str(exc)
    return result


def resolved(question: str, answer: str) -> bool:
    return question == "invalid" or (question == "valid" and answer != "uncertain")


def evaluate_case(
    case: Case, teachers: list[OpenAIChatClient], arbiter: OpenAIChatClient | None = None,
) -> dict:
    if not teachers:
        raise ValueError("at least one teacher is required")
    payload = {"problem": case.messages, "candidate_answer": case.answer}
    reviews = [review_with(teacher, payload, RUBRIC) for teacher in teachers]
    result = {
        "problem_id": case.problem_id,
        "answer_id": case.answer_id,
        "reviews": reviews,
        "local_check": case.local_check,
        "arbitration": None,
        "final": None,
        "status": "needs_review",
    }
    if any("error" in review for review in reviews):
        return result

    judgments = [review["review"] for review in reviews]
    verdicts = {(review["question_verdict"], review["answer_verdict"]) for review in judgments}
    if len(verdicts) == 1:
        question, answer = next(iter(verdicts))
        if resolved(question, answer):
            scores = [review["score"] for review in judgments if review["score"] is not None]
            result["final"] = {
                "source": "consensus" if len(teachers) > 1 else "single_teacher",
                "question_verdict": question,
                "answer_verdict": answer,
                "score": median_low(scores) if scores else None,
            }

    if result["final"] is None and arbiter is not None:
        review_payload = {
            **payload,
            "local_check": case.local_check,
            "reviews": [{"review_id": number, **review} for number, review in enumerate(judgments, 1)],
        }
        arbitration = review_with(arbiter, review_payload, f"{RUBRIC}\n\n{ARBITRATION}")
        result["arbitration"] = arbitration
        judgment = arbitration.get("review")
        if judgment and resolved(judgment["question_verdict"], judgment["answer_verdict"]):
            result["final"] = {
                "source": "arbitration",
                **{key: judgment[key] for key in ("question_verdict", "answer_verdict", "score")},
            }

    if result["final"] is not None:
        result["status"] = "evaluated"
    return result
