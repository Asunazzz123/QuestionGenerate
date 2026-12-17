import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from questiongenerate.__main__ import main
from questiongenerate.evaluate.trace import parse_trace
from questiongenerate.evaluate.trace_review import evaluate_trace
from questiongenerate.utils.jsonl import read_jsonl, write_jsonl


def record():
    return {
        "trace_id": "dual-numbers",
        "problem": "在 R=k[e]/(e²) 中证明 (e,0) 满足 x²−y²=0 而不满足 x−y=0。",
        "steps": [
            {"id": "ring", "claim": "e²=0", "reasoning": "取商环后 e² 的像为零。"},
            {"id": "square", "claim": "该点满足 x²−y²=0", "reasoning": "代入 e 与 0。",
             "depends_on": ["ring"]},
            {"id": "other_route", "claim": "e=0", "reasoning": "误把平方为零当成元素为零。"},
            {"id": "witness", "claim": "该点在前一个集合中，且不在后一个集合中。",
             "reasoning": "前一式成立，后一式的值为非零余类 e。", "depends_on": ["square"]},
        ],
        "conclusions": ["witness"],
    }


class Judge:
    profile = SimpleNamespace(name="SOTA", model="mock")

    def __init__(self, classify):
        self.calls = []
        self.classify = classify

    def complete(self, messages):
        view = json.loads(messages[1]["content"])
        self.calls.append(view)
        verdict = self.classify(view)
        return json.dumps({
            "verdict": verdict,
            "score": {"pass": 3, "fail": 0, "needs_context": None}[verdict],
            "reason": "mock review",
            "evidence": ["mock evidence"],
            "missing_context": ["original definition"] if verdict == "needs_context" else [],
        })

    def close(self):
        pass


class TraceTests(unittest.TestCase):
    def test_transition_failure_blocks_even_when_local_steps_pass(self):
        judge = Judge(lambda view: "fail" if view["layer"] == "transition" else "pass")
        report = evaluate_trace(parse_trace(record()), judge)
        self.assertEqual({row["verdict"] for row in report["steps"].values()}, {"pass"})
        self.assertEqual(report["proof"]["status"], "fail")
        self.assertEqual(report["proof"]["first_failed_step"], "square")
        self.assertEqual(report["proof"]["bottleneck_score"], 0)
        self.assertEqual(report["global"]["verdict"], "pass")

    def test_context_retry_includes_only_ancestors_and_keeps_failed_branch_separate(self):
        def classify(view):
            target = view.get("target", {}).get("id")
            if target == "other_route":
                return "fail"
            if target == "witness" and view["layer"] == "step" and "extended_dependencies" not in view:
                return "needs_context"
            return "pass"

        judge = Judge(classify)
        report = evaluate_trace(parse_trace(record()), judge)
        initial, expanded = [v for v in judge.calls if v["layer"] == "step" and v["target"]["id"] == "witness"]
        self.assertEqual([d["id"] for d in initial["direct_dependencies"]], ["square"])
        self.assertNotIn("reasoning", initial["direct_dependencies"][0])
        self.assertEqual([d["id"] for d in expanded["extended_dependencies"]], ["ring", "square"])
        self.assertEqual(report["steps"]["witness"]["initial_review"]["verdict"], "needs_context")
        self.assertEqual(report["proof"]["status"], "pass")
        self.assertEqual(report["whole_trace"]["status"], "fail")
        self.assertEqual([s["id"] for s in judge.calls[-1]["supporting_outline"]], ["ring", "square", "witness"])

    def test_scope_leak_requires_an_explicit_discharge(self):
        raw = record()
        raw["assumptions"] = {"H": "只在一个分支暂设 H。"}
        raw["steps"][0]["scope"] = ["H"]
        with self.assertRaisesRegex(ValueError, "outside its assumption scope"):
            parse_trace(raw)
        raw["steps"][1]["discharges"] = ["H"]
        trace = parse_trace(raw)
        self.assertEqual(trace.steps["square"].discharges, ["H"])
        raw["steps"][0]["depends_on"] = ["witness"]
        with self.assertRaisesRegex(ValueError, "forward dependency"):
            parse_trace(raw)

    def test_context_budget_marks_unresolved_without_sending_truncated_requests(self):
        judge = Judge(lambda _: "pass")
        report = evaluate_trace(parse_trace(record()), judge, max_context_chars=150)
        self.assertEqual(judge.calls, [])
        self.assertEqual(report["proof"]["status"], "needs_review")
        self.assertIsNone(report["proof"]["bottleneck_score"])

    def test_cli_writes_three_layer_report(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            inputs, output, env = root / "in.jsonl", root / "out.jsonl", root / ".env"
            write_jsonl(inputs, [record()])
            env.write_text("QG_TRACE_TEST_BASE_URL=http://127.0.0.1:1/v1\n"
                           "QG_TRACE_TEST_API_KEY=test\nQG_TRACE_TEST_MODEL=mock\n",
                           encoding="utf-8")
            judge = Judge(lambda view: "fail" if view["layer"] == "global" else "pass")
            with patch("questiongenerate.utils.openai_client.OpenAIChatClient", return_value=judge):
                code = main(["evaluate-trace", "--traces", str(inputs), "--output", str(output),
                             "--teacher", "TRACE_TEST", "--env-file", str(env)])
            self.assertEqual(code, 0)
            [report] = read_jsonl(output)
            self.assertEqual({call["layer"] for call in judge.calls}, {"step", "transition", "global"})
            self.assertEqual(report["proof"]["status"], "fail")
            self.assertIsNone(report["proof"]["first_failed_step"])


if __name__ == "__main__":
    unittest.main()
