import unittest
from pathlib import Path

from questiongenerate.evaluate.cli import load_cases
from questiongenerate.evaluate.trace import parse_trace
from questiongenerate.math.audit import audit
from questiongenerate.math.build import DEMO_SEEDS, generate
from questiongenerate.math.verify import grade
from questiongenerate.utils.jsonl import read_jsonl


EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


class PublicExamplesTests(unittest.TestCase):
    def test_examples_match_public_generation_and_review_inputs(self):
        problems_path = EXAMPLES / "problems.jsonl"
        traces_path = EXAMPLES / "step_rollouts.jsonl"
        problems = list(read_jsonl(problems_path))
        traces = list(read_jsonl(traces_path))
        self.assertEqual(len(problems), 4)
        self.assertEqual(len(traces), 4)
        self.assertEqual(audit(problems)["status"], "pass")
        generated = generate(EXAMPLES / "fixtures/candidates.jsonl", DEMO_SEEDS, 8, 42)
        self.assertEqual(len(load_cases(problems_path, traces_path)), 4)
        self.assertEqual(len({row["trace_id"] for row in traces}), 4)
        for problem, row in zip(problems, traces, strict=True):
            with self.subTest(problem_id=problem["problem_id"]):
                self.assertIn(problem, generated)
                self.assertEqual(row["problem_id"], problem["problem_id"])
                trace = parse_trace(row)
                self.assertEqual(trace.problem, problem["messages"][0]["content"])
                self.assertTrue(row["reasoning_content"].strip())
                self.assertTrue(grade(problem, row["answer"]))
                self.assertEqual(trace.ancestors(trace.conclusions), set(trace.steps))
                self.assertEqual(trace.steps[trace.conclusions[0]].claim, row["answer"].strip().splitlines()[-1])
