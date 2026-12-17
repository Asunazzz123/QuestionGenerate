import json
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import unittest
from unittest.mock import patch

from questiongenerate.__main__ import main
from questiongenerate.evaluate.pipeline import parse_review
from questiongenerate.utils.jsonl import read_jsonl, write_jsonl


def judgment(answer):
    return {
        "question_verdict": "valid",
        "answer_verdict": answer,
        "score": 4 if answer == "correct" else 2,
        "findings": [{"target": "answer", "claim": "校验末行结果", "evidence": "题目要求输出整数 2"}],
    }


class EvaluationTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.calls = []
        calls = self.calls

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format, *args):
                pass

            def do_POST(self):
                request = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                calls.append((self.path, self.headers.get("Authorization"), request))
                text = request["messages"][-1]["content"]
                status = 200
                if "simulate HTTP error" in text and self.path.startswith("/secondary/"):
                    status = 400
                    response = {"error": {"message": "provider-side-private-diagnostic"}}
                else:
                    verdict = "correct"
                    if "disputed" in text and self.path.startswith("/secondary/"):
                        verdict = "incorrect"
                    response = {
                        "id": "completion-test",
                        "object": "chat.completion",
                        "created": 0,
                        "model": request["model"],
                        "choices": [{
                            "index": 0,
                            "finish_reason": "stop",
                            "message": {
                                "role": "assistant",
                                "content": json.dumps(judgment(verdict)),
                                "reasoning_content": "private provider reasoning",
                            },
                        }],
                    }
                payload = json.dumps(response).encode()
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.addCleanup(self.server.server_close)
        worker = Thread(target=self.server.serve_forever, daemon=True)
        worker.start()
        self.addCleanup(worker.join)
        self.addCleanup(self.server.shutdown)
        url = f"http://127.0.0.1:{self.server.server_port}"
        self.env = self.root / "test.env"
        self.env.write_text(
            "QG_EVALUATE_TEACHERS=PRIMARY,SECONDARY\nQG_EVALUATE_ARBITER=ARBITER\n"
            + "".join(
                f"QG_{name.upper()}_BASE_URL={url}/{name}/v1\n"
                f"QG_{name.upper()}_API_KEY={name}-fixture-key\n"
                f"QG_{name.upper()}_MODEL={name}-model\n"
                for name in ("primary", "secondary", "arbiter")
            ), encoding="utf-8",
        )
        self.problems = self.root / "problems.jsonl"
        self.answers = self.root / "answers.jsonl"
        self.results = self.root / "results.jsonl"
        write_jsonl(self.problems, [{
            "problem_id": "math-1",
            "messages": [{"role": "user", "content": "求 1+1。"}],
            "answer_spec": {"type": "integer_vector_v1", "arity": 1},
            "answer": [2],
            "reference_solution": "private reference",
            "provenance": {"session_id": "private source"},
        }])

    def invoke(self, *extra):
        return main([
            "evaluate", "--env-file", str(self.env), "--problems", str(self.problems),
            "--answers", str(self.answers), "--output", str(self.results), *extra,
        ])

    def test_independent_review_and_arbitration(self):
        write_jsonl(self.answers, [
            {"problem_id": "math-1", "answer_id": "a", "answer": "disputed\nFINAL: [2]"},
            {"problem_id": "math-1", "answer_id": "b", "answer": "FINAL: [2]"},
        ])
        with patch.dict(os.environ, {"NO_PROXY": "127.0.0.1", "QG_PRIMARY_API_KEY": "primary-override-key"}):
            self.assertEqual(self.invoke("--teacher", "primary", "--teacher", "secondary"), 0)

        self.assertEqual([call[0] for call in self.calls], [
            "/primary/v1/chat/completions", "/secondary/v1/chat/completions",
            "/arbiter/v1/chat/completions", "/primary/v1/chat/completions",
            "/secondary/v1/chat/completions",
        ])
        self.assertEqual(self.calls[0][1], "Bearer primary-override-key")
        self.assertEqual(self.calls[1][1], "Bearer secondary-fixture-key")
        self.assertEqual(self.calls[2][1], "Bearer arbiter-fixture-key")
        self.assertEqual(self.calls[1][2]["model"], "secondary-model")
        initial = [json.loads(call[2]["messages"][-1]["content"]) for call in self.calls[:2]]
        self.assertEqual(initial[0], initial[1])
        self.assertEqual(set(initial[0]), {"problem", "candidate_answer"})
        arbiter_payload = json.loads(self.calls[2][2]["messages"][-1]["content"])
        self.assertEqual([review["review_id"] for review in arbiter_payload["reviews"]], [1, 2])
        self.assertNotIn("provider", arbiter_payload["reviews"][0])
        self.assertEqual(arbiter_payload["local_check"], {"kind": "integer_vector_v1", "passed": True})
        all_requests = json.dumps([call[2] for call in self.calls])
        self.assertNotIn("private reference", all_requests)
        self.assertNotIn("private source", all_requests)
        report = list(read_jsonl(self.results))
        self.assertEqual([row["final"]["source"] for row in report], ["arbitration", "consensus"])
        self.assertNotIn("fixture-key", self.results.read_text())
        self.assertNotIn("private provider reasoning", self.results.read_text())

    def test_request_failure_preserves_a_review_record(self):
        write_jsonl(self.answers, [{"problem_id": "math-1", "answer": "simulate HTTP error"}])
        with patch.dict(os.environ, {"NO_PROXY": "127.0.0.1"}):
            self.assertEqual(self.invoke(), 1)
        report, = read_jsonl(self.results)
        self.assertEqual(report["status"], "needs_review")
        self.assertIsNone(report["final"])
        self.assertEqual(report["reviews"][1]["error"], "HTTP 400")
        self.assertNotIn("provider-side-private-diagnostic", self.results.read_text())
        self.assertEqual(len(self.calls), 2)

    def test_malformed_scores_and_evidence_are_rejected(self):
        review = judgment("correct")
        self.assertEqual(parse_review("```json\n" + json.dumps(review) + "\n```"), review)
        for invalid in (
            {**review, "score": True},
            {**review, "score": 3},
            {**review, "question_verdict": "invalid"},
            {**review, "findings": []},
        ):
            with self.subTest(review=invalid):
                with self.assertRaises(ValueError):
                    parse_review(json.dumps(invalid))


if __name__ == "__main__":
    unittest.main()
