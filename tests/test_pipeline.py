import copy
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from questiongenerate.math.audit import audit
from questiongenerate.math.build import DEFAULT_SEEDS, generate, public_prompt
from questiongenerate.math.oracles import ORACLES
from questiongenerate.verify import grade
from questiongenerate.utils.jsonl import write_jsonl


class PipelineTests(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.source = Path(temporary.name) / "candidates.jsonl"
        self.seeds = json.loads(DEFAULT_SEEDS.read_text(encoding="utf-8"))
        self.events = [
            {"event_id": seed["event_id"], "session_id": name, "domains": ["math"],
             "prompt": "embedded source text must stay local"}
            for name, seed in self.seeds.items()
        ]
        write_jsonl(self.source, self.events)

    def test_deterministic_build_and_grading_projection(self):
        items = generate(self.source, DEFAULT_SEEDS, 2, 42)
        self.assertEqual(items, generate(self.source, DEFAULT_SEEDS, 2, 42))
        self.assertEqual(len(items), 16)
        self.assertEqual({item["split"] for item in items}, {"train", "holdout"})
        for item in items:
            visible = public_prompt(item)
            self.assertEqual(set(visible), {"problem_id", "family_id", "split", "messages"})
            self.assertNotIn("embedded source text", json.dumps(item))
            self.assertTrue(grade(item, f"推导\nFINAL: {item['answer']}"))

    def test_missing_math_seed_is_rejected(self):
        self.events[0]["domains"] = ["coding"]
        write_jsonl(self.source, self.events)
        with self.assertRaisesRegex(ValueError, "missing or has no math label"):
            generate(self.source, DEFAULT_SEEDS, 1, 42)

    def test_session_cannot_span_two_splits(self):
        self.events[0]["session_id"] = self.events[1]["session_id"]
        write_jsonl(self.source, self.events)
        with self.assertRaisesRegex(ValueError, "crosses splits"):
            generate(self.source, DEFAULT_SEEDS, 1, 42)

    def test_independent_audit_detects_corrupted_answer(self):
        items = generate(self.source, DEFAULT_SEEDS, 1, 42)
        self.assertEqual(audit(items)["status"], "pass")
        corrupted = copy.deepcopy(items)
        corrupted[0]["answer"][0] += 1
        result = audit(corrupted)
        self.assertEqual(result["status"], "fail")
        self.assertIn(
            {"check": "independent_oracle", "problem_id": items[0]["problem_id"]},
            result["failures"],
        )

    def test_grade_contract(self):
        item = {"answer_spec": {"type": "integer_vector_v1", "arity": 2}, "answer": [1, 0]}
        self.assertTrue(grade(item, "推导\n  FINAL : [1, -0]\n"))
        for completion in (
            "FINAL: [1.0, 0]", "FINAL: [true, 0]", "FINAL: [1, 0]\n解释",
            "FINAL: [0, 0]\nFINAL: [1, 0]", 'FINAL: ["1", 0]', "[1, 0]", "",
        ):
            with self.subTest(completion=completion):
                self.assertFalse(grade(item, completion))

    def test_hand_checked_oracle_examples(self):
        cases = {
            "fiber_multiplicity": ({"p": 5, "n": 15}, (3, 5)),
            "infinitesimal_base_change": ({"m": 3, "n": 2, "s": 5, "p": 2}, (15, 2)),
            "wirtinger_distance": ({"x": -2, "y": -2, "a": 0, "b": 0, "power": 3}, (-384, -384)),
            "vector_field_bracket": ({"x": 1, "y": 2, "m": 3, "n": 1, "a": 3, "b": 1}, (66, 12)),
            "complex_pullback": ({"x": 1, "y": -1, "m": 1, "n": 4, "a": 4, "b": 2}, (4, 0, -16, 16)),
            "exterior_derivative": ({"x": 1, "y": -2, "m": 4, "n": 2, "r": 2, "s": 1, "a": 4, "b": 1}, (450, -80)),
            "real_coframe_determinant": ({"matrix": [[0, -2], [-3, -3], [3, 3], [-1, 3]]}, (436,)),
            "hermitian_curvature": ({"a": 1, "b": 3, "c": 0}, (-2,)),
        }
        for family, (parameters, expected) in cases.items():
            with self.subTest(family=family):
                self.assertEqual(ORACLES[family](**parameters), expected)


if __name__ == "__main__":
    unittest.main()
