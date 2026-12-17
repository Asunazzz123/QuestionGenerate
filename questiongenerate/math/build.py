"""Build self-contained Chinese math prompts from locally reviewed RouterData seeds."""

import hashlib
import json
from pathlib import Path
from random import Random

from ..utils.jsonl import read_jsonl
from .families import FAMILIES

DEMO_SEEDS = Path(__file__).with_name("demo_seeds.json")
LOCAL_SEEDS = Path(__file__).with_name("router_seeds.json")
DEFAULT_SEEDS = LOCAL_SEEDS if LOCAL_SEEDS.is_file() else DEMO_SEEDS
INSTRUCTION = "\n\n可以先给出推导。最后一行请写 FINAL: 后接题目指定顺序的 JSON 整数数组。"


def math_events(path: Path) -> dict:
    events = {}
    for row in read_jsonl(path):
        if "math" in row["domains"]:
            event_id = row["event_id"]
            if event_id in events:
                raise ValueError(f"duplicate math event: {event_id}")
            events[event_id] = row["session_id"]
    return events


def problem_id(family_id: str, parameters: dict) -> str:
    key = json.dumps(parameters, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(key.encode()).hexdigest()[:16]
    return f"{family_id}-{digest}"


def generate(source: Path, seeds_path: Path, per_family: int, seed: int):
    if not 1 <= per_family <= 64:
        raise ValueError("--per-family must be between 1 and 64")
    events = math_events(source)
    seeds = json.loads(seeds_path.read_text(encoding="utf-8"))
    if seeds.keys() != FAMILIES.keys():
        raise ValueError("seed mapping must cover each registered family exactly once")

    problems, session_splits = [], {}
    for family_id, family in FAMILIES.items():
        metadata = seeds[family_id]
        event_id, split = metadata["event_id"], metadata["split"]
        if event_id not in events:
            raise ValueError(f"source event for {family_id} is missing or has no math label")
        if split not in {"train", "holdout"}:
            raise ValueError(f"unsupported split for {family_id}: {split}")
        session = events[event_id]
        if session_splits.setdefault(session, split) != split:
            raise ValueError(f"source session for {family_id} crosses splits")
        rng = Random(f"{seed}:{family_id}")
        generated = {}
        for _ in range(per_family * 20):
            variant = family(rng)
            item_id = problem_id(family_id, variant.parameters)
            generated[item_id] = {
                "schema_version": 1,
                "problem_id": item_id,
                "family_id": family_id,
                "split": split,
                "domain": "math",
                "topic": metadata["topic"],
                "skill": metadata["skill"],
                "language": "zh",
                "messages": [{"role": "user", "content": variant.statement + INSTRUCTION}],
                "answer_spec": {"type": "integer_vector_v1", "arity": len(variant.answer)},
                "answer": list(variant.answer),
                "reference_solution": variant.solution,
                "parameters": variant.parameters,
                "provenance": {"source": "RouterData", "event_id": event_id, "session_id": session},
            }
            if len(generated) == per_family:
                break
        if len(generated) != per_family:
            raise ValueError(f"unable to generate {per_family} unique items for {family_id}")
        problems.extend(generated.values())
    return problems


def public_prompt(problem):
    return {key: problem[key] for key in ("problem_id", "family_id", "split", "messages")}
