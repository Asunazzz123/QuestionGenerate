"""Read input JSONL and coordinate teacher evaluation."""

from collections import Counter
from contextlib import ExitStack
from pathlib import Path

from ..utils.env import DEFAULT_ENV_FILE
from ..utils.jsonl import read_jsonl, write_jsonl


def load_cases(problems_path, answers_path):
    from ..math.verify import grade
    from .pipeline import Case

    problems = {}
    for problem in read_jsonl(problems_path):
        problem_id = problem["problem_id"]
        if not isinstance(problem_id, str) or not problem_id.strip():
            raise ValueError("each problem needs a non-empty problem_id")
        if problem_id in problems:
            raise ValueError(f"duplicate problem_id: {problem_id}")
        messages = problem.get("messages")
        if messages is None:
            messages = [{"role": "user", "content": problem.get("prompt")}]
        if not isinstance(messages, list) or not messages or any(
            not isinstance(message, dict) or any(
                not isinstance(message.get(key), str) or not message[key].strip()
                for key in ("role", "content")
            ) for message in messages
        ):
            raise ValueError(f"problem {problem_id} needs text messages or a prompt")
        visible = [{key: message[key] for key in ("role", "content")} for message in messages]
        problems[problem_id] = (visible, problem)

    cases, keys = [], set()
    for number, row in enumerate(read_jsonl(answers_path), 1):
        problem_id, answer = row["problem_id"], row["answer"]
        answer_id = row.get("answer_id", str(number))
        if not isinstance(problem_id, str) or not problem_id.strip():
            raise ValueError(f"answer record {number} needs a non-empty problem_id")
        if not isinstance(answer, str) or not answer.strip():
            raise ValueError(f"answer record {number} needs non-empty answer text")
        if not isinstance(answer_id, str) or not answer_id.strip():
            raise ValueError(f"answer record {number} needs a non-empty answer_id")
        if problem_id not in problems:
            raise ValueError(f"answer record {number} references an unknown problem")
        key = (problem_id, answer_id)
        if key in keys:
            raise ValueError(f"duplicate answer_id for problem {problem_id}: {answer_id}")
        keys.add(key)

        messages, problem = problems[problem_id]
        local = None
        if problem.get("answer_spec", {}).get("type") == "integer_vector_v1" and "answer" in problem:
            local = {"kind": "integer_vector_v1", "passed": grade(problem, answer)}
        cases.append(Case(problem_id, answer_id, messages, answer, local))
    if not cases:
        raise ValueError("answers file does not contain any cases")
    return cases


def evaluate_command(args):
    from ..utils.env import load_env, load_profile, profile_name
    from ..utils.openai_client import OpenAIChatClient
    from .pipeline import evaluate_case

    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    settings = load_env(args.env_file)
    configured = settings.get("QG_EVALUATE_TEACHERS") or ""
    names = args.teacher or [part.strip() for part in configured.split(",") if part.strip()]
    if not names:
        raise ValueError("select a teacher with --teacher or QG_EVALUATE_TEACHERS")
    profiles = [load_profile(settings, name) for name in names]
    unique = {profile.name for profile in profiles}
    if len(unique) != len(profiles):
        raise ValueError("teacher profiles must be distinct")
    arbiter_name = args.arbiter or settings.get("QG_EVALUATE_ARBITER") or ""
    arbiter_profile = None
    if arbiter_name.strip():
        if profile_name(arbiter_name) in unique:
            raise ValueError("arbiter must use a profile outside the first-round panel")
        arbiter_profile = load_profile(settings, arbiter_name)

    cases = load_cases(args.problems, args.answers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with ExitStack() as stack:
        teachers = []
        for profile in profiles:
            teacher = OpenAIChatClient(profile)
            stack.callback(teacher.close)
            teachers.append(teacher)
        arbiter = OpenAIChatClient(arbiter_profile) if arbiter_profile else None
        if arbiter:
            stack.callback(arbiter.close)

        def results():
            for case in cases:
                result = evaluate_case(case, teachers, arbiter)
                counts[result["status"]] += 1
                counts["errors"] += sum("error" in review for review in result["reviews"])
                counts["errors"] += "error" in (result["arbitration"] or {})
                yield result

        write_jsonl(args.output, results(), mode="x")
    print(f"Evaluated {counts['evaluated']}/{len(cases)} answers, "
          f"{counts['needs_review']} need review, {counts['errors']} request or format errors. "
          f"Report: {args.output}")
    return int(counts["errors"] > 0)


def add_command(subcommands):
    evaluate = subcommands.add_parser("evaluate", help="score candidate answers with named teachers")
    evaluate.add_argument("--problems", type=Path, required=True, help="problem records in JSONL")
    evaluate.add_argument("--answers", type=Path, required=True, help="candidate answer records in JSONL")
    evaluate.add_argument("--output", type=Path, required=True, help="new evaluation report in JSONL")
    evaluate.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE, help="dotenv file")
    evaluate.add_argument("--teacher", action="append", help="teacher profile name, repeat for a panel")
    evaluate.add_argument("--arbiter", help="optional profile for disputed judgments")
    evaluate.set_defaults(command=evaluate_command)

    trace = subcommands.add_parser("evaluate-trace", help="review a structured proof trace in layers")
    trace.add_argument("--traces", type=Path, required=True, help="one structured trace per JSONL line")
    trace.add_argument("--output", type=Path, required=True, help="new evaluation report in JSONL")
    trace.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE, help="dotenv file")
    trace.add_argument("--teacher", required=True, help="OpenAI-compatible judge profile")
    trace.add_argument("--max-context-chars", type=int, default=24_000, help="character budget per review")
    trace.set_defaults(command=evaluate_traces_command)


def evaluate_traces_command(args):
    from ..utils.env import load_env, load_profile
    from ..utils.openai_client import OpenAIChatClient
    from .trace import parse_trace
    from .trace_review import evaluate_trace

    if args.output.exists():
        raise FileExistsError(f"output already exists: {args.output}")
    if args.max_context_chars <= 0:
        raise ValueError("max context chars must be positive")
    traces = [parse_trace(record) for record in read_jsonl(args.traces)]
    if not traces or len({trace.trace_id for trace in traces}) != len(traces):
        raise ValueError("traces file must contain unique trace IDs")

    profile = load_profile(load_env(args.env_file), args.teacher)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = Counter()
    with ExitStack() as stack:
        client = OpenAIChatClient(profile)
        stack.callback(client.close)

        def results():
            for trace in traces:
                result = evaluate_trace(trace, client, args.max_context_chars)
                counts[result["proof"]["status"]] += 1
                counts["errors"] += result["errors"]
                yield result

        write_jsonl(args.output, results(), mode="x")
    print(f"Reviewed {len(traces)} traces: {counts['pass']} passed, {counts['fail']} failed, "
          f"{counts['needs_review']} need review, {counts['errors']} request or format errors. "
          f"Report: {args.output}")
    return int(counts["errors"] > 0)
