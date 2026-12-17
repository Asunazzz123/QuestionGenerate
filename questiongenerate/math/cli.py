"""CLI commands for math generation and audit."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from ..utils.jsonl import read_jsonl, write_jsonl
from .build import DEFAULT_SEEDS, generate, public_prompt


def generate_command(args):
    output = args.output
    if output.exists():
        raise FileExistsError(f"output already exists: {output}")
    problems = generate(args.source, args.seeds, args.per_family, args.seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".qg-", dir=output.parent) as temporary:
        staging = Path(temporary) / "dataset"
        staging.mkdir(mode=0o700)
        write_jsonl(staging / "problems.jsonl", problems)
        write_jsonl(staging / "prompts.jsonl", map(public_prompt, problems))
        if output.exists():
            raise FileExistsError(f"output already exists: {output}")
        staging.rename(output)
    print(f"Generated {len(problems)} math problems in {output}")
    return 0


def audit_command(args):
    from .audit import audit

    report = audit(list(read_jsonl(args.problems)))
    payload = json.dumps(report, ensure_ascii=False, indent=2, sort_keys=True) + "\n"
    if args.report:
        with args.report.open("x", encoding="utf-8") as handle:
            handle.write(payload)
    print(payload, end="")
    return int(report["status"] != "pass")


def add_commands(subcommands):
    build = subcommands.add_parser("generate", help="generate a new math dataset from RouterData seeds")
    build.add_argument("--source", type=Path, required=True, help="RouterData candidates.jsonl")
    build.add_argument("--seeds", type=Path, default=DEFAULT_SEEDS)
    build.add_argument("--output", type=Path, required=True, help="new dataset directory")
    build.add_argument("--per-family", type=int, default=8)
    build.add_argument("--seed", type=int, default=42)
    build.set_defaults(command=generate_command)

    audit = subcommands.add_parser("audit", help="verify a generated math dataset")
    audit.add_argument("--problems", type=Path, required=True)
    audit.add_argument("--report", type=Path, help="new JSON audit report")
    audit.set_defaults(command=audit_command)
