"""Command-line entry point for QuestionGenerate."""

import argparse

from .evaluate.cli import add_command as add_evaluate_command
from .math.cli import add_commands as add_math_commands


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    subcommands = parser.add_subparsers(required=True)
    add_math_commands(subcommands)
    add_evaluate_command(subcommands)
    args = parser.parse_args(argv)
    try:
        return args.command(args)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.exit(2, f"error: {exc}\n")


if __name__ == "__main__":
    raise SystemExit(main())
