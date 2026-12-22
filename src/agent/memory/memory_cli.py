"""
Command-line control of the agent's long-term memory.

Lets the user see what the agent remembers and delete facts, which
matters because the memory holds information about their computer.

Usage:
    python -m agent.memory.memory_cli list
    python -m agent.memory.memory_cli forget NUMBER
"""

import argparse

from agent.memory.memory_store import MemoryStoreError, forget_fact, load_facts


def _build_parser() -> argparse.ArgumentParser:
    """
    Builds the argument parser of the memory command.

    Returns:
        The parser with the list and forget sub-commands.
    """
    parser = argparse.ArgumentParser(
        prog="python -m agent.memory.memory_cli",
        description="See and delete what the agent remembers.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="show the remembered facts")
    forget = commands.add_parser("forget", help="delete one fact by its number")
    forget.add_argument("number", type=int, help="the number shown by list")
    return parser


def main(argv: list[str] | None = None) -> int:
    """
    Runs the memory command.

    Args:
        argv: The command-line arguments. None means sys.argv.

    Returns:
        The exit code: 0 on success, 1 if the fact does not exist or
        the memory cannot be saved.
    """
    args = _build_parser().parse_args(argv)

    if args.command == "list":
        facts = load_facts()
        if not facts:
            print("The agent remembers nothing yet.")
        for number, fact in enumerate(facts, start=1):
            print(f"{number}. {fact}")
        return 0

    try:
        removed = forget_fact(args.number)
    except (IndexError, MemoryStoreError) as error:
        print(error)
        return 1
    print(f"Forgot: {removed}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
