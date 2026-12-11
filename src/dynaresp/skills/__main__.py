"""List, read, or install the bundled agent skills."""

from __future__ import annotations

import argparse
from collections.abc import Sequence

from . import available_skills, install_skills, read_skill


def main(argv: Sequence[str] | None = None) -> None:
    """Run the skill CLI without modifying an agent unless install is selected."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("list", help="List bundled skills")
    show = commands.add_parser("show", help="Print a skill's instructions")
    show.add_argument("name", choices=available_skills())
    install = commands.add_parser("install", help="Copy skills to a chosen directory")
    install.add_argument(
        "destination", help="Agent skill directory, e.g. .agents/skills"
    )
    args = parser.parse_args(argv)
    if args.command == "list":
        print("\n".join(available_skills()))
    elif args.command == "show":
        print(read_skill(args.name), end="")
    else:
        try:
            paths = install_skills(args.destination)
        except OSError as error:
            parser.exit(1, f"{error}\n")
        for path in paths:
            print(path)


if __name__ == "__main__":
    main()
