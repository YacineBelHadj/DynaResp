"""Portable agent instructions shipped with DynaResp."""

from __future__ import annotations

from importlib.resources import files
from pathlib import Path

__all__ = ["available_skills", "install_skills", "read_skill"]


def available_skills() -> tuple[str, ...]:
    """List the bundled Agent Skills by folder name."""
    return tuple(
        sorted(
            item.name
            for item in files(__package__).iterdir()
            if item.is_dir() and item.joinpath("SKILL.md").is_file()
        )
    )


def read_skill(name: str) -> str:
    """Read one bundled SKILL.md, including its discovery metadata."""
    if name not in available_skills():
        raise ValueError(f"Unknown DynaResp skill: {name}")
    return files(__package__).joinpath(name, "SKILL.md").read_text(encoding="utf-8")


def install_skills(destination: str | Path) -> tuple[Path, ...]:
    """Copy the skills into an agent's chosen discovery directory.

    Identical installations are reusable. An existing modified SKILL.md is
    never overwritten; conflicts are checked before any skills are written.
    Installing the Python package alone does not configure any agent.
    """
    root = Path(destination).expanduser()
    planned = [
        (root / name / "SKILL.md", read_skill(name)) for name in available_skills()
    ]
    for path, content in planned:
        if path.parent.exists() and not path.parent.is_dir():
            raise FileExistsError(f"Skill directory is occupied: {path.parent}")
        if path.exists() and (
            not path.is_file() or path.read_text(encoding="utf-8") != content
        ):
            raise FileExistsError(
                f"Existing skill differs; choose another directory: {path}"
            )
    for path, content in planned:
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            path.write_text(content, encoding="utf-8")
    return tuple(path for path, _ in planned)
