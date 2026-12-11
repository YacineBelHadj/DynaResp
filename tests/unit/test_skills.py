from pathlib import Path

import pytest

from dynaresp.skills import available_skills, install_skills, read_skill
from dynaresp.skills.__main__ import main


def test_install_and_read_bundled_skills(tmp_path):
    names = available_skills()
    assert names
    installed = install_skills(tmp_path / "agent-skills")
    assert {path.parent.name for path in installed} == set(names)
    for path in installed:
        assert path.read_text(encoding="utf-8") == read_skill(path.parent.name)
    assert install_skills(tmp_path / "agent-skills") == installed


def test_modified_skill_is_preserved_before_any_other_skill_is_written(tmp_path):
    name = available_skills()[-1]
    modified = tmp_path / name / "SKILL.md"
    modified.parent.mkdir()
    modified.write_text("User instructions", encoding="utf-8")
    with pytest.raises(FileExistsError, match="Existing skill differs"):
        install_skills(tmp_path)
    assert modified.read_text(encoding="utf-8") == "User instructions"
    assert sorted(tmp_path.iterdir()) == [modified.parent]


@pytest.mark.parametrize("directory_conflict", [False, True])
def test_non_file_destinations_are_preserved(tmp_path, directory_conflict):
    occupied = tmp_path / available_skills()[0]
    if directory_conflict:
        occupied.mkdir()
        (occupied / "SKILL.md").mkdir()
    else:
        occupied.write_text("Existing file", encoding="utf-8")
    with pytest.raises(FileExistsError):
        install_skills(tmp_path)


@pytest.mark.parametrize("name", ["missing", "../__init__.py", ""])
def test_unknown_skill_is_rejected(name):
    with pytest.raises(ValueError, match="Unknown DynaResp skill"):
        read_skill(name)


def test_cli_lists_reads_and_installs(tmp_path, capsys):
    main(["list"])
    assert capsys.readouterr().out.splitlines() == list(available_skills())
    name = available_skills()[0]
    main(["show", name])
    assert capsys.readouterr().out == read_skill(name)
    main(["install", str(tmp_path)])
    paths = [Path(line) for line in capsys.readouterr().out.splitlines()]
    assert len(paths) == len(available_skills())
    assert all(path.is_file() for path in paths)
    paths[0].write_text("Edited", encoding="utf-8")
    with pytest.raises(SystemExit) as error:
        main(["install", str(tmp_path)])
    assert error.value.code == 1
    assert "Existing skill differs" in capsys.readouterr().err


def test_cli_rejects_unknown_skills(capsys):
    with pytest.raises(SystemExit) as error:
        main(["show", "missing"])
    assert error.value.code == 2
    assert "invalid choice" in capsys.readouterr().err
