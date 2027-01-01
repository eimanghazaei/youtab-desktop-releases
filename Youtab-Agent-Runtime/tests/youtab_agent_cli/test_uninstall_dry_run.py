from pathlib import Path
from types import SimpleNamespace

import stat

import pytest

from youtab_agent_cli import uninstall


@pytest.mark.parametrize("mode", ["gui", "lite", "full"])
def test_uninstall_refuses_junction_before_cleanup(monkeypatch, tmp_path, mode):
    root = tmp_path / "youtab-agent-runtime"
    root.mkdir()
    original = Path.lstat

    def metadata(path):
        if path == root:
            return SimpleNamespace(st_mode=stat.S_IFDIR, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return original(path)

    monkeypatch.setattr(Path, "lstat", metadata)
    monkeypatch.setattr(uninstall, "get_youtab_home", lambda: tmp_path)
    monkeypatch.setattr(uninstall, "get_project_root", lambda: root)
    monkeypatch.setattr(uninstall, "_perform_uninstall", lambda **kw: pytest.fail("unexpected cleanup"))
    with pytest.raises(SystemExit, match="linked Runtime"):
        uninstall.main(["--mode", mode])
    assert root.is_dir()


def test_regular_install_is_not_a_junction(tmp_path):
    (tmp_path / "youtab-agent-runtime").mkdir()
    uninstall._require_unlinked_runtime(tmp_path)


def test_dry_run_prints_plan_without_mutating(monkeypatch, tmp_path, capsys):
    project_root = tmp_path / "youtab-agent-runtime"
    youtab_home = tmp_path / ".youtab-agent-runtime"
    project_root.mkdir()
    youtab_home.mkdir()
    (youtab_home / "config.yaml").write_text("model: {}\n", encoding="utf-8")

    called = False

    def _fail_if_called(**kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr(uninstall, "get_project_root", lambda: project_root)
    monkeypatch.setattr(uninstall, "get_youtab_home", lambda: youtab_home)
    monkeypatch.setattr(uninstall, "_is_default_youtab_home", lambda home: False)
    monkeypatch.setattr(uninstall, "_discover_named_profiles", lambda: [])
    monkeypatch.setattr(uninstall, "_perform_uninstall", _fail_if_called)

    uninstall.run_uninstall(SimpleNamespace(dry_run=True, yes=True, full=True))

    output = capsys.readouterr().out
    assert called is False
    assert "Dry run" in output
    assert str(project_root) in output
    assert str(youtab_home) in output
    assert project_root.exists()
    assert youtab_home.exists()


def test_build_uninstall_parser_accepts_dry_run():
    import argparse
    from youtab_agent_cli.subcommands.uninstall import build_uninstall_parser

    parser = argparse.ArgumentParser()
    subparsers = parser.add_subparsers(dest="command")
    build_uninstall_parser(subparsers, cmd_uninstall=lambda args: args)

    args = parser.parse_args(["uninstall", "--dry-run", "--full"])

    assert args.dry_run is True
    assert args.full is True
