from __future__ import annotations

import pytest

from shardlift.cli import build_parser, main


def test_parser_has_stable_program_name() -> None:
    assert build_parser().prog == "shardlift"


def test_empty_cli_succeeds() -> None:
    assert main([]) == 0


def test_version_is_exposed(capsys: pytest.CaptureFixture[str]) -> None:
    with pytest.raises(SystemExit) as error:
        main(["--version"])

    assert error.value.code == 0
    assert capsys.readouterr().out == "shardlift 0.1.0.dev0\n"
