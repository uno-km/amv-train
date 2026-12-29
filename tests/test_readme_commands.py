# SPDX-License-Identifier: Apache-2.0 OR Commercial-License
"""Every `amv-train ...` command in the READMEs is accepted by the real argument parser. Nothing is executed."""
import re
import shlex
import sys
from pathlib import Path

import pytest

import amv_train.cli as cli

ROOT = Path(__file__).resolve().parents[1]


def _commands():
    found = []
    for name in ("README.md", "README.pypi.md"):
        text = (ROOT / name).read_text(encoding="utf-8")
        for block in re.findall(r"```bash\n(.*?)```", text, re.S):
            for line in block.replace("\\\n", " ").splitlines():
                if line.startswith("amv-train "):
                    found.append(pytest.param(line, id=f"{name}: {line[:60]}"))
    return found


def test_readmes_have_commands():
    assert len(_commands()) >= 10


@pytest.mark.parametrize("line", _commands())
def test_command_parses(monkeypatch, line):
    parsed = []
    for name in [n for n in vars(cli) if n.startswith("cmd_")]:
        monkeypatch.setattr(cli, name, parsed.append)
    monkeypatch.setattr(sys, "argv", shlex.split(line, comments=True))
    cli.main()
    assert len(parsed) == 1
