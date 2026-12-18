"""The examples of README.md and then docs/details.md, run in order in one temporary directory.

Python blocks run in one shared namespace, as the README continues from its quick start; of the
shell blocks, only the lines that start with "python -m dualectic" run.
"""

import os
import re
import shlex
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from dualectic.decomposition import compress
from dualectic.decomposition.angular import channel_labels
from dualectic.decomposition.basis import RadialBasis

ROOT = Path(__file__).resolve().parents[1]
BLOCK = re.compile(r"^```(\w*)\n(.*?)^```", re.DOTALL | re.MULTILINE)


def blocks() -> list[tuple[str, str]]:
    """(language, code) of every fenced block of the two pages, in order."""
    pages = (ROOT / "README.md", ROOT / "docs/details.md")
    return [block for page in pages for block in BLOCK.findall(page.read_text())]


def commands(code: str) -> list[list[str]]:
    """The "python -m dualectic" commands of a shell block, continuation lines joined."""
    lines = code.replace("\\\n", " ").splitlines()
    out = []
    for line in lines:
        words = shlex.split(line, comments=True)
        if words[:3] == ["python", "-m", "dualectic.train"]:
            out.append([sys.executable, *words[1:]])
    return out


def test_blocks_found():
    languages = [language for language, _ in blocks()]
    assert languages.count("python") >= 7 and "sh" in languages


def test_examples(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.chdir(tmp_path)
    env = os.environ | {
        "PYTHONPATH": os.pathsep.join([str(ROOT / "src"), os.environ.get("PYTHONPATH", "")]),
        "OMP_NUM_THREADS": "2",
    }
    # the table of ring order 6 that the README has the reader compute: here random factors
    monkeypatch.setenv("DUALECTIC_DATA", str(tmp_path / "tables"))
    basis = RadialBasis(l_max=2)
    table = [[torch.randn(basis.n_rad, 12) for _ in d] for d, _ in channel_labels(6, 2)]
    compress.save(basis, 12, {6: table}, "{}")
    ran, namespace = 0, {"__name__": "__main__"}
    for k, (language, code) in enumerate(blocks()):
        if language == "python":
            exec(compile(code, f"example {k}", "exec"), namespace)
            ran += 1
        elif language == "sh":
            for command in commands(code):
                subprocess.run(command, check=True, env=env, capture_output=True, timeout=600)
                ran += 1
    assert ran >= 9
    assert (tmp_path / "run" / "best.pt").exists()
