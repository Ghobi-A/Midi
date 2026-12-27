"""Run the documentation: every example command, every Python block, every local link."""

import json
import re
import shlex
import shutil
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

import pytest

from creative_audio_lab import __version__

ROOT = Path(__file__).resolve().parent.parent
PAGES = sorted([*ROOT.glob("*.md"), *ROOT.glob("docs/*.md")])
BLOCK = re.compile(r"(<!-- needs: (?P<needs>\w+) -->\n)?```(?P<lang>\w+)\n(?P<body>.*?)```", re.S)


def blocks(page, language):
    text = (ROOT / page).read_text(encoding="utf-8")
    return [match for match in BLOCK.finditer(text) if match["lang"] == language]


@pytest.mark.parametrize("page", ["README.md", "docs/TRAINING.md"])
def test_documented_commands_run(page, tmp_path):
    """Run a page top to bottom, as a reader would, in one empty folder."""
    shutil.copytree(ROOT / "examples", tmp_path / "examples")
    ran = 0
    for block in blocks(page, "bash"):
        if block["needs"] and find_spec(block["needs"]) is None:
            continue
        for line in block["body"].splitlines():
            program, *arguments = shlex.split(line, comments=True) or [""]
            if program == "creative-audio-lab":
                command = [sys.executable, "-m", "creative_audio_lab", *arguments]
            elif program == "python" and arguments[0].startswith("examples/"):
                command = [sys.executable, *arguments]
            else:
                continue  # git, pip and streamlit
            result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True)
            assert result.returncode == 0, f"{line}\n{result.stdout}\n{result.stderr}"
            ran += 1
    assert ran >= 4


@pytest.mark.parametrize("page", ["README.md", "docs/PYTHON_API.md"])
def test_documented_python_runs(page, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    found = blocks(page, "python")
    assert found
    for block in found:
        exec(compile(block["body"], page, "exec"), {"__name__": "example"})


@pytest.mark.parametrize("script", ["library_usage.py", "export_workflow.py"])
def test_example_scripts_run(script, tmp_path):
    subprocess.run([sys.executable, str(ROOT / "examples" / script), "out"], cwd=tmp_path,
                   check=True, capture_output=True)
    assert (tmp_path / "out" / "full_arrangement.mid").read_bytes().startswith(b"MThd")


def test_notebook_runs(tmp_path, monkeypatch):
    pytest.importorskip("soundfile")
    pytest.importorskip("pyloudnorm")
    monkeypatch.chdir(tmp_path)
    notebook = json.loads((ROOT / "examples/demo_pipeline.ipynb").read_text(encoding="utf-8"))
    code = ["".join(cell["source"]) for cell in notebook["cells"] if cell["cell_type"] == "code"]
    exec(compile("\n".join(code), "demo_pipeline.ipynb", "exec"), {})
    assert (tmp_path / "mastered.wav").stat().st_size > 0


def anchors(path):
    """GitHub's heading anchors for a Markdown file."""
    headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), re.M)
    return {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}


@pytest.mark.parametrize("page", PAGES, ids=lambda page: page.name)
def test_local_links_resolve(page):
    for target in re.findall(r"\]\(([^)\s]+)\)", page.read_text(encoding="utf-8")):
        if re.match(r"[a-z]+:", target):
            continue
        if target.startswith("../src/") and not (ROOT / "src").is_dir():
            continue  # checking an installed wheel, away from the source
        name, _, anchor = target.partition("#")
        path = (page.parent / name).resolve() if name else page
        assert path.exists(), f"{page.name} links to missing {target}"
        if anchor:
            assert anchor in anchors(path), f"{page.name} links to missing heading {target}"


def test_versions_agree():
    citation = (ROOT / "CITATION.cff").read_text(encoding="utf-8")
    assert f"\nversion: {__version__}\n" in citation
    assert __version__ in (ROOT / "CHANGELOG.md").read_text(encoding="utf-8")
