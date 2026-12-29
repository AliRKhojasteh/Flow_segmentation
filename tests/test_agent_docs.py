"""Checks on the files written for AI agents. Needs only pytest."""
import re
import shlex
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SKILL = ROOT / "skills" / "flow-segmentation" / "SKILL.md"
DOCS = [ROOT / "AGENTS.md", ROOT / "llms.txt", ROOT / "docs" / "ai_agents.md",
        *sorted(SKILL.parent.rglob("*.md"))]
# Files written by others. A link to them is accepted before they exist.
OWNED_ELSEWHERE = {"docs/piv_tools.md", "README.md", "CITATION.cff"}

FORMATS = {"png", "npy", "mat", "tif", "overlay", "pivlab", "openpiv", "davis"}
MODELS = {"tiny", "small", "base_plus", "large"}
IMAGE = {"--text", "--point", "--box", "--out", "--format", "--model",
         "--device", "--invert", "--json"}
OPTIONS = {
    "image": IMAGE,
    "video": IMAGE | {"--start-frame"},
    "export": {"--format", "--out", "--source", "--invert", "--json"},
    "formats": set(),
    "cite": {"--bibtex", "--doi"},
}


def commands(text):
    """Yield every flowseg command in code blocks and in inline code."""
    text = text.replace("\\\n", " ")
    fence = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("```"):
            fence = not fence
            continue
        if fence or line.startswith("    "):
            if stripped.startswith("flowseg "):
                yield stripped
        else:
            for span in re.findall(r"`([^`]+)`", line):
                if span.startswith("flowseg "):
                    yield span


def test_skill_frontmatter():
    text = SKILL.read_text(encoding="utf-8")
    assert text.startswith("---\n")
    head, body = text[4:].split("\n---\n", 1)
    fields = {}
    for line in head.splitlines():
        key, sep, value = line.partition(": ")
        assert sep and key not in fields, line
        # An unquoted ": " or " #" would break or cut the YAML value.
        assert ": " not in value and " #" not in value, line
        fields[key] = value.strip()
    assert set(fields) <= {"name", "description", "license", "compatibility"}
    name = fields["name"]
    assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", name) and len(name) <= 64
    assert name == SKILL.parent.name
    assert 0 < len(fields["description"]) <= 1024
    assert len(fields.get("compatibility", "")) <= 500
    assert body.strip() and len(text.splitlines()) < 500


@pytest.mark.parametrize("path", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_relative_links(path):
    for link in re.findall(r"\]\(([^)\s]+)\)", path.read_text(encoding="utf-8")):
        if link.startswith(("http://", "https://", "#")):
            continue
        target = (path.parent / link.split("#")[0]).resolve()
        rel = target.relative_to(ROOT).as_posix()
        assert target.exists() or rel in OWNED_ELSEWHERE, link


@pytest.mark.parametrize("path", DOCS, ids=lambda p: str(p.relative_to(ROOT)))
def test_commands_match_contract(path):
    for command in commands(path.read_text(encoding="utf-8")):
        words = shlex.split(command.replace("[,0|1]", ""), comments=True)
        sub = words[1]
        assert sub in OPTIONS, command
        for i, word in enumerate(words[2:], start=2):
            if not word.startswith("--"):
                continue
            option = word.split("=")[0]
            assert option in OPTIONS[sub], command
            value = words[i + 1] if i + 1 < len(words) else ""
            if option == "--format":
                assert set(value.split(",")) <= FORMATS, command
            if option == "--model":
                assert value in MODELS or "|" in value, command


def test_commands_are_found():
    assert len(list(commands(SKILL.read_text(encoding="utf-8")))) >= 5


def test_agents_md_is_short():
    assert len((ROOT / "AGENTS.md").read_text(encoding="utf-8").splitlines()) < 120
