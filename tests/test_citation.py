import re
from pathlib import Path

import pytest

from flow_segmentation import citation

ROOT = Path(__file__).resolve().parents[1]
DOI = "10.1007/s00348-024-03852-7"
TITLE = "Practical object and flow structure segmentation using artificial intelligence"


def read(name):
    return (ROOT / name).read_text(encoding="utf-8")


def bibtex_fields(bibtex):
    return dict(re.findall(r"^\s*(\w+)=\{(.*)\},?$", bibtex, re.M))


def cff_paper():
    """Fields of preferred-citation, read without a YAML library."""
    block = read("CITATION.cff").split("preferred-citation:")[1]
    fields = {k: v.strip('"') for k, v in re.findall(r"^  (\w+): (.+)$", block, re.M)}
    names = re.findall(r'family-names: (.+)\n\s+given-names: (.+)', block)
    fields["author"] = " and ".join(f"{family}, {given}" for family, given in names)
    return fields


def test_cite_formats():
    assert citation.cite() == citation.TEXT
    assert citation.cite("bibtex") == citation.BIBTEX
    assert citation.cite("doi") == citation.DOI == DOI
    with pytest.raises(ValueError):
        citation.cite("apa")


def test_reminder_is_one_line_with_doi():
    assert "\n" not in citation.reminder()
    assert DOI in citation.reminder()


def test_readme_has_the_same_bibtex():
    blocks = re.findall(r"```bibtex\n(.*?)\n```", read("README.md"), re.S)
    assert blocks == [citation.BIBTEX]


def test_cff_agrees_with_bibtex():
    bib, cff = bibtex_fields(citation.BIBTEX), cff_paper()
    pairs = {"title": "title", "author": "author", "journal": "journal", "volume": "volume",
             "number": "issue", "pages": "start", "year": "year", "doi": "doi"}
    for bib_key, cff_key in pairs.items():
        assert bib[bib_key] == cff[cff_key], bib_key


def test_text_agrees_with_bibtex():
    for part in (TITLE, "Experiments in Fluids, 65, 119", "(2024)", DOI):
        assert part in citation.TEXT


ZENODO_WARNING = (
    "Do not switch on Zenodo for this repository, because a second DOI splits the citations. "
    'GitHub\'s button "Cite this repository" gives the paper.'
)
THIRD_PARTY = ("dynamic_SAM2/sam2/", "dynamic_SAM2/functions/", "dynamic_SAM2/hydra_Gokul/",
               "dynamic_SAM2/omegaconf_Gokul/", "Scripts/libs/")
TEXT_SUFFIXES = {".md", ".txt", ".py", ".cff", ".json", ".toml", ".yml", ".yaml", ".ipynb"}
ASKS_FOR_REPO = re.compile(
    r"\bcit(?:e|ing)\s+(?:(?:the|this|our)\s+)?(?:\[[^\]]*\]\([^)]*\)\s+)?"
    r"(?:repo\b|repository|software|package|code\b|version)", re.I)


def own_text_files():
    for path in ROOT.rglob("*"):
        name = path.relative_to(ROOT).as_posix()
        hidden = any(p.startswith(".") and p != ".github" for p in path.parts[len(ROOT.parts):-1])
        built = {"build", "dist", "venv", "env"} & set(path.relative_to(ROOT).parts[:-1])
        if (path.is_file() and not hidden and not built and not name.startswith(THIRD_PARTY)
                and (path.suffix in TEXT_SUFFIXES or path.name in ("NOTICE", ".zenodo.json"))
                and path != Path(__file__).resolve()):
            yield name, path.read_text(encoding="utf-8", errors="ignore")


def test_only_the_paper_is_asked_for():
    for name, text in own_text_files():
        # The name of the GitHub button is not a request to cite the repository.
        text = " ".join(text.replace('"Cite this repository"', "").split())
        assert not ASKS_FOR_REPO.search(text), name


def test_no_zenodo_except_the_warning():
    assert not (ROOT / ".zenodo.json").exists()
    assert read("docs/release.md").count(ZENODO_WARNING) == 1
    for name, text in own_text_files():
        if name == "docs/release.md":
            text = text.replace(ZENODO_WARNING, "")
        assert "zenodo" not in text.lower(), name


def test_cff_has_no_software_doi():
    cff = read("CITATION.cff")
    assert not re.search(r"^(doi|identifiers):", cff, re.M)
    assert 'message: "Please cite the paper, not the repository."' in cff
    assert cff_paper()["type"] == "article"
