"""The citation of the paper. Standard library only."""

DOI = "10.1007/s00348-024-03852-7"

TEXT = (
    "Khojasteh, A. R., van de Water, W., & Westerweel, J. (2024). "
    "Practical object and flow structure segmentation using artificial intelligence. "
    "Experiments in Fluids, 65, 119. https://doi.org/" + DOI
)

BIBTEX = """@article{khojasteh2024practical,
  title={Practical object and flow structure segmentation using artificial intelligence},
  author={Khojasteh, Ali Rahimi and van de Water, Willem and Westerweel, Jerry},
  journal={Experiments in Fluids},
  volume={65},
  number={8},
  pages={119},
  year={2024},
  doi={10.1007/s00348-024-03852-7}
}"""


def cite(fmt="text"):
    """Return the citation of the paper as "text", "bibtex" or "doi"."""
    formats = {"text": TEXT, "bibtex": BIBTEX, "doi": DOI}
    if fmt not in formats:
        raise ValueError(f"Unknown format {fmt!r}. Use text, bibtex or doi.")
    return formats[fmt]


def reminder():
    """One line that asks the user to cite the paper."""
    return (
        "If you use this work, please cite Khojasteh, van de Water and Westerweel, "
        "Experiments in Fluids 65, 119 (2024), https://doi.org/" + DOI
    )
