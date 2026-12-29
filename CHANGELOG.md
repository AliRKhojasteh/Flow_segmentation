# Changelog

## 2026.12.29

Python package v0.1.0.

### Added

- Python package `flow_segmentation` and command `flowseg` for images and image sequences, with text, point and box prompts.
- SAM 2.1 through Hugging Face `transformers`, and Grounding DINO for text prompts.
- Mask export as png, npy, mat, tif, overlay, pivlab, openpiv and davis.
- Guide for AI agents (`AGENTS.md`, `docs/ai_agents.md`).
- `NOTICE`, this changelog and the release steps.

### Changed

- New README order and one way to cite.
- The vendored folders are not used by the new package. The old notebooks and demo data stay.

## 2026.04.24

- Dynamic version: one click mask propagation across time resolved PIV / PTV sequences (`dynamic_SAM2/`).

## 2024.04.15

- First release.
