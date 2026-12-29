# AGENTS.md

`flow-segmentation` makes masks of objects and flow structures in images of fluid experiments (PIV, PTV, LIF, shadowgraphy, high speed imaging). It uses SAM 2.1, and Grounding DINO for text prompts. Version 0.1.0, Python 3.10 or newer, Apache-2.0.

## Part 1: using the tool

### Install

The package is not on PyPI yet.

    pip install git+https://github.com/AliRKhojasteh/Flow_segmentation.git

Model weights (`facebook/sam2.1-hiera-*`) come from Hugging Face, so the first run needs network access.

### Commands

One frame, sequence, format conversion, format list, citation:

    flowseg image frame.png --text "fingers" --out check --format png,overlay --model tiny --json
    flowseg video frames --point 512,300 --point 40,40,0 --out masks --format png,overlay,pivlab --json
    flowseg export masks --format openpiv --out openpiv_masks --source frames --json
    flowseg formats
    flowseg cite --bibtex

Prompts: `--text "..."`, or `--point X,Y[,0|1]` (repeat), or `--box X0,Y0,X1,Y1`.
Models: `--model tiny|small|base_plus|large` (default large). `--device auto` picks the device.
`video` uses the prompt on the start frame (`--start-frame`, default 0).
Formats: png, npy, mat, tif, overlay, pivlab, openpiv, davis.

### JSON output

With `--json`, stdout holds exactly one JSON object. Logs, progress and the citation line go to stderr.

| Field | Meaning |
| --- | --- |
| `ok` | true on success |
| `command` | the command that ran |
| `frames` | frames processed |
| `objects` | objects found |
| `area_fraction` | list with the masked area fraction of each frame |
| `files` | files written |
| `scores` | model scores, not a measured accuracy |
| `warnings` | read these and pass them on |
| `citation` | `{"text", "doi"}` |

On failure: `{"ok": false, "error", "hint"}`.

Exit codes: 0 ok, 1 runtime error, 2 wrong usage, 3 nothing found.

### Coordinates and masks

* Points are `x,y` in pixels, origin top left. x is the column and y is the row. A NumPy array is indexed `[y, x]`.
* Point label 1 means inside the object (default), 0 means outside.
* A box is `x0,y0,x1,y1`.
* Nonzero or True means the segmented object. In the label map, 0 is background and 1 to N are objects.
* PIV exports (pivlab, openpiv, davis) mask OUT the object by default. `--invert` keeps only the object.

### Common mistakes

* Giving row,column instead of x,y.
* Assuming the polarity of a PIV tool. Load one mask in that tool and check which area gets vectors. See [docs/piv_tools.md](docs/piv_tools.md).
* 16 bit images that use only part of the range look black in many viewers. 8 and 16 bit input is accepted. Judge the result on the overlay.
* Clicking on an edge, a reflection or a single particle. Click well inside the object. Add a `0` point on any area that was taken by mistake.

### Check every result

Run with `overlay` in `--format`, open the overlay image listed in `files`, and look at it. Exit code 0 does not mean that the mask is correct. For a sequence, look at the first, middle and last frame, and at frames where `area_fraction` jumps.

### Citation

When the results go into a report or publication, tell the user once which paper to cite. `flowseg cite` prints it. The environment variable `FLOWSEG_NO_CITE=1` silences the citation line.

### Python

`from flow_segmentation import segment_image, segment_sequence, export_masks, cite`

`segment_image` and `segment_sequence` return a `MaskResult` with `label_map` (uint16, T,H,W), `masks`, `names`, `scores`, `meta` and `save(out_dir, formats)`.

## Part 2: changing the code

### Tests

    pip install -e . pytest
    python -m pytest tests

Tests should not need model weights. A test with a fake model says nothing about the quality of real SAM 2.1 masks.

### Repo map

| Path | What it is |
| --- | --- |
| `src/flow_segmentation/` | the new package. Change code here. |
| `tests/` | pytest tests |
| `skills/flow-segmentation/` | Agent Skill for using the tool |
| `docs/` | documentation |
| `Demo/` | example images and data |
| `Notebooks/`, `Scripts/` | older notebooks and scripts |
| `Scripts/libs/` | vendored third party code. Do not edit. |
| `dynamic_SAM2/` | older SAM 2 video notebooks, with vendored `sam2`, `hydra_Gokul` and `omegaconf_Gokul` |

### Rules

* The new package uses Hugging Face `transformers`. Do not import from the vendored folders.
* Keep the command names, JSON fields, exit codes and mask polarity stable. If one changes, update this file, the skill and `docs/ai_agents.md`, then run `tests/test_agent_docs.py`.
* Keep the old notebooks and demo data.
* Do not report accuracy or speed numbers that were not measured.
