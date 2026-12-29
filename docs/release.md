# Release steps

These steps are for the author. Nothing here has been done yet.

## Before the release

1. Merge the branch `package-v0.1.0` into `main` and run `pytest`.
2. Run one text prompt and one sequence with the default `large` model. Until now only clicks and a box with the real `tiny` model were run. Then open the PIVlab, OpenPIV and DaVis masks in those tools.
3. Publish the page https://www.4d-ptv.com/flow-segmentation, because the README links to it.
4. Finish `Demo/LICENSE.md`: give the source of each file marked "to be confirmed by the author".
5. In `README.md` and `CHANGELOG.md`, check that the date of the package (2026.12.29) is the release date. Check that the version is 0.1.0 in `pyproject.toml` and `CITATION.cff`. Add `date-released: YYYY-MM-DD` to `CITATION.cff`.

Do not switch on Zenodo for this repository, because a second DOI splits the citations. GitHub's button "Cite this repository" gives the paper.

## 1. Prepare PyPI with trusted publishing

1. Log in at https://pypi.org and open "Publishing" in your account sidebar.
2. Add a pending GitHub publisher: project `flow-segmentation`, owner `AliRKhojasteh`, repository `Flow_segmentation`, workflow `release.yml`, environment `pypi`.
3. On GitHub, open Settings, Environments, and create the environment `pypi`.
4. If `.github/workflows/release.yml` does not exist, add it:

```yaml
name: release
on:
  release:
    types: [published]
jobs:
  build:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v7
      - uses: actions/setup-python@v7
        with:
          python-version: "3.12"
      - run: pip install build && python -m build
      - uses: actions/upload-artifact@v7
        with:
          name: dist
          path: dist/
  publish:
    needs: build
    runs-on: ubuntu-latest
    environment: pypi
    permissions:
      id-token: write
    steps:
      - uses: actions/download-artifact@v8
        with:
          name: dist
          path: dist/
      - uses: pypa/gh-action-pypi-publish@release/v1
```

A pending publisher does not reserve the name. Someone else can take `flow-segmentation` until your first upload.

## 2. Tag v0.1.0

```bash
git checkout main
git pull
git tag -a v0.1.0 -m "flow-segmentation 0.1.0"
git push origin v0.1.0
```

## 3. GitHub release

1. Releases, "Draft a new release", choose the tag `v0.1.0`.
2. Title: `v0.1.0`. Paste the 0.1.0 part of `CHANGELOG.md` and add the paper citation.
3. Publish. This starts the PyPI upload.

## 4. GitHub description and topics

On the repository page, press the gear next to "About".

Description:

```
Segment Anything in Flow Experiments. Code of the Experiments in Fluids paper on object and flow structure segmentation for PIV and PTV.
```

Website:

```
https://www.4d-ptv.com/flow-segmentation
```

Topics:

```
piv ptv particle-image-velocimetry particle-tracking-velocimetry fluid-mechanics flow-visualization image-segmentation segment-anything sam2 grounding-dino pivlab openpiv
```

## 5. After the release

When PyPI shows the package, change the install line to `pip install flow-segmentation` in `README.md`, `AGENTS.md`, `llms.txt`, `docs/` and the website.
