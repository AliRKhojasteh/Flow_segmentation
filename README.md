<div align="center">

# Flow_segmentation

### [Practical object and flow structure segmentation using artificial intelligence](https://doi.org/10.1007/s00348-024-03852-7)

Ali R Khojasteh, Willem van de Water, Jerry Westerweel<br>
*Experiments in Fluids* 65, 119 (2024)

[![Paper](https://img.shields.io/badge/Paper-10.1007%2Fs00348--024--03852--7-blue)](https://doi.org/10.1007/s00348-024-03852-7)
[![Project page](https://img.shields.io/badge/Project_page-4d--ptv.com-informational)](https://www.4d-ptv.com/flow-segmentation)
[![Colab image](https://img.shields.io/badge/Colab-image-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/AliRKhojasteh/Flow_segmentation/blob/main/Notebooks/Flow_segmentation.ipynb)
[![Colab sequence](https://img.shields.io/badge/Colab-sequence-F9AB00?logo=googlecolab&logoColor=white)](https://colab.research.google.com/github/AliRKhojasteh/Flow_segmentation/blob/main/dynamic_SAM2/video_predictor_colab.ipynb)

</div>

This is the official repository for "Segment Anything in Flow Experiments".
Segment objects and flow structures in PIV and PTV images with AI. Code, Colab notebooks and paper.

<img src="dynamic_SAM2/preview.gif" width="100%" alt="Moving blade in a PIV recording with its mask">

*Moving blade in a PIV recording, 7 frames. Flow_segmentation mask from 3 clicks on the first frame, with a zoom on the blade and a refinement of each frame.*

The Colab notebook and the `flowseg` command can give a thicker mask, because the zoom and refinement are not in them yet.

## Installation

You need Python 3.10 or newer.

```bash
pip install git+https://github.com/AliRKhojasteh/Flow_segmentation.git
```

The package is not on PyPI yet. This installs the package only, with no demo images. The model weights are downloaded from Hugging Face on the first run. The default model is `large`. Use `--model tiny` for a smaller one.

Or clone the repository. You get the demo images and the notebooks.

```bash
conda create -n flowsam python=3.10 -y
conda activate flowsam
git clone https://github.com/AliRKhojasteh/Flow_segmentation.git
cd Flow_segmentation
pip install .
```

## Quick start

These commands use the demo images, so run them from the cloned folder. With the one line install, replace the demo paths with your own.

One image with a text prompt:

```bash
flowseg image Demo/Fingers.png --text "Fingers and a hand" --out masks --format png,overlay
```

One image sequence. The point marks the object on the first frame, and the mask follows it through the next frames:

```bash
flowseg video dynamic_SAM2/videos/blade --point 548,138 --out masks_blade --format png,overlay
```

Both commands take `--text`, `--point X,Y` or `--box X0,Y0,X1,Y1`. Points and boxes are in pixels from the top left corner.

Each format is saved in its own folder, for example `masks/png/` and `masks/overlay/`.

Python:

```python
from flow_segmentation import segment_image, export_masks, cite
result = segment_image("Demo/Fingers.png", text="Fingers and a hand")
export_masks(result.label_map, "masks", formats=("png", "pivlab"), source_files=["Demo/Fingers.png"])
print(int(result.label_map.max()), "objects, scores:", result.scores)
print(cite("bibtex"))
```

## Export to PIVlab, OpenPIV and DaVis

```bash
flowseg image Demo/Fingers.png --text "Fingers and a hand" --out masks --format pivlab,openpiv,davis
```

By default the segmented object is masked out of the PIV analysis. Add `--invert` to keep only the object. See [docs/piv_tools.md](docs/piv_tools.md) for how to load the masks in each tool.

## Run in Colab

### One image in Colab

[Open in Colab](https://colab.research.google.com/github/AliRKhojasteh/Flow_segmentation/blob/main/Notebooks/Flow_segmentation.ipynb) to start the image notebook. It uses GroundingDINO and SAM. Follow the instructions inside the notebook. Within the notebook, you will automatically install and clone required packages, input your image and the text prompt. The model checkpoints are downloaded and available.

1. Click on "Open in Colab" if you would like to **run on your browser** without the need for further installations.
2. Read dependencies and install them
3. Loading the Input Image "Fingers.png"
4. text_prompt = 'Fingers and a hand'
5. Compute masks

<img src="Fingers_masks.png" width="100%" alt="Masks of a hand and its fingers in a PIV image">

*2D PIV experiment of a moving hand, textual input = fingers + hand*

### One sequence in Colab

Open the [sequence notebook](https://colab.research.google.com/github/AliRKhojasteh/Flow_segmentation/blob/main/dynamic_SAM2/video_predictor_colab.ipynb) and press Run All. It uses SAM 2.1 and follows the mask from the first frame through the sequence.

## Run the sequence notebook on your computer

```bash
conda create -n flowsam python=3.10 -y
conda activate flowsam
git clone https://github.com/AliRKhojasteh/Flow_segmentation.git
cd Flow_segmentation/dynamic_SAM2
python setup_env.py
python -m jupyter lab
```

Then open `video_predictor_colab.ipynb`. The setup downloads the large model (about 900 MB). See [dynamic_SAM2/README.md](dynamic_SAM2/README.md) for the options.

## For AI agents

AI agents and coding assistants can start with [AGENTS.md](AGENTS.md) and [docs/ai_agents.md](docs/ai_agents.md). Add `--json` to `flowseg image`, `flowseg video` or `flowseg export` to get one JSON object as output.

## Overview

<img src="Flow_segmentation.png" width="100%" alt="Method overview: image encoder, text, box and point prompts, mask decoder and three masks with scores">

## News

- 2026.12.29: Python package v0.1.0. The command `flowseg` segments images and sequences and exports masks for PIVlab, OpenPIV and DaVis.
- 2026.04.24: Dynamic version released -- one-click mask propagation across time-resolved PIV / PTV sequences.

  See [`dynamic_SAM2/`](dynamic_SAM2/) for the code, the Colab notebook, and a local-run bootstrap that handles Windows, Linux, macOS, and CPU/GPU/MPS automatically.

- 2024.04.15: First release

## How to cite

If you use this work, please cite the paper below. Citation metadata is also available in [`CITATION.cff`](CITATION.cff) (GitHub's "Cite this repository" button).

```bibtex
@article{khojasteh2024practical,
  title={Practical object and flow structure segmentation using artificial intelligence},
  author={Khojasteh, Ali R. and van de Water, Willem and Westerweel, Jerry},
  journal={Experiments in Fluids},
  volume={65},
  number={8},
  pages={119},
  year={2024},
  doi={10.1007/s00348-024-03852-7}
}
```

The command `flowseg cite --bibtex` prints the same entry.

## References

This project makes use of the following repositories:

- [Segment Anything](https://github.com/facebookresearch/segment-anything)
- [Segment Anything 2](https://github.com/facebookresearch/sam2)
- [Transformers](https://github.com/huggingface/transformers)
- [GroundingDINO](https://github.com/IDEA-Research/GroundingDINO)
- [Lang Segment Anything](https://github.com/luca-medeiros/lang-segment-anything)
- [Lightning SAM](https://github.com/luca-medeiros/lightning-sam)
- [Supervision](https://github.com/roboflow/supervision)

## Sample Usage Permissions

The hand and blade images are from the Westerweel group at TU Delft and are open under CC BY 4.0, with credit to the Experiments in Fluids paper (https://doi.org/10.1007/s00348-024-03852-7).

Images from other groups are permitted for demonstration purposes only. For additional usage permissions, please contact the corresponding authors listed in the references.

The images in `Demo`, `dynamic_SAM2/videos` and `dynamic_SAM2/pkl` are not covered by the Apache-2.0 licence, and [Demo/LICENSE.md](Demo/LICENSE.md) lists what is known about the source of each one.

The author's own code is under the Apache License 2.0. Third party code and its licences are listed in [NOTICE](NOTICE).
