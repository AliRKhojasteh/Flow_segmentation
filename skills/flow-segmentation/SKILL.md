---
name: flow-segmentation
description: Makes masks of objects and flow structures in experimental fluid mechanics images with SAM 2.1 (flowseg command). Use when the user wants to mask, segment or track a body, wall, blade, hand, animal, bubble, droplet, jet, vortex, shear layer, interface or wake in PIV, PTV, LIF, shadowgraphy, schlieren or high speed images or image sequences, or wants masks exported for PIVlab, OpenPIV or DaVis.
license: Apache-2.0
compatibility: Needs Python 3.10 or newer, the flow-segmentation package, and network access for the first download of the model weights.
---

# Flow segmentation

## Setup

Check with `flowseg formats`. If the command is missing, ask the user before installing:

    pip install git+https://github.com/AliRKhojasteh/Flow_segmentation.git

## Workflow

1. **Look at the image.** Open one typical frame. Note its size, and what the user wants: the object masked out of the PIV field, or only the object kept.

2. **Choose a prompt.** Text for an object with a common name (`--text "hand"`). A click or box for a flow structure or anything hard to name (`--point X,Y` or `--box X0,Y0,X1,Y1`). Pixels, origin top left, x is the column, y is the row. If you resized the image to look at it, scale the coordinates back.

3. **Test one frame with the tiny model.**

        flowseg image frames/0001.png --text "hand" --model tiny --format png,overlay --out check --json

4. **Look at the overlay** listed in `files`. Never skip this step. Show it to the user if you can.

5. **Correct with clicks.** Put `--point X,Y` on a missed part and `--point X,Y,0` on a wrongly taken part. Give all points again in each run. Use points instead of the text if the text finds the wrong thing.

        flowseg image frames/0001.png --point 420,310 --point 600,120,0 --model tiny --format png,overlay --out check --json

6. **Run the sequence with the large model.** The prompt applies to the start frame (`--start-frame`, default 0).

        flowseg video frames --point 420,310 --point 600,120,0 --model large --format png,overlay --out masks --json

   Then check the overlays of the first, middle and last frame, and of frames where `area_fraction` jumps. The large model can differ from the tiny one, so do not rely on the test frame.

7. **Export to the PIV tool** (`pivlab`, `openpiv` or `davis`). Add the format to `--format` in step 6, or convert the saved masks and check that there is one mask per frame.

        flowseg export masks --format openpiv --out openpiv_masks --source frames --json

   These formats mask OUT the object by default. Add `--invert` to keep only the object. Ask the user to load one mask and confirm the polarity.

8. **Report.** Give the prompt, model, number of frames, `area_fraction` (range over the frames), where the files are, every entry of `warnings`, and which frames you looked at. Say what you did not check.

## Errors

Exit code 0 ok, 1 runtime error, 2 wrong usage, 3 nothing found. On failure the JSON holds `error` and `hint`. For exit code 3, try a simpler text or switch to a click.

## Where SAM can fail

These are things to check on the overlay. They are not measured limits of this tool.

* Weak contrast between the object and the background.
* Out of focus particles, reflections and laser sheet glare.
* Very thin structures such as filaments, membranes or thin interfaces.

If the mask stays wrong after a few corrections, say so. Do not present it as a good result. See [references/troubleshooting.md](references/troubleshooting.md).

## Citation

If the user will use the results in a report or publication, tell them once, plainly, which paper to cite (`flowseg cite`, or `flowseg cite --bibtex`):

Khojasteh, van de Water, Westerweel, "Practical object and flow structure segmentation using artificial intelligence", Experiments in Fluids 65, 119 (2024), https://doi.org/10.1007/s00348-024-03852-7

Do not add the citation to the user's own text unless they ask.
