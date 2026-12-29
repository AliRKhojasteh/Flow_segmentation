# Use the masks in PIVlab, OpenPIV and DaVis

First make the masks, then export them for your PIV tool.

```
flowseg video frames --text "fingers" --out masks --format png,overlay
flowseg export masks --format pivlab,openpiv --out piv_masks --source frames
```

In Python:

```python
from flow_segmentation import segment_sequence, export_masks

result = segment_sequence("frames", text="fingers")
export_masks(result.label_map, "piv_masks", formats=["pivlab", "openpiv"], source_files="frames")
```

Each format gets its own folder, for example `piv_masks/pivlab`. Look at the `overlay` images before you use a mask.

By default the object is masked out. With `--invert` (Python: `invert=True`) only the object is kept.

| Format | What you get | Value in the masked area |
|---|---|---|
| `png`, `tif`, `npy`, `mat` | Object numbers, 0 = background | 1 to N |
| `pivlab` | Black and white PNG, one per image pair | white (255) |
| `openpiv` | Boolean `.npy`, one per image | `True` |
| `davis` | New `.im7` with a mask, or 16 bit TIFF | 0 (1 = valid) |

## What was checked

| Tool | Version | How it was checked |
|---|---|---|
| PIVlab | 3.14, commit `ac2f343` (22 Dec 2026) | The source was read. It was not run in MATLAB. |
| OpenPIV | 0.27.1 from PyPI, and commit `fd1fe5e` (24 Dec 2026) | A small synthetic PIV case runs in `tests/test_export.py`. |
| lvpyio (LaVision) | 1.5.0 from PyPI | Real write and read of `.im7` files, see below. |
| DaVis | none | Not checked. DaVis was not available. |

## PIVlab

PIVlab keeps one mask per image pair, not one per image. It uses this mask for image A and image B. So the export joins the masks of both images. For a sequence you get two folders:

* `pivlab/pairwise` for the PIVlab setting "Pairwise: [A+B], [C+D], [E+F], ..."
* `pivlab/time_resolved` for the PIVlab setting "Time resolved: [A+B], [B+C], [C+D], ..."

There is no export for the setting "Reference".

Steps:

1. Choose File > Mode > Advanced. The import button is on the list of items that the Basic mode hides.
2. Load your images. Remember which image sequencing style you choose.
3. Choose Image settings > Define masks (exclude regions from analysis).
4. Go to the first image pair with the slider. PIVlab gives the first mask to the pair that you see, and the next masks to the next pairs.
5. Click "Import pixel mask" and select all files of the folder that fits your sequencing style. The file names have pair numbers, so keep them in this order.
6. Check a few pairs, then run the analysis.

If you have one mask for a body that does not move, import the one file at the first pair. Then click "Copy mask to frames" with `1:end` in the box next to it.

Good to know:

* Import the masks only once. PIVlab adds new masks to the old ones, and where two masks overlap an even number of times the area is not masked. Click "Clear masks in frames" before you import again.
* PIVlab turns the pixel mask into polygons with fewer points. The edge can move a little.
* If a mask image has more than 300 separate regions, PIVlab closes small holes and removes regions smaller than 100 pixels.

In a PIVlab script you can give the pixel mask directly. `true` means masked out:

```matlab
mask_inpt = imread('piv_masks/pivlab/pairwise/pair_00001_1A_1B_mask.png') > 0;
```

Pass it to `piv.piv_FFTmulti` as `mask_inpt=mask_inpt`, as in `Example_scripts/PIVlab_process_commandline.m`.

## OpenPIV

`static_mask` in the settings is a boolean array with the size of the image. `True` means masked out. OpenPIV sets these pixels to 0 in both images and masks the vectors there.

One mask for all image pairs:

```python
import numpy as np
from openpiv import windef
from openpiv.settings import PIVSettings

settings = PIVSettings()
settings.filepath_images = "frames"
settings.save_path = "results"
settings.frame_pattern_a, settings.frame_pattern_b = "*A.tif", "*B.tif"
settings.static_mask = np.load("piv_masks/openpiv/image_001A_mask.npy")
windef.piv(settings)
```

If the object moves, join the masks of image A and image B, and run each pair with its own mask:

```python
settings.static_mask = np.load(mask_a) | np.load(mask_b)
```

Good to know:

* Keep the mask boolean. In version 0.27.1 a float mask also removes vectors far away from the object. The reason is a spline interpolation of the mask.
* In version 0.27.1 the mask must have the size of the region of interest if you set `settings.roi`.

## DaVis

### Write the mask into a new .im7

You need lvpyio from LaVision. It is free to use, but it is closed source and not part of this package.

```
pip install lvpyio
flowseg export masks --format davis --out piv_masks --source B00001.im7
```

If the mask is called `B00001_mask.png`, this writes `piv_masks/davis/B00001_masked.im7`. The source file is only read and never changed. The new file has the same pixels, scales and attributes, and a mask. In the DaVis mask 1 is valid and 0 is masked out. This is written in the source of lvpyio.

An `.im7` file often holds several images, for example 1A, 1B, 2A and 2B for two cameras.

* If all images are from one camera, one mask is used for all of them.
* If there are two cameras, one mask is not enough and you get an error. Choose the images in Python:

```python
from flow_segmentation import davis

images, cameras = davis.read_im7("B00001.im7")
print(cameras)
davis.write_masked_im7("B00001.im7", "B00001_masked.im7", mask, frames=[0, 1])
```

Here nonzero in `mask` means masked out. With `mode="zero"` the masked pixels are also set to 0. Use this if a processing step does not look at the mask.

What was tested: two recorded DaVis files (one camera and two cameras, double frame, from the ReadIM package) and small synthetic files. After writing and reading back, pixels, scales and attributes were equal and the mask was correct. Only the entries that lvpyio writes itself were different: file name, header type and lvpyio version.

What was not tested:

* DaVis did not open the new files. Please open one file in DaVis and look at the mask before you process a full set.
* It was not checked which DaVis versions read these files, and which processing steps use the mask.
* The demo file `Demo/DAVIS_im7_example/B00001.im7` could not be downloaded in the test workspace. The test runs on it by itself after `git lfs pull`.

### Without lvpyio

lvpyio 1.5.0 has wheels for Python 3.10 to 3.14 on Windows x64, Linux x86_64 (glibc 2.28 or newer) and macOS (Intel and Apple silicon). There is no source package, so it does not install on other platforms, for example Linux on ARM.

Then `davis` writes 16 bit TIFF masks with 1 = valid and 0 = masked out. You get the same files if your images are not `.im7`. The files look black in most viewers because the values are only 0 and 1. The import of these files in DaVis was not checked.

## Read masks back

`load_masks` reads `png`, `tif`, `npy` and `mat` masks, also masks from other programs. Black and white images (0 and 255) are fine.

```python
from flow_segmentation.export import load_masks

label_map = load_masks("masks")   # uint16 array (T, H, W)
```

Files are sorted in natural order, so `img2` comes before `img10`.
