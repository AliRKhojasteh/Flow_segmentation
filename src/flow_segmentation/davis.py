"""Read LaVision DaVis .im7 images and write masks back to new .im7 files.

The work is done by lvpyio, the reader and writer of LaVision. It is not
installed by default because it is closed source and has no wheels for some
platforms. Install it with ``pip install lvpyio``.

In a DaVis buffer the mask is a component called MASK next to PIXEL.
There 1 means valid pixel and 0 means masked out. In this module a mask argument
is the other way around: nonzero means masked out. The conversion is done here.
"""

from __future__ import annotations

import os
import re
from pathlib import Path

import numpy as np

LVPYIO_HINT = (
    "Reading and writing .im7 needs lvpyio 1.5 or newer from LaVision (pip install lvpyio). "
    "It has wheels for Python 3.10 to 3.14 on Windows x64, Linux x86_64 (glibc 2.28 or newer) "
    "and macOS (Intel and Apple silicon). There is no source package, so it does not run on "
    "other platforms such as Linux on ARM or Alpine."
)


class DavisError(RuntimeError):
    """A .im7 file could not be read or written."""


def _load_lvpyio():
    try:
        import lvpyio
    except (ImportError, OSError) as err:
        raise DavisError(f"lvpyio cannot be loaded ({err}). {LVPYIO_HINT}") from err
    if not hasattr(lvpyio, "Component") or not hasattr(lvpyio, "write_buffer"):
        raise DavisError(f"This version of lvpyio is too old. {LVPYIO_HINT}")
    return lvpyio


def is_available() -> bool:
    """True if lvpyio can be loaded on this computer."""
    try:
        _load_lvpyio()
    except DavisError:
        return False
    return True


def is_im7(path) -> bool:
    return Path(path).suffix.lower() == ".im7"


def _is_lfs_pointer(path) -> bool:
    with open(path, "rb") as stream:
        return stream.read(40).startswith(b"version https://git-lfs")


def _read_buffer(path):
    lvpyio = _load_lvpyio()
    path = Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"File not found: {path}")
    if _is_lfs_pointer(path):
        raise DavisError(f"{path} is only a Git LFS pointer and not the image. Run: git lfs pull")
    try:
        buffer = lvpyio.read_buffer(str(path))
    except Exception as err:
        raise DavisError(f"lvpyio could not read {path}: {err}") from err
    if any("PIXEL" not in frame.components for frame in buffer):
        raise DavisError(f"{path} holds vectors and not images.")
    return buffer


def _camera(frame) -> str | None:
    """Camera number of a frame, for example "1" for the CameraName "1A: Imager"."""
    name = str(frame.attributes.get("CameraName", "")).strip()
    match = re.match(r"(\d+)\s*[A-Za-z]?\s*:", name)
    return match.group(1) if match else (name or None)


def read_im7(path) -> tuple[list[np.ndarray], list[str]]:
    """Read the images of one .im7 file.

    Returns the raw pixel arrays (first plane of every frame, rows by columns)
    and the CameraName of every frame. A double frame recording with two cameras
    usually gives four frames, named 1A, 1B, 2A and 2B.
    """
    buffer = _read_buffer(path)
    images = [np.array(frame.images[0]) for frame in buffer]
    return images, [str(frame.attributes.get("CameraName", "")) for frame in buffer]


def _choose_frames(buffer, frames, path) -> list[int]:
    count = len(buffer)
    if frames is not None:
        chosen = [frames] if isinstance(frames, (int, np.integer)) else list(frames)
        if not chosen or len(set(chosen)) != len(chosen):
            raise ValueError("frames must be a list of different frame numbers.")
        if any(not 0 <= f < count for f in chosen):
            raise ValueError(f"{path} has frames 0 to {count - 1}, but frames={chosen}.")
        return [int(f) for f in chosen]
    cameras = [_camera(frame) for frame in buffer]
    if count > 1 and (None in cameras or len(set(cameras)) > 1):
        names = [frame.attributes.get("CameraName", "no name") for frame in buffer]
        raise ValueError(
            f"{path} has {count} frames and it is not clear that they are from one camera: "
            f"{names}. One mask does not fit two cameras. Give the frame numbers, for example "
            "flow_segmentation.davis.write_masked_im7(source, target, mask, frames=[0, 1])."
        )
    return list(range(count))


def write_masked_im7(
    source, target, mask, frames=None, mode="attach", keep_existing=True, overwrite=False
) -> Path:
    """Write a copy of an .im7 file with a mask. The source file is never changed.

    mask : (H, W), used for all chosen frames, or (F, H, W), one mask per chosen
        frame. Nonzero or True = masked OUT.
    frames : frame numbers in the file, counted from 0. By default all frames,
        which is only allowed for one mask if all frames are from the same camera.
        Frames that are not chosen stay valid.
    mode : "attach" adds the DaVis mask and keeps all pixel values.
        "zero" also sets the masked pixels to 0.
    keep_existing : pixels that were already masked in the source stay masked.
    overwrite : allow to replace an existing target. The source is always refused.
    """
    if mode not in ("attach", "zero"):
        raise ValueError(f'mode must be "attach" or "zero", not {mode!r}.')
    source, target = Path(source), Path(target)
    if not is_im7(target):
        raise ValueError(f"The target must end with .im7: {target}")
    if target.exists():
        if source.exists() and os.path.samefile(source, target):
            raise ValueError(f"The target is the source file. It is not overwritten: {source}")
        if not overwrite:
            raise FileExistsError(f"The target exists already: {target}")

    lvpyio = _load_lvpyio()
    buffer = _read_buffer(source)
    shape = tuple(buffer[0].shape)
    out = np.asarray(mask) != 0
    if out.ndim == 3 and frames is None:
        frames = range(len(buffer))
    chosen = _choose_frames(buffer, frames, source)
    if out.ndim == 2:
        out = np.broadcast_to(out, (len(chosen), *out.shape))
    if out.ndim != 3 or out.shape[0] != len(chosen):
        raise ValueError(
            f"mask has shape {np.shape(mask)}, but {len(chosen)} frames of {source} are chosen."
        )
    if out.shape[1:] != shape:
        raise ValueError(f"mask is {out.shape[1:]} pixels, but {source} is {shape}.")

    masked_out = dict(zip(chosen, out))
    for number, frame in enumerate(buffer):
        off = masked_out.get(number)
        planes = []
        for plane, old in enumerate(frame.masks):
            valid = np.ones(shape, np.uint8) if off is None else (~off).astype(np.uint8)
            if keep_existing or off is None:
                valid &= (np.asarray(old) != 0).astype(np.uint8)
            planes.append(valid)
            if mode == "zero" and off is not None:
                pixels = np.array(frame.images[plane])
                pixels[off] = 0
                frame.components["PIXEL"].planes[plane] = pixels
        frame.components["MASK"] = lvpyio.Component(lvpyio.Scale(1.0, 0.0, "Valid", "Mask"), planes)

    target.parent.mkdir(parents=True, exist_ok=True)
    try:
        lvpyio.write_buffer(buffer, str(target))
    except Exception as err:
        raise DavisError(f"lvpyio could not write {target}: {err}") from err
    return target
