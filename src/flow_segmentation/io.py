"""Read images, sequences and saved masks.

Contrast of the images
----------------------
SAM 2.1 was trained on 8 bit colour photos. PIV cameras often write 10, 12 or
16 bit gray images in a 16 bit file, and the used part of the range is small.
Images that are not 8 bit are therefore stretched to 8 bit:

    value = (raw - low) / (high - low) * 255, clipped to 0..255

low and high are the 0.5 and 99.5 percentiles of the raw values. For a sequence
the same low and high are used for all frames (from up to 9 frames spread over
the sequence), so the brightness does not jump from frame to frame.
8 bit images are used as they are. Your files are never changed.
"""
from __future__ import annotations

import warnings
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from .export import IMAGE_SUFFIXES, natural_key

PERCENTILES = (0.5, 99.5)
_LIMIT_FRAMES = 9


class FlowSegError(RuntimeError):
    """An error with a hint that tells the user what to do next."""

    def __init__(self, message: str, hint: str = ""):
        super().__init__(message)
        self.hint = hint

    def __str__(self):
        message = super().__str__()
        return f"{message} {self.hint}" if self.hint else message

    @property
    def message(self) -> str:
        return super().__str__()


class UsageError(FlowSegError, ValueError):
    """A wrong option or prompt. The command line returns exit code 2."""


def list_images(folder) -> list[Path]:
    """All images in a folder in natural order. Hidden files are skipped."""
    folder = Path(folder)
    if not folder.exists():
        raise FlowSegError(f"Folder not found: {folder}.", "Check the path.")
    if not folder.is_dir():
        raise FlowSegError(
            f"Not a folder: {folder}.",
            "A sequence is a folder with one image file per frame. For one image use segment_image or `flowseg image`.",
        )
    files = sorted(
        (p for p in folder.iterdir()
         if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES and not p.name.startswith(".")),
        key=lambda p: natural_key(p.name),
    )
    if not files:
        raise FlowSegError(
            f"No images found in {folder}.",
            "Supported files: " + ", ".join(sorted(IMAGE_SUFFIXES)) + ".",
        )
    return files


def read_image(path) -> np.ndarray:
    """Read one image file without changing its values. Returns (H, W) or (H, W, 3).

    From a file with several images (.im7 or multipage tif) the first one is used.
    """
    from PIL import Image, UnidentifiedImageError

    path = Path(path)
    if not path.exists():
        raise FlowSegError(f"Image not found: {path}.", "Check the path.")
    if path.is_dir():
        raise FlowSegError(
            f"{path} is a folder, not an image.",
            "For a folder of frames use segment_sequence or `flowseg video`.",
        )
    if path.suffix.lower() not in IMAGE_SUFFIXES:
        raise FlowSegError(
            f"Cannot read {path.suffix or 'this kind of'} files: {path}.",
            "Save the image as 8 or 16 bit png or tif first.",
        )
    if path.suffix.lower() == ".im7":
        return _read_im7(path)
    try:
        with Image.open(path) as image:
            if getattr(image, "n_frames", 1) > 1:
                warnings.warn("A file holds several images. Only the first one is used.", stacklevel=2)
            if image.mode in ("L", "RGB", "F") or image.mode.startswith("I"):
                pass
            elif image.mode in ("1", "LA", "La"):
                image = image.convert("L")
            else:
                image = image.convert("RGB")
            return np.array(image)
    except (UnidentifiedImageError, OSError, SyntaxError) as error:
        raise FlowSegError(
            f"Cannot read the image {path} ({error}).",
            "Save it again as 8 or 16 bit gray png or tif.",
        ) from error


def _read_im7(path) -> np.ndarray:
    from . import davis

    try:
        images, names = davis.read_im7(path)
    except davis.DavisError as error:
        raise FlowSegError(str(error)) from error
    if len(images) > 1:
        warnings.warn(
            f"The .im7 files hold several images ({', '.join(names)}). Only the first one is used.",
            stacklevel=3,
        )
    return check_image_array(images[0])


def check_image_array(array) -> np.ndarray:
    """Return an (H, W) or (H, W, 3) array or raise a clear error."""
    array = np.asarray(array)
    if array.ndim == 3 and array.shape[2] == 1:
        array = array[:, :, 0]
    if array.ndim == 3 and array.shape[2] == 4:
        array = array[:, :, :3]
    if array.size == 0 or not (array.ndim == 2 or (array.ndim == 3 and array.shape[2] == 3)):
        raise UsageError(
            f"One image must have shape (H, W) or (H, W, 3), got {array.shape}.",
            "For a stack of frames (T, H, W) use segment_sequence.",
        )
    if array.dtype != bool and not (np.issubdtype(array.dtype, np.integer) or np.issubdtype(array.dtype, np.floating)):
        raise UsageError(f"Image values of type {array.dtype} are not supported.", "Use integers or floats.")
    return array


def contrast_limits(arrays) -> tuple[float, float] | None:
    """Low and high value for the stretch, or None when no stretch is needed (8 bit)."""
    values = []
    for array in arrays:
        if array.dtype in (np.uint8, bool):
            continue
        array = array[np.isfinite(array)] if array.dtype.kind == "f" else array
        if array.size:
            values.append(np.percentile(array, (*PERCENTILES, 0, 100)))
    if not values:
        return None
    low, high, smallest, largest = np.array(values).T
    low, high = float(low.min()), float(high.max())
    if high <= low:  # nearly all pixels have the same value
        low, high = float(smallest.min()), float(largest.max())
    return low, high


def to_rgb8(array: np.ndarray, limits: tuple[float, float] | None = None) -> np.ndarray:
    """Convert an image to (H, W, 3) uint8. See the top of this file for the stretch."""
    if array.dtype == bool:
        array = array.astype(np.uint8) * 255
    elif array.dtype != np.uint8:
        low, high = limits or contrast_limits([array]) or (0.0, 1.0)
        scale = 255.0 / (high - low) if high > low else 0.0
        array = np.nan_to_num(array.astype(np.float32), nan=low, posinf=high, neginf=low)
        array = np.clip((array - low) * scale, 0, 255).round().astype(np.uint8)
    if array.ndim == 2:
        array = np.repeat(array[:, :, None], 3, axis=2)
    return np.ascontiguousarray(array)


class Frames(Sequence):
    """Frames of a sequence as RGB uint8 images. Files are read one by one when needed."""

    def __init__(self, frames):
        self.source_files: list[Path] = []
        self._array = None
        if isinstance(frames, (str, Path)):
            self.source_files = list_images(frames)
        elif isinstance(frames, np.ndarray):
            self._array = self._check_stack(frames)
        else:
            frames = list(frames)
            if not frames:
                raise UsageError("The sequence has no frames.", "Give a folder, a list of files or an array.")
            if all(isinstance(f, (str, Path)) for f in frames):
                self.source_files = [Path(f) for f in frames]
            else:
                arrays = [check_image_array(f) for f in frames]
                if len({a.shape for a in arrays}) > 1:
                    raise UsageError("All frames must have the same size.")
                self._array = np.stack(arrays)

        count = len(self)
        picks = np.unique(np.linspace(0, count - 1, min(count, _LIMIT_FRAMES)).round().astype(int))
        first = self._raw(0)
        self.size = first.shape[:2]
        self.limits = contrast_limits(self._raw(i) for i in picks)

    @staticmethod
    def _check_stack(array: np.ndarray) -> np.ndarray:
        if array.ndim == 4 and array.shape[3] == 4:
            array = array[..., :3]
        looks_like_one_image = array.ndim == 3 and array.shape[2] in (3, 4)
        if array.size == 0 or looks_like_one_image or not (
            array.ndim == 3 or (array.ndim == 4 and array.shape[3] == 3)
        ):
            raise UsageError(
                f"A sequence must have shape (T, H, W) or (T, H, W, 3), got {array.shape}.",
                "For one image use segment_image.",
            )
        check_image_array(array[0])
        return array

    def _raw(self, index: int) -> np.ndarray:
        if self._array is not None:
            return self._array[index]
        return read_image(self.source_files[index])

    def __len__(self):
        return len(self.source_files) if self._array is None else len(self._array)

    def __getitem__(self, index: int) -> np.ndarray:
        raw = self._raw(index)
        if raw.shape[:2] != self.size:
            raise FlowSegError(
                f"Frame {self.source_files[index].name} is {raw.shape[1]} x {raw.shape[0]} pixels, "
                f"but the first frame is {self.size[1]} x {self.size[0]}.",
                "All frames must have the same size. Is there another image in the folder?",
            )
        return to_rgb8(raw, self.limits)
