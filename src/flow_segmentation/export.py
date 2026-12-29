"""Write masks in the file types that PIV tools read, and read masks back.

Every format goes into its own folder: out_dir/png, out_dir/pivlab and so on.

png, npy, mat and tif keep the object numbers: 0 = background, 1..N = objects.
pivlab, openpiv and davis are made for one tool. They mask OUT the object.
With invert=True the object is kept and everything around it is masked out.
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path

import numpy as np
from PIL import Image, ImageSequence

from . import davis

FORMATS = {
    "png": "One PNG per image, pixel value = object number, shown in colour",
    "npy": "One NumPy file masks.npy, uint16 array (T, H, W) with object numbers",
    "mat": "One MATLAB file masks.mat, label_map is (H, W, T) with object numbers",
    "tif": "One 16 bit TIFF per image, pixel value = object number",
    "overlay": "One PNG per image with the mask drawn on it, to check by eye (needs the images)",
    "pivlab": "Black and white PNG per image pair for the PIVlab button Import pixel mask, "
    "white = masked out",
    "openpiv": "One boolean NumPy file per image for the static_mask of OpenPIV, True = masked out",
    "davis": "New .im7 files with a DaVis mask if the images are .im7 and lvpyio is installed, "
    "otherwise 16 bit TIFF, 0 = masked out",
}

IMAGE_SUFFIXES = (".png", ".tif", ".tiff", ".bmp", ".jpg", ".jpeg", ".im7")
_LABEL_FORMATS = ("png", "npy", "tif", "mat")
_COLOURS = np.array(
    [
        (255, 255, 255), (255, 120, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66),
        (0, 114, 178), (200, 30, 40), (204, 121, 167), (150, 90, 220), (120, 200, 80),
    ],
    dtype=np.uint8,
)  # fmt: skip


def natural_key(name):
    """Sort key that puts img2 before img10."""
    parts = re.split(r"(\d+)", str(name).lower())
    return [(0, int(p), "") if p.isdecimal() else (1, 0, p) for p in parts if p]


# ---------------------------------------------------------------- input checks


def _check_label_map(label_map) -> np.ndarray:
    labels = np.asarray(label_map)
    if labels.ndim == 2:
        labels = labels[None]
    if labels.ndim != 3 or 0 in labels.shape:
        raise ValueError(f"label_map must be (H, W) or (T, H, W), not {labels.shape}.")
    if labels.dtype != bool and not np.issubdtype(labels.dtype, np.integer):
        raise ValueError(f"label_map must hold whole numbers or booleans, not {labels.dtype}.")
    if labels.dtype != bool and (labels.min() < 0 or labels.max() > 65535):
        raise ValueError("Object numbers must be between 0 and 65535.")
    return labels.astype(np.uint16)


def _list_sources(source_files) -> list[Path]:
    if source_files is None:
        return []
    if isinstance(source_files, (str, os.PathLike)):
        path = Path(source_files)
        if path.is_dir():
            files = [p for p in path.iterdir() if p.suffix.lower() in IMAGE_SUFFIXES]
            if not files:
                raise FileNotFoundError(f"No images found in {path}")
            return sorted(files, key=lambda p: natural_key(p.name))
        source_files = [path]
    files = [Path(p) for p in source_files]
    for path in files:
        if not path.is_file():
            raise FileNotFoundError(f"Source image not found: {path}")
    return files


def _frame_names(count, names, sources) -> list[str]:
    """One file name per frame, all different, and in frame order when sorted."""
    if names is not None:
        names = [names] if isinstance(names, (str, os.PathLike)) else list(names)
        if len(names) != count:
            raise ValueError(
                f"names needs one name per frame: {count} frames, but {len(names)} names."
            )
        stems = [re.split(r"[\\/]", str(name))[-1] for name in names]
    elif len(sources) == count:
        stems = [path.name for path in sources]
    else:
        stems = [f"frame_{i:05d}" for i in range(count)]
    known = (*IMAGE_SUFFIXES, ".npy", ".mat")
    stems = [s[: -len(Path(s).suffix)] if Path(s).suffix.lower() in known else s for s in stems]
    stems = [re.sub(r'[<>:"|?*\x00-\x1f]', "_", s) or "frame" for s in stems]
    keys = [natural_key(f"{s}_mask.png") for s in stems]
    if any(a >= b for a, b in zip(keys, keys[1:])):
        stems = [f"{i:05d}_{s}" for i, s in enumerate(stems)]
    return stems


# --------------------------------------------------------------------- writers


class _Writer:
    """Folder of one format. Never writes on top of a source image."""

    def __init__(self, folder: Path, sources):
        self.folder = folder
        self.sources = {os.path.realpath(p) for p in sources}
        self.written: list[Path] = []
        folder.mkdir(parents=True, exist_ok=True)

    def path(self, name, subfolder="") -> Path:
        path = self.folder / subfolder / name
        if os.path.realpath(path) in self.sources:
            raise ValueError(f"This would overwrite a source file: {path}. Use another out_dir.")
        path.parent.mkdir(parents=True, exist_ok=True)
        self.written.append(path)
        return path

    def warn_old_files(self):
        folders = {path.parent for path in self.written}
        old = {p for f in folders for p in f.iterdir() if p.is_file()} - set(self.written)
        if old:
            warnings.warn(
                f"{self.folder} also holds {len(old)} older files, for example "
                f"{sorted(old)[0].name}. Do not mix them with the new masks.",
                stacklevel=3,
            )


def _write_png(writer, labels, stems, sources):
    for frame, stem in zip(labels, stems):
        path = writer.path(f"{stem}_mask.png")
        if labels.max() > 255:
            Image.fromarray(frame).save(path)
            continue
        image = Image.fromarray(frame.astype(np.uint8))
        colours = _COLOURS[np.r_[0, np.arange(255) % (len(_COLOURS) - 1) + 1]]
        colours[0], colours[1] = 0, 255
        image.putpalette(colours.tobytes())
        image.save(path)


def _write_tif(writer, labels, stems, sources):
    for frame, stem in zip(labels, stems):
        Image.fromarray(frame).save(writer.path(f"{stem}_mask.tif"))


def _write_npy(writer, labels, stems, sources):
    np.save(writer.path("masks.npy"), labels, allow_pickle=False)


def _write_mat(writer, labels, stems, sources):
    from scipy.io import savemat

    if labels.nbytes >= 2**31:
        raise ValueError("The masks are too large for a MATLAB 5 file. Use png, tif or npy.")
    data = {
        "label_map": np.moveaxis(labels, 0, 2),
        "names": np.array(stems, dtype=object),
    }
    savemat(writer.path("masks.mat"), data, do_compression=True)


def _write_overlay(writer, labels, stems, sources):
    # The images come first in zip, so that a wrong number of images is noticed.
    for image, frame, stem in zip(_source_images(sources, labels), labels, stems):
        gray = image.astype(np.float32)
        low, high = np.percentile(gray, (0.5, 99.5))
        if high <= low:
            low, high = float(gray.min()), max(float(gray.max()), float(gray.min()) + 1)
        gray = np.clip((gray - low) / (high - low), 0, 1) * 255
        if gray.ndim == 2:
            gray = np.repeat(gray[..., None], 3, axis=2)
        colours = _COLOURS[1:].astype(np.float32)[(frame.astype(int) - 1) % (len(_COLOURS) - 1)]
        # The object gets a gray copy of the image below the colour. On a blue or cyan
        # image the colour would otherwise turn into green.
        inside = frame > 0
        edge = np.zeros(frame.shape, bool)
        edge[1:] |= frame[1:] != frame[:-1]
        edge[:-1] |= frame[1:] != frame[:-1]
        edge[:, 1:] |= frame[:, 1:] != frame[:, :-1]
        edge[:, :-1] |= frame[:, 1:] != frame[:, :-1]
        weight = np.where(edge, 1.0, 0.55)[..., None]
        tinted = gray.mean(axis=2, keepdims=True) * (1 - weight) + colours * weight
        mixed = np.where(inside[..., None], tinted, gray)
        Image.fromarray(mixed.astype(np.uint8)).save(writer.path(f"{stem}_overlay.png"))


def _write_pivlab(writer, labels, stems, sources):
    # PIVlab holds one mask per image pair and uses it for both images A and B.
    # Always 0 and 255: PIVlab finds its own threshold, so object numbers would be lost.
    masked = labels > 0

    def save(mask, name, subfolder=""):
        image = Image.fromarray(np.where(mask, 255, 0).astype(np.uint8))
        image.save(writer.path(name, subfolder))

    count = len(masked)
    if count == 1:
        save(masked[0], f"{stems[0]}_mask.png")
        return
    if count % 2:
        warnings.warn(
            f"{count} images is an odd number. The last image has no partner in "
            "pivlab/pairwise and is left out there, as in PIVlab.",
            stacklevel=3,
        )
    for subfolder, step in (("pairwise", 2), ("time_resolved", 1)):
        for number, first in enumerate(range(0, count - 1, step), start=1):
            both = masked[first] | masked[first + 1]
            name = f"pair_{number:05d}_{stems[first]}_{stems[first + 1]}_mask.png"
            save(both, name, subfolder)


def _write_openpiv(writer, labels, stems, sources):
    # Boolean on purpose. OpenPIV 0.27.1 interpolates the mask with a spline, and a
    # float mask then removes vectors that are far from the object.
    for frame, stem in zip(labels, stems):
        np.save(writer.path(f"{stem}_mask.npy"), frame > 0, allow_pickle=False)


def _write_davis(writer, labels, stems, sources):
    im7 = [path for path in sources if davis.is_im7(path)]
    reason = "The source images are not .im7 files."
    if im7:
        if len(im7) != len(sources):
            raise ValueError("source_files mixes .im7 and other images.")
        if davis.is_available():
            for path, mask, stem in _split_over_im7(im7, labels, stems):
                target = writer.path(f"{stem}_masked.im7")
                davis.write_masked_im7(path, target, mask, overwrite=True)
            return
        reason = davis.LVPYIO_HINT
    warnings.warn(
        f"No .im7 written, but 16 bit TIFF masks (1 = valid, 0 = masked out). {reason}",
        stacklevel=3,
    )
    for frame, stem in zip(labels, stems):
        valid = (frame == 0).astype(np.uint16)
        Image.fromarray(valid).save(writer.path(f"{stem}_mask.tif"))


def _split_over_im7(files, labels, stems):
    """Yield (file, mask, name). One mask per file, or one mask per frame in the files."""
    if len(labels) == len(files):
        yield from zip(files, labels, stems)
        return
    counts = [len(davis.read_im7(path)[0]) for path in files]
    if sum(counts) != len(labels):
        raise ValueError(
            f"There are {len(labels)} masks, but {len(files)} .im7 files with "
            f"{sum(counts)} frames in total. Give one mask per file or one per frame."
        )
    names = _frame_names(len(files), None, files)
    start = 0
    for path, count, name in zip(files, counts, names):
        yield path, labels[start : start + count], name
        start += count


def _source_images(sources, labels):
    """Yield one image per mask. Multipage TIFF and .im7 files can hold several."""
    count, shape = len(labels), labels.shape[1:]

    def images():
        for path in sources:
            if davis.is_im7(path):
                frames = davis.read_im7(path)[0]
                yield from frames[:1] if len(sources) == count else frames
            else:
                with Image.open(path) as image:
                    pages = getattr(image, "n_frames", 1)
                    for page in range(1 if len(sources) == count else pages):
                        image.seek(page)
                        colour = image.mode in ("RGB", "RGBA", "P", "CMYK", "LA", "YCbCr")
                        yield np.array(image.convert("RGB") if colour else image)

    number = 0
    for image in images():
        if number < count and image.shape[:2] != shape:
            raise ValueError(f"Source image {number} is {image.shape[:2]}, the mask is {shape}.")
        if number < count:
            yield image
        number += 1
    if number != count:
        raise ValueError(f"There are {count} masks but {number} source images.")


_WRITERS = {
    "png": _write_png,
    "npy": _write_npy,
    "mat": _write_mat,
    "tif": _write_tif,
    "overlay": _write_overlay,
    "pivlab": _write_pivlab,
    "openpiv": _write_openpiv,
    "davis": _write_davis,
}


def export_masks(
    label_map, out_dir, names=None, formats=("png",), invert=False, source_files=None
) -> list[Path]:
    """Write a label map as mask files. Returns the paths of all files written.

    label_map : (T, H, W) or (H, W), 0 = background, 1..N = objects. Boolean is fine.
    out_dir : each format gets its own folder in here, for example out_dir/pivlab.
    names : one name per frame (not per object). Default: names of the source files.
    formats : one name or a list of names, see FORMATS.
    invert : False: the PIV formats mask OUT the objects. True: they keep only the
        objects. png, npy, mat, tif and overlay then hold the area around the
        objects as object 1.
    source_files : the images of the masks: a file, a folder or a list. Needed for
        overlay and for .im7 output. These files are only read, never changed.
    """
    labels = _check_label_map(label_map)
    formats = [formats] if isinstance(formats, str) else list(formats)
    formats = list(dict.fromkeys(str(f).strip().lower() for f in formats))
    unknown = [f for f in formats if f not in FORMATS]
    if unknown or not formats:
        raise ValueError(f"Unknown format {unknown}. Choose from: {', '.join(FORMATS)}.")
    sources = _list_sources(source_files)
    if "overlay" in formats and not sources:
        raise ValueError(
            "The format overlay needs the images. Give source_files "
            "(command line: --source FILE_OR_FOLDER)."
        )
    stems = _frame_names(len(labels), names, sources)
    if invert:
        labels = (labels == 0).astype(np.uint16)

    written: list[Path] = []
    for name in formats:
        writer = _Writer(Path(out_dir) / name, sources)
        _WRITERS[name](writer, labels, stems, sources)
        writer.warn_old_files()
        written += writer.written
    return written


# --------------------------------------------------------------------- readers


def mask_files(path) -> list[Path]:
    """The mask files that load_masks reads for this path, in frame order."""
    path = Path(path)
    if path.is_file():
        return [path]
    if not path.is_dir():
        raise FileNotFoundError(f"Masks not found: {path}")
    groups = {
        "png": (".png",), "tif": (".tif", ".tiff"), "npy": (".npy",), "mat": (".mat",)
    }  # fmt: skip
    files = [p for p in path.iterdir() if p.is_file() and not p.name.startswith(".")]
    found = {
        kind: [p for p in files if p.suffix.lower() in suffixes]
        for kind, suffixes in groups.items()
    }
    found = {kind: group for kind, group in found.items() if group}
    if len(found) > 1:
        raise ValueError(f"{path} holds different mask types: {', '.join(found)}. Give one file.")
    if found:
        return sorted(next(iter(found.values())), key=lambda p: natural_key(p.name))
    for kind in _LABEL_FORMATS:
        if (path / kind).is_dir():
            return mask_files(path / kind)
    raise FileNotFoundError(f"No png, tif, npy or mat masks in {path}")


def mask_names(path) -> list[str] | None:
    """Frame names of saved masks without the ending _mask, for names= of export_masks.

    None if the files do not hold one name per frame.
    """
    files = mask_files(path)
    if files[0].suffix.lower() == ".mat":
        from scipy.io import loadmat

        names = _read_mat_file(files[0], loadmat).get("names")
        return None if names is None else [str(np.ravel(n)[0]) for n in np.ravel(names)]
    if len(files) == 1 and len(_read_stack(files[0])) > 1:
        return None
    return [re.sub(r"_mask$", "", p.stem) for p in files]


def load_masks(path) -> np.ndarray:
    """Read png, tif, npy or mat masks into a uint16 label map (T, H, W).

    path : one file, a folder with one file per frame, or the out_dir of an earlier
    export (then png, npy, tif or mat is used, in this order). Files are sorted in
    natural order. Black and white masks (0 and 255) become 0 and 1.
    The values are read as they are. An inverted mask stays inverted.
    """
    files = mask_files(path)
    stacks = [_read_stack(file) for file in files]
    shape = stacks[0].shape[1:]
    for file, stack in zip(files, stacks):
        if stack.shape[1:] != shape:
            raise ValueError(f"{file} is {stack.shape[1:]}, but {files[0]} is {shape}.")
    dtypes = {stack.dtype for stack in stacks}
    labels = np.concatenate(stacks)
    if labels.dtype != bool and labels.min() < 0:
        raise ValueError(f"Negative values in {path}. This is not a mask.")
    values = np.unique(labels)
    top = values[-1]
    if len(dtypes) == 1 and len(values[values != 0]) == 1 and top in (255, 65535):
        labels = labels != 0
    elif top > 65535:
        raise ValueError(f"Values up to {top} in {path}. Object numbers end at 65535.")
    return labels.astype(np.uint16)


def _read_stack(file: Path) -> np.ndarray:
    suffix = file.suffix.lower()
    if suffix == ".npy":
        stack = np.load(file, allow_pickle=False)
    elif suffix == ".mat":
        stack = _read_mat(file)
    elif suffix in (".png", ".tif", ".tiff"):
        with Image.open(file) as image:
            stack = np.stack([_read_page(page, file) for page in ImageSequence.Iterator(image)])
    else:
        raise ValueError(f"Cannot read {file}. Masks must be png, tif, npy or mat.")
    if stack.ndim == 2:
        stack = stack[None]
    if stack.ndim != 3 or 0 in stack.shape:
        raise ValueError(f"{file} has shape {stack.shape}. Expected (H, W) or (T, H, W).")
    if stack.dtype.kind == "f" and np.array_equal(stack, np.round(stack)):
        stack = stack.astype(np.int64)
    if stack.dtype.kind not in "bui":
        raise ValueError(f"{file} holds {stack.dtype} values and not object numbers.")
    return stack


def _read_page(image, file) -> np.ndarray:
    """Pixel values of one page. For a palette image these are the object numbers."""
    page = np.array(image)
    if page.ndim == 3:
        colour = page[..., :3] if page.shape[2] >= 3 else page[..., :1]
        if (colour != colour[..., :1]).any():
            raise ValueError(f"{file} is a colour image and not a mask.")
        page = colour[..., 0]
    if image.mode == "L" and len(np.unique(page)) > 64:
        warnings.warn(f"{file} has many gray levels. Is it an image and not a mask?", stacklevel=4)
    return page


def _read_mat_file(file, loadmat) -> dict:
    try:
        content = loadmat(file)
    except NotImplementedError as err:
        raise ValueError(
            f"{file} is a MATLAB 7.3 file. Save it again in MATLAB with: save(file, '-v7')"
        ) from err
    return {k: v for k, v in content.items() if not k.startswith("__")}


def _read_mat(file: Path) -> np.ndarray:
    from scipy.io import loadmat

    content = _read_mat_file(file, loadmat)
    if "label_map" in content:
        array = content["label_map"]
    elif "masks" in content and np.ndim(content["masks"]) == 3:
        array = content["masks"]
        if array.shape[0] < min(array.shape[1:]):
            # Files of the older Scripts/Save_masks.py: (objects, H, W) of one image.
            objects = array
            array = np.zeros(objects.shape[1:], np.uint16)
            for number, mask in enumerate(objects, start=1):
                array[mask != 0] = number
    else:
        arrays = [v for v in content.values() if v.dtype.kind in "buif" and min(v.shape) > 1]
        if len(arrays) != 1:
            raise ValueError(f"{file} needs one mask variable. It holds: {', '.join(content)}")
        array = arrays[0]
    return np.moveaxis(array, 2, 0) if array.ndim == 3 else array
