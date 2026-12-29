"""The Python functions: segment_image and segment_sequence."""
from __future__ import annotations

import logging
import math
import os
import sys
from pathlib import Path

import numpy as np

from .io import Frames, UsageError, check_image_array, contrast_limits, read_image, to_rgb8
from .models import Predictor
from .result import MaskResult

log = logging.getLogger("flow_segmentation")
_reminded = False


def segment_image(image, *, text=None, points=None, point_labels=None, box=None,
                  model="large", device="auto") -> MaskResult:
    """Segment objects or flow structures in one image.

    image        : path or array (H, W) or (H, W, 3), 8 or 16 bit.
    text         : what to look for, for example "fingers" or "hand, arm".
    points       : [(x, y), ...] in pixels, origin top left. All points belong to one object.
    point_labels : 1 = inside the object, 0 = outside. Default: all 1.
    box          : (x0, y0, x1, y1) around one object.
    model        : tiny, small, base_plus or large.
    device       : auto, cuda, mps or cpu.

    Give a text, or points and/or a box. If the text finds nothing, the result
    has no objects and meta["warnings"] says so.
    """
    prompt = _check_prompt(text, points, point_labels, box)
    if isinstance(image, (str, Path)):
        source_files, raw = [Path(image)], read_image(image)
    else:
        source_files, raw = [], check_image_array(image)
    _check_inside(prompt, raw.shape[:2])
    limits = contrast_limits([raw])
    rgb = to_rgb8(raw, limits)

    predictor = Predictor(model, device)
    prompts, objects, text_scores = _find_objects(predictor, rgb, prompt)
    if objects:
        labels, scores = predictor.segment(rgb, **prompts)
        score_type = "SAM 2.1 predicted IoU"
    else:
        labels, scores, score_type = np.zeros(rgb.shape[:2], np.uint16), [], None
    if text_scores:
        scores, score_type = text_scores, "Grounding DINO box score"
    result = MaskResult(labels[None], objects=objects, scores=_round(scores))
    return _finish(result, predictor, prompt, prompts, source_files, limits, score_type)


def segment_sequence(frames, *, text=None, points=None, point_labels=None, box=None,
                     start_frame=0, model="large", device="auto") -> MaskResult:
    """Segment objects in one frame and follow them through a sequence.

    frames      : folder with images, list of paths, or array (T, H, W) or (T, H, W, 3).
                  Files in a folder are used in natural order (frame2 before frame10).
    start_frame : the frame the prompt belongs to, counted from 0. The objects are
                  followed forward from here, and also backward when it is not 0.

    The other arguments are the same as in segment_image.
    """
    prompt = _check_prompt(text, points, point_labels, box)
    frames = Frames(frames)
    if not 0 <= start_frame < len(frames):
        raise UsageError(
            f"start_frame is {start_frame}, but the sequence has {len(frames)} frames.",
            f"Use a number from 0 to {len(frames) - 1}.",
        )
    _check_inside(prompt, frames.size)

    predictor = Predictor(model, device)
    prompts, objects, text_scores = _find_objects(predictor, frames[start_frame], prompt)
    label_map = np.zeros((len(frames), *frames.size), np.uint16)
    scores, score_type = [], None
    if objects:
        score_type = "SAM 2.1 object score on the start frame"
        tracked = predictor.track(frames, start_frame=start_frame, **prompts)
        for count, (index, labels, frame_scores) in enumerate(tracked, start=1):
            label_map[index] = labels
            if index == start_frame:
                scores = frame_scores
            log.info("Frame %d of %d done", count, len(frames))
    if text_scores:
        scores, score_type = text_scores, "Grounding DINO box score"
    result = MaskResult(label_map, objects=objects, scores=_round(scores))
    result.meta["start_frame"] = start_frame
    return _finish(result, predictor, prompt, prompts, frames.source_files, frames.limits, score_type)


def _check_prompt(text, points, point_labels, box) -> dict:
    """Check the prompt before any model is loaded."""
    if text is not None:
        if points is not None or point_labels is not None or box is not None:
            raise UsageError("Use a text, or points and a box, not both.",
                             "Start with the text. If the mask is wrong, use points instead.")
        if not isinstance(text, str) or not text.strip(" .,;"):
            raise UsageError("The text prompt is empty.", 'Give a name, for example "fingers".')
        return {"text": text}
    if points is None and box is None:
        if point_labels is not None:
            raise UsageError("point_labels needs points.")
        raise UsageError("No prompt given.", "Give a text, one or more points, or a box.")

    prompt = {}
    if points is not None:
        array = _numbers(points, "points")
        if array.ndim == 1 and array.size == 2:
            array = array[None]
        if array.ndim != 2 or array.shape[1] != 2 or len(array) == 0:
            raise UsageError("points must be a list of (x, y).", "Example: points=[(120, 80), (300, 210)]")
        labels = [1] * len(array) if point_labels is None else np.asarray(point_labels).reshape(-1).tolist()
        if len(labels) != len(array):
            raise UsageError(f"There are {len(array)} points but {len(labels)} point_labels.")
        if any(label not in (0, 1) for label in labels):
            raise UsageError("point_labels must be 1 (inside) or 0 (outside).")
        if box is None and not any(labels):
            raise UsageError("All points are outside points.", "Add at least one point inside the object.")
        prompt["points"] = array.tolist()
        prompt["point_labels"] = [int(label) for label in labels]
    elif point_labels is not None:
        raise UsageError("point_labels needs points.")
    if box is not None:
        array = _numbers(box, "box")
        if array.shape != (4,):
            raise UsageError("box must be (x0, y0, x1, y1).", "One box per call.")
        x0, y0, x1, y1 = array.tolist()
        if x1 <= x0 or y1 <= y0:
            raise UsageError(f"The box ({x0:g}, {y0:g}, {x1:g}, {y1:g}) is empty.",
                             "x0, y0 is the top left corner and x1, y1 the bottom right corner.")
        prompt["box"] = [x0, y0, x1, y1]
    return prompt


def _numbers(values, name) -> np.ndarray:
    try:
        array = np.asarray(values, dtype=float)
    except (TypeError, ValueError):
        raise UsageError(f"{name} must hold only numbers.") from None
    if not np.isfinite(array).all():
        raise UsageError(f"{name} must hold only finite numbers.")
    return array


def _check_inside(prompt, size):
    height, width = size
    for x, y in prompt.get("points", []):
        if not (0 <= x < width and 0 <= y < height):
            raise UsageError(
                f"The point ({x:g}, {y:g}) is outside the image ({width} x {height} pixels).",
                "Points are x, y in pixels from the top left corner. x is the column, y is the row.",
            )
    if "box" in prompt:
        x0, y0, x1, y1 = prompt["box"]
        if x0 >= width or y0 >= height or x1 <= 0 or y1 <= 0:
            raise UsageError(f"The box is outside the image ({width} x {height} pixels).")
        prompt["box"] = [max(x0, 0.0), max(y0, 0.0), min(x1, float(width)), min(y1, float(height))]


def _find_objects(predictor, image, prompt):
    """Turn the prompt into one entry per object: prompts for SAM, names, text scores."""
    if "text" in prompt:
        boxes, scores, names = predictor.detect(image, prompt["text"])
        return {"boxes": boxes}, names, scores
    prompts = {}
    if "points" in prompt:
        prompts["points"] = [prompt["points"]]
        prompts["point_labels"] = [prompt["point_labels"]]
    if "box" in prompt:
        prompts["boxes"] = [prompt["box"]]
    return prompts, ["object"], []


def _round(scores):
    return [round(float(s), 4) if math.isfinite(s) else 0.0 for s in scores]


def _finish(result, predictor, prompt, prompts, source_files, limits, score_type) -> MaskResult:
    from . import __version__

    if source_files:
        result.names = [Path(p).stem for p in source_files]
    else:
        result.names = [f"frame_{index:05d}" for index in range(len(result.label_map))]
    result.meta.update(
        prompt=prompt,
        boxes=prompts.get("boxes") or [],
        model=predictor.source,
        detector=predictor.detector_source if "text" in prompt else None,
        device=predictor.device,
        source_files=[str(p) for p in source_files],
        contrast_limits=limits,
        score_type=score_type,
        version=__version__,
        warnings=_warnings(result, prompt),
    )
    _remind_once()
    return result


def _warnings(result, prompt) -> list[str]:
    if not result.objects:
        return [f"Nothing found for the text '{prompt['text']}'."]
    found = []
    label_map = result.label_map
    frames = len(label_map)
    present = np.zeros((frames, len(result.objects) + 1), bool)
    for index, frame in enumerate(label_map):
        present[index, np.unique(frame)] = True
    for number, name in enumerate(result.objects, start=1):
        missing = np.flatnonzero(~present[:, number])
        if len(missing) == frames:
            found.append(f"Object {number} ({name}) has no pixels.")
        elif len(missing):
            found.append(f"Object {number} ({name}) has no pixels in {len(missing)} of {frames} frames, "
                         f"first in frame {missing[0]}.")
    return found


def _remind_once():
    """Print the citation line once per run, on stderr."""
    global _reminded
    if _reminded or os.environ.get("FLOWSEG_NO_CITE") == "1":
        return
    from .citation import reminder

    _reminded = True
    print(reminder(), file=sys.stderr)
