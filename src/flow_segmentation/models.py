"""SAM 2.1 and Grounding DINO through Hugging Face transformers.

torch and transformers are imported only when a model is needed.
"""
from __future__ import annotations

import logging
import os
from functools import lru_cache
from pathlib import Path

import numpy as np

from .io import FlowSegError, UsageError

log = logging.getLogger("flow_segmentation")

SAM_MODELS = {
    "tiny": "facebook/sam2.1-hiera-tiny",
    "small": "facebook/sam2.1-hiera-small",
    "base_plus": "facebook/sam2.1-hiera-base-plus",
    "large": "facebook/sam2.1-hiera-large",
}
# The Swin B Grounding DINO, as in Scripts/Flow_segmentation.py. The environment
# variable FLOWSEG_DETECTOR can point to a local folder instead.
DETECTOR = "IDEA-Research/grounding-dino-base"
BOX_THRESHOLD = 0.3
TEXT_THRESHOLD = 0.25
# Two text boxes that overlap more than this are the same object.
SAME_BOX_IOU = 0.8


def sam_source(model: str) -> str:
    """Hugging Face name of a model option. A local folder with weights is also accepted."""
    if model in SAM_MODELS:
        return SAM_MODELS[model]
    if Path(model).is_dir():
        return str(model)
    raise UsageError(
        f"Unknown model '{model}'.",
        "Use " + ", ".join(SAM_MODELS) + ", or the path of a local folder with SAM 2.1 weights.",
    )


def pick_device(device: str = "auto") -> str:
    # Lets Apple computers run the few operations that mps does not have on the CPU.
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    import torch

    cuda, mps = torch.cuda.is_available(), torch.backends.mps.is_available()
    if device == "auto":
        return "cuda" if cuda else "mps" if mps else "cpu"
    kind = device.split(":")[0]
    if kind not in ("cuda", "mps", "cpu"):
        raise UsageError(f"Unknown device '{device}'.", "Use auto, cuda, mps or cpu.")
    if (kind == "cuda" and not cuda) or (kind == "mps" and not mps):
        raise FlowSegError(f"The device '{device}' is not available here.", "Use --device auto or cpu.")
    return device


def _load(cls, source: str):
    from transformers.utils import logging as hf_logging

    # Without this transformers warns that Sam2Model reads a video checkpoint, which is intended.
    level = hf_logging.get_verbosity()
    hf_logging.set_verbosity_error()
    try:
        return cls.from_pretrained(source)
    except Exception as error:  # OSError, or an error of the web client, which depends on the version
        first_line = str(error).strip().splitlines()[0] if str(error).strip() else type(error).__name__
        raise FlowSegError(
            f"Could not load the model {source} ({first_line})",
            "The first run downloads the weights from huggingface.co, so check the internet connection. "
            "Without internet, copy the model folder from another computer and give its path as the model "
            "(for Grounding DINO: environment variable FLOWSEG_DETECTOR).",
        ) from error
    finally:
        hf_logging.set_verbosity(level)


def _load_pair(processor_cls, model_cls, source: str, device: str):
    import torch

    log.info("Loading %s on %s", source, device)
    processor = _load(processor_cls, source)
    model = _load(model_cls, source).to(device=device, dtype=torch.float32).eval()
    return processor, model


@lru_cache(maxsize=1)
def _load_image_model(source, device):
    from transformers import Sam2Model, Sam2Processor

    return _load_pair(Sam2Processor, Sam2Model, source, device)


@lru_cache(maxsize=1)
def _load_video_model(source, device):
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    return _load_pair(Sam2VideoProcessor, Sam2VideoModel, source, device)


@lru_cache(maxsize=1)
def _load_detector(source, device):
    from transformers import AutoProcessor, GroundingDinoForObjectDetection

    return _load_pair(AutoProcessor, GroundingDinoForObjectDetection, source, device)


def clean_text(text: str) -> str:
    """Grounding DINO wants lower case names that end with a dot: 'hand. arm.'"""
    names = [n.strip().lower() for n in text.replace(",", ".").replace(";", ".").split(".")]
    return " ".join(f"{n}." for n in names if n)


def _merge_labels(logits, size) -> np.ndarray:
    """Low resolution logits (N, h, w) to one label map (H, W).

    A pixel is an object when its logit is above 0. If objects overlap, the
    object with the highest logit gets the pixel. Objects are enlarged one by
    one to save memory.
    """
    import torch
    import torch.nn.functional as F

    best = torch.zeros(size, dtype=torch.float32, device=logits.device)
    labels = torch.zeros(size, dtype=torch.int32, device=logits.device)
    for number, logit in enumerate(logits, start=1):
        full = F.interpolate(logit[None, None].float(), size=size, mode="bilinear", align_corners=False)[0, 0]
        inside = full > best
        best[inside] = full[inside]
        labels[inside] = number
    return labels.cpu().numpy().astype(np.uint16)


class _LazyVideo(dict):
    """Frames for the SAM 2.1 video session, prepared only when the model asks for one.

    A prepared frame takes about 12 MB, so a long PIV recording would not fit in
    memory if all frames were prepared at the start.
    """

    def __init__(self, frames, processor):
        super().__init__()
        self._frames, self._processor = frames, processor

    def __len__(self):
        return len(self._frames)

    def __getitem__(self, index):
        video = self._processor.video_processor(videos=[self._frames[index][None]], return_tensors="pt")
        return video.pixel_values_videos[0][0]


class Predictor:
    """Runs the real models. The tests replace it with a small fake one.

    Prompts are given per object: `points` is a list with one list of (x, y) per
    object, `point_labels` the same with 1 or 0, `boxes` one (x0, y0, x1, y1) per object.
    """

    def __init__(self, model: str = "large", device: str = "auto"):
        self.source = sam_source(model)
        try:
            self.device = pick_device(device)
            import transformers

            transformers.Sam2VideoModel  # noqa: B018  (fails when transformers is too old)
        except (ImportError, AttributeError) as error:
            raise FlowSegError(
                f"torch, torchvision or transformers is missing or too old ({error}).",
                "Run: pip install --upgrade torch torchvision transformers",
            ) from error
        self.detector_source = os.environ.get("FLOWSEG_DETECTOR", DETECTOR)

    def detect(self, image: np.ndarray, text: str):
        """Boxes, scores and names of the objects that match the text."""
        import torch
        from torchvision.ops import nms

        processor, model = _load_detector(self.detector_source, self.device)
        inputs = processor(images=image, text=clean_text(text), return_tensors="pt").to(self.device)
        with torch.inference_mode():
            outputs = model(**inputs)
        found = processor.post_process_grounded_object_detection(
            outputs,
            inputs["input_ids"],
            threshold=BOX_THRESHOLD,
            text_threshold=TEXT_THRESHOLD,
            target_sizes=[image.shape[:2]],
        )[0]
        boxes, scores = found["boxes"].float().cpu(), found["scores"].float().cpu()
        height, width = image.shape[:2]
        boxes = torch.stack(
            [boxes[:, 0].clamp(0, width), boxes[:, 1].clamp(0, height),
             boxes[:, 2].clamp(0, width), boxes[:, 3].clamp(0, height)], dim=1)
        keep = nms(boxes, scores, SAME_BOX_IOU).tolist()
        names = found["text_labels"]
        return boxes[keep].tolist(), scores[keep].tolist(), [names[i] or text for i in keep]

    def segment(self, image: np.ndarray, points=None, point_labels=None, boxes=None):
        """Label map (H, W) and one score per object for one image."""
        import torch

        processor, model = _load_image_model(self.source, self.device)
        inputs = processor(
            images=image,
            input_points=[points] if points else None,
            input_labels=[point_labels] if points else None,
            input_boxes=[boxes] if boxes else None,
            return_tensors="pt",
        ).to(self.device)
        inputs.pop("original_sizes")
        # One click can mean several things, so SAM gives three masks and the best one is used.
        several = boxes is None and len(points[0]) == 1
        with torch.inference_mode():
            outputs = model(**inputs, multimask_output=several)
            scores, best = outputs.iou_scores[0].max(dim=-1)
            logits = outputs.pred_masks[0][torch.arange(len(best), device=best.device), best]
            return _merge_labels(logits, image.shape[:2]), scores.clamp(0, 1).tolist()

    def track(self, frames, start_frame=0, points=None, point_labels=None, boxes=None):
        """Yield (frame index, label map, scores). Forward from start_frame, then backward."""
        import torch

        processor, model = _load_video_model(self.source, self.device)
        session = processor.init_video_session(inference_device=self.device, inference_state_device="cpu")
        session.processed_frames = _LazyVideo(frames, processor)
        size = session.video_height, session.video_width = tuple(frames[0].shape[:2])
        object_ids = list(range(1, len(boxes or points) + 1))
        reach = max(model.config.num_maskmem, model.config.max_object_pointers_in_encoder)
        with torch.inference_mode():
            processor.add_inputs_to_inference_session(
                session,
                frame_idx=start_frame,
                obj_ids=list(object_ids),
                input_points=[points] if points else None,
                input_labels=[point_labels] if points else None,
                input_boxes=[boxes] if boxes else None,
            )
            for reverse in (False, True) if start_frame > 0 else (False,):
                for output in model.propagate_in_video_iterator(
                    session, start_frame_idx=start_frame, reverse=reverse
                ):
                    self._forget(session, output.frame_idx, reach, None if reverse or start_frame == 0 else start_frame)
                    if reverse and output.frame_idx == start_frame:
                        continue
                    yield output.frame_idx, _merge_labels(output.pred_masks[:, 0], size), self._scores(session)

    @staticmethod
    def _scores(session):
        """How sure SAM 2.1 is that each object is there, on the frame of the prompt."""
        logits = [next(iter(outputs["cond_frame_outputs"].values()))["object_score_logits"]
                  for outputs in session.output_dict_per_obj.values()]
        return [float(logit.float().sigmoid()) for logit in logits]

    @staticmethod
    def _forget(session, index, reach, start_frame):
        """Remove results that the tracker does not need any more, so memory does not grow with the sequence.

        SAM 2.1 looks back at most `reach` frames. The first frames after
        start_frame are kept, because the backward pass begins with them.
        """
        for outputs in session.output_dict_per_obj.values():
            tracked = outputs["non_cond_frame_outputs"]
            for old in list(tracked):
                if abs(old - index) > reach and (start_frame is None or old > start_frame + reach):
                    del tracked[old]
                else:
                    tracked[old].pop("high_res_masks", None)  # a full size mask that is not used again
