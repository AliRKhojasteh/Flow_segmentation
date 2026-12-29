import os
from pathlib import Path

import numpy as np
import pytest

from flow_segmentation import MaskResult, UsageError, segment_image, segment_sequence
from flow_segmentation.models import clean_text

IMAGE = np.random.default_rng(0).integers(0, 3000, (40, 48)).astype(np.uint16)


# ------------------------------------------------------------- with the fake model


def test_text_on_one_image(fake):
    result = segment_image(IMAGE, text="hand")
    assert result.label_map.shape == (1, 40, 48) and result.label_map.dtype == np.uint16
    assert set(np.unique(result.label_map)) == {0, 1, 2}
    assert result.names == ["frame_00000"] and result.objects == ["hand", "hand"] and result.scores == [0.9, 0.5]
    assert result.meta["score_type"] == "Grounding DINO box score"
    assert (result.masks == (result.label_map > 0)).all()
    assert result.area_fraction == [pytest.approx((10 * 8 + 10 * 20) / (40 * 48))]


def test_point_is_x_then_y(fake):
    result = segment_image(IMAGE, points=[(30, 10)])
    rows, columns = np.nonzero(result.masks[0])
    assert (rows.mean(), columns.mean()) == (10, 30)


def test_sequence_follows_in_both_directions(fake, frames_folder):
    result = segment_sequence(frames_folder, points=[(20, 20)], start_frame=2)
    centres = [np.nonzero(m)[1].mean() for m in result.masks]
    assert centres == [18, 19, 20, 21, 22, 23]
    assert result.meta["start_frame"] == 2
    assert result.names == ["B1", "B2", "B3", "B9", "B10", "B11"]


def test_text_without_a_match(fake, frames_folder):
    for result in (segment_image(IMAGE, text="unicorn"), segment_sequence(frames_folder, text="unicorn")):
        assert result.objects == [] and not result.masks.any()
        assert "Nothing found" in result.warnings[0]


def test_warning_when_an_object_is_lost(fake, monkeypatch):
    def track(self, frames, start_frame=0, **prompts):
        for index in range(len(frames)):
            yield index, np.full((40, 48), index < 2, np.uint16), [0.9]

    monkeypatch.setattr(fake, "track", track)
    result = segment_sequence(np.stack([IMAGE] * 5), points=[(1, 1)])
    assert result.warnings == ["Object 1 (object) has no pixels in 3 of 5 frames, first in frame 2."]


@pytest.mark.parametrize("prompt, message", [
    ({}, "No prompt"),
    ({"text": " . "}, "empty"),
    ({"text": "hand", "points": [(1, 1)]}, "not both"),
    ({"points": [(1, 2, 3)]}, "list of"),
    ({"points": []}, "list of"),
    ({"points": [("a", 1)]}, "only numbers"),
    ({"points": [(float("nan"), 1)]}, "finite"),
    ({"points": [(1, 1)], "point_labels": [1, 0]}, "1 points but 2"),
    ({"points": [(1, 1)], "point_labels": [2]}, "must be 1"),
    ({"points": [(1, 1)], "point_labels": [0]}, "outside points"),
    ({"point_labels": [1]}, "needs points"),
    ({"points": [(48, 1)]}, r"outside the image \(48 x 40"),
    ({"box": (1, 2, 3)}, "box must be"),
    ({"box": (5, 5, 5, 9)}, "is empty"),
    ({"box": (50, 5, 60, 9)}, "outside the image"),
])
def test_wrong_prompts_stop_before_the_model_is_loaded(fake, prompt, message):
    with pytest.raises(UsageError, match=message):
        segment_image(IMAGE, **prompt)
    assert fake.created == 0


def test_box_is_cut_at_the_image_edge(fake):
    result = segment_image(IMAGE, box=(-5, 10, 90, 20))
    assert result.meta["boxes"] == [[0, 10, 48, 20]]


@pytest.mark.parametrize("start", [-1, 6])
def test_wrong_start_frame(fake, frames_folder, start):
    with pytest.raises(UsageError, match="start_frame"):
        segment_sequence(frames_folder, points=[(1, 1)], start_frame=start)


def test_citation_is_printed_once_on_stderr(fake, monkeypatch, capsys):
    monkeypatch.setenv("FLOWSEG_NO_CITE", "0")
    segment_image(IMAGE, points=[(1, 1)])
    segment_image(IMAGE, points=[(1, 1)])
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err.count("10.1007/s00348-024-03852-7") == 1


def test_save(fake, frames_folder, tmp_path):
    result = segment_sequence(frames_folder, points=[(20, 20)])
    files = result.save(tmp_path / "out", formats=["npy", "overlay"])
    assert len(files) == 7 and all(f.exists() for f in files)
    assert (np.load(files[0]) == result.label_map).all()


def test_mask_result_accepts_one_frame():
    assert MaskResult(np.zeros((4, 5), int)).label_map.shape == (1, 4, 5)
    with pytest.raises(ValueError):
        MaskResult(np.zeros(4))


def test_clean_text():
    assert clean_text(" Fingers, a Hand.") == "fingers. a hand."


# ------------------------------- with the real classes and tiny random networks


@pytest.mark.parametrize("prompt", [
    {"points": [(20, 10)]},
    {"points": [(20, 10), (40, 30)], "point_labels": [1, 0]},
    {"box": (5, 5, 30, 25)},
    {"box": (5, 5, 30, 25), "points": [(20, 10)]},
])
def test_real_code_path_with_points_and_box(tiny_sam, prompt):
    frames = np.random.default_rng(1).integers(0, 3000, (4, 40, 48)).astype(np.uint16)
    options = {"model": str(tiny_sam), "device": "cpu", **prompt}
    sequence = segment_sequence(frames, start_frame=1, **options)
    assert sequence.label_map.shape == (4, 40, 48)
    assert sequence.label_map.max() == 1 and len(sequence.scores) == 1
    assert sequence.masks.any(axis=(1, 2)).all()


def test_image_model_and_video_model_agree(tiny_sam):
    """Both read the same checkpoint, so the start frame must give the same mask."""
    options = {"model": str(tiny_sam), "device": "cpu", "points": [(20, 10)]}
    image = segment_image(IMAGE, **options)
    sequence = segment_sequence(IMAGE[None], **options)
    assert image.masks.any() and not image.masks.all()
    assert (image.label_map == sequence.label_map).mean() > 0.999


@pytest.mark.parametrize("start", [0, 3, 21])
def test_track_equals_the_documented_use_of_transformers(tiny_sam, start):
    """track() prepares frames one by one and forgets old results. That must not change the masks."""
    import torch
    from transformers import Sam2VideoModel, Sam2VideoProcessor

    from flow_segmentation.models import Predictor

    count = 40
    noise = np.random.default_rng(2).integers(0, 255, (count, 40, 48, 1)).astype(np.uint8)
    frames = np.repeat(noise, 3, axis=3)
    boxes = [[5.0, 5.0, 30.0, 25.0], [20.0, 10.0, 45.0, 38.0]]

    model = Sam2VideoModel.from_pretrained(tiny_sam).eval()
    processor = Sam2VideoProcessor.from_pretrained(tiny_sam)
    expected = {}
    with torch.inference_mode():
        session = processor.init_video_session(video=frames)
        processor.add_inputs_to_inference_session(session, frame_idx=start, obj_ids=[1, 2], input_boxes=[boxes])
        for reverse in (False, True):
            for output in model.propagate_in_video_iterator(session, start_frame_idx=start, reverse=reverse):
                logits = processor.post_process_masks([output.pred_masks], [[40, 48]], binarize=False)[0][:, 0]
                best = logits.max(dim=0)
                expected[output.frame_idx] = torch.where(best.values > 0, best.indices + 1, 0).numpy()

    result = {i: labels for i, labels, _ in Predictor(str(tiny_sam), "cpu").track(frames, start, boxes=boxes)}
    assert sorted(result) == sorted(expected) == list(range(count))
    assert len(np.unique(np.stack(list(expected.values())))) > 1
    for index in range(count):
        assert (result[index] == expected[index]).all(), index


def test_real_code_path_with_text(tiny_sam, tiny_detector, monkeypatch):
    from flow_segmentation import models

    monkeypatch.setenv("FLOWSEG_DETECTOR", str(tiny_detector))
    monkeypatch.setattr(models, "BOX_THRESHOLD", 0.0)  # a random network has low scores
    monkeypatch.setattr(models, "SAME_BOX_IOU", 1.0)
    options = {"model": str(tiny_sam), "device": "cpu", "text": "Hand, arm"}
    image = segment_image(IMAGE, **options)
    assert len(image.objects) == len(image.scores) == len(image.meta["boxes"]) == 10
    x0, y0, x1, y1 = np.array(image.meta["boxes"]).T
    assert (x0 >= 0).all() and (y0 >= 0).all() and (x1 <= 48).all() and (y1 <= 40).all()
    sequence = segment_sequence(np.stack([IMAGE] * 3), start_frame=1, **options)
    assert sequence.label_map.shape == (3, 40, 48) and sequence.scores == image.scores

    monkeypatch.setattr(models, "BOX_THRESHOLD", 1.0)
    assert segment_image(IMAGE, **options).objects == []


def test_blocked_network_gives_the_same_hint():
    from flow_segmentation import FlowSegError
    from flow_segmentation.models import _load

    class Blocked:
        @staticmethod
        def from_pretrained(source):
            raise RuntimeError("403 Forbidden")

    with pytest.raises(FlowSegError, match="403 Forbidden.*check the internet connection"):
        _load(Blocked, "facebook/sam2.1-hiera-tiny")


def test_model_that_cannot_be_downloaded(tmp_path, monkeypatch):
    from flow_segmentation import FlowSegError

    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path))
    (tmp_path / "empty").mkdir()
    with pytest.raises(FlowSegError, match="Could not load the model"):
        segment_image(IMAGE, points=[(1, 1)], model=str(tmp_path / "empty"), device="cpu")
    with pytest.raises(UsageError, match="Unknown model"):
        segment_image(IMAGE, points=[(1, 1)], model="huge")
    with pytest.raises(UsageError, match="Unknown device"):
        segment_image(IMAGE, points=[(1, 1)], model="tiny", device="gpu")


# ----------------------------------------- with real weights, skipped by default


def real_weights():
    """FLOWSEG_TEST_WEIGHTS is one folder with SAM 2.1 weights in Hugging Face format, or a folder of those."""
    folder = os.environ.get("FLOWSEG_TEST_WEIGHTS")
    if not folder:
        return []
    return sorted({p.parent for p in Path(folder).rglob("config.json")})


@pytest.mark.skipif(not real_weights(), reason="FLOWSEG_TEST_WEIGHTS is not set")
@pytest.mark.parametrize("weights", real_weights(), ids=lambda p: p.name)
def test_real_weights_on_a_simple_disc(weights):
    """A bright disc on dark noise that moves to the right. Real SAM 2.1 must find and follow it."""
    rows, columns = np.ogrid[:200, :300]
    truth = np.stack([(rows - 100) ** 2 + (columns - 100 - 10 * t) ** 2 < 40**2 for t in range(4)])
    noise = np.random.default_rng(0).normal(200, 20, truth.shape)
    frames = (noise + 1500 * truth).astype(np.uint16)

    def overlap(mask, disc):
        return (mask & disc).sum() / (mask | disc).sum()

    image = segment_image(frames[0], points=[(100, 100)], model=str(weights))
    assert overlap(image.masks[0], truth[0]) > 0.9
    sequence = segment_sequence(frames, box=(75, 55, 165, 145), start_frame=2, model=str(weights))
    assert min(overlap(m, d) for m, d in zip(sequence.masks, truth)) > 0.9
