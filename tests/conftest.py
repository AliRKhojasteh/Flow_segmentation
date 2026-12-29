"""Fake and tiny models, so that no test needs the real weights.

The fake predictor returns simple shapes. The tiny models are the real
transformers classes with a very small, randomly initialised network. They check
the code path, not the quality of the masks.
"""
import os

# No test may download anything.
os.environ["HF_HUB_OFFLINE"] = "1"

import numpy as np
import pytest

from flow_segmentation import api


class FakePredictor:
    """Marks a rectangle for each box, or a disc around the first point."""

    source, device, detector_source = "fake", "cpu", "fake-detector"
    created = 0

    def __init__(self, model="large", device="auto"):
        FakePredictor.created += 1

    def detect(self, image, text):
        if text == "unicorn":
            return [], [], []
        return [[2, 2, 12, 10], [20, 5, 30, 25]], [0.9, 0.5], [text, text]

    def segment(self, image, points=None, point_labels=None, boxes=None):
        height, width = image.shape[:2]
        labels = np.zeros((height, width), np.uint16)
        for number, (x0, y0, x1, y1) in enumerate(boxes or [], start=1):
            labels[int(y0):int(y1), int(x0):int(x1)] = number
        if not boxes:
            x, y = points[0][0]
            rows, columns = np.ogrid[:height, :width]
            labels[(rows - y) ** 2 + (columns - x) ** 2 <= 9] = 1
        return labels, [0.75] * len(boxes or points)

    def track(self, frames, start_frame=0, **prompts):
        order = [*range(start_frame, len(frames)), *range(start_frame - 1, -1, -1)]
        for index in order:
            labels, scores = self.segment(frames[index], **prompts)
            yield index, np.roll(labels, index - start_frame, axis=1), scores


@pytest.fixture(autouse=True)
def quiet_citation(monkeypatch):
    monkeypatch.setenv("FLOWSEG_NO_CITE", "1")
    monkeypatch.setattr(api, "_reminded", False)


@pytest.fixture
def fake(monkeypatch):
    FakePredictor.created = 0
    monkeypatch.setattr(api, "Predictor", FakePredictor)
    return FakePredictor


@pytest.fixture
def frames_folder(tmp_path):
    """Six 16 bit frames of 48 x 40 pixels, numbered without leading zeros up to 11."""
    from PIL import Image

    folder = tmp_path / "frames"
    folder.mkdir()
    rng = np.random.default_rng(0)
    for number in (1, 2, 3, 9, 10, 11):
        frame = rng.integers(100, 900, (40, 48)).astype(np.uint16)
        frame[0, 0] = number  # marks the frame
        Image.fromarray(frame).save(folder / f"B{number}.tif")
    (folder / "settings.txt").write_text("not an image")
    return folder


@pytest.fixture(scope="session")
def tiny_sam(tmp_path_factory):
    """Folder with a tiny random SAM 2.1 checkpoint, laid out like the ones on Hugging Face."""
    torch = pytest.importorskip("torch")
    import transformers
    from transformers import Sam2VideoConfig, Sam2VideoModel, Sam2VideoProcessor, Sam2VideoVideoProcessor

    # transformers 4 has only the fast class, transformers 5 has one class.
    name = "Sam2ImageProcessor" if hasattr(transformers, "Sam2ImageProcessor") else "Sam2ImageProcessorFast"
    image_processor = getattr(transformers, name)

    size = 128
    config = Sam2VideoConfig(
        vision_config={
            "backbone_config": {
                "model_type": "sam2_hiera_det_model",
                "hidden_size": 8,
                "image_size": [size, size],
                "blocks_per_stage": [1, 1, 2, 1],
                "embed_dim_per_stage": [8, 16, 32, 64],
                "num_attention_heads_per_stage": [1, 1, 2, 4],
                "window_size_per_stage": [8, 4, 8, 4],
                "global_attention_blocks": [3],
            },
            "backbone_channel_list": [64, 32, 16, 8],
            "backbone_feature_sizes": [[size // s, size // s] for s in (4, 8, 16)],
            "fpn_hidden_size": 128,
        },
        prompt_encoder_config={"hidden_size": 128, "image_size": size},
        mask_decoder_config={"hidden_size": 128, "mlp_dim": 32, "num_attention_heads": 2, "iou_head_hidden_dim": 32},
        image_size=size,
        memory_attention_hidden_size=128,
        memory_attention_num_layers=1,
        memory_attention_feed_forward_hidden_size=32,
        memory_attention_rope_feat_sizes=[size // 16, size // 16],
        memory_encoder_hidden_size=128,
        memory_encoder_output_channels=64,
        mask_downsampler_embed_dim=128,
        memory_fuser_embed_dim=128,
        memory_fuser_intermediate_dim=32,
    )
    torch.manual_seed(1)
    model = Sam2VideoModel(config)
    with torch.no_grad():  # a random network would often say that there is no object
        model.mask_decoder.pred_obj_score_head.proj_out.bias.fill_(20.0)
    square = {"height": size, "width": size}
    processor = Sam2VideoProcessor(
        image_processor=image_processor(size=square, mask_size={"height": size // 4, "width": size // 4}),
        video_processor=Sam2VideoVideoProcessor(size=square),
    )
    folder = tmp_path_factory.mktemp("tiny_sam")
    model.save_pretrained(folder)
    processor.save_pretrained(folder)
    return folder


@pytest.fixture(scope="session")
def tiny_detector(tmp_path_factory):
    """Folder with a tiny random Grounding DINO checkpoint and a word list of a few words."""
    torch = pytest.importorskip("torch")
    from transformers import (
        BertTokenizerFast,
        GroundingDinoConfig,
        GroundingDinoForObjectDetection,
        GroundingDinoImageProcessor,
        GroundingDinoProcessor,
    )

    folder = tmp_path_factory.mktemp("tiny_detector")
    words = ["[PAD]", "[UNK]", "[CLS]", "[SEP]", "[MASK]", ".", "?", "hand", "arm", "a"]
    (folder / "vocab.txt").write_text("\n".join(words) + "\n")
    config = GroundingDinoConfig(
        backbone_config={
            "model_type": "swin",
            "image_size": 64,
            "window_size": 4,
            "embed_dim": 8,
            "depths": [1, 1, 1, 1],
            "num_heads": [1, 1, 2, 4],
            "out_indices": [2, 3, 4],
        },
        text_config={
            "model_type": "bert",
            "vocab_size": 1100,
            "hidden_size": 16,
            "num_hidden_layers": 1,
            "num_attention_heads": 2,
            "intermediate_size": 16,
            "max_position_embeddings": 64,
        },
        d_model=32,
        num_queries=10,
        encoder_layers=1,
        decoder_layers=2,
        encoder_attention_heads=2,
        decoder_attention_heads=2,
        encoder_ffn_dim=16,
        decoder_ffn_dim=16,
        max_text_len=32,
    )
    torch.manual_seed(0)
    GroundingDinoForObjectDetection(config).save_pretrained(folder)
    GroundingDinoProcessor(
        GroundingDinoImageProcessor(size={"shortest_edge": 64, "longest_edge": 96}),
        BertTokenizerFast(vocab_file=str(folder / "vocab.txt")),
    ).save_pretrained(folder)
    return folder
