import numpy as np
import pytest
from PIL import Image

from flow_segmentation.io import (
    FlowSegError,
    Frames,
    UsageError,
    contrast_limits,
    list_images,
    read_image,
    to_rgb8,
)


def test_natural_order_and_other_files_skipped(frames_folder):
    assert [p.name for p in list_images(frames_folder)] == [f"B{n}.tif" for n in (1, 2, 3, 9, 10, 11)]


@pytest.mark.parametrize("suffix", [".png", ".tif"])
def test_16_bit_values_are_read_unchanged(tmp_path, suffix):
    raw = np.arange(12, dtype=np.uint16).reshape(3, 4) * 5000
    path = tmp_path / f"a{suffix}"
    Image.fromarray(raw).save(path)
    assert (read_image(path) == raw).all()


@pytest.mark.parametrize("mode, shape", [("L", (3, 4)), ("RGB", (3, 4, 3)), ("RGBA", (3, 4, 3)),
                                         ("P", (3, 4, 3)), ("1", (3, 4)), ("LA", (3, 4))])
def test_8_bit_modes(tmp_path, mode, shape):
    path = tmp_path / "a.png"
    Image.new(mode, (4, 3)).save(path)
    image = read_image(path)
    assert image.dtype == np.uint8 and image.shape == shape


def test_8_bit_is_not_stretched():
    image = np.array([[3, 9], [20, 40]], np.uint8)
    assert contrast_limits([image]) is None
    rgb = to_rgb8(image)
    assert rgb.shape == (2, 2, 3) and (rgb[..., 1] == image).all()


def test_dark_16_bit_image_uses_the_full_range():
    # A 12 bit camera with weak light, and one hot pixel.
    raw = np.random.default_rng(0).integers(90, 400, (200, 200)).astype(np.uint16)
    raw[5, 5] = 4095
    rgb = to_rgb8(raw)
    assert rgb.dtype == np.uint8 and rgb.min() == 0 and rgb.max() == 255
    assert 110 < rgb.mean() < 145  # the hot pixel does not make the rest dark
    brighter = raw > 300
    assert rgb[brighter].min() > rgb[raw < 200].max()  # the order of the gray values is kept


def test_constant_float_nan_and_bool_images():
    assert (to_rgb8(np.full((4, 4), 700, np.uint16)) == 0).all()
    image = np.linspace(0, 1, 100, dtype=np.float32).reshape(10, 10)
    image[0, 0] = np.nan
    assert to_rgb8(image)[0, 0, 0] == 0 and to_rgb8(image).max() == 255
    assert to_rgb8(np.eye(3, dtype=bool)).max() == 255


def test_sequence_uses_one_contrast_for_all_frames():
    frames = Frames(np.stack([np.full((6, 6), v, np.uint16) for v in (100, 200, 300)]))
    values = [int(frames[i][0, 0, 0]) for i in range(3)]
    assert values[0] == 0 and 120 < values[1] < 135 and values[2] == 255


def test_sequence_from_list_of_paths_keeps_the_given_order(frames_folder):
    paths = [frames_folder / "B10.tif", str(frames_folder / "B2.tif")]
    frames = Frames(paths)
    assert len(frames) == 2 and frames[0].shape == (40, 48, 3)
    assert [p.name for p in frames.source_files] == ["B10.tif", "B2.tif"]


def test_frames_of_different_size(frames_folder):
    Image.new("L", (10, 10)).save(frames_folder / "B20.png")
    frames = Frames(frames_folder)
    with pytest.raises(FlowSegError, match="B20.png is 10 x 10"):
        frames[6]


def test_only_first_page_of_a_tif_is_used(tmp_path):
    pages = [Image.new("L", (4, 3), v) for v in (10, 20)]
    pages[0].save(tmp_path / "a.tif", save_all=True, append_images=pages[1:])
    with pytest.warns(UserWarning, match="several images"):
        assert (read_image(tmp_path / "a.tif") == 10).all()


@pytest.mark.parametrize("shape", [(5,), (2, 3, 7), (3, 8, 8), (0, 4)])
def test_wrong_image_shape(shape):
    from flow_segmentation import segment_image

    with pytest.raises(UsageError, match="must have shape"):
        segment_image(np.zeros(shape, np.uint8), points=[(0, 0)])


@pytest.mark.parametrize("shape", [(8, 8), (20, 30, 3), (0, 4, 4)])
def test_wrong_sequence_shape(shape):
    with pytest.raises(UsageError):
        Frames(np.zeros(shape, np.uint8))


def test_clear_errors_for_files(tmp_path):
    with pytest.raises(FlowSegError, match="not found"):
        read_image(tmp_path / "no.png")
    with pytest.raises(FlowSegError, match="is a folder"):
        read_image(tmp_path)
    with pytest.raises(FlowSegError, match="No images found"):
        list_images(tmp_path)
    (tmp_path / "bad.png").write_text("no image")
    with pytest.raises(FlowSegError, match="Cannot read the image"):
        read_image(tmp_path / "bad.png")
    with pytest.raises(FlowSegError, match="Not a folder"):
        list_images(tmp_path / "bad.png")
    with pytest.raises(FlowSegError, match="Cannot read .cine"):
        (tmp_path / "a.cine").touch()
        read_image(tmp_path / "a.cine")
