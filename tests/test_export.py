import hashlib
import os
import sys
import warnings
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from flow_segmentation import davis
from flow_segmentation.export import (
    FORMATS,
    export_masks,
    load_masks,
    mask_names,
    natural_key,
)

H, W = 48, 64
DEMO_IM7 = Path(__file__).parents[1] / "Demo" / "DAVIS_im7_example" / "B00001.im7"


@pytest.fixture
def labels():
    """Three frames with two objects. Object 1 moves to the right."""
    out = np.zeros((3, H, W), np.uint16)
    for t in range(3):
        out[t, 5:15, 5 + 10 * t : 15 + 10 * t] = 1
        out[t, 30:40, 40:60] = 2
    return out


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def save_images(folder, names, shape=(H, W)):
    folder.mkdir(parents=True, exist_ok=True)
    ramp = np.linspace(0, 4000, shape[0] * shape[1]).reshape(shape).astype(np.uint16)
    for name in names:
        Image.fromarray(ramp).save(folder / name)
    return [folder / name for name in names]


# -------------------------------------------------------------- general formats


def test_formats_match_contract():
    assert list(FORMATS) == ["png", "npy", "mat", "tif", "overlay", "pivlab", "openpiv", "davis"]
    assert all(text and "\n" not in text for text in FORMATS.values())


@pytest.mark.parametrize("fmt", ["png", "npy", "mat", "tif"])
def test_round_trip_sequence(labels, tmp_path, fmt):
    files = export_masks(labels, tmp_path, formats=fmt)
    assert len(files) == (3 if fmt in ("png", "tif") else 1)
    assert all(f.is_file() and f.parent == tmp_path / fmt for f in files)
    back = load_masks(tmp_path)
    assert back.dtype == np.uint16
    np.testing.assert_array_equal(back, labels)
    np.testing.assert_array_equal(load_masks(tmp_path / fmt), labels)


@pytest.mark.parametrize("fmt", ["png", "npy", "mat", "tif"])
@pytest.mark.parametrize("dtype", [bool, np.uint8, np.int64])
def test_round_trip_single_image(labels, tmp_path, fmt, dtype):
    single = (labels[0] > 0).astype(dtype)
    (file,) = export_masks(single, tmp_path, formats=(fmt,))
    np.testing.assert_array_equal(load_masks(file), single[None])


@pytest.mark.parametrize("fmt", ["png", "npy", "mat", "tif"])
def test_many_objects(tmp_path, fmt):
    many = np.arange(H * W).reshape(1, H, W)
    export_masks(many, tmp_path, formats=fmt)
    np.testing.assert_array_equal(load_masks(tmp_path), many)


@pytest.mark.parametrize("fmt", ["png", "npy", "mat", "tif"])
def test_invert_general(labels, tmp_path, fmt):
    export_masks(labels, tmp_path, formats=fmt, invert=True)
    np.testing.assert_array_equal(load_masks(tmp_path), labels == 0)


def test_single_object_png_is_black_and_white(labels, tmp_path):
    (file,) = export_masks(labels[0] == 1, tmp_path)
    gray = np.array(Image.open(file).convert("L"))
    np.testing.assert_array_equal(gray, np.where(labels[0] == 1, 255, 0))


def test_mat_is_matlab_order(labels, tmp_path):
    from scipy.io import loadmat

    (file,) = export_masks(labels, tmp_path, names=["a1", "a2", "a10"], formats="mat")
    content = loadmat(file)
    assert content["label_map"].shape == (H, W, 3)
    np.testing.assert_array_equal(content["label_map"][:, :, 1], labels[1])
    assert mask_names(file) == ["a1", "a2", "a10"]


# ------------------------------------------------------------------------ names


def test_natural_order(labels, tmp_path):
    names = ["img2.tif", "img10.tif", "img11.tif"]
    assert sorted(reversed(names), key=natural_key) == names
    files = export_masks(labels, tmp_path, names=names)
    assert [f.name for f in files] == ["img2_mask.png", "img10_mask.png", "img11_mask.png"]
    np.testing.assert_array_equal(load_masks(tmp_path), labels)
    assert mask_names(tmp_path) == ["img2", "img10", "img11"]


@pytest.mark.parametrize(
    "names", [["b", "a", "c"], ["a", "a", "a"], ["A", "a", "b"], ["a", "a_b", "a_c"]]
)
def test_names_out_of_order_or_double(labels, tmp_path, names):
    files = export_masks(labels, tmp_path, names=names, formats="tif")
    assert len(set(files)) == 3
    np.testing.assert_array_equal(load_masks(tmp_path), labels)


def test_names_from_source_folder(labels, tmp_path):
    save_images(tmp_path / "in", ["B10.tif", "B9.tif", "B1.tif"])
    files = export_masks(labels, tmp_path / "out", source_files=tmp_path / "in")
    assert [f.stem for f in files] == ["B1_mask", "B9_mask", "B10_mask"]


def test_names_cannot_leave_the_folder(labels, tmp_path):
    (file,) = export_masks(labels[0], tmp_path / "out", names=["../../evil/x.png"])
    assert file == tmp_path / "out" / "png" / "x_mask.png"


# ---------------------------------------------------------------------- overlay


def test_overlay(labels, tmp_path):
    sources = save_images(tmp_path / "in", ["a1.tif", "a2.tif", "a3.tif"])
    files = export_masks(labels, tmp_path / "out", formats=("overlay",), source_files=sources)
    image = np.array(Image.open(files[0]))
    assert image.shape == (H, W, 3)
    colour = image.max(axis=2).astype(int) - image.min(axis=2)
    assert colour[8, 8] > 20 and colour[25, 5] == 0


def test_overlay_is_orange_on_a_blue_image(tmp_path):
    source = tmp_path / "blue.png"
    Image.fromarray(np.full((H, W, 3), (0, 90, 200), np.uint8)).save(source)
    mask = np.zeros((H, W), np.uint16)
    mask[5:15, 5:15] = 1
    (file,) = export_masks(mask, tmp_path / "out", formats="overlay", source_files=source)
    red, green, blue = np.array(Image.open(file)).astype(int)[10, 10]
    assert red > green + 40 > blue + 60


def test_overlay_errors(labels, tmp_path):
    with pytest.raises(ValueError, match="needs the images.*--source"):
        export_masks(labels, tmp_path, formats=("png", "overlay"))
    assert not list(tmp_path.rglob("*.png"))
    sources = save_images(tmp_path / "in", ["a1.tif", "a2.tif", "a3.tif", "a4.tif"])
    for wrong in (sources, sources[:2]):
        with pytest.raises(ValueError, match="source images"):
            export_masks(labels, tmp_path / "o", formats="overlay", source_files=wrong)
    small = save_images(tmp_path / "small", ["a1.tif"], (10, 10))
    with pytest.raises(ValueError, match="the mask is"):
        export_masks(labels[0], tmp_path / "o", formats="overlay", source_files=small)


# ----------------------------------------------------------------------- pivlab


def test_pivlab_single(labels, tmp_path):
    (file,) = export_masks(labels[0], tmp_path, formats="pivlab")
    image = Image.open(file)
    assert image.mode == "L"
    np.testing.assert_array_equal(np.array(image), np.where(labels[0] > 0, 255, 0))
    (file,) = export_masks(labels[0], tmp_path / "inv", formats="pivlab", invert=True)
    np.testing.assert_array_equal(np.array(Image.open(file)), np.where(labels[0] > 0, 0, 255))


def test_pivlab_one_mask_per_pair(tmp_path):
    labels = np.zeros((4, H, W), np.uint16)
    for t in range(4):
        labels[t, t, t] = t + 1
    export_masks(labels, tmp_path, names=["1A", "1B", "2A", "2B"], formats="pivlab")
    pairs = {
        "pairwise": [(0, 1), (2, 3)],
        "time_resolved": [(0, 1), (1, 2), (2, 3)],
    }
    for folder, expected in pairs.items():
        files = sorted((tmp_path / "pivlab" / folder).iterdir())
        assert len(files) == len(expected)
        for file, (a, b) in zip(files, expected):
            want = np.where((labels[a] > 0) | (labels[b] > 0), 255, 0)
            np.testing.assert_array_equal(np.array(Image.open(file)), want)
    assert sorted((tmp_path / "pivlab" / "pairwise").iterdir())[1].name == (
        "pair_00002_2A_2B_mask.png"
    )


def test_pivlab_odd_number_warns(labels, tmp_path):
    with pytest.warns(UserWarning, match="odd number"):
        export_masks(labels, tmp_path, formats="pivlab")


# ---------------------------------------------------------------------- openpiv


def test_openpiv_files(labels, tmp_path):
    files = export_masks(labels, tmp_path, formats="openpiv")
    for file, frame in zip(files, labels):
        mask = np.load(file)
        assert mask.dtype == bool
        np.testing.assert_array_equal(mask, frame > 0)
    files = export_masks(labels, tmp_path / "inv", formats="openpiv", invert=True)
    np.testing.assert_array_equal(np.load(files[0]), labels[0] == 0)


@pytest.mark.parametrize("invert", [False, True])
def test_openpiv_real_case(tmp_path, invert):
    """Particles move by (3, 2) pixels. A still, bright block covers a part."""
    pytest.importorskip("openpiv")
    from openpiv import windef
    from openpiv.settings import PIVSettings

    size, dx, dy = 256, 3, 2
    rng = np.random.default_rng(1)
    y, x = np.mgrid[:size, :size]

    def picture(shift_x, shift_y):
        image = np.zeros((size, size))
        for px, py in points:
            px, py = px + shift_x, py + shift_y
            part = np.s_[
                max(int(py) - 4, 0) : max(int(py) + 5, 0), max(int(px) - 4, 0) : max(int(px) + 5, 0)
            ]
            image[part] += np.exp(-((x[part] - px) ** 2 + (y[part] - py) ** 2) / 2)
        image = np.clip(image, 0, 1) * 200
        image[body] = texture[body]
        return image.astype(np.uint8)

    points = rng.uniform(-10, size + 10, (2500, 2))
    texture = rng.uniform(150, 250, (size, size))
    body = np.zeros((size, size), bool)
    body[96:160, 64:192] = True
    for name, shift in (("a.tif", (0, 0)), ("b.tif", (dx, dy))):
        Image.fromarray(picture(*shift)).save(tmp_path / name)

    (file,) = export_masks(body, tmp_path / "masks", formats="openpiv", invert=invert)
    settings = PIVSettings()
    settings.filepath_images = tmp_path
    settings.save_path = tmp_path
    settings.frame_pattern_a, settings.frame_pattern_b = "a.tif", "b.tif"
    settings.windowsizes, settings.overlap, settings.num_iterations = (32,), (16,), 1
    settings.show_plot = settings.save_plot = settings.show_all_plots = False
    settings.static_mask = np.load(file)
    windef.piv(settings)

    (result,) = [f for f in tmp_path.rglob("*.txt") if f.stat().st_size > 1000]
    gx, gy, u, v, flags, masked = np.loadtxt(result).T[:6]
    on_body = body[np.round(size - gy).astype(int).clip(0, 255), np.round(gx).astype(int)]
    np.testing.assert_array_equal(masked.astype(bool), on_body != invert)
    if not invert:
        far = ~body_near(gx, size - gy)
        assert far.sum() > 80
        assert abs(np.median(u[far]) - dx) < 0.1
        assert abs(abs(np.median(v[far])) - dy) < 0.1


def body_near(gx, gy):
    return (gx > 64 - 20) & (gx < 192 + 20) & (gy > 96 - 20) & (gy < 160 + 20)


# ------------------------------------------------------------------------ davis


def make_im7(path, cameras=("1A", "1B"), shape=(H, W), seed=0):
    """Small synthetic buffer, written by lvpyio, with attributes and a scale."""
    lvpyio = pytest.importorskip("lvpyio")
    rng = np.random.default_rng(seed)
    images = [rng.integers(1, 4000, shape).astype(np.uint16) for _ in cameras]
    buffer = lvpyio.arrays_to_buffer(images)
    for frame, camera in zip(buffer.frames, cameras):
        if camera:
            frame.attributes["CameraName"] = f"{camera}: Test camera"
        frame.scales.x.slope, frame.scales.x.unit = 0.25, "mm"
    buffer.attributes["Comment"] = "synthetic"
    path.parent.mkdir(parents=True, exist_ok=True)
    lvpyio.write_buffer(buffer, str(path))
    return images


def same(a, b):
    return np.array_equal(a, b) if isinstance(a, np.ndarray) else a == b


def assert_only_mask_changed(source, target, masked_out):
    """Pixels, scales and attributes must be equal. masked_out: one mask per frame."""
    import lvpyio

    old, new = lvpyio.read_buffer(str(source)), lvpyio.read_buffer(str(target))
    assert len(old) == len(new) == len(masked_out)
    for key, value in old.attributes.items():
        if key != "LoadFile" and not key.startswith(("_Header", "_lvpyio")):
            assert same(value, new.attributes[key]), key
    for a, b, off in zip(old.frames, new.frames, masked_out):
        assert a.scales == b.scales
        assert set(a.attributes) == set(b.attributes)
        assert all(same(v, b.attributes[k]) for k, v in a.attributes.items())
        for plane in range(len(a)):
            assert a.images[plane].dtype == b.images[plane].dtype
            np.testing.assert_array_equal(a.images[plane], b.images[plane])
            np.testing.assert_array_equal(b.masks[plane] == 0, off)


def test_im7_round_trip(labels, tmp_path):
    source = tmp_path / "in" / "B00001.im7"
    make_im7(source)
    before = digest(source)
    (file,) = export_masks(labels[0], tmp_path / "out", formats="davis", source_files=source)
    assert file == tmp_path / "out" / "davis" / "B00001_masked.im7"
    assert digest(source) == before
    assert_only_mask_changed(source, file, [labels[0] > 0] * 2)
    # as_masked_array of lvpyio uses the numpy convention: True = invalid
    import lvpyio

    seen = lvpyio.read_buffer(str(file)).as_masked_array(frame=1)
    np.testing.assert_array_equal(np.ma.getmaskarray(seen), labels[0] > 0)


def test_im7_invert_and_sequence(labels, tmp_path):
    sources = [tmp_path / "in" / f"B{i}.im7" for i in (9, 10, 11)]
    for source in sources:
        make_im7(source)
    files = export_masks(
        labels, tmp_path / "o", formats="davis", invert=True, source_files=tmp_path / "in"
    )
    assert [f.name for f in files] == ["B9_masked.im7", "B10_masked.im7", "B11_masked.im7"]
    for source, file, frame in zip(sources, files, labels):
        assert_only_mask_changed(source, file, [frame == 0] * 2)
    # the overlay reads .im7 images too
    assert len(export_masks(labels, tmp_path / "o", formats="overlay", source_files=sources)) == 3


def test_im7_one_mask_per_frame(labels, tmp_path):
    source = tmp_path / "B1.im7"
    make_im7(source, cameras=("1A", "1B", "2A"))
    (file,) = export_masks(labels, tmp_path / "o", formats="davis", source_files=source)
    assert_only_mask_changed(source, file, labels > 0)


@pytest.mark.parametrize("cameras", [("1A", "1B", "2A", "2B"), ("", "")])
def test_im7_two_cameras_need_a_choice(labels, tmp_path, cameras):
    source = tmp_path / "B1.im7"
    make_im7(source, cameras=cameras)
    with pytest.raises(ValueError, match="frames="):
        export_masks(labels[0], tmp_path / "o", formats="davis", source_files=source)
    target = davis.write_masked_im7(source, tmp_path / "new.im7", labels[0], frames=[0, 1])
    empty = np.zeros((H, W), bool)
    want = [labels[0] > 0] * 2 + [empty] * (len(cameras) - 2)
    assert_only_mask_changed(source, target, want)


def test_im7_zero_mode_and_existing_mask(labels, tmp_path):
    source = tmp_path / "B1.im7"
    images = make_im7(source, cameras=("1A",))
    first = davis.write_masked_im7(source, tmp_path / "first.im7", labels[0] == 1)
    second = davis.write_masked_im7(first, tmp_path / "second.im7", labels[0] == 2, mode="zero")
    import lvpyio

    frame = lvpyio.read_buffer(str(second))[0]
    np.testing.assert_array_equal(frame.masks[0] == 0, labels[0] > 0)
    np.testing.assert_array_equal(frame.images[0], np.where(labels[0] == 2, 0, images[0]))
    third = davis.write_masked_im7(
        first, tmp_path / "third.im7", labels[0] == 2, keep_existing=False
    )
    masked = lvpyio.read_buffer(str(third))[0].masks[0] == 0
    np.testing.assert_array_equal(masked, labels[0] == 2)


def test_im7_never_overwrites_source(labels, tmp_path):
    source = tmp_path / "B1.im7"
    make_im7(source)
    before = digest(source)
    for name in ("B1.im7", "./B1.im7"):
        with pytest.raises(ValueError, match="source"):
            davis.write_masked_im7(source, f"{tmp_path}/{name}", labels[0], overwrite=True)
    os.link(source, tmp_path / "link.im7")
    with pytest.raises(ValueError, match="source"):
        davis.write_masked_im7(source, tmp_path / "link.im7", labels[0], overwrite=True)
    target = davis.write_masked_im7(source, tmp_path / "new.im7", labels[0])
    with pytest.raises(FileExistsError):
        davis.write_masked_im7(source, target, labels[0])
    assert digest(source) == before


def test_davis_without_lvpyio(labels, tmp_path, monkeypatch):
    source = tmp_path / "B1.im7"
    source.write_bytes(b"not read")
    monkeypatch.setitem(sys.modules, "lvpyio", None)
    assert not davis.is_available()
    with pytest.warns(UserWarning, match="pip install lvpyio"):
        (file,) = export_masks(labels[0], tmp_path / "o", formats="davis", source_files=source)
    assert file.name == "B1_mask.tif"
    image = np.array(Image.open(file))
    assert image.dtype == np.uint16
    np.testing.assert_array_equal(image, labels[0] == 0)  # 1 = valid
    with pytest.raises(davis.DavisError, match="Linux on ARM"):
        davis.read_im7(source)


def test_davis_tif_without_im7_source(labels, tmp_path):
    with pytest.warns(UserWarning, match="not .im7"):
        files = export_masks(labels, tmp_path, formats="davis", invert=True)
    np.testing.assert_array_equal(np.array(Image.open(files[2])), labels[2] > 0)


def test_lfs_pointer_message(tmp_path):
    pytest.importorskip("lvpyio")
    pointer = tmp_path / "B1.im7"
    pointer.write_text("version https://git-lfs.github.com/spec/v1\noid sha256:0\nsize 1\n")
    with pytest.raises(davis.DavisError, match="git lfs pull"):
        davis.read_im7(pointer)


def real_im7_files():
    """The demo file if Git LFS has fetched it, and files named in FLOWSEG_TEST_IM7."""
    files = [Path(p) for p in os.environ.get("FLOWSEG_TEST_IM7", "").split(os.pathsep) if p]
    if DEMO_IM7.is_file() and DEMO_IM7.stat().st_size > 1000:
        files.append(DEMO_IM7)
    return files


@pytest.mark.skipif(not real_im7_files(), reason="no recorded .im7 file here")
@pytest.mark.parametrize("source", real_im7_files(), ids=lambda p: p.name)
def test_recorded_im7_round_trip(source, tmp_path):
    pytest.importorskip("lvpyio")
    before = digest(source)
    images, _ = davis.read_im7(source)
    masks = np.zeros((len(images), *images[0].shape), np.uint16)
    for number, mask in enumerate(masks):
        mask[100:300, 50 * number : 50 * number + 200] = 1
    (file,) = export_masks(masks, tmp_path, formats="davis", source_files=source)
    assert_only_mask_changed(source, file, masks > 0)
    assert digest(source) == before


# ----------------------------------------------------------------------- safety


def test_source_files_stay_unchanged(labels, tmp_path):
    sources = save_images(tmp_path / "in", ["a1.tif", "a2.tif", "a3.tif"])
    before = [digest(p) for p in sources]
    formats = [f for f in FORMATS]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        files = export_masks(labels, tmp_path / "in", formats=formats, source_files=sources)
    assert [digest(p) for p in sources] == before
    assert not set(files) & set(sources)
    assert {f.parent.name for f in files} >= set(FORMATS) - {"pivlab"}


def test_refuses_to_overwrite_a_source(labels, tmp_path):
    (tmp_path / "tif").mkdir()
    (source,) = save_images(tmp_path / "tif", ["a_mask.tif"])
    before = digest(source)
    with pytest.raises(ValueError, match="overwrite a source"):
        export_masks(labels[0], tmp_path, names=["a"], formats="tif", source_files=source)
    assert digest(source) == before


def test_warns_about_old_masks(labels, tmp_path):
    export_masks(labels, tmp_path)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        export_masks(labels, tmp_path)
    with pytest.warns(UserWarning, match="1 older file"):
        export_masks(labels[:2], tmp_path)


def test_bad_input(labels, tmp_path):
    for bad, text in [
        (np.zeros((2, 2, 2, 2), int), "label_map must be"),
        (np.zeros((4, 4)), "whole numbers"),
        (np.full((4, 4), -1), "between 0 and 65535"),
    ]:
        with pytest.raises(ValueError, match=text):
            export_masks(bad, tmp_path)
    with pytest.raises(ValueError, match="Unknown format.*pivlab"):
        export_masks(labels, tmp_path, formats=("jpg",))
    with pytest.raises(ValueError, match="one name per frame"):
        export_masks(labels, tmp_path, names=["fingers"])
    with pytest.raises(FileNotFoundError):
        export_masks(labels, tmp_path, source_files=tmp_path / "missing.tif")


# ------------------------------------------------------------------- load_masks


def test_load_black_and_white(tmp_path):
    mask = np.zeros((H, W), np.uint8)
    mask[3:9, 4:20] = 255
    Image.fromarray(mask).save(tmp_path / "gray.png")
    Image.fromarray(mask).convert("RGBA").save(tmp_path / "rgba.png")
    Image.fromarray(mask).convert("1").save(tmp_path / "bit.png")
    for name in ("gray", "rgba", "bit"):
        np.testing.assert_array_equal(load_masks(tmp_path / f"{name}.png")[0], mask > 0)


def test_load_masks_of_this_repo():
    demo = Path(__file__).parents[1] / "Demo" / "Train_data" / "Jet_mask_1.png"
    if not demo.exists():
        pytest.skip("the demo images are not in the source package")
    labels = load_masks(demo)
    assert labels.shape == (1, 496, 496)
    assert set(np.unique(labels)) == {0, 1}


def test_load_old_mat_with_objects(labels, tmp_path):
    from scipy.io import savemat

    objects = np.stack([labels[0] == 1, labels[0] == 2]).astype(np.int32)
    savemat(tmp_path / "x_masks.mat", {"masks": objects})
    np.testing.assert_array_equal(load_masks(tmp_path / "x_masks.mat"), labels[:1])


def test_load_multipage_tif(labels, tmp_path):
    pages = [Image.fromarray(frame) for frame in labels]
    pages[0].save(tmp_path / "all.tif", save_all=True, append_images=pages[1:])
    np.testing.assert_array_equal(load_masks(tmp_path / "all.tif"), labels)
    assert mask_names(tmp_path / "all.tif") is None


def test_load_errors(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_masks(tmp_path / "nothing")
    with pytest.raises(FileNotFoundError, match="No png"):
        load_masks(tmp_path)
    np.save(tmp_path / "a.npy", np.full((4, 4), 0.5))
    with pytest.raises(ValueError, match="not object numbers"):
        load_masks(tmp_path)
    Image.fromarray(np.zeros((4, 4), np.uint8)).save(tmp_path / "a.png")
    with pytest.raises(ValueError, match="different mask types"):
        load_masks(tmp_path)
    Image.new("RGB", (4, 4), (10, 20, 30)).save(tmp_path / "rgb.png")
    with pytest.raises(ValueError, match="colour image"):
        load_masks(tmp_path / "rgb.png")
    (tmp_path / "s").mkdir()
    Image.new("L", (4, 4)).save(tmp_path / "s" / "a.png")
    Image.new("L", (5, 4)).save(tmp_path / "s" / "b.png")
    with pytest.raises(ValueError, match="b.png"):
        load_masks(tmp_path / "s")
