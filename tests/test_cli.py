import json
import subprocess
import sys

import numpy as np
import pytest

from flow_segmentation import cli

KEYS = {"ok", "command", "frames", "objects", "area_fraction", "files", "scores", "warnings", "citation"}


def run(capsys, *args):
    code = cli.main([str(a) for a in args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def run_json(capsys, *args):
    code, out, _ = run(capsys, *args, "--json")
    assert out.count("\n") == 1
    return code, json.loads(out)


def test_video_then_export(fake, frames_folder, tmp_path, capsys):
    code, data = run_json(capsys, "video", frames_folder, "--point", "20,20", "--point", "40,30,0",
                          "--start-frame", "1", "--out", tmp_path / "out", "--format", "png,overlay")
    assert code == 0 and set(data) == KEYS and data["ok"] is True
    assert (data["command"], data["frames"], data["objects"], data["warnings"]) == ("video", 6, 1, [])
    assert len(data["area_fraction"]) == 6 and len(data["files"]) == 12
    assert data["citation"]["doi"] == "10.1007/s00348-024-03852-7"

    code, exported = run_json(capsys, "export", tmp_path / "out", "--format", "openpiv,overlay",
                              "--source", frames_folder, "--out", tmp_path / "openpiv")
    assert code == 0 and set(exported) == KEYS and exported["command"] == "export"
    assert exported["area_fraction"] == data["area_fraction"] and exported["objects"] == 1
    masks = [np.load(f) for f in exported["files"] if f.endswith(".npy")]
    assert [round(float(m.mean()), 6) for m in masks] == data["area_fraction"]


def test_export_does_not_overwrite_its_masks(tmp_path, capsys):
    from flow_segmentation import export_masks

    (file,) = export_masks(np.eye(8, dtype=np.uint16), tmp_path)
    before = file.read_bytes()
    code, data = run_json(capsys, "export", tmp_path, "--invert", "--out", tmp_path)
    assert code == 2 and "overwrite" in data["error"] and file.read_bytes() == before


def test_image_without_json(fake, frames_folder, tmp_path, capsys):
    code, out, _ = run(capsys, "image", frames_folder / "B1.tif", "--box", "5,5,20,20", "--out", tmp_path / "o")
    assert code == 0 and "1 object(s)" in out and "1 file(s)" in out


def test_invert_changes_the_files_only(fake, frames_folder, tmp_path, capsys):
    args = ["image", frames_folder / "B1.tif", "--box", "5,5,20,20", "--format", "openpiv"]
    _, normal = run_json(capsys, *args, "--out", tmp_path / "a")
    _, inverted = run_json(capsys, *args, "--out", tmp_path / "b", "--invert")
    assert normal["area_fraction"] == inverted["area_fraction"]
    assert (np.load(normal["files"][0]) == ~np.load(inverted["files"][0])).all()


def test_nothing_found(fake, frames_folder, tmp_path, capsys):
    code, data = run_json(capsys, "image", frames_folder / "B1.tif", "--text", "unicorn", "--out", tmp_path / "o")
    assert code == 3 and data["ok"] is False and "unicorn" in data["error"] and data["hint"]
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("extra", [
    [],
    ["--text", "hand", "--point", "1,1"],
    ["--point", "1"],
    ["--point", "1,1,5"],
    ["--box", "1,2,3"],
    ["--point", "900,1"],
    ["--text", "hand", "--format", "gif"],
    ["--wrong"],
])
def test_wrong_usage(fake, frames_folder, tmp_path, capsys, extra):
    args = ["image", frames_folder / "B1.tif", "--out", tmp_path / "o", *extra]
    code, data = run_json(capsys, *args)
    assert code == 2 and set(data) == {"ok", "error", "hint"} and data["ok"] is False
    code, out, err = run(capsys, *args)
    assert code == 2 and out == "" and "Error" in err
    assert fake.created == 0


def test_runtime_error(fake, tmp_path, capsys):
    code, data = run_json(capsys, "image", tmp_path / "no.png", "--text", "hand", "--out", tmp_path / "o")
    assert code == 1 and "not found" in data["error"] and data["hint"]
    code, data = run_json(capsys, "export", tmp_path / "no", "--out", tmp_path / "o")
    assert code == 1 and data["ok"] is False


def test_library_output_does_not_break_the_json(fake, frames_folder, tmp_path, capsys, monkeypatch):
    segment = fake.segment

    def noisy(self, *args, **kwargs):
        print("a library prints this")
        return segment(self, *args, **kwargs)

    monkeypatch.setattr(fake, "segment", noisy)
    code, data = run_json(capsys, "image", frames_folder / "B1.tif", "--point", "9,9", "--out", tmp_path / "o")
    assert code == 0 and data["ok"]


def test_cite_and_formats(capsys):
    assert run(capsys, "cite", "--doi")[1].strip() == "10.1007/s00348-024-03852-7"
    assert "@article" in run(capsys, "cite", "--bibtex")[1]
    assert "Experiments in Fluids" in run(capsys, "cite")[1]
    _, out, _ = run(capsys, "formats")
    assert [line.split()[0] for line in out.splitlines()] == [
        "png", "npy", "mat", "tif", "overlay", "pivlab", "openpiv", "davis"]


@pytest.mark.parametrize("command", [["--help"], ["image", "--help"], ["cite"], ["formats"]])
def test_light_commands_do_not_import_torch(command):
    code = (
        "import sys\n"
        "from flow_segmentation.cli import main\n"
        "try:\n    main(sys.argv[1:])\nexcept SystemExit:\n    pass\n"
        "heavy = {'torch', 'transformers', 'torchvision', 'scipy'} & set(sys.modules)\n"
        "sys.exit(f'imported {heavy}' if heavy else 0)\n"
    )
    done = subprocess.run([sys.executable, "-c", code, *command], capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr


def test_real_code_path(tiny_sam, frames_folder, tmp_path):
    """The installed command in its own process, with the tiny random SAM 2.1."""
    done = subprocess.run(
        [sys.executable, "-m", "flow_segmentation.cli", "video", str(frames_folder), "--point", "20,20",
         "--model", str(tiny_sam), "--device", "cpu", "--start-frame", "2", "--out", str(tmp_path / "o"),
         "--format", "png,npy,mat,tif,overlay,pivlab,openpiv,davis", "--json"],
        capture_output=True, text=True, check=False)
    assert done.returncode == 0, done.stderr
    data = json.loads(done.stdout)
    assert data["frames"] == 6 and data["files"]
    assert "Frame 6 of 6" in done.stderr
