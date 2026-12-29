"""The flowseg command."""
from __future__ import annotations

import argparse
import contextlib
import json
import logging
import sys
import warnings
from pathlib import Path

EXIT_OK, EXIT_ERROR, EXIT_USAGE, EXIT_NOTHING = 0, 1, 2, 3

EXAMPLES = """examples:
  flowseg image frame.png --text "fingers" --out masks --format png,overlay
  flowseg image frame.png --point 420,310 --point 600,120,0 --out masks
  flowseg video frames --box 100,80,400,300 --out masks --format pivlab
  flowseg export masks --format openpiv --out openpiv_masks
  flowseg cite --bibtex

exit codes: 0 ok, 1 runtime error, 2 wrong usage, 3 nothing found
"""


class _WrongUsage(Exception):
    def __init__(self, parser, message):
        super().__init__(message)
        self.parser = parser


class _Parser(argparse.ArgumentParser):
    """Lets main() print the error, because with --json it must be a JSON object."""

    def error(self, message):
        raise _WrongUsage(self, message)


def _numbers(text, counts, example):
    try:
        values = [float(v) for v in text.split(",")]
    except ValueError:
        values = []
    if len(values) not in counts:
        raise argparse.ArgumentTypeError(f"'{text}' is not {example}")
    return values


def _point(text):
    x, y, label = (*_numbers(text, (2, 3), "X,Y or X,Y,0 or X,Y,1"), 1.0)[:3]
    if label not in (0, 1):
        raise argparse.ArgumentTypeError(f"'{text}': the third number must be 1 (inside) or 0 (outside)")
    return x, y, int(label)


def _box(text):
    return _numbers(text, (4,), "X0,Y0,X1,Y1")


def _formats(text):
    from .export import FORMATS

    names = list(dict.fromkeys(n.strip().lower() for n in text.split(",") if n.strip()))
    unknown = [n for n in names if n not in FORMATS]
    if unknown or not names:
        raise argparse.ArgumentTypeError(f"unknown format '{', '.join(unknown)}'. Choose from {', '.join(FORMATS)}")
    return names


def build_parser() -> argparse.ArgumentParser:
    from . import __version__

    parser = _Parser(
        prog="flowseg",
        description="Masks of objects and flow structures in images of fluid experiments, with SAM 2.1.",
        epilog=EXAMPLES,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--version", action="version", version=f"flowseg {__version__}")
    commands = parser.add_subparsers(dest="command", metavar="COMMAND", required=True)

    output = argparse.ArgumentParser(add_help=False)
    output.add_argument("--out", required=True, metavar="DIR", help="folder for the results")
    output.add_argument("--format", type=_formats, default=["png"], metavar="A,B",
                        help="output formats, see `flowseg formats` (default: png)")
    output.add_argument("--invert", action="store_true",
                        help="keep only the object (PIV formats mask the object out by default)")
    output.add_argument("--json", action="store_true", help="print one JSON object on stdout")

    prompt = argparse.ArgumentParser(add_help=False)
    group = prompt.add_argument_group("prompt (give a text, or points and/or a box)")
    group.add_argument("--text", help='what to look for, for example "hand" or "hand, arm"')
    group.add_argument("--point", type=_point, action="append", metavar="X,Y[,0|1]",
                       help="pixel inside the object, or outside with ,0 (repeat for more points)")
    group.add_argument("--box", type=_box, metavar="X0,Y0,X1,Y1", help="box around the object in pixels")
    prompt.add_argument("--model", default="large", metavar="NAME",
                        help="tiny, small, base_plus or large, or a local folder with weights (default: large)")
    prompt.add_argument("--device", default="auto", help="auto, cuda, mps or cpu (default: auto)")

    image = commands.add_parser("image", parents=[prompt, output], help="segment one image")
    image.add_argument("input", metavar="INPUT", help="image file, 8 or 16 bit")
    video = commands.add_parser("video", parents=[prompt, output], help="segment a folder of frames")
    video.add_argument("input", metavar="FOLDER", help="folder with one image per frame")
    video.add_argument("--start-frame", type=int, default=0, metavar="N",
                       help="frame of the prompt, counted from 0 (default: 0)")
    export = commands.add_parser("export", parents=[output], help="convert saved masks to other formats")
    export.add_argument("masks", metavar="MASKS", help="mask file, or folder with masks")
    export.add_argument("--source", metavar="FILE_OR_FOLDER", help="the images that belong to the masks")
    commands.add_parser("formats", help="list the output formats")
    cite = commands.add_parser("cite", help="show how to cite the paper")
    style = cite.add_mutually_exclusive_group()
    style.add_argument("--bibtex", action="store_true")
    style.add_argument("--doi", action="store_true")
    return parser


def _segment(args):
    from .api import segment_image, segment_sequence

    options = {
        "text": args.text,
        "points": [p[:2] for p in args.point] if args.point else None,
        "point_labels": [p[2] for p in args.point] if args.point else None,
        "box": args.box,
        "model": args.model,
        "device": args.device,
    }
    if args.command == "image":
        result = segment_image(args.input, **options)
    else:
        result = segment_sequence(args.input, start_frame=args.start_frame, **options)
    files = []
    if result.masks.any():
        files = result.save(args.out, formats=args.format, invert=args.invert)
    return result, files


def _export(args):
    import numpy as np

    from .api import _remind_once
    from .export import export_masks, load_masks, mask_files, mask_names
    from .io import UsageError
    from .result import MaskResult

    label_map = load_masks(args.masks)
    mask_folder = mask_files(args.masks)[0].resolve().parent
    if any((Path(args.out) / name).resolve() == mask_folder for name in args.format):
        raise UsageError(f"This would overwrite the masks in {mask_folder}.", "Use another folder for --out.")
    objects = [str(number) for number in np.unique(label_map) if number]
    result = MaskResult(label_map, names=mask_names(args.masks) or [], objects=objects)
    files = export_masks(label_map, args.out, names=result.names or None, formats=args.format,
                         invert=args.invert, source_files=args.source)
    if not result.masks.any():
        result.warnings.append("The masks are empty.")
    _remind_once()
    return result, files


def _run(args) -> int:
    from .citation import DOI, TEXT

    # Nothing but the answer may go to stdout, whatever the libraries print.
    with contextlib.redirect_stdout(sys.stderr), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("default")
        if args.command == "export":
            result, files = _export(args)
        else:
            result, files = _segment(args)
    notes = list(dict.fromkeys(
        [*result.warnings, *(str(w.message) for w in caught if issubclass(w.category, UserWarning))]))

    if args.command != "export" and not files:
        reason = " ".join(result.warnings) or "The mask is empty."
        return _fail(args, EXIT_NOTHING, reason,
                     "Try a simpler word, a point inside the object (--point X,Y) or a box. No files were written.")
    if args.json:
        _print_json({
            "ok": True,
            "command": args.command,
            "frames": len(result.label_map),
            "objects": len(result.objects),
            "area_fraction": [round(a, 6) for a in result.area_fraction],
            "files": [str(f) for f in files],
            "scores": result.scores,
            "warnings": notes,
            "citation": {"text": TEXT, "doi": DOI},
        })
        return EXIT_OK
    for note in notes:
        print(f"Warning: {note}", file=sys.stderr)
    area = result.area_fraction
    print(f"{len(area)} frame(s), {len(result.objects)} object(s), "
          f"masked area {100 * min(area):.1f} to {100 * max(area):.1f} % of the image")
    print(f"{len(files)} file(s) written in {Path(args.out)}")
    return EXIT_OK


def _print_json(data):
    print(json.dumps(data))


def _fail(args, code, error, hint="") -> int:
    if getattr(args, "json", False):
        _print_json({"ok": False, "error": error, "hint": hint})
    else:
        print(f"Error: {error}", file=sys.stderr)
        if hint:
            print(f"Hint: {hint}", file=sys.stderr)
    return code


def main(argv=None) -> int:
    from .io import FlowSegError, UsageError

    argv = sys.argv[1:] if argv is None else list(argv)
    try:
        args = build_parser().parse_args(argv)
    except _WrongUsage as error:
        options = argparse.Namespace(json="--json" in argv)
        return _fail(options, EXIT_USAGE, str(error), f"Run: {error.parser.prog} --help")
    if args.command == "cite":
        from .citation import cite

        print(cite("bibtex" if args.bibtex else "doi" if args.doi else "text"))
        return EXIT_OK
    if args.command == "formats":
        from .export import FORMATS

        for name, meaning in FORMATS.items():
            print(f"{name:<8} {meaning}")
        return EXIT_OK

    handler = logging.StreamHandler(sys.stderr)
    log = logging.getLogger("flow_segmentation")
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        return _run(args)
    except UsageError as error:
        return _fail(args, EXIT_USAGE, error.message, error.hint)
    except FlowSegError as error:
        return _fail(args, EXIT_ERROR, error.message, error.hint)
    except Exception as error:  # noqa: BLE001  (the user gets a message, not a traceback)
        hint = ""
        if "out of memory" in str(error).lower():
            hint = "Use a smaller model (--model tiny) or --device cpu."
        return _fail(args, EXIT_ERROR, str(error) or type(error).__name__, hint)
    finally:
        log.removeHandler(handler)


if __name__ == "__main__":
    sys.exit(main())
