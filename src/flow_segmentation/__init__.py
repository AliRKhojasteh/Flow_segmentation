"""Masks of objects and flow structures in images of fluid experiments (PIV, PTV and others)."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("flow-segmentation")
except PackageNotFoundError:  # the source folder is used without installing it
    __version__ = "unknown"

from .api import segment_image, segment_sequence
from .citation import cite
from .export import export_masks
from .io import FlowSegError, UsageError
from .result import MaskResult

__all__ = [
    "FlowSegError",
    "MaskResult",
    "UsageError",
    "cite",
    "export_masks",
    "segment_image",
    "segment_sequence",
]
