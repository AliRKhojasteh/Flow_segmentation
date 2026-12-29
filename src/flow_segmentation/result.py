"""The object returned by segment_image and segment_sequence."""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import numpy as np


@dataclass
class MaskResult:
    """Masks of one image or of a sequence.

    label_map : uint16 array (T, H, W). 0 = background, 1..N = objects.
    names     : one name per frame (name of the image file), used for the file names.
    objects   : one name per object, in the order of the labels.
    scores    : one model score per object (0 to 1). This is what the model
                says about itself, not a measured accuracy.
                meta["score_type"] says which score it is.
    meta      : model, device, prompt, source files, warnings and so on.
    """

    label_map: np.ndarray
    names: list[str] = field(default_factory=list)
    objects: list[str] = field(default_factory=list)
    scores: list[float] = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def __post_init__(self):
        label_map = np.asarray(self.label_map)
        if label_map.ndim == 2:
            label_map = label_map[None]
        if label_map.ndim != 3:
            raise ValueError(f"label_map must have shape (T, H, W), got {label_map.shape}")
        self.label_map = label_map.astype(np.uint16, copy=False)

    @property
    def masks(self) -> np.ndarray:
        """Boolean array (T, H, W). True = inside any segmented object."""
        return self.label_map > 0

    @property
    def area_fraction(self) -> list[float]:
        """Fraction of the image covered by objects, one value per frame."""
        return [float(np.count_nonzero(frame)) / frame.size for frame in self.label_map]

    @property
    def warnings(self) -> list[str]:
        return self.meta.setdefault("warnings", [])

    def save(self, out_dir, formats=("png",), invert=False, source_files=None) -> list[Path]:
        """Write the masks to out_dir and return the list of files.

        See export_masks for the formats and for the meaning of invert.
        source_files is only needed when the images were given as an array.
        """
        from .export import export_masks

        return export_masks(
            self.label_map,
            out_dir,
            names=self.names or None,
            formats=formats,
            invert=invert,
            source_files=source_files or self.meta.get("source_files") or None,
        )

    def __repr__(self):
        t, h, w = self.label_map.shape
        return f"MaskResult(frames={t}, height={h}, width={w}, objects={self.objects})"
