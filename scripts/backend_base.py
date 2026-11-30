"""Pluggable visual extraction backend interface for wish-manga-translation-skill.

Decouples the MIT-licensed CLI / BubbleFit-CJK / QA core from external vision
pipelines (such as `manga-translator-ui` via subprocess, or a future lightweight
standalone inference backend).
"""
from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List


@dataclass
class ExtractedPageData:
    stem: str
    raw_path: Path
    clean_path: Path
    mask_path: Path
    raw_regions: List[Dict[str, Any]]
    text_mask_path: Path


class VisualBackend(ABC):
    """Abstract interface for manga vision extraction (bubble seg + text det + OCR + inpaint)."""

    name: str = "base"

    @abstractmethod
    def check_health(self, verify_hash: bool = False) -> Dict[str, Any]:
        """Return structured health diagnostics for `manga-loc doctor`."""
        raise NotImplementedError

    @abstractmethod
    def extract_batch(
        self,
        imgs: List[Path],
        work_dir: Path,
        device: str = "auto",
    ) -> Dict[str, ExtractedPageData]:
        """Run bubble segmentation, detection, OCR, and inpainting for a batch of pages.

        Must populate:
          - `<work_dir>/raw_stage/<name>`
          - `<work_dir>/bubble_masks/<stem>_bubbles.png`
          - `<work_dir>/clean/<stem>.png`
          - `<work_dir>/text_masks/<stem>.png`
        and return per-page `ExtractedPageData` keyed by `stem`.
        """
        raise NotImplementedError
