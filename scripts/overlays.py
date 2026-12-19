"""Persistent manual overlay registry and automatic replay engine (P0-1).

Stores manual pages (locks), localized image patches (diffusion redraws / surgical edits),
and parametric text boxes (margin notes / chapter-end labels) in `<work_dir>/overlays.json`,
with cropped image patch assets preserved in `<work_dir>/overlays/` across `finalize` cleanups.
"""
from __future__ import annotations

import json
import math
import re
import shutil
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from config_loader import resolve_font_paths
from engine_version import utc_now_iso

OVERLAYS_FILENAME = "overlays.json"
OVERLAYS_ASSET_DIR = "overlays"
VALID_OVERLAY_KINDS = {"locked_page", "patch", "text_box"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}

VERTICAL_PUNCT_MAP = {
    "（": "︵", "）": "︶", "【": "︻", "】": "︼",
    "《": "︽", "》": "︾", "「": "﹁", "」": "﹂",
    "『": "﹃", "』": "﹄", "〔": "︹", "〕": "︺",
    "［": "﹇", "］": "﹈", "｛": "︷", "｝": "︸",
    "…": "︙", "—": "︱",
}


def _natural_key(name: str) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(name))]


def overlays_json_path(work_dir: Path) -> Path:
    return Path(work_dir) / OVERLAYS_FILENAME


def overlays_asset_dir(work_dir: Path) -> Path:
    return Path(work_dir) / OVERLAYS_ASSET_DIR


def load_overlays(work_dir: Path) -> Dict[str, Any]:
    path = overlays_json_path(work_dir)
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and isinstance(data.get("overlays"), list):
                return data
        except Exception:
            pass
    return {"schema_version": 1, "overlays": []}


def save_overlays(work_dir: Path, data: Dict[str, Any]) -> Path:
    path = overlays_json_path(work_dir)
    entries = list(data.get("overlays", []))
    entries.sort(key=lambda e: (_natural_key(str(e.get("page", ""))), int(e.get("z_order", 10)), str(e.get("id", ""))))
    payload = {
        "schema_version": 1,
        "updated_at": utc_now_iso(),
        "overlays": entries,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def normalize_page_id(page: str, available_pages: Optional[List[str]] = None) -> str:
    tok = str(page).strip()
    if not available_pages:
        return tok
    if tok in available_pages:
        return tok
    if tok.isdigit():
        num = tok.lstrip("0") or "0"
        for s in available_pages:
            if s.isdigit() and (s.lstrip("0") or "0") == num:
                return s
    return tok


def sanitize_overlay_id(raw_id: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_\-]+", "_", str(raw_id).strip()).strip("_")
    return cleaned or "ov"


def upsert_overlay(work_dir: Path, entry: Dict[str, Any]) -> Dict[str, Any]:
    data = load_overlays(work_dir)
    entries: List[Dict[str, Any]] = list(data.get("overlays", []))
    oid = str(entry["id"]).strip()
    now = utc_now_iso()
    replaced = False
    for idx, existing in enumerate(entries):
        if str(existing.get("id")) == oid:
            merged = dict(existing)
            merged.update(entry)
            merged.setdefault("created_at", existing.get("created_at") or now)
            merged["updated_at"] = now
            entries[idx] = merged
            entry = merged
            replaced = True
            break
    if not replaced:
        entry = dict(entry)
        entry.setdefault("enabled", True)
        entry.setdefault("created_at", now)
        entry["updated_at"] = now
        entries.append(entry)
    data["overlays"] = entries
    save_overlays(work_dir, data)
    return entry


def remove_overlays(
    work_dir: Path,
    overlay_id: Optional[str] = None,
    page: Optional[str] = None,
    kind: Optional[str] = None,
    delete_files: bool = False,
) -> List[Dict[str, Any]]:
    data = load_overlays(work_dir)
    kept: List[Dict[str, Any]] = []
    removed: List[Dict[str, Any]] = []
    for entry in data.get("overlays", []):
        match = True
        if overlay_id is not None and str(entry.get("id")) != str(overlay_id):
            match = False
        if page is not None and str(entry.get("page")) != str(page):
            match = False
        if kind is not None and str(entry.get("kind")) != str(kind):
            match = False
        if match:
            removed.append(entry)
            if delete_files:
                for pkey in ("patch_path", "mask_path"):
                    rp = entry.get(pkey)
                    if rp:
                        cand = resolve_overlay_file(work_dir, str(rp))
                        if cand and cand.is_file() and overlays_asset_dir(work_dir).resolve() in cand.resolve().parents:
                            try:
                                cand.unlink()
                            except OSError:
                                pass
        else:
            kept.append(entry)
    data["overlays"] = kept
    save_overlays(work_dir, data)
    return removed


def get_page_overlays(
    data: Optional[Dict[str, Any]],
    page_id: str,
    include_disabled: bool = False,
) -> List[Dict[str, Any]]:
    if not data or not isinstance(data.get("overlays"), list):
        return []
    out = []
    for entry in data["overlays"]:
        if str(entry.get("page")) != str(page_id):
            continue
        if not include_disabled and entry.get("enabled", True) is False:
            continue
        out.append(entry)
    out.sort(key=lambda e: (int(e.get("z_order", 10)), str(e.get("id", ""))))
    return out


def is_page_locked(data: Optional[Dict[str, Any]], page_id: str) -> Optional[Dict[str, Any]]:
    for entry in get_page_overlays(data, page_id, include_disabled=False):
        if entry.get("kind") == "locked_page" and entry.get("locked", True) is not False:
            return entry
    return None


def get_locked_pages(data: Optional[Dict[str, Any]]) -> set[str]:
    if not data or not isinstance(data.get("overlays"), list):
        return set()
    return {
        str(e["page"])
        for e in data["overlays"]
        if e.get("kind") == "locked_page"
        and e.get("enabled", True) is not False
        and e.get("locked", True) is not False
        and e.get("page") is not None
    }


def resolve_overlay_file(work_dir: Path, raw_path: Optional[str]) -> Optional[Path]:
    if not raw_path:
        return None
    p = Path(raw_path)
    if p.is_absolute():
        return p
    return (Path(work_dir) / p).resolve()


def store_overlay_asset(work_dir: Path, src_path: Path, target_name: str) -> str:
    """Copy or save an asset image into `<work_dir>/overlays/<target_name>` and return relative POSIX path."""
    adir = overlays_asset_dir(work_dir)
    adir.mkdir(parents=True, exist_ok=True)
    dst = (adir / target_name).resolve()
    if src_path.resolve() != dst:
        shutil.copy2(src_path, dst)
    return f"{OVERLAYS_ASSET_DIR}/{target_name}"


def resolve_final_dir(
    work_dir: Path,
    manifest: Optional[Dict[str, Any]] = None,
    explicit_final_dir: Optional[str] = None,
) -> Path:
    if explicit_final_dir:
        return Path(explicit_final_dir).resolve()
    source_dir: Optional[Path] = None
    if manifest and manifest.get("source_dir"):
        source_dir = Path(str(manifest["source_dir"])).resolve()
    elif (work_dir / "project_manifest.json").is_file():
        try:
            m = json.loads((work_dir / "project_manifest.json").read_text(encoding="utf-8-sig"))
            if m.get("source_dir"):
                source_dir = Path(str(m["source_dir"])).resolve()
        except Exception:
            source_dir = None
    if source_dir is not None and source_dir.name.lower() in ("生肉", "raw", "raws"):
        return (source_dir.parent / "熟肉").resolve()
    return (work_dir.parent / "熟肉").resolve()


def _find_image_by_stem(folder: Optional[Path], stem: str) -> Optional[Path]:
    if not folder or not folder.is_dir():
        return None
    for ext in (".png", ".jpg", ".jpeg", ".webp", ".bmp"):
        cand = folder / f"{stem}{ext}"
        if cand.is_file():
            return cand
    return None


def resolve_locked_page_source(
    work_dir: Path,
    entry: Dict[str, Any],
    render_out: Optional[Path] = None,
    final_dir: Optional[Path] = None,
) -> Optional[Path]:
    """Locate the preserved image for a `locked_page` overlay."""
    page_id = str(entry["page"])
    sp = resolve_overlay_file(work_dir, entry.get("source_path"))
    if sp is not None and sp.is_file():
        return sp
    for cand_dir in (final_dir, (render_out / "final") if render_out else None):
        found = _find_image_by_stem(cand_dir, page_id)
        if found is not None:
            return found
    return None


def make_feather_mask(width: int, height: int, feather_px: int) -> np.ndarray:
    """Create a smooth float32 [0, 1] rectangular inner-edge feather mask of shape (height, width)."""
    if feather_px <= 0 or width <= 2 or height <= 2:
        return np.ones((height, width), dtype=np.float32)
    f = min(int(feather_px), max(1, min(width, height) // 3))
    wx = np.ones(width, dtype=np.float32)
    wy = np.ones(height, dtype=np.float32)
    ramp = np.linspace(0.0, 1.0, f + 2, dtype=np.float32)[1:-1]
    wx[:f] = ramp
    wx[-f:] = ramp[::-1]
    wy[:f] = ramp
    wy[-f:] = ramp[::-1]
    return np.minimum(wy[:, None], wx[None, :])


def parse_color(val: Any, default: Optional[Tuple[int, ...]] = None) -> Optional[Tuple[int, ...]]:
    if val is None:
        return default
    if isinstance(val, str):
        s = val.strip().lower()
        if s in ("", "none", "null", "transparent"):
            return None
        if s == "white":
            return (255, 255, 255)
        if s == "black":
            return (0, 0, 0)
        if s.startswith("#"):
            hx = s[1:]
            if len(hx) == 6:
                return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
            if len(hx) == 8:
                return (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16), int(hx[6:8], 16))
        parts = [p.strip() for p in s.split(",") if p.strip()]
        if len(parts) in (3, 4) and all(p.isdigit() for p in parts):
            return tuple(max(0, min(255, int(p))) for p in parts)
        return default
    if isinstance(val, (list, tuple)) and len(val) in (3, 4):
        try:
            return tuple(max(0, min(255, int(round(float(v))))) for v in val)
        except Exception:
            return default
    return default


def _to_rgba(col: Tuple[int, ...], default_alpha: int = 255) -> Tuple[int, int, int, int]:
    if len(col) == 4:
        return (col[0], col[1], col[2], col[3])
    return (col[0], col[1], col[2], default_alpha)


def _apply_patch_overlay(
    canvas_rgb: np.ndarray,
    entry: Dict[str, Any],
    work_dir: Path,
    final_dir: Optional[Path] = None,
) -> bool:
    H, W = canvas_rgb.shape[:2]
    bbox = entry.get("bbox")
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4):
        return False
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 0 or bh <= 0:
        return False

    patch_im: Optional[Image.Image] = None
    p_file = resolve_overlay_file(work_dir, entry.get("patch_path"))
    if p_file is not None and p_file.is_file():
        patch_im = Image.open(p_file)
    elif entry.get("source") == "final":
        final_img = _find_image_by_stem(final_dir, str(entry["page"]))
        if final_img is not None:
            with Image.open(final_img) as fim:
                patch_im = fim.convert("RGB").crop((x1, y1, x2, y2))
    if patch_im is None:
        return False

    has_alpha = patch_im.mode in ("RGBA", "LA") or ("transparency" in patch_im.info)
    if has_alpha:
        patch_rgba = patch_im.convert("RGBA")
        if patch_rgba.size != (bw, bh):
            patch_rgba = patch_rgba.resize((bw, bh), Image.Resampling.LANCZOS)
        p_arr = np.array(patch_rgba, dtype=np.float32)
        patch_rgb = p_arr[:, :, :3]
        alpha = p_arr[:, :, 3] / 255.0
    else:
        patch_rgb_im = patch_im.convert("RGB")
        if patch_rgb_im.size != (bw, bh):
            patch_rgb_im = patch_rgb_im.resize((bw, bh), Image.Resampling.LANCZOS)
        patch_rgb = np.array(patch_rgb_im, dtype=np.float32)
        alpha = np.ones((bh, bw), dtype=np.float32)

    m_file = resolve_overlay_file(work_dir, entry.get("mask_path"))
    feather_px = int(entry.get("feather_px", 4) or 0)
    if m_file is not None and m_file.is_file():
        with Image.open(m_file) as mim:
            m_l = mim.convert("L")
            if m_l.size == (W, H):
                m_l = m_l.crop((x1, y1, x2, y2))
            if m_l.size != (bw, bh):
                m_l = m_l.resize((bw, bh), Image.Resampling.BILINEAR)
            m_arr = np.array(m_l, dtype=np.float32) / 255.0
        if feather_px > 0:
            k = max(3, (feather_px // 2) * 2 + 1)
            m_arr = cv2.GaussianBlur(m_arr, (k, k), 0)
        alpha = alpha * np.clip(m_arr, 0.0, 1.0)
    elif not has_alpha and feather_px > 0:
        alpha = alpha * make_feather_mask(bw, bh, feather_px)

    opacity = float(entry.get("opacity", 1.0))
    alpha = np.clip(alpha * max(0.0, min(1.0, opacity)), 0.0, 1.0)[:, :, None]

    base_roi = canvas_rgb[y1:y2, x1:x2].astype(np.float32)
    blended = patch_rgb * alpha + base_roi * (1.0 - alpha)
    canvas_rgb[y1:y2, x1:x2] = np.clip(np.round(blended), 0, 255).astype(np.uint8)
    return True


def _load_overlay_font(style: str, size: int, fonts: Optional[Dict[str, str]] = None) -> ImageFont.FreeTypeFont:
    fmap = fonts or resolve_font_paths()["fonts"]
    fpath = fmap.get(style) or fmap.get("narration") or fmap.get("dialogue") or ""
    if fpath and Path(fpath).is_file():
        try:
            return ImageFont.truetype(fpath, max(8, int(size)))
        except Exception:
            pass
    return ImageFont.load_default()


def _draw_stroked_text(
    draw: ImageDraw.ImageDraw,
    xy: Tuple[float, float],
    text: str,
    font: Any,
    fill_rgba: Tuple[int, int, int, int],
    stroke_rgba: Optional[Tuple[int, int, int, int]],
    stroke_w: int,
    anchor: str = "mm",
) -> None:
    if stroke_rgba and stroke_w > 0:
        steps = max(8, int(2 * math.pi * stroke_w))
        for k in range(steps):
            ang = 2.0 * math.pi * k / steps
            draw.text(
                (xy[0] + stroke_w * math.cos(ang), xy[1] + stroke_w * math.sin(ang)),
                text,
                font=font,
                fill=stroke_rgba,
                anchor=anchor,
            )
    draw.text(xy, text, font=font, fill=fill_rgba, anchor=anchor)


def _apply_text_box_overlay(
    canvas_rgb: np.ndarray,
    entry: Dict[str, Any],
    fonts: Optional[Dict[str, str]] = None,
) -> bool:
    H, W = canvas_rgb.shape[:2]
    bbox = entry.get("bbox")
    text = str(entry.get("text", "")).strip()
    if not (isinstance(bbox, (list, tuple)) and len(bbox) == 4) or not text:
        return False
    x1, y1, x2, y2 = [int(round(float(v))) for v in bbox]
    x1, y1 = max(0, x1), max(0, y1)
    x2, y2 = min(W, x2), min(H, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw <= 4 or bh <= 4:
        return False

    direction = str(entry.get("direction", "h") or "h").lower()
    style = str(entry.get("style", "narration") or "narration").lower()
    padding = max(0, int(entry.get("padding", 4) or 0))
    align = str(entry.get("align", "center") or "center").lower()
    ink_col = parse_color(entry.get("ink_color"), (20, 20, 20)) or (20, 20, 20)
    bg_col = parse_color(entry.get("bg_color"), None)
    border_col = parse_color(entry.get("border_color"), None)
    border_w = max(0, int(entry.get("border_width", 0) or 0))
    stroke_col = parse_color(entry.get("stroke_color"), None)
    stroke_w = max(0, int(entry.get("stroke_width", 0) or 0))
    explicit_fs = entry.get("font_size")

    S = 2  # 2x supersampling for crisp edges
    surf = Image.new("RGBA", (bw * S, bh * S), (0, 0, 0, 0))
    draw = ImageDraw.Draw(surf)
    if bg_col is not None:
        draw.rectangle((0, 0, bw * S - 1, bh * S - 1), fill=_to_rgba(bg_col, 255))
    if border_col is not None and border_w > 0:
        draw.rectangle(
            (0, 0, bw * S - 1, bh * S - 1),
            outline=_to_rgba(border_col, 255),
            width=border_w * S,
        )

    lines = [ln for ln in text.replace("\r\n", "\n").split("\n") if ln]
    if not lines:
        return False

    inner_w = max(4, bw - 2 * padding)
    inner_h = max(4, bh - 2 * padding)
    ink_rgba = _to_rgba(ink_col, 255)
    stroke_rgba = _to_rgba(stroke_col, 255) if stroke_col is not None else None

    if direction == "v":
        max_col_len = max(len(ln) for ln in lines)
        n_cols = len(lines)
        if explicit_fs is not None:
            fs = max(8, int(round(float(explicit_fs))))
        else:
            fs_h = int(inner_h / max(1.0, max_col_len * 1.12))
            fs_w = int(inner_w / max(1.0, n_cols * 1.25))
            fs = max(10, min(fs_h, fs_w))
        font = _load_overlay_font(style, fs * S, fonts=fonts)
        step_y = fs * 1.08 * S
        step_x = fs * 1.22 * S
        total_w = (n_cols - 1) * step_x + fs * S
        start_x = (bw * S + total_w) / 2.0 - (fs * S) / 2.0
        for ci, col_text in enumerate(lines):
            cx = start_x - ci * step_x
            col_h = len(col_text) * step_y
            start_y = (bh * S - col_h) / 2.0 + step_y / 2.0
            for ri, ch in enumerate(col_text):
                glyph = VERTICAL_PUNCT_MAP.get(ch, ch)
                cy = start_y + ri * step_y
                _draw_stroked_text(draw, (cx, cy), glyph, font, ink_rgba, stroke_rgba, stroke_w * S, anchor="mm")
    else:
        if explicit_fs is not None:
            fs = max(8, int(round(float(explicit_fs))))
        else:
            max_chars = max(len(ln) for ln in lines)
            fs_w = int(inner_w / max(1.0, max_chars * 1.05))
            fs_h = int(inner_h / max(1.0, len(lines) * 1.28))
            fs = max(10, min(fs_w, fs_h))
        font = _load_overlay_font(style, fs * S, fonts=fonts)
        line_step = fs * 1.25 * S
        total_h = len(lines) * line_step
        start_y = (bh * S - total_h) / 2.0 + line_step / 2.0
        for li, ln in enumerate(lines):
            cy = start_y + li * line_step
            if align == "left":
                cx = padding * S
                anc = "lm"
            elif align == "right":
                cx = (bw - padding) * S
                anc = "rm"
            else:
                cx = (bw * S) / 2.0
                anc = "mm"
            _draw_stroked_text(draw, (cx, cy), ln, font, ink_rgba, stroke_rgba, stroke_w * S, anchor=anc)

    down = surf.resize((bw, bh), Image.Resampling.LANCZOS)
    base_roi = Image.fromarray(canvas_rgb[y1:y2, x1:x2]).convert("RGBA")
    comp = Image.alpha_composite(base_roi, down).convert("RGB")
    canvas_rgb[y1:y2, x1:x2] = np.array(comp, dtype=np.uint8)
    return True


def apply_page_overlays(
    base_rgb: np.ndarray,
    page_id: str,
    work_dir: Path,
    overlays_data: Optional[Dict[str, Any]] = None,
    fonts: Optional[Dict[str, str]] = None,
    final_dir: Optional[Path] = None,
) -> Tuple[np.ndarray, List[str]]:
    """Replay all enabled `patch` and `text_box` overlays for `page_id` onto `base_rgb`."""
    data = overlays_data if overlays_data is not None else load_overlays(work_dir)
    entries = [e for e in get_page_overlays(data, page_id, include_disabled=False) if e.get("kind") != "locked_page"]
    if not entries:
        return base_rgb, []

    out = base_rgb.copy()
    applied: List[str] = []
    for entry in entries:
        kind = entry.get("kind")
        ok = False
        if kind == "patch":
            ok = _apply_patch_overlay(out, entry, work_dir, final_dir=final_dir)
        elif kind == "text_box":
            ok = _apply_text_box_overlay(out, entry, fonts=fonts)
        if ok:
            applied.append(str(entry.get("id")))
    return out, applied
