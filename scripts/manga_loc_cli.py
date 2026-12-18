"""JSON-First Manga Localization CLI for Autonomous Multimodal Agents.

Subcommands:
  doctor       Check Python/GPU/backend/models/fonts readiness (works with stdlib only).
  setup        Configure existing MTU backend or install via `uv`, download verified models
               & SIL OFL fonts from upstream repos, or print manual download guide (`--manual`).
  extract      Detect text, OCR, segment bubbles, clean pages via pluggable vision backend,
               sort into panel-aware Japanese reading order, compute char budgets, and build
               numbered preview contact sheets.
  merge-trans  Safely merge batch translations or targeted rework patches into a master
               translations JSON by (page_id, id).
  validate     Verify translation JSON completeness, format, kana leaks, and length budgets.
  render       Batch or incremental (`--pages`) BubbleFit-CJK v3.1 typesetting + RGBA layers
               + rendered overview contact sheets.
  qa           6-dimension quantitative acceptance check + actionable `qa_summary.json` +
               side-by-side Raw/Rendered defect contact sheet (`qa_defects_sheet.png`).
  crop         Generate high-res Raw|Clean|Rendered zoomed triptychs for specific `page:id`s.
  finalize     Publish ONLY final images into `<final_dir>` (default `熟肉`), keep lightweight
               JSON metadata in `work`, and clean up bulky intermediate images to save disk.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import shutil
import sys
import time
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional, Tuple

# Ensure UTF-8 stdout/stderr on Windows regardless of caller shell
if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(sys.stderr, "reconfigure"):
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")

SCRIPT_DIR = Path(__file__).resolve().parent
SKILL_ROOT = SCRIPT_DIR.parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from config_loader import resolve_font_paths, resolve_runtime_config

VALID_STYLES = {"dialogue", "shout", "narration", "title", "dark_panel", "cute"}
VALID_DIRS = {"v", "h"}
VALID_STROKES = {"auto", "white", "black", "none"}
VALID_INKS = {"auto", "black", "white"}
VALID_GROUP_ALIGNS = {"auto", "top", "keep_y"}
VALID_LATIN_MODES = {"auto", "upright"}
IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def natural_key(name: str) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", name)]


def parse_page_filter(pages_arg: Any, available_stems: List[str]) -> List[str]:
    """PowerShell-proof page filter: handles commas, spaces, lists, and stripped leading zeros (064 -> 64)."""
    if not pages_arg:
        return list(available_stems)
    raw_items = pages_arg if isinstance(pages_arg, list) else [str(pages_arg)]
    tokens: List[str] = []
    for item in raw_items:
        for tok in re.split(r"[,\s]+", str(item).strip()):
            if tok:
                tokens.append(tok)
    if not tokens:
        return list(available_stems)

    exact = set(tokens)
    num_tokens = {t.lstrip("0") or "0" for t in tokens if t.isdigit()}
    matched = []
    for s in available_stems:
        if s in exact or (s.isdigit() and (s.lstrip("0") or "0") in num_tokens):
            matched.append(s)
    return matched


def emit_json(obj: Dict[str, Any]) -> None:
    print(json.dumps(obj, ensure_ascii=False, indent=2))


def default_fonts(fonts_dir: Optional[str | Path] = None) -> Dict[str, str]:
    rt = resolve_runtime_config({"fonts_dir": str(fonts_dir)} if fonts_dir else None)
    return resolve_font_paths(Path(rt["fonts_dir"]))["fonts"]


def _load_ui_font(size: int) -> Any:
    from PIL import ImageFont

    sys_name = platform.system().lower()
    if sys_name == "windows":
        candidates = (
            r"C:\Windows\Fonts\msyhbd.ttc",
            r"C:\Windows\Fonts\msyh.ttc",
            r"C:\Windows\Fonts\simhei.ttf",
        )
    elif sys_name == "darwin":
        candidates = (
            "/System/Library/Fonts/PingFang.ttc",
            "/System/Library/Fonts/Helvetica.ttc",
        )
    else:
        candidates = (
            "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        )
    for p in candidates:
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except Exception:
                pass
    return ImageFont.load_default()


def _build_contact_sheets(
    image_items: List[Tuple[str, Path]],
    out_dir: Path,
    prefix: str = "sheet",
    per_sheet: int = 6,
    cols: int = 3,
    tile_w: int = 520,
    tile_h: int = 760,
) -> List[str]:
    """Stitch numbered/rendered pages into compact grid sheets for low-token multimodal viewing."""
    from PIL import Image, ImageDraw

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob(f"{prefix}_*.jpg"):
        try:
            old.unlink()
        except Exception:
            pass

    sheet_paths: List[str] = []
    f_hdr = _load_ui_font(16)
    pad = 12
    hdr_h = 26

    for s_idx in range(0, len(image_items), per_sheet):
        chunk = image_items[s_idx : s_idx + per_sheet]
        n = len(chunk)
        c = min(cols, n)
        r = math.ceil(n / c)
        cw = c * tile_w + (c + 1) * pad
        ch = r * (tile_h + hdr_h) + (r + 1) * pad
        canvas = Image.new("RGB", (cw, ch), (240, 242, 246))
        draw = ImageDraw.Draw(canvas)

        for i, (label, path) in enumerate(chunk):
            ri, ci = i // c, i % c
            ox = pad + ci * (tile_w + pad)
            oy = pad + ri * (tile_h + hdr_h + pad)
            draw.rectangle((ox, oy, ox + tile_w, oy + hdr_h), fill=(35, 42, 54))
            draw.text((ox + 8, oy + 3), label, fill=(255, 255, 255), font=f_hdr)
            im = Image.open(path).convert("RGB")
            scale = min(tile_w / max(1, im.width), tile_h / max(1, im.height))
            nw, nh = max(1, int(im.width * scale)), max(1, int(im.height * scale))
            im_r = im.resize((nw, nh), Image.Resampling.LANCZOS)
            bg = Image.new("RGB", (tile_w, tile_h), (225, 228, 234))
            bg.paste(im_r, ((tile_w - nw) // 2, (tile_h - nh) // 2))
            canvas.paste(bg, (ox, oy + hdr_h))

        sp = out_dir / f"{prefix}_{s_idx // per_sheet + 1:02d}.jpg"
        canvas.save(sp, quality=88)
        sheet_paths.append(str(sp))

    return sheet_paths


def _annotate_ocr_preview(
    raw_rgb: Any,
    regions: List[Dict[str, Any]],
    panels: List[Tuple[int, int, int, int]],
    out_path: Path,
) -> None:
    """Draw numbered reading-order boxes and subtle panel frames on a copy of the raw page."""
    from PIL import Image, ImageDraw

    im = Image.fromarray(raw_rgb).convert("RGB")
    draw = ImageDraw.Draw(im)
    H, W = raw_rgb.shape[:2]
    f_id = _load_ui_font(max(13, int(round(H * 0.017))))

    for _pi, (px1, py1, px2, py2) in enumerate(panels, 1):
        draw.rectangle((px1, py1, px2, py2), outline=(80, 145, 235), width=1)

    for r in regions:
        x1, y1, x2, y2 = r["bbox"]
        col = (16, 158, 72) if r["has_bubble"] else (230, 108, 18)
        draw.rectangle((x1, y1, x2, y2), outline=col, width=2)
        tag = f"#{r['id']}"
        tb = draw.textbbox((0, 0), tag, font=f_id)
        tw, th = tb[2] - tb[0] + 6, tb[3] - tb[1] + 4
        tx = max(0, min(W - tw, x1))
        ty = max(0, y1 - th) if y1 >= th else min(H - th, y2)
        draw.rectangle((tx, ty, tx + tw, ty + th), fill=col)
        draw.text((tx + 3, ty + 1), tag, fill=(255, 255, 255), font=f_id)

    if W > 960:
        nh = int(round(H * 960 / W))
        im = im.resize((960, nh), Image.Resampling.LANCZOS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    im.save(out_path, quality=88)


def _classify_bg_and_budget(
    clean_rgb: Any,
    bmask: Any,
    bbox: List[int],
    has_bubble: bool,
    page_h: int,
    text_mask: Any = None,
) -> Tuple[str, str, int]:
    """Infer background category, default style hint, and comfortable CJK char budget."""
    import cv2
    import numpy as np
    from qa_engine import extract_bubble_interior_mask

    H, W = clean_rgb.shape[:2]
    x1, y1, x2, y2 = [max(0, int(v)) for v in bbox]
    x2, y2 = min(W, x2), min(H, y2)
    crop = clean_rgb[y1:y2, x1:x2]
    gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.size else np.array([[255]], dtype=np.uint8)
    samples = gray.ravel()
    if text_mask is not None and crop.size:
        tm_crop = text_mask[y1:y2, x1:x2]
        if tm_crop.shape == gray.shape:
            # Exclude text strokes so raw images classify background accurately without pre-inpainting
            non_text = tm_crop < 35
            bg_vals = gray[non_text]
            if bg_vals.size < 16:
                px1, py1 = max(0, x1 - 6), max(0, y1 - 6)
                px2, py2 = min(W, x2 + 6), min(H, y2 + 6)
                pad_gray = cv2.cvtColor(clean_rgb[py1:py2, px1:px2], cv2.COLOR_RGB2GRAY)
                pad_tm = text_mask[py1:py2, px1:px2]
                bg_vals = pad_gray[pad_tm < 35]
            if bg_vals.size >= 16:
                samples = bg_vals
    med = float(np.median(samples))
    std = float(np.std(samples))

    if has_bubble:
        bg_type = "white_bubble" if med > 210 else ("dark_bubble" if med < 110 else "toned_bubble")
        style_hint = "dark_panel" if med < 110 else "dialogue"
    else:
        if med < 115:
            bg_type = "dark_panel"
            style_hint = "dark_panel"
        elif med > 225 and std < 25:
            bg_type = "light_open"
            style_hint = "narration"
        else:
            bg_type = "complex_bg"
            style_hint = "narration"

    interior_m, _ = extract_bubble_interior_mask(bmask, bbox, has_bubble)
    area = float(np.count_nonzero(interior_m)) if has_bubble else float(max(1, (x2 - x1) * (y2 - y1)))
    usable_area = area * (0.62 if has_bubble else 0.85)
    base_body = max(14.0, page_h * 0.0215)
    cell_area = (base_body * 1.15) ** 2
    budget = max(2, int(round(usable_area / max(1.0, cell_area))))
    return bg_type, style_hint, budget


def _estimate_orig_font_and_angle(
    lines: List[Any],
    bbox: List[int],
    direction: str,
) -> Tuple[Optional[float], Optional[float]]:
    """Estimate original glyph size (px) and clockwise tilt angle (deg) from OCR line quads."""
    import cv2
    import numpy as np

    minor_axes: List[float] = []
    tilt_angles: List[float] = []
    for poly in lines or []:
        if not poly or len(poly) < 3:
            continue
        pts = np.asarray(poly, dtype=np.float32)
        rect = cv2.minAreaRect(pts)
        w, h = float(rect[1][0]), float(rect[1][1])
        mn, mx = min(w, h), max(w, h)
        if mn >= 4.0:
            minor_axes.append(mn)
        # Only estimate tilt angle on elongated quads (aspect >= 2.0)
        if mn >= 6.0 and mx >= mn * 2.0 and len(pts) >= 4:
            # Find longest edge vector (dx, dy)
            edges = [pts[(i + 1) % len(pts)] - pts[i] for i in range(len(pts))]
            long_e = max(edges, key=lambda v: float(v[0] * v[0] + v[1] * v[1]))
            dx, dy = float(long_e[0]), float(long_e[1])
            if direction == "v":
                # Canonical vertical text axis points downward (0, +1)
                if dy < 0:
                    dx, dy = -dx, -dy
                # Clockwise rotation from (0, +1): +x is CCW, -x is CW -> atan2(-dx, dy)
                ang = math.degrees(math.atan2(-dx, dy))
            else:
                # Canonical horizontal text axis points rightward (+1, 0)
                if dx < 0:
                    dx, dy = -dx, -dy
                # Clockwise rotation from (+1, 0): +y is CW -> atan2(dy, dx)
                ang = math.degrees(math.atan2(dy, dx))
            if -68.0 <= ang <= 68.0:
                tilt_angles.append(ang)

    orig_font_px = round(float(np.median(minor_axes)), 1) if minor_axes else None
    angle_hint = None
    if tilt_angles:
        med_ang = float(np.median(tilt_angles))
        if abs(med_ang) >= 2.5:
            angle_hint = round(med_ang, 1)
    return orig_font_px, angle_hint


def _is_garbled_bubble_ocr(jp: str) -> bool:
    """Detect broken/garbled OCR common inside heavily tilted/diagonal speech bubbles."""
    norm = unicodedata.normalize("NFKC", jp).strip()
    if not norm:
        return False
    # Suspicious programming/symbol characters rarely seen in manga dialogue
    weird_syms = sum(1 for c in norm if c in "#{}[]<>\\|_^$@%*=+`")
    if weird_syms >= 2 or (weird_syms >= 1 and len(norm) <= 6):
        return True
    # Mixed digits + ASCII letters + weird symbols (e.g. '#q44}') without forming a normal word
    if re.search(r"[A-Za-z]", norm) and re.search(r"\d", norm) and weird_syms >= 1:
        return True
    return False


def _annotate_tilted_bubbles(bmask: Any, parsed_regs: List[Dict[str, Any]]) -> None:
    """Detect elongated diagonal speech bubbles (e.g. 54 deg) via bubble-mask PCA."""
    import cv2
    import numpy as np

    if not parsed_regs:
        return
    n_cc, cc_labels, cc_stats, _ = cv2.connectedComponentsWithStats((bmask > 127).astype(np.uint8), connectivity=8)
    if n_cc < 2:
        return
    H, W = bmask.shape[:2]
    cc_to_indices: Dict[int, List[int]] = {}
    for idx, reg in enumerate(parsed_regs):
        if not reg.get("has_bubble"):
            continue
        x1, y1, x2, y2 = reg["bbox"]
        roi = cc_labels[max(0, y1):min(H, y2), max(0, x1):min(W, x2)]
        if roi.size == 0:
            continue
        u, c = np.unique(roi, return_counts=True)
        cands = [(int(cnt), int(uid)) for uid, cnt in zip(u, c) if uid != 0]
        if cands:
            best_cid = max(cands)[1]
            cc_to_indices.setdefault(best_cid, []).append(idx)

    for cid, idxs in cc_to_indices.items():
        area = int(cc_stats[cid, cv2.CC_STAT_AREA])
        if area < 10000:
            continue
        ys, xs = np.nonzero(cc_labels == cid)
        if xs.size < 200:
            continue
        step = max(1, xs.size // 4000)
        pts = np.column_stack((xs[::step], ys[::step])).astype(np.float64)
        pts_c = pts - pts.mean(axis=0, keepdims=True)
        cov = (pts_c.T @ pts_c) / max(1, len(pts_c))
        eigvals, eigvecs = np.linalg.eigh(cov)
        major_std = math.sqrt(max(1e-6, float(eigvals[1])))
        minor_std = math.sqrt(max(1e-6, float(eigvals[0])))
        aspect = major_std / minor_std
        if aspect < 2.0:
            continue
        vx, vy = float(eigvecs[0, 1]), float(eigvecs[1, 1])
        if vy < 0:
            vx, vy = -vx, -vy
        ang_v = math.degrees(math.atan2(-vx, vy))
        if not (15.0 <= abs(ang_v) <= 75.0):
            continue
        bx = int(cc_stats[cid, cv2.CC_STAT_LEFT])
        by = int(cc_stats[cid, cv2.CC_STAT_TOP])
        bw = int(cc_stats[cid, cv2.CC_STAT_WIDTH])
        bh = int(cc_stats[cid, cv2.CC_STAT_HEIGHT])
        bubble_bbox = [bx, by, bx + bw, by + bh]
        for ri in idxs:
            reg = parsed_regs[ri]
            flags = reg.setdefault("ocr_flags", [])
            if "tilted_bubble_candidate" not in flags:
                flags.append("tilted_bubble_candidate")
            reg["angle_hint"] = round(ang_v, 1)
            reg["bubble_bbox"] = bubble_bbox
            if len(idxs) >= 2:
                reg["_tilted_cc_id"] = cid


def _annotate_furigana_and_dots(
    raw_rgb: Any,
    bmask: Any,
    parsed_regs: List[Dict[str, Any]],
    page_h: int,
) -> None:
    """Flag tiny furigana strips and dot-only bubbles prone to MangaOCR hallucinations."""
    import cv2
    import numpy as np

    if not parsed_regs:
        return
    H, W = raw_rgb.shape[:2]
    gray = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2GRAY)
    base_body = max(14.0, page_h * 0.0215)

    n_cc, cc_labels, _, _ = cv2.connectedComponentsWithStats((bmask > 127).astype(np.uint8), connectivity=8)
    cc_to_indices: Dict[int, List[int]] = {}
    for idx, reg in enumerate(parsed_regs):
        if not reg.get("has_bubble"):
            continue
        x1, y1, x2, y2 = reg["bbox"]
        rx1, ry1, rx2, ry2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if rx2 <= rx1 or ry2 <= ry1:
            continue
        roi = cc_labels[ry1:ry2, rx1:rx2]
        u, c = np.unique(roi, return_counts=True)
        cands = [(int(cnt), int(uid)) for uid, cnt in zip(u, c) if uid != 0]
        if cands:
            cc_to_indices.setdefault(max(cands)[1], []).append(idx)

    # 1. Tiny narrow furigana strip sitting next to a larger main region in the same bubble
    for idxs in cc_to_indices.values():
        if len(idxs) < 2:
            continue
        for i in idxs:
            ri = parsed_regs[i]
            bx1, by1, bx2, by2 = ri["bbox"]
            bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
            minor_i = min(bw, bh)
            if minor_i > max(18.0, base_body * 0.68):
                continue
            area_i = bw * bh
            for j in idxs:
                if i == j:
                    continue
                rj = parsed_regs[j]
                sx1, sy1, sx2, sy2 = rj["bbox"]
                sw, sh = max(1, sx2 - sx1), max(1, sy2 - sy1)
                minor_j = min(sw, sh)
                if minor_j < minor_i * 1.40 and (sw * sh) < area_i * 2.2:
                    continue
                gap_x = max(0, max(bx1 - sx2, sx1 - bx2))
                gap_y = max(0, max(by1 - sy2, sy1 - by2))
                ov_y = max(0, min(by2, sy2) - max(by1, sy1)) / float(bh)
                ov_x = max(0, min(bx2, sx2) - max(bx1, sx1)) / float(bw)
                max_gap = max(24.0, base_body * 1.15)
                if (ov_y >= 0.45 and gap_x <= max_gap) or (ov_x >= 0.45 and gap_y <= max_gap):
                    flags = ri.setdefault("ocr_flags", [])
                    if "furigana_strip_candidate" not in flags:
                        flags.append("furigana_strip_candidate")
                    break

    # 2. Dot-only bubbles (`……`) where MangaOCR hallucinates kana/kanji
    max_dot_dim = max(10, int(round(base_body * 0.36)))
    max_dot_area = max(85, int(round(base_body * base_body * 0.10)))
    for reg in parsed_regs:
        if not reg.get("has_bubble") or reg.get("bg_type") != "white_bubble":
            continue
        jp = str(reg.get("jp", "")).strip()
        if not re.search(r"[\u3040-\u30FF\u4E00-\u9FFF]", jp):
            continue
        x1, y1, x2, y2 = reg["bbox"]
        rx1, ry1, rx2, ry2 = max(0, x1), max(0, y1), min(W, x2), min(H, y2)
        if rx2 <= rx1 or ry2 <= ry1:
            continue
        dark = (gray[ry1:ry2, rx1:rx2] < 170) & (bmask[ry1:ry2, rx1:rx2] > 127)
        if not np.any(dark):
            continue
        n_d, _, d_st, _ = cv2.connectedComponentsWithStats(dark.astype(np.uint8), connectivity=8)
        sig_ccs = []
        for ci in range(1, n_d):
            area = int(d_st[ci, cv2.CC_STAT_AREA])
            if area < 4:
                continue
            cw = int(d_st[ci, cv2.CC_STAT_WIDTH])
            ch = int(d_st[ci, cv2.CC_STAT_HEIGHT])
            sig_ccs.append((cw, ch, area))
        if sig_ccs and all(cw <= max_dot_dim and ch <= max_dot_dim and area <= max_dot_area for cw, ch, area in sig_ccs):
            flags = reg.setdefault("ocr_flags", [])
            if "visual_dots_only_candidate" not in flags:
                flags.append("visual_dots_only_candidate")


def _is_foreign_english_text(jp: str) -> bool:
    """Detect intentional English/Latin dialogue (even when MangaOCR outputs fullwidth Latin)."""
    norm = unicodedata.normalize("NFKC", jp).strip()
    if not norm:
        return False
    # If any hiragana, katakana, or CJK ideograph exists, it's not pure English dialogue
    if re.search(r"[\u3040-\u30FF\u4E00-\u9FFF]", norm):
        return False
    latin = re.findall(r"[A-Za-z]", norm)
    alnum = re.findall(r"[A-Za-z0-9]", norm)
    return len(latin) >= 3 and (len(latin) / max(1, len(alnum))) >= 0.75


def _ocr_flags(
    jp: str,
    has_bubble: bool,
    bbox: List[int],
    page_h: int,
    orig_font_px: Optional[float] = None,
) -> List[str]:
    flags: List[str] = []
    s = jp.strip()
    bw, bh = max(1, bbox[2] - bbox[0]), max(1, bbox[3] - bbox[1])
    if (not has_bubble) and re.fullmatch(r"\d{1,3}", s) and (bbox[1] / max(1, page_h) > 0.93 or bbox[3] / max(1, page_h) < 0.07):
        flags.append("page_number_candidate")
    if not has_bubble and len(s) <= 4 and "page_number_candidate" not in flags:
        flags.append("non_bubble_sfx_candidate")
    if min(bw, bh) < max(16, int(page_h * 0.018)):
        flags.append("very_small_box")
    if len(s) >= 4 and len(set(s)) == 1 and s[0] not in ("…", "・", "。", "!", "！", "?", "？"):
        flags.append("suspicious_ocr_repeat")
    if not s:
        flags.append("empty_ocr")
    if _is_foreign_english_text(s):
        flags.append("foreign_english_candidate")
    if has_bubble and _is_garbled_bubble_ocr(s):
        flags.append("garbled_ocr_candidate")
    base_body = max(14.0, page_h * 0.0215)
    if orig_font_px is not None and orig_font_px >= base_body * 1.60:
        flags.append("large_emphasis_candidate")
    return flags


def _discover_series_glossaries(in_dir: Path, work_dir: Path) -> List[str]:
    """Look for existing volume/series glossaries in parent or sibling volume directories."""
    found: List[Path] = []
    seen: set[str] = set()

    def add_if(p: Path) -> None:
        if p.is_file():
            rp = str(p.resolve())
            if rp not in seen:
                seen.add(rp)
                found.append(p.resolve())

    for base in (work_dir, in_dir.parent, in_dir.parent.parent):
        if base and base.exists():
            add_if(base / "series_glossary.json")
            add_if(base / "glossary.json")
            add_if(base / "work" / "glossary.json")

    series_root = in_dir.parent.parent
    if series_root.is_dir():
        try:
            for sib in sorted(series_root.iterdir(), key=lambda x: natural_key(x.name)):
                if not sib.is_dir() or sib.resolve() == in_dir.parent.resolve():
                    continue
                add_if(sib / "work" / "glossary.json")
                add_if(sib / "glossary.json")
        except Exception:
            pass
    return [str(p) for p in found[:12]]


def _get_visual_backend(rt: Dict[str, Any]) -> Any:
    backend_name = rt.get("backend", "mtu")
    if backend_name == "mtu":
        from backend_mtu import MTUVisionBackend

        return MTUVisionBackend(mtu_dir=rt.get("mtu_dir"), mtu_python=rt.get("mtu_python"))
    raise SystemExit(f"Unsupported vision backend: {backend_name!r}. Supported: 'mtu'.")


def cmd_doctor(args: argparse.Namespace) -> None:
    from setup_manager import run_doctor

    report = run_doctor(
        verify_hash=bool(args.verify_hash),
        overrides={"mtu_dir": args.mtu_dir} if args.mtu_dir else None,
    )
    emit_json(report)
    if args.strict and report["status"] == "needs_setup":
        sys.exit(2)


def cmd_setup(args: argparse.Namespace) -> None:
    from setup_manager import run_setup

    result = run_setup(args)
    emit_json(result)
    if result.get("status") in ("failed", "license_confirmation_required"):
        sys.exit(2)


def cmd_extract(args: argparse.Namespace) -> None:
    import numpy as np
    from PIL import Image
    from reading_order import sort_regions_reading_order

    t0 = time.perf_counter()
    in_dir = Path(args.input).resolve()
    work_dir = Path(args.work).resolve()
    if not in_dir.exists():
        raise SystemExit(f"Input directory not found: {in_dir}")

    preview_dir = work_dir / "ocr_preview"
    sheets_dir = work_dir / "preview_sheets"
    preview_dir.mkdir(parents=True, exist_ok=True)
    sheets_dir.mkdir(parents=True, exist_ok=True)

    # Strictly scan ONLY direct top-level image files (never recurse into existing output folders!)
    imgs = sorted(
        [p for p in in_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: natural_key(p.name),
    )
    if args.pages:
        wanted = set(parse_page_filter(args.pages, [p.stem for p in imgs]))
        imgs = [p for p in imgs if p.stem in wanted]
    if not imgs:
        raise SystemExit(f"No top-level manga images found in {in_dir}")

    refresh_masks_only = bool(getattr(args, "refresh_masks_only", False))
    ocr_work_path = work_dir / "ocr_work.json"
    manifest_path = work_dir / "project_manifest.json"
    existing_manifest: Optional[Dict[str, Any]] = None
    existing_ocr: Optional[Dict[str, Any]] = None
    if manifest_path.is_file():
        try:
            existing_manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
        except Exception:
            existing_manifest = None
    if ocr_work_path.is_file():
        try:
            existing_ocr = json.loads(ocr_work_path.read_text(encoding="utf-8-sig"))
        except Exception:
            existing_ocr = None
    if refresh_masks_only and (not existing_manifest or not existing_manifest.get("pages")):
        raise SystemExit(f"--refresh-masks-only requires an existing {manifest_path}.")

    rt = resolve_runtime_config({
        "backend": args.backend,
        "mtu_dir": args.mtu_dir,
        "device": args.device,
    })
    backend = _get_visual_backend(rt)
    extracted = backend.extract_batch(imgs, work_dir=work_dir, device=rt["device"])

    if refresh_masks_only and existing_manifest is not None:
        refreshed_pages: List[str] = []
        for p in imgs:
            stem = p.stem
            ep = extracted[stem]
            if stem in existing_manifest["pages"]:
                existing_manifest["pages"][stem]["raw_path"] = str(ep.raw_path)
                existing_manifest["pages"][stem]["clean_path"] = str(ep.clean_path)
                existing_manifest["pages"][stem]["mask_path"] = str(ep.mask_path)
                existing_manifest["pages"][stem]["text_mask_path"] = str(ep.text_mask_path)
                refreshed_pages.append(stem)
        existing_manifest["backend"] = backend.name
        if backend.name == "mtu":
            existing_manifest["mtu_dir"] = rt["mtu_dir"]
            existing_manifest["mtu_python"] = rt["mtu_python"]
        manifest_path.write_text(json.dumps(existing_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        emit_json({
            "status": "ok",
            "command": "extract",
            "mode": "refresh_masks_only",
            "backend": backend.name,
            "elapsed_sec": round(time.perf_counter() - t0, 2),
            "page_count": len(refreshed_pages),
            "pages": refreshed_pages,
            "project_manifest_json": str(manifest_path),
            "ocr_work_json": str(ocr_work_path) if ocr_work_path.is_file() else None,
        })
        return

    # Incremental `--pages` merge: preserve other pages when re-extracting a subset of the same source_dir
    preserve_existing = bool(
        args.pages
        and existing_manifest
        and Path(str(existing_manifest.get("source_dir", ""))).resolve() == in_dir
    )
    ocr_work: Dict[str, Any] = {
        "pages": dict(existing_ocr.get("pages", {})) if (preserve_existing and existing_ocr) else {}
    }
    manifest: Dict[str, Any] = {
        "source_dir": str(in_dir),
        "work_dir": str(work_dir),
        "backend": backend.name,
        "pages": dict(existing_manifest.get("pages", {})) if (preserve_existing and existing_manifest) else {},
    }
    if backend.name == "mtu":
        manifest["mtu_dir"] = rt["mtu_dir"]
        manifest["mtu_python"] = rt["mtu_python"]
    preview_items: List[Tuple[str, Path]] = []
    total_regions = 0
    non_bubble_count = 0
    flagged_ocr_count = 0

    for p in imgs:
        stem = p.stem
        ep = extracted[stem]
        raw_rgb = np.array(Image.open(ep.raw_path).convert("RGB"))
        H, W = raw_rgb.shape[:2]
        clean_rgb = np.array(Image.open(ep.clean_path).convert("RGB"))
        bmask = np.array(Image.open(ep.mask_path).convert("L"))
        tmask = np.array(Image.open(ep.text_mask_path).convert("L")) if ep.text_mask_path.is_file() else None
        if tmask is not None and tmask.shape != (H, W):
            import cv2 as _cv2

            tmask = _cv2.resize(tmask, (W, H), interpolation=_cv2.INTER_LINEAR)

        parsed_regs = []
        for r in ep.raw_regions:
            lines = r.get("lines", [])
            xs = [pt[0] for poly in lines for pt in poly]
            ys = [pt[1] for poly in lines for pt in poly]
            if not xs:
                continue
            bbox = [int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys))]
            x1, y1, x2, y2 = bbox
            ov_bubble = float(np.mean(bmask[max(0, y1) : y2, max(0, x1) : x2] > 127)) if (x2 > x1 and y2 > y1) else 0.0
            has_bubble = ov_bubble > 0.15
            direction = r.get("direction", "v")
            if direction not in ("v", "h"):
                direction = "h" if (x2 - x1) > (y2 - y1) * 1.35 else "v"
            bg_type, style_hint, char_budget = _classify_bg_and_budget(
                clean_rgb, bmask, bbox, has_bubble, H, text_mask=tmask
            )
            jp_text = str(r.get("text", "")).strip()
            orig_font_px, angle_hint = _estimate_orig_font_and_angle(lines, bbox, direction)
            oflags = _ocr_flags(jp_text, has_bubble, bbox, H, orig_font_px=orig_font_px)
            reg_entry: Dict[str, Any] = {
                "jp": jp_text,
                "bbox": bbox,
                "lines": lines,
                "has_bubble": has_bubble,
                "bg_type": bg_type,
                "direction": direction,
                "style": style_hint,
                "char_budget": char_budget,
                "ocr_flags": oflags,
                "fg_colors": r.get("fg_colors", [0, 0, 0]),
                "bg_colors": r.get("bg_colors", [255, 255, 255]),
            }
            if orig_font_px is not None:
                reg_entry["orig_font_px"] = orig_font_px
            if angle_hint is not None:
                reg_entry["angle_hint"] = angle_hint
            parsed_regs.append(reg_entry)

        _annotate_tilted_bubbles(bmask, parsed_regs)
        _annotate_furigana_and_dots(raw_rgb, bmask, parsed_regs, H)
        sorted_regs, panels = sort_regions_reading_order(raw_rgb, parsed_regs)

        tilted_cc_to_ids: Dict[int, List[int]] = {}
        for idx, r in enumerate(sorted_regs, 1):
            r["id"] = idx
            tcc = r.pop("_tilted_cc_id", None)
            if tcc is not None:
                tilted_cc_to_ids.setdefault(tcc, []).append(idx)
                r["_tcc_ref"] = tcc

        page_llm_items = []
        page_manifest_regs = []
        base_body_h = max(14.0, H * 0.0215)
        for idx, r in enumerate(sorted_regs, 1):
            tcc_ref = r.pop("_tcc_ref", None)
            x1, y1, x2, y2 = r["bbox"]
            total_regions += 1
            if not r["has_bubble"]:
                non_bubble_count += 1
            if r["ocr_flags"]:
                flagged_ocr_count += 1

            item_llm: Dict[str, Any] = {
                "id": idx,
                "panel": r["panel_id"],
                "jp": r["jp"],
                "zh": "",
                "in_bubble": r["has_bubble"],
                "bg_type": r["bg_type"],
                "direction": r["direction"],
                "style": r["style"],
                "char_budget": r["char_budget"],
                "bbox_norm": [round(x1 / W, 3), round(y1 / H, 3), round(x2 / W, 3), round(y2 / H, 3)],
            }
            if r.get("orig_font_px") is not None:
                item_llm["orig_font_px"] = r["orig_font_px"]
                item_llm["orig_font_ratio"] = round(float(r["orig_font_px"]) / base_body_h, 2)
            if r.get("angle_hint") is not None:
                item_llm["angle_hint"] = r["angle_hint"]
            if r.get("bubble_bbox") is not None:
                item_llm["bubble_bbox"] = r["bubble_bbox"]
            if tcc_ref is not None and len(tilted_cc_to_ids.get(tcc_ref, [])) >= 2:
                item_llm["shared_tilted_bubble_ids"] = tilted_cc_to_ids[tcc_ref]
            if r["ocr_flags"]:
                item_llm["ocr_flags"] = r["ocr_flags"]
            page_llm_items.append(item_llm)
            page_manifest_regs.append(r)

        prev_path = preview_dir / f"{stem}.jpg"
        _annotate_ocr_preview(raw_rgb, page_manifest_regs, panels, prev_path)
        preview_items.append((f"{stem} ({len(page_manifest_regs)} boxes, {len(panels)} panels)", prev_path))

        ocr_work["pages"][stem] = page_llm_items
        manifest["pages"][stem] = {
            "raw_path": str(ep.raw_path),
            "clean_path": str(ep.clean_path),
            "mask_path": str(ep.mask_path),
            "text_mask_path": str(ep.text_mask_path),
            "preview_path": str(prev_path),
            "size": [W, H],
            "panel_count": len(panels),
            "regions": page_manifest_regs,
        }

    ocr_work["pages"] = {k: ocr_work["pages"][k] for k in sorted(ocr_work["pages"].keys(), key=natural_key)}
    manifest["pages"] = {k: manifest["pages"][k] for k in sorted(manifest["pages"].keys(), key=natural_key)}

    sheet_paths = _build_contact_sheets(preview_items, sheets_dir, prefix="preview_sheet", per_sheet=6, cols=3)

    ocr_work_path.write_text(json.dumps(ocr_work, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    discovered_glossaries = _discover_series_glossaries(in_dir, work_dir)
    emit_json({
        "status": "ok",
        "command": "extract",
        "backend": backend.name,
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "page_count": len(imgs),
        "pages": [p.stem for p in imgs],
        "total_regions": total_regions,
        "non_bubble_regions": non_bubble_count,
        "flagged_ocr_regions": flagged_ocr_count,
        "ocr_work_json": str(ocr_work_path),
        "project_manifest_json": str(manifest_path),
        "preview_sheets": sheet_paths,
        "ocr_preview_dir": str(preview_dir),
        "discovered_glossaries": discovered_glossaries,
    })


def _normalize_trans_payload(data: Any) -> Dict[str, List[Dict[str, Any]]]:
    """Accept either `{"pages": {"064": [...]}}` or flat `{"064": [...]}`."""
    if isinstance(data, dict) and "pages" in data and isinstance(data["pages"], dict):
        return data["pages"]
    if isinstance(data, dict):
        return {k: v for k, v in data.items() if isinstance(v, list)}
    raise ValueError("Translations JSON must be an object mapping page_id -> list of items (or {'pages': {...}})")


def _load_project_manifest(work_dir: Path) -> Dict[str, Any]:
    path = work_dir / "project_manifest.json"
    if not path.is_file():
        raise SystemExit(f"Project manifest missing: {path}. Run `manga-loc extract` first.")
    manifest = json.loads(path.read_text(encoding="utf-8-sig"))
    if not manifest.get("pages") or any(not page.get("text_mask_path") for page in manifest["pages"].values()):
        raise SystemExit(f"MTU + CTD requires a project with text masks: {path}. Run `manga-loc extract` in a fresh work directory.")
    return manifest


def cmd_merge_trans(args: argparse.Namespace) -> None:
    trans_path = Path(args.translations).resolve()
    patch_path = Path(args.patch).resolve()

    if trans_path.exists():
        master = _normalize_trans_payload(json.loads(trans_path.read_text(encoding="utf-8-sig")))
    else:
        master = {}

    patch_raw = json.loads(patch_path.read_text(encoding="utf-8-sig"))
    patch_pages = _normalize_trans_payload(patch_raw)

    updated_pages: List[str] = []
    updated_bubbles = 0
    for pid, items in patch_pages.items():
        existing_list = master.get(pid, [])
        by_id = {int(it["id"]): dict(it) for it in existing_list if "id" in it}
        for it in items:
            bid = int(it["id"])
            if bid in by_id:
                by_id[bid].update(it)
            else:
                by_id[bid] = dict(it)
            updated_bubbles += 1
        master[pid] = [by_id[k] for k in sorted(by_id.keys())]
        updated_pages.append(pid)

    ordered_master = {k: master[k] for k in sorted(master.keys(), key=natural_key)}
    trans_path.parent.mkdir(parents=True, exist_ok=True)
    trans_path.write_text(json.dumps({"pages": ordered_master}, ensure_ascii=False, indent=2), encoding="utf-8")

    emit_json({
        "status": "ok",
        "command": "merge-trans",
        "translations_json": str(trans_path),
        "updated_pages": sorted(updated_pages, key=natural_key),
        "updated_bubbles": updated_bubbles,
        "total_pages_in_file": len(ordered_master),
    })


def _is_valid_bbox(val: Any) -> bool:
    return (
        isinstance(val, (list, tuple))
        and len(val) == 4
        and all(isinstance(v, (int, float)) for v in val)
        and float(val[2]) > float(val[0])
        and float(val[3]) > float(val[1])
    )


def _load_glossary_rules(work_dir: Path, manifest: Dict[str, Any], explicit_path: Optional[str]) -> Dict[str, Any]:
    """Load canonical_terms, forbidden_variants, and pinned_lines from glossary JSON(s)."""
    paths: List[Path] = []
    if explicit_path:
        p = Path(explicit_path).resolve()
        if not p.is_file():
            raise SystemExit(f"Glossary file not found: {p}")
        paths.append(p)
    else:
        src_dir = Path(manifest.get("source_dir", "")) if manifest.get("source_dir") else None
        for cand in [
            src_dir.parent.parent / "series_glossary.json" if src_dir else None,
            src_dir.parent / "series_glossary.json" if src_dir else None,
            src_dir.parent.parent / "glossary.json" if src_dir else None,
            work_dir / "glossary.json",
        ]:
            if cand is not None and cand.is_file() and cand.resolve() not in paths:
                paths.append(cand.resolve())

    canonical: Dict[str, List[str]] = {}
    forbidden: Dict[str, List[str]] = {}
    pinned: Dict[Tuple[str, int], str] = {}
    loaded_files: List[str] = []

    for gp in paths:
        try:
            data = json.loads(gp.read_text(encoding="utf-8-sig"))
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        loaded_files.append(str(gp))
        ct = data.get("canonical_terms")
        if isinstance(ct, dict):
            for k, v in ct.items():
                ks = str(k).strip()
                if not ks:
                    continue
                if isinstance(v, list):
                    vals = [str(x).strip() for x in v if str(x).strip()]
                else:
                    vs = str(v).strip()
                    vals = [vs] if vs else []
                if vals:
                    canonical[ks] = vals
        fv = data.get("forbidden_variants")
        if isinstance(fv, dict):
            for k, v in fv.items():
                vals = [str(x).strip() for x in (v if isinstance(v, list) else [v]) if str(x).strip()]
                if vals:
                    forbidden[str(k).strip()] = vals
        elif isinstance(fv, list):
            vals = [str(x).strip() for x in fv if str(x).strip()]
            if vals:
                forbidden["*"] = forbidden.get("*", []) + vals
        pl = data.get("pinned_lines")
        if isinstance(pl, list):
            for entry in pl:
                if not isinstance(entry, dict):
                    continue
                if "page" in entry and "id" in entry and "zh" in entry:
                    pinned[(str(entry["page"]).strip(), int(entry["id"]))] = str(entry["zh"]).strip()

    return {
        "files": loaded_files,
        "canonical_terms": canonical,
        "forbidden_variants": forbidden,
        "pinned_lines": pinned,
    }


def cmd_validate(args: argparse.Namespace) -> None:
    from qa_engine import JP_KANA_RE, MARKUP_LEAK_RE

    work_dir = Path(args.work).resolve()
    trans_path = Path(args.translations).resolve()
    manifest = _load_project_manifest(work_dir)
    trans_pages = _normalize_trans_payload(json.loads(trans_path.read_text(encoding="utf-8-sig")))
    glossary = _load_glossary_rules(work_dir, manifest, getattr(args, "glossary", None))
    strict_glossary = bool(getattr(args, "strict_glossary", False))

    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    stats = {
        "pages_expected": len(manifest["pages"]),
        "pages_present": 0,
        "translated": 0,
        "skipped": 0,
        "missing": 0,
        "custom_regions": 0,
    }

    def _validate_item_fields(pid: str, bid: int, ti: Dict[str, Any], zh: str, jp: str, budget: Optional[int]) -> None:
        zh_clean = zh.replace("|", "")
        if JP_KANA_RE.search(zh_clean):
            errors.append({"page_id": pid, "id": bid, "error": "untranslated_jp_kana", "zh": zh})
        if MARKUP_LEAK_RE.search(zh_clean):
            errors.append({"page_id": pid, "id": bid, "error": "markup_leak", "zh": zh})
        if "style" in ti and ti["style"] is not None and ti["style"] not in VALID_STYLES:
            errors.append({"page_id": pid, "id": bid, "error": f"invalid_style: {ti['style']}"})
        if "direction" in ti and ti["direction"] is not None and ti["direction"] not in VALID_DIRS:
            errors.append({"page_id": pid, "id": bid, "error": f"invalid_direction: {ti['direction']}"})
        if "stroke" in ti and ti["stroke"] is not None and str(ti["stroke"]).lower() not in VALID_STROKES:
            errors.append({"page_id": pid, "id": bid, "error": f"invalid_stroke: {ti['stroke']}"})
        if "ink_color" in ti and ti["ink_color"] is not None and str(ti["ink_color"]).lower() not in VALID_INKS:
            errors.append({"page_id": pid, "id": bid, "error": f"invalid_ink_color: {ti['ink_color']}"})
        if "group_align" in ti and ti["group_align"] is not None and str(ti["group_align"]).lower() not in VALID_GROUP_ALIGNS:
            errors.append({"page_id": pid, "id": bid, "error": f"invalid_group_align: {ti['group_align']}"})
        if "latin_mode" in ti and ti["latin_mode"] is not None and str(ti["latin_mode"]).lower() not in VALID_LATIN_MODES:
            errors.append({"page_id": pid, "id": bid, "error": f"invalid_latin_mode: {ti['latin_mode']}"})
        if "angle" in ti and ti["angle"] is not None:
            try:
                ang = float(ti["angle"])
                if not (-90.0 <= ang <= 90.0):
                    errors.append({"page_id": pid, "id": bid, "error": f"angle_out_of_range: {ang}"})
            except Exception:
                errors.append({"page_id": pid, "id": bid, "error": f"invalid_angle: {ti['angle']}"})
        if "bbox_override" in ti and ti["bbox_override"] is not None and not _is_valid_bbox(ti["bbox_override"]):
            errors.append({"page_id": pid, "id": bid, "error": f"invalid_bbox_override: {ti['bbox_override']}"})
        if "font_size" in ti and ti["font_size"] is not None:
            try:
                fs_v = float(ti["font_size"])
                if not (8.0 <= fs_v <= 300.0):
                    errors.append({"page_id": pid, "id": bid, "error": f"font_size_out_of_range: {fs_v}"})
            except Exception:
                errors.append({"page_id": pid, "id": bid, "error": f"invalid_font_size: {ti['font_size']}"})
        if "font_scale" in ti and ti["font_scale"] is not None:
            try:
                sc_v = float(ti["font_scale"])
                if not (0.40 <= sc_v <= 3.00):
                    errors.append({"page_id": pid, "id": bid, "error": f"font_scale_out_of_range: {sc_v}"})
            except Exception:
                errors.append({"page_id": pid, "id": bid, "error": f"invalid_font_scale: {ti['font_scale']}"})
        if "offset_xy" in ti and ti["offset_xy"] is not None:
            oxy = ti["offset_xy"]
            if not (isinstance(oxy, (list, tuple)) and len(oxy) == 2 and all(isinstance(v, (int, float)) for v in oxy)):
                errors.append({"page_id": pid, "id": bid, "error": f"invalid_offset_xy: {oxy}"})

        if budget is not None and len(zh_clean) > max(12, int(round(budget * 1.85))):
            warnings.append({
                "page_id": pid,
                "id": bid,
                "warning": "over_char_budget",
                "zh_len": len(zh_clean),
                "char_budget": budget,
                "zh": zh,
            })

        # Cross-volume glossary & pinned-line enforcement
        jp_norm = unicodedata.normalize("NFKC", jp)
        for src_term, allowed_zhs in glossary["canonical_terms"].items():
            src_norm = unicodedata.normalize("NFKC", src_term)
            if src_norm and src_norm in jp_norm and not any(az in zh_clean for az in allowed_zhs):
                msg = {
                    "page_id": pid,
                    "id": bid,
                    "term_jp": src_term,
                    "expected_zh": allowed_zhs,
                    "zh": zh,
                }
                if strict_glossary:
                    errors.append(dict(msg, error="glossary_mismatch"))
                else:
                    warnings.append(dict(msg, warning="glossary_mismatch"))

        for src_key, bad_list in glossary["forbidden_variants"].items():
            if src_key != "*" and unicodedata.normalize("NFKC", src_key) not in jp_norm:
                continue
            for bad in bad_list:
                if bad and bad in zh_clean:
                    errors.append({
                        "page_id": pid,
                        "id": bid,
                        "error": "forbidden_term_variant",
                        "forbidden": bad,
                        "zh": zh,
                    })

        # Check pinned line (supports matching stripped leading zeros like "004" vs "4")
        pid_num = pid.lstrip("0") or "0" if pid.isdigit() else pid
        for (p_key, p_id), expected_line in glossary["pinned_lines"].items():
            pk_num = p_key.lstrip("0") or "0" if p_key.isdigit() else p_key
            if (p_key == pid or pk_num == pid_num) and p_id == bid:
                if zh_clean != expected_line.replace("|", ""):
                    errors.append({
                        "page_id": pid,
                        "id": bid,
                        "error": "pinned_line_mismatch",
                        "expected_zh": expected_line,
                        "zh": zh,
                    })

    for pid, pinfo in manifest["pages"].items():
        if pid not in trans_pages:
            errors.append({"page_id": pid, "error": "missing_page"})
            stats["missing"] += len(pinfo["regions"])
            continue
        stats["pages_present"] += 1
        t_by_id = {int(it["id"]): it for it in trans_pages[pid] if "id" in it}
        expected_ids = {int(r["id"]) for r in pinfo["regions"]}
        extra_ids = sorted(set(t_by_id.keys()) - expected_ids)
        unknown_ids = []
        for eid in extra_ids:
            ti = t_by_id[eid]
            if _is_valid_bbox(ti.get("bbox")) or _is_valid_bbox(ti.get("bbox_override")):
                if ti.get("skip") is True or not str(ti.get("zh", "")).strip():
                    continue
                stats["custom_regions"] += 1
                stats["translated"] += 1
                _validate_item_fields(pid, eid, ti, str(ti["zh"]).strip(), str(ti.get("jp", "")), None)
            else:
                unknown_ids.append(eid)
        if unknown_ids:
            warnings.append({"page_id": pid, "warning": f"unknown_ids_without_bbox: {unknown_ids}"})

        for r in pinfo["regions"]:
            bid = int(r["id"])
            ti = t_by_id.get(bid)
            if ti is None:
                errors.append({"page_id": pid, "id": bid, "error": "missing_bubble_entry"})
                stats["missing"] += 1
                continue
            if ti.get("skip") is True or not str(ti.get("zh", "")).strip():
                stats["skipped"] += 1
                continue
            zh = str(ti["zh"]).strip()
            stats["translated"] += 1
            _validate_item_fields(pid, bid, ti, zh, str(r.get("jp", "")), int(r.get("char_budget", 20)))

    ok = len(errors) == 0
    emit_json({
        "status": "ok" if ok else "failed",
        "command": "validate",
        "valid": ok,
        "glossary_files": glossary["files"],
        "stats": stats,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors[:30],
        "warnings": warnings[:30],
    })
    if not ok:
        sys.exit(2)


_RENDER_OVERRIDE_KEYS = (
    "direction",
    "style",
    "font_scale",
    "font_size",
    "offset_xy",
    "stroke",
    "ink_color",
    "bbox_override",
    "use_bbox_only",
    "angle",
    "layout_group",
    "group_align",
    "latin_mode",
)


def _select_render_regions(regions, translations):
    edits = {int(item["id"]): item for item in translations if "id" in item}
    manifest_ids = {int(r["id"]) for r in regions}
    active, erase_ids, custom_cleanup = [], [], []
    for region in regions:
        bid = int(region["id"])
        edit = edits.get(bid, {})
        translation = str(edit.get("zh", "")).strip()
        if edit.get("skip") is True or not translation:
            if edit.get("restore_raw") is False:
                erase_ids.append(bid)
            continue
        item = dict(region, translation=translation)
        for key in _RENDER_OVERRIDE_KEYS:
            if edit.get(key) is not None:
                item[key] = edit[key]
        active.append(item)
        erase_ids.append(bid)

    # Support custom/supplement regions (missed phone screens, diagonal bubbles, split bilingual/L-shape titles)
    for bid in sorted(set(edits.keys()) - manifest_ids):
        edit = edits[bid]
        translation = str(edit.get("zh", "")).strip()
        if edit.get("skip") is True or not translation:
            continue
        bbox = edit.get("bbox_override") if _is_valid_bbox(edit.get("bbox_override")) else edit.get("bbox")
        if not _is_valid_bbox(bbox):
            continue
        bbox_int = [int(round(float(v))) for v in bbox]
        bw = max(1, bbox_int[2] - bbox_int[0])
        bh = max(1, bbox_int[3] - bbox_int[1])
        has_bubble = bool(edit.get("in_bubble", edit.get("has_bubble", False)))
        default_dir = "h" if bw > bh * 1.25 else "v"
        item = {
            "id": bid,
            "jp": str(edit.get("jp", "")),
            "bbox": bbox_int,
            "lines": [],
            "has_bubble": has_bubble,
            "use_bbox_only": bool(edit.get("use_bbox_only", not has_bubble)),
            "direction": edit.get("direction") or default_dir,
            "style": edit.get("style") or "dialogue",
            "translation": translation,
            "custom": True,
        }
        for key in _RENDER_OVERRIDE_KEYS:
            if edit.get(key) is not None:
                item[key] = edit[key]
        active.append(item)
        if edit.get("erase") is True:
            cc_item = {
                "id": bid,
                "bbox": bbox_int,
                "lines": [],
                "has_bubble": has_bubble,
            }
            if edit.get("angle") is not None:
                cc_item["angle"] = float(edit["angle"])
            custom_cleanup.append(cc_item)
            erase_ids.append(bid)

    return active, erase_ids, custom_cleanup


def _cleanup_key(page, config_and_code):
    digest = config_and_code.copy()
    for name in ("raw_path", "clean_path", "mask_path", "text_mask_path"):
        digest.update(hashlib.sha256(Path(page[name]).read_bytes()).digest())
    geometry = [
        [r["id"], r["bbox"], r.get("lines"), r.get("has_bubble"), r.get("angle"), r.get("direction")]
        for r in page["regions"]
    ]
    digest.update(json.dumps([page["erase_ids"], geometry], separators=(",", ":")).encode("utf-8"))
    return digest.hexdigest()


def cmd_render(args: argparse.Namespace) -> None:
    import numpy as np
    from PIL import Image
    from bubblefit_cjk import BubbleFitCJKRenderer

    t0 = time.perf_counter()
    work_dir = Path(args.work).resolve()
    trans_path = Path(args.translations).resolve()
    out_dir = Path(args.output).resolve()
    final_dir = out_dir / "final"
    layer_dir = out_dir / "text_layers"
    eff_clean_dir = out_dir / "effective_clean"
    sheets_dir = out_dir / "rendered_sheets"

    manifest = _load_project_manifest(work_dir)
    trans_pages = _normalize_trans_payload(json.loads(trans_path.read_text(encoding="utf-8-sig")))
    renderer = BubbleFitCJKRenderer(fonts=default_fonts(), render_scale=3)

    meta_path = out_dir / "layout_meta.json"
    gt_path = out_dir / "active_gt.json"
    all_meta = json.loads(meta_path.read_text(encoding="utf-8-sig")) if meta_path.exists() else {}
    gt_eval = json.loads(gt_path.read_text(encoding="utf-8-sig")) if gt_path.exists() else {"pages": {}}

    target_pages = list(manifest["pages"].keys())
    if args.pages:
        target_pages = parse_page_filter(args.pages, target_pages)
        if not target_pages:
            raise SystemExit(f"No matching pages for --pages={args.pages}")

    rendered_bubbles = 0
    skipped_bubbles = 0
    cleanup_review = []

    selections = {}
    requests = {}
    for page_id in target_pages:
        pinfo = manifest["pages"][page_id]
        t_list = trans_pages.get(page_id, [])
        active, erase_ids, custom_cleanup = _select_render_regions(pinfo["regions"], t_list)
        selections[page_id] = active
        manifest_active_cnt = sum(1 for r in active if not r.get("custom"))
        skipped_bubbles += len(pinfo["regions"]) - manifest_active_cnt

        # Propagate expanding bbox_override, angle, and direction overrides into selective cleanup
        edits_by_id = {int(it["id"]): it for it in t_list if "id" in it}
        erase_id_set = set(erase_ids)
        cleanup_regions = []
        for mr in pinfo["regions"]:
            bid = int(mr["id"])
            ed = edits_by_id.get(bid, {})
            cr = dict(mr)
            if ed.get("direction") is not None:
                cr["direction"] = ed["direction"]
            if ed.get("angle") is not None:
                try:
                    cr["angle"] = float(ed["angle"])
                except Exception:
                    pass
            if bid in erase_id_set and _is_valid_bbox(ed.get("bbox_override")):
                bb_o = [int(round(float(v))) for v in ed["bbox_override"]]
                ob = mr["bbox"]
                expands = (
                    bb_o[0] < ob[0] - 2
                    or bb_o[1] < ob[1] - 2
                    or bb_o[2] > ob[2] + 2
                    or bb_o[3] > ob[3] + 2
                )
                if expands:
                    cr["bbox"] = [min(ob[0], bb_o[0]), min(ob[1], bb_o[1]), max(ob[2], bb_o[2]), max(ob[3], bb_o[3])]
                    orig_lines = list(mr.get("lines") or [])
                    if orig_lines:
                        quad_o = [[bb_o[0], bb_o[1]], [bb_o[2], bb_o[1]], [bb_o[2], bb_o[3]], [bb_o[0], bb_o[3]]]
                        cr["lines"] = orig_lines + [quad_o]
                    else:
                        cr["lines"] = []
            cleanup_regions.append(cr)
        cleanup_regions.extend(custom_cleanup)
        requests[page_id] = dict(pinfo, regions=cleanup_regions, erase_ids=erase_ids)

    config_path = work_dir / "extract_config.json"
    runtime = resolve_runtime_config({"backend": manifest["backend"], "mtu_dir": manifest.get("mtu_dir"),
                                      "mtu_python": manifest.get("mtu_python")})
    backend = _get_visual_backend(runtime)
    ctd_model = backend.require_ctd_model()
    if not config_path.is_file():
        raise SystemExit(f"Extraction configuration missing: {config_path}. Run `manga-loc extract` first.")
    signature = hashlib.sha256(config_path.read_bytes())
    signature.update((SCRIPT_DIR / "mtu_cleanup_worker.py").read_bytes())
    signature.update(ctd_model.read_bytes())
    cleanup_keys = {}
    cached = {}
    for page_id, page in requests.items():
        try:
            key = _cleanup_key(page, signature)
        except FileNotFoundError as exc:
            raise SystemExit(f"MTU + CTD input missing for page {page_id}: {exc.filename}. Run `manga-loc extract` first.") from exc
        cleanup_keys[page_id] = key
        previous = all_meta.get(page_id, {})
        effective = eff_clean_dir / f"{page_id}.png"
        if (previous.get("cleanup_key") == key and "cleanup" in previous and effective.is_file()
                and hashlib.sha256(effective.read_bytes()).hexdigest() == previous.get("cleanup_image_hash")):
            cached[page_id] = previous["cleanup"]

    with TemporaryDirectory(prefix="cleanup-", dir=work_dir) as staging:
        staging_dir = Path(staging)
        pending = {page_id: page for page_id, page in requests.items() if page_id not in cached}
        selective = dict(cached)
        if pending:
            selective.update(backend.repair_batch(pending, config_path, staging_dir, ctd_model))

        for directory in (final_dir, layer_dir, eff_clean_dir):
            directory.mkdir(parents=True, exist_ok=True)
        for page_id in target_pages:
            pinfo = manifest["pages"][page_id]
            eff_clean_path = eff_clean_dir / f"{page_id}.png"
            if page_id in pending:
                eff_clean_path.write_bytes((staging_dir / f"{page_id}.png").read_bytes())
            with Image.open(pinfo["mask_path"]) as image:
                bmask = np.array(image.convert("L"))
            with Image.open(eff_clean_path) as image:
                clean_rgb = np.array(image.convert("RGB"))
            result = selective[page_id]
            held = result["held"]
            review = [{"page": page_id, "id": r["id"], "bbox": r["bbox"], "reason": held[str(r["id"])]}
                      for r in requests[page_id]["regions"] if str(r["id"]) in held]
            active_regs = [r for r in selections[page_id] if str(r["id"]) not in held]

            out_rgb, text_rgba, pmeta = renderer.render_page(clean_rgb, bmask, active_regs)
            Image.fromarray(out_rgb).save(final_dir / f"{page_id}.png")
            Image.fromarray(text_rgba, mode="RGBA").save(layer_dir / f"{page_id}_text.png")
            pmeta["cleanup"] = result
            pmeta["cleanup_review"] = review
            pmeta["cleanup_key"] = cleanup_keys[page_id]
            pmeta["cleanup_image_hash"] = hashlib.sha256(eff_clean_path.read_bytes()).hexdigest()
            cleanup_review.extend(review)
            rendered_bubbles += len(active_regs)
            all_meta[page_id] = pmeta
            gt_eval["pages"][page_id] = {"regions": active_regs}

    meta_path.write_text(json.dumps(all_meta, ensure_ascii=False, indent=2), encoding="utf-8")
    gt_path.write_text(json.dumps(gt_eval, ensure_ascii=False, indent=2), encoding="utf-8")

    sheet_paths: List[str] = []
    if not args.no_sheets:
        all_final = sorted(
            [(p.stem, p) for p in final_dir.glob("*.png")],
            key=lambda x: natural_key(x[0]),
        )
        sheet_paths = _build_contact_sheets(all_final, sheets_dir, prefix="rendered_sheet", per_sheet=6, cols=3)

    emit_json({
        "status": "ok",
        "command": "render",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "pages_rendered": target_pages,
        "rendered_bubbles": rendered_bubbles,
        "skipped_bubbles": skipped_bubbles,
        "cleanup_review_count": len(cleanup_review),
        "cleanup_review": cleanup_review,
        "cleanup_cache_hits": len(cached),
        "cleanup_ctd_pages": sum(result["ctd_device"] is not None for result in selective.values()),
        "final_dir": str(final_dir),
        "text_layers_dir": str(layer_dir),
        "rendered_sheets": sheet_paths,
    })


def cmd_qa(args: argparse.Namespace) -> None:
    from qa_engine import build_agent_qa_summary, render_defects_contact_sheet, score_system

    t0 = time.perf_counter()
    work_dir = Path(args.work).resolve()
    out_dir = Path(args.output).resolve()
    final_dir = out_dir / "final"
    gt_path = out_dir / "active_gt.json"
    meta_path = out_dir / "layout_meta.json"
    _load_project_manifest(work_dir)
    if not gt_path.is_file() or not meta_path.is_file():
        raise SystemExit(f"Render metadata missing in {out_dir}. Run `manga-loc render` first.")

    gt_eval = json.loads(gt_path.read_text(encoding="utf-8-sig"))
    recorded = json.loads(meta_path.read_text(encoding="utf-8-sig"))
    clean_dir = out_dir / "effective_clean"
    for page_id in gt_eval["pages"]:
        if ("ctd_device" not in recorded.get(page_id, {}).get("cleanup", {})
                or not (clean_dir / f"{page_id}.png").is_file()):
            raise SystemExit(f"MTU + CTD render data missing for page {page_id}. Run `manga-loc render` first.")
    qa_report = score_system(
        system_name="BubbleFit-CJK-v3.1",
        gt_data=gt_eval,
        clean_dir=clean_dir,
        mask_dir=work_dir / "bubble_masks",
        rendered_dir=final_dir,
        meta_path=meta_path,
        engineering_meta={"cleanliness_score": 3.9, "automation_score": 9.8},
    )
    summary = build_agent_qa_summary(qa_report)
    cleanup_review = [item for meta in recorded.values() for item in meta.get("cleanup_review", [])]
    summary["cleanup_review_count"] = len(cleanup_review)
    summary["cleanup_review"] = cleanup_review
    if cleanup_review:
        summary["verdict"] = "NEEDS_REWORK"

    report_path = out_dir / "qa_report.json"
    summary_path = out_dir / "qa_summary.json"
    report_path.write_text(json.dumps(qa_report, ensure_ascii=False, indent=2), encoding="utf-8")
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    sheet_items = summary["issues_to_fix"] + summary["style_hints"]
    sheet_path = render_defects_contact_sheet(
        sheet_items,
        raw_dir=work_dir / "raw_stage",
        rendered_dir=final_dir,
        out_path=out_dir / "qa_defects_sheet.png",
        max_items=args.max_sheet_items,
    )

    emit_json({
        "status": "ok",
        "command": "qa",
        "elapsed_sec": round(time.perf_counter() - t0, 2),
        "verdict": summary["verdict"],
        "total_score": summary["total_score"],
        "bubble_pass_rate_pct": summary["bubble_pass_rate_pct"],
        "page_zero_touch_rate_pct": summary["page_zero_touch_rate_pct"],
        "hard_fail_count": summary["hard_fail_count"],
        "fail_count": summary["fail_count"],
        "style_hint_count": summary["style_hint_count"],
        "cleanup_review_count": len(cleanup_review),
        "cleanup_review": cleanup_review[:16],
        "semantic_split_pct": summary["key_metrics"]["semantic_split_pct"],
        "avg_overflow_pct": summary["key_metrics"]["avg_overflow_pct"],
        "qa_summary_json": str(summary_path),
        "qa_report_json": str(report_path),
        "qa_defects_sheet": str(sheet_path) if sheet_path else None,
        "issues_to_fix": summary["issues_to_fix"][:16],
    })


def cmd_crop(args: argparse.Namespace) -> None:
    """Create zoomed Raw | Clean | Rendered triptych for requested `page:id` targets."""
    from PIL import Image, ImageDraw

    work_dir = Path(args.work).resolve()
    out_dir = Path(args.output).resolve() if args.output else None
    manifest = _load_project_manifest(work_dir)

    avail_pages = list(manifest["pages"].keys())
    raw_items = args.items if isinstance(args.items, list) else [str(args.items)]
    targets: List[Tuple[str, int]] = []
    for chunk in raw_items:
        for tok in re.split(r"[,\s]+", str(chunk).strip()):
            if not tok or ":" not in tok:
                continue
            pid_raw, bid_s = tok.split(":", 1)
            matched_p = parse_page_filter([pid_raw.strip()], avail_pages)
            pid = matched_p[0] if matched_p else pid_raw.strip()
            targets.append((pid, int(bid_s.strip())))
    if not targets:
        raise SystemExit("Provide --items as comma-separated page:id pairs, e.g. 064:3,072:5")

    gt_fallback = {}
    if out_dir and (out_dir / "active_gt.json").is_file():
        try:
            gt_fallback = json.loads((out_dir / "active_gt.json").read_text(encoding="utf-8-sig")).get("pages", {})
        except Exception:
            gt_fallback = {}

    resolved_targets: List[Tuple[str, int, Dict[str, Any], Dict[str, Any], float]] = []
    any_tilted = False
    for pid, bid in targets:
        pinfo = manifest["pages"].get(pid)
        if not pinfo:
            continue
        reg = next((r for r in pinfo["regions"] if int(r["id"]) == bid), None)
        if not reg and pid in gt_fallback:
            reg = next((r for r in gt_fallback[pid].get("regions", []) if int(r["id"]) == bid), None)
        if not reg:
            continue
        ang = float(reg.get("angle") or reg.get("angle_hint") or 0.0)
        if abs(ang) >= 15.0:
            any_tilted = True
        resolved_targets.append((pid, bid, pinfo, reg, ang))

    has_final = bool(out_dir and (out_dir / "final").exists())
    tile_w, tile_h = (440, 440) if any_tilted else (340, 300)
    hdr_h = 34
    cols = (3 if has_final else 2) + (1 if any_tilted else 0)
    row_w = cols * tile_w + (cols - 1) * 10
    pad = 12
    canvas = Image.new("RGB", (row_w + 2 * pad, max(1, len(resolved_targets)) * (tile_h + hdr_h + pad) + pad), (244, 246, 250))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_ui_font(15)

    def crop_fit(im: Image.Image, bbox: List[int], rotate_ccw: float = 0.0) -> Image.Image:
        W, H = im.size
        x1, y1, x2, y2 = bbox
        m = max(32, int(max(x2 - x1, y2 - y1) * (0.18 if abs(rotate_ccw) >= 15.0 else 0.55)))
        c = im.crop((max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)))
        if abs(rotate_ccw) >= 15.0:
            c = c.rotate(rotate_ccw, expand=True, resample=Image.Resampling.BICUBIC, fillcolor=(240, 240, 240))
        s = min(tile_w / max(1, c.width), tile_h / max(1, c.height))
        c = c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))), Image.Resampling.LANCZOS)
        bg = Image.new("RGB", (tile_w, tile_h), (228, 230, 236))
        bg.paste(c, ((tile_w - c.width) // 2, (tile_h - c.height) // 2))
        return bg

    for idx, (pid, bid, pinfo, reg, ang) in enumerate(resolved_targets):
        oy = pad + idx * (tile_h + hdr_h + pad)
        draw.rectangle((pad, oy, pad + row_w, oy + hdr_h), fill=(38, 45, 58))
        ang_lbl = f" | angle={ang:+.1f} (upright shown)" if abs(ang) >= 15.0 else ""
        draw.text(
            (pad + 8, oy + 7),
            f"{pid} #{bid} | in_bubble={reg['has_bubble']} | jp={reg['jp'][:24]}{ang_lbl}",
            fill=(255, 255, 255),
            font=f_hdr,
        )
        crop_bb = reg.get("bubble_bbox") if (abs(ang) >= 15.0 and _is_valid_bbox(reg.get("bubble_bbox"))) else reg["bbox"]
        raw_im = Image.open(pinfo["raw_path"]).convert("RGB")
        clean = out_dir / "effective_clean" / f"{pid}.png" if out_dir is not None else None
        cln_im = Image.open(clean if clean is not None and clean.is_file() else pinfo["clean_path"]).convert("RGB")
        col_i = 0
        canvas.paste(crop_fit(raw_im, crop_bb), (pad + col_i * (tile_w + 10), oy + hdr_h))
        col_i += 1
        if any_tilted:
            canvas.paste(crop_fit(raw_im, crop_bb, rotate_ccw=ang if abs(ang) >= 15.0 else 0.0), (pad + col_i * (tile_w + 10), oy + hdr_h))
            col_i += 1
        canvas.paste(crop_fit(cln_im, crop_bb), (pad + col_i * (tile_w + 10), oy + hdr_h))
        col_i += 1
        if has_final and out_dir is not None:
            ren_p = out_dir / "final" / f"{pid}.png"
            if ren_p.exists():
                ren_im = Image.open(ren_p).convert("RGB")
                canvas.paste(crop_fit(ren_im, crop_bb), (pad + col_i * (tile_w + 10), oy + hdr_h))

    out_png = Path(args.out).resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    emit_json({"status": "ok", "command": "crop", "crop_image": str(out_png), "items": len(targets)})


def _dir_size_bytes(path: Path) -> int:
    if not path.exists():
        return 0
    if path.is_file():
        try:
            return path.stat().st_size
        except OSError:
            return 0
    total = 0
    for f in path.rglob("*"):
        if f.is_file():
            try:
                total += f.stat().st_size
            except OSError:
                pass
    return total


def cmd_finalize(args: argparse.Namespace) -> None:
    """Publish ONLY final localized images into `<final_dir>` (default `熟肉`) and clean up intermediate images."""
    work_dir = Path(args.work).resolve()
    manifest_path = work_dir / "project_manifest.json"
    source_dir: Optional[Path] = None
    if manifest_path.is_file():
        try:
            m = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
            if m.get("source_dir"):
                source_dir = Path(m["source_dir"]).resolve()
        except Exception:
            source_dir = None

    if args.output:
        render_out = Path(args.output).resolve()
    elif (work_dir / "render_out" / "final").is_dir():
        render_out = (work_dir / "render_out").resolve()
    else:
        render_out = work_dir

    if args.final_dir:
        final_dir = Path(args.final_dir).resolve()
    elif source_dir is not None and source_dir.name.lower() in ("生肉", "raw", "raws"):
        final_dir = (source_dir.parent / "熟肉").resolve()
    else:
        final_dir = (work_dir.parent / "熟肉").resolve()

    if source_dir is not None and final_dir == source_dir:
        raise SystemExit(f"Refusing to publish into raw source directory: {final_dir}")
    if final_dir == work_dir:
        raise SystemExit(f"Refusing to publish flat final images into work directory: {final_dir}")

    final_src = render_out / "final"
    if not final_src.is_dir():
        raise SystemExit(f"Rendered final directory not found: {final_src}. Run `manga-loc render` first.")

    src_imgs = sorted(
        [p for p in final_src.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS],
        key=lambda p: natural_key(p.name),
    )
    if args.pages:
        wanted = set(parse_page_filter(args.pages, [p.stem for p in src_imgs]))
        src_imgs = [p for p in src_imgs if p.stem in wanted]
    if not src_imgs:
        raise SystemExit(f"No rendered final images found in {final_src}")

    final_dir.mkdir(parents=True, exist_ok=True)
    published: List[Dict[str, str]] = []
    for img in src_imgs:
        dst = final_dir / img.name
        if img.resolve() != dst.resolve():
            shutil.copy2(img, dst)
        posix_path = str(dst).replace("\\", "/")
        uri = f"file:///{posix_path.lstrip('/')}"
        published.append({
            "page": img.stem,
            "path": str(dst),
            "markdown_link": f"[{dst.name}]({uri})",
        })

    # Keep lightweight JSON metadata inside work_dir before cleaning render_out
    if render_out != work_dir and work_dir.is_dir():
        for jname in ("qa_summary.json", "qa_report.json", "active_gt.json", "layout_meta.json"):
            src_j = render_out / jname
            dst_j = work_dir / jname
            if src_j.is_file():
                if jname == "qa_summary.json" and dst_j.is_file():
                    try:
                        prev_q = json.loads(dst_j.read_text(encoding="utf-8-sig"))
                        new_q = json.loads(src_j.read_text(encoding="utf-8-sig"))
                        if "visual_review" in prev_q and "visual_review" not in new_q:
                            new_q["visual_review"] = prev_q["visual_review"]
                            dst_j.write_text(json.dumps(new_q, ensure_ascii=False, indent=2), encoding="utf-8")
                            continue
                    except Exception:
                        pass
                shutil.copy2(src_j, dst_j)

    cleaned_bytes = 0
    cleaned_paths: List[str] = []
    if not args.no_cleanup:
        protected_roots = {final_dir}
        if source_dir is not None:
            protected_roots.add(source_dir)

        def _safe_remove(target: Path) -> None:
            nonlocal cleaned_bytes
            if not target.exists():
                return
            t_res = target.resolve()
            for pr in protected_roots:
                if t_res == pr or pr in t_res.parents:
                    return
            sz = _dir_size_bytes(t_res)
            if t_res.is_dir():
                shutil.rmtree(t_res, ignore_errors=True)
            else:
                try:
                    t_res.unlink()
                except OSError:
                    return
            cleaned_bytes += sz
            cleaned_paths.append(str(t_res))

        work_img_dirs = [
            "clean",
            "raw_stage",
            "mtu_stage_out",
            "bubble_masks",
            "text_masks",
            "ocr_preview",
            "preview_sheets",
            "effective_clean",
            "rendered_sheets",
        ]
        if not args.keep_text_layers:
            work_img_dirs.append("text_layers")

        for dname in work_img_dirs:
            _safe_remove(work_dir / dname)
        for f in list(work_dir.iterdir()):
            if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                _safe_remove(f)

        if render_out != work_dir and render_out.exists() and render_out not in protected_roots:
            ro_img_dirs = ["effective_clean", "rendered_sheets", "final"]
            if not args.keep_text_layers:
                ro_img_dirs.append("text_layers")
            for dname in ro_img_dirs:
                _safe_remove(render_out / dname)
            for f in list(render_out.iterdir()):
                if f.is_file() and f.suffix.lower() in IMAGE_EXTS:
                    _safe_remove(f)
            # Remove redundant copied JSONs in render_out if inside work_dir
            if work_dir in render_out.parents:
                for jname in ("qa_summary.json", "qa_report.json", "active_gt.json", "layout_meta.json"):
                    if (work_dir / jname).is_file() and (render_out / jname).is_file():
                        _safe_remove(render_out / jname)
                try:
                    if not any(render_out.iterdir()):
                        render_out.rmdir()
                except OSError:
                    pass
        elif render_out == work_dir:
            _safe_remove(work_dir / "final")

    preserved_meta = sorted(
        f.name for f in work_dir.iterdir() if f.is_file() and f.suffix.lower() in (".json", ".md", ".txt")
    ) if work_dir.is_dir() else []

    emit_json({
        "status": "ok",
        "command": "finalize",
        "final_dir": str(final_dir),
        "work_dir": str(work_dir),
        "published_count": len(published),
        "published_files": published,
        "cleanup_performed": not args.no_cleanup,
        "keep_text_layers": bool(args.keep_text_layers),
        "cleaned_mb": round(cleaned_bytes / (1024.0 * 1024.0), 2),
        "cleaned_count": len(cleaned_paths),
        "preserved_metadata": preserved_meta,
    })


def main() -> None:
    parser = argparse.ArgumentParser(description="Autonomous Manga Localization CLI (BubbleFit-CJK v3.1)")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p0 = sub.add_parser("doctor", help="Inspect Python/GPU/backend/models/fonts readiness (JSON)")
    p0.add_argument("--verify-hash", action="store_true", help="Verify SHA256 hashes of all downloaded model weights")
    p0.add_argument("--mtu-dir", default=None, help="Optional MTU directory override to inspect")
    p0.add_argument("--strict", action="store_true", help="Exit with code 2 if status is needs_setup")

    ps = sub.add_parser("setup", help="Configure backend, download verified models/fonts, or show manual guide")
    ps.add_argument("--mtu-dir", default=None, help="Bind an existing manga-translator-ui directory")
    ps.add_argument("--mtu-python", default=None, help="Explicit Python executable for MTU backend")
    ps.add_argument("--cli-python", default=None, help="Explicit Python executable for CLI launcher (.python_path)")
    ps.add_argument(
        "--install-mtu",
        nargs="?",
        const="DEFAULT",
        default=None,
        help="Clone manga-translator-ui (GPL-3.0) and provision env via `uv sync` (optional target dir)",
    )
    ps.add_argument("--gpu-group", default="auto", choices=["auto", "cuda13.0", "cuda12.6", "cpu", "metal"])
    ps.add_argument("--mirror", default=None, choices=["global", "cn"], help="Download mirror preference")
    ps.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"], help="Default inference device")
    ps.add_argument("--fonts-dir", default=None, help="Custom directory to store/load CJK fonts")
    ps.add_argument("--fonts-src", default=None, help="Copy existing Source Han OTF fonts from a local directory")
    ps.add_argument("--download-fonts", action="store_true", help="Download Source Han CJK fonts (SIL OFL 1.1) from Adobe")
    ps.add_argument("--download-models", action="store_true", help="Download missing AI weights listed in models.json")
    ps.add_argument("--force", action="store_true", help="Re-download even if target files already exist")
    ps.add_argument(
        "-y",
        "--accept-licenses",
        action="store_true",
        help="Acknowledge upstream third-party licenses in THIRD_PARTY_NOTICES.md for automated downloads",
    )
    ps.add_argument(
        "--manual",
        action="store_true",
        help="Do not download; output upstream URLs, licenses, SHA256, and target paths for manual setup",
    )

    p1 = sub.add_parser("extract", help="Detect, OCR, clean, sort reading order, and generate preview sheets")
    p1.add_argument("-i", "--input", required=True, help="Raw manga image folder (top-level images only)")
    p1.add_argument("-w", "--work", required=True, help="Isolated working directory")
    p1.add_argument("--pages", nargs="*", default=None, help="Optional page stems to process (comma or space separated)")
    p1.add_argument(
        "--refresh-masks-only",
        action="store_true",
        help="Re-extract raw_stage/clean/bubble_masks/text_masks for targeted pages while preserving existing manifest regions and IDs",
    )
    p1.add_argument("--backend", default=None, help="Vision backend override (default: mtu)")
    p1.add_argument("--mtu-dir", default=None, help="Override MTU directory for this run")
    p1.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"], help="Override inference device")

    p2 = sub.add_parser("merge-trans", help="Safely merge batch/patch JSON into master translations JSON")
    p2.add_argument("-t", "--translations", required=True, help="Master translations JSON path")
    p2.add_argument("-p", "--patch", required=True, help="Batch or rework patch JSON path")

    p3 = sub.add_parser("validate", help="Validate translations JSON before rendering")
    p3.add_argument("-w", "--work", required=True)
    p3.add_argument("-t", "--translations", required=True)
    p3.add_argument("--glossary", default=None, help="Optional glossary JSON path for canonical_terms / pinned_lines checks")
    p3.add_argument("--strict-glossary", action="store_true", help="Treat canonical term mismatches as errors instead of warnings")

    p4 = sub.add_parser("render", help="Render pages with BubbleFit-CJK v3.1 (supports incremental --pages)")
    p4.add_argument("-w", "--work", required=True)
    p4.add_argument("-t", "--translations", required=True)
    p4.add_argument("-o", "--output", required=True)
    p4.add_argument("--pages", nargs="*", default=None, help="Optional page stems for fast incremental rework")
    p4.add_argument("--no-sheets", action="store_true", help="Skip regenerating overview contact sheets")

    p5 = sub.add_parser("qa", help="Run 6-dim QA acceptance check + generate qa_summary.json & defect sheet")
    p5.add_argument("-w", "--work", required=True)
    p5.add_argument("-o", "--output", required=True)
    p5.add_argument("--max-sheet-items", type=int, default=16)

    p6 = sub.add_parser("crop", help="Export zoomed Raw|Clean|Rendered triptych for specific page:id pairs")
    p6.add_argument("-w", "--work", required=True)
    p6.add_argument("-o", "--output", default="")
    p6.add_argument("--items", nargs="+", required=True, help="page:id pairs, e.g. 064:3,072:5")
    p6.add_argument("--out", required=True, help="Output PNG path")

    p7 = sub.add_parser("finalize", help="Publish ONLY final images to <final_dir> (default 熟肉) and clean intermediate images")
    p7.add_argument("-w", "--work", required=True, help="Working directory containing intermediate artifacts")
    p7.add_argument("-o", "--output", default="", help="Render output directory (default: <work>/render_out or <work>)")
    p7.add_argument("--final-dir", default="", help="Target final delivery folder (default: sibling 熟肉)")
    p7.add_argument("--pages", nargs="*", default=None, help="Optional page stems to publish (for incremental rework)")
    p7.add_argument("--keep-text-layers", action="store_true", help="Keep RGBA text_layers/ instead of cleaning them")
    p7.add_argument("--no-cleanup", action="store_true", help="Publish final images without deleting intermediate images yet")

    args = parser.parse_args()
    dispatch = {
        "doctor": cmd_doctor,
        "setup": cmd_setup,
        "extract": cmd_extract,
        "merge-trans": cmd_merge_trans,
        "validate": cmd_validate,
        "render": cmd_render,
        "qa": cmd_qa,
        "crop": cmd_crop,
        "finalize": cmd_finalize,
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
