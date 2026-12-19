"""BubbleFit-CJK v3.2: Contour-Aware Automated CJK Manga Typesetting Engine.

Upgraded from v3 (95.2/100 on 99-page / 756-bubble benchmark) with Agent-friendly features:
  - Soft semantic phrase break marker `|` in LLM translations (gives DP a strong bonus
    to break at natural phrase boundaries, cutting semantic word splits to <3%, while
    never rendering `|` onto the page).
  - Per-bubble rework overrides: `font_scale`, `offset_xy`, `stroke`, `ink_color`,
    `direction`, `style`, `bbox_override`.
  - Self-contained imports via local `qa_engine`.
"""
from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from qa_engine import (
    _fill_small_mask_holes,
    extract_bubble_interior_mask,
    get_cjk_word_spans,
    split_conjoined_bubble_masks,
)

# Punctuation & Kinsoku sets
FORBIDDEN_START = set("、。，．！？：；）》】」』〕〉〗〙〛］｝’”ゝゞ々ー～…—")
FORBIDDEN_END = set("（《「『【〔〈〖〘〚［｛‘“")
VERTICAL_FORMS = {
    "（": "︵", "）": "︶", "【": "︻", "】": "︼",
    "《": "︽", "》": "︾", "「": "﹁", "」": "﹂",
    "『": "﹃", "』": "﹄", "〔": "︹", "〕": "︺",
    "［": "﹇", "］": "﹈", "｛": "︷", "｝": "︸",
}
ROTATE_90_PUNCT = set("（）【】《》「」『』〔〕［］｛｝～~")
UPPER_RIGHT_PUNCT = set("，。、")
ELLIPSIS_CHARS = set("…⋯︙")
DASH_CHARS = set("—―─")
TCY_PAIRS = ("！？", "？！", "!!", "！！", "??", "？？", "!?", "?!")


@dataclass
class VToken:
    text: str
    kind: str  # 'char', 'tcy', 'latin_rot', 'ellipsis', 'dash', 'punct'
    cells: float  # vertical height in em-cells


def normalize_chinese_text(text: str) -> str:
    """Normalize punctuation for clean manga CJK typesetting (preserves `|` soft break marker)."""
    t = text.strip().replace("\r\n", "\n").replace("\r", "\n")
    t = t.replace("[BR]", "\n")
    # Convert fullwidth vertical bar to ASCII soft break marker ONLY when used between CJK/text
    t = t.replace("｜", "|")
    v_norm = str.maketrans({
        "︐": "，", "︒": "。", "︑": "、", "︓": "：", "︔": "；",
        "︕": "！", "︖": "？", "︙": "…", "︱": "—", "│": "—", "┃": "—",
        "〜": "～",
    })
    t = t.translate(v_norm)
    t = re.sub(r"[·・]{4,}", "……", t)
    t = re.sub(r"[·・]{2,3}", "…", t)
    t = re.sub(r"\.{6,}|。{3,}", "……", t)
    t = re.sub(r"\.{2,5}", "…", t)
    t = re.sub(r"…{3,}", "……", t)
    t = re.sub(r"-{2,}|—{3,}", "——", t)
    t = re.sub(r"\s*([…—]+)\s*", r"\1", t)
    # Collapse redundant pipes and spaces around pipes
    t = re.sub(r"\s*\|+\s*", "|", t).strip("|")

    repl = {",": "，", "!": "！", "?": "？", ":": "：", ";": "；", "(": "（", ")": "）", "~": "～"}
    out = []
    for i, ch in enumerate(t):
        if ch in repl:
            prev_c = t[i - 1] if i > 0 else ""
            next_c = t[i + 1] if i + 1 < len(t) else ""
            if not (prev_c.isascii() and prev_c.isalnum() and next_c.isascii() and next_c.isalnum()):
                out.append(repl[ch])
                continue
        out.append(ch)
    t = "".join(out)
    # Remove trailing period in manga dialogue (standard Chinese scanlation convention)
    if t.endswith("。") and len(t.replace("|", "")) > 1:
        t = t[:-1]
    return t


def tokenize_vertical(text: str, latin_mode: str = "auto") -> Tuple[List[VToken], Dict[int, str]]:
    """Tokenize Chinese manga text into vertical cells and record soft `|` / `\n` break hints.

    Returns (tokens, break_hints) where break_hints[i] in ('soft', 'hard') marks a
    preferred break AFTER token i.
    When `latin_mode == 'upright'`, ASCII letters/digits stack upright one-per-cell
    (for manga shouting English like 'MY WIFE' / 'VERY CUTE').
    """
    tokens: List[VToken] = []
    break_hints: Dict[int, str] = {}
    upright_latin = str(latin_mode or "auto").lower() == "upright"
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "|":
            if tokens:
                break_hints[len(tokens) - 1] = "soft"
            i += 1
            continue
        if ch == "\n":
            if tokens:
                break_hints[len(tokens) - 1] = "hard"
            i += 1
            continue
        if ch in (" ", "\t"):
            if upright_latin and tokens and tokens[-1].kind != "space":
                tokens.append(VToken(" ", "space", 0.35))
            i += 1
            continue
        if i + 2 <= n and text[i : i + 2] in TCY_PAIRS:
            tokens.append(VToken(text[i : i + 2], "tcy", 1.0))
            i += 2
            continue
        if ch in ELLIPSIS_CHARS:
            tokens.append(VToken("…", "ellipsis", 1.0))
            i += 1
            continue
        if ch in DASH_CHARS:
            tokens.append(VToken("—", "dash", 1.0))
            i += 1
            continue
        if ch.isascii() and ch.isalnum():
            if upright_latin:
                tokens.append(VToken(ch, "char", 1.0))
                i += 1
                continue
            j = i + 1
            while j < n and text[j].isascii() and text[j].isalnum():
                j += 1
            run = text[i:j]
            if len(run) <= 2:
                tokens.append(VToken(run, "tcy", 1.0))
            else:
                tokens.append(VToken(run, "latin_rot", max(1.2, len(run) * 0.56)))
            i = j
            continue
        if ch in FORBIDDEN_START or ch in FORBIDDEN_END or ch in UPPER_RIGHT_PUNCT:
            tokens.append(VToken(ch, "punct", 1.0))
            i += 1
            continue
        tokens.append(VToken(ch, "char", 1.0))
        i += 1
    while tokens and tokens[-1].kind == "space":
        tokens.pop()
    return tokens, break_hints


def get_token_break_penalties(
    tokens: List[VToken],
    break_hints: Optional[Dict[int, str]] = None,
) -> List[float]:
    """Compute break penalty AFTER token i (index 0..len(tokens)-2).
    Lower/negative penalty = more natural semantic break; >=5e5 = forbidden by Kinsoku.
    """
    break_hints = break_hints or {}
    joined = "".join(tok.text for tok in tokens)
    spans = get_cjk_word_spans(joined)
    mid_word_pos = set()
    for s, e in spans:
        if e - s >= 2:
            for p in range(s + 1, e):
                mid_word_pos.add(p)

    has_explicit_hints = bool(break_hints)
    penalties = []
    char_pos = 0
    for i in range(len(tokens) - 1):
        tok = tokens[i]
        nxt = tokens[i + 1]
        char_pos += len(tok.text)

        nxt_first = nxt.text[0]
        tok_last = tok.text[-1]
        if nxt_first in FORBIDDEN_START and not (tok.kind == "ellipsis" and nxt.kind == "ellipsis"):
            penalties.append(1e6)
            continue
        if tok_last in FORBIDDEN_END:
            penalties.append(1e6)
            continue
        if tok.kind == "ellipsis" and nxt.kind == "ellipsis":
            penalties.append(5e5)
            continue
        if tok.kind == "dash" and nxt.kind == "dash":
            penalties.append(5e5)
            continue

        hint = break_hints.get(i)
        if hint == "hard":
            penalties.append(-120.0)
        elif hint == "soft":
            penalties.append(-85.0)
        elif tok_last in "。！？…—":
            penalties.append(0.0)
        elif tok_last in "，、；：":
            penalties.append(8.0)
        elif char_pos in mid_word_pos:
            penalties.append(360.0)
        elif has_explicit_hints:
            # Translator explicitly provided `|` / `\n` phrase breaks; discourage arbitrary breaks
            penalties.append(110.0)
        else:
            penalties.append(18.0)
    return penalties


def detect_enclosed_container(
    clean_rgb: np.ndarray,
    gt_bbox: List[int],
) -> Optional[np.ndarray]:
    """Fallback container recovery for narration boxes, dark bubbles, and thin-bordered bubbles."""
    H, W = clean_rgb.shape[:2]
    x1, y1, x2, y2 = [max(0, int(v)) for v in gt_bbox]
    x2, y2 = min(W, x2), min(H, y2)
    bw, bh = x2 - x1, y2 - y1
    if bw < 10 or bh < 10:
        return None
    gt_area = float(bw * bh)

    pad = max(28, min(140, int(round(max(bw, bh) * 0.55))))
    rx1, ry1 = max(0, x1 - pad), max(0, y1 - pad)
    rx2, ry2 = min(W, x2 + pad), min(H, y2 + pad)
    rw, rh = rx2 - rx1, ry2 - ry1
    if rw < bw + 6 or rh < bh + 6:
        return None

    roi_gray = cv2.cvtColor(clean_rgb[ry1:ry2, rx1:rx2], cv2.COLOR_RGB2GRAY)
    seed_x = max(1, min(rw - 2, int(round((x1 + x2) / 2.0)) - rx1))
    seed_y = max(1, min(rh - 2, int(round((y1 + y2) / 2.0)) - ry1))
    gt_lx1, gt_ly1 = x1 - rx1, y1 - ry1
    gt_lx2, gt_ly2 = x2 - rx1, y2 - ry1

    def validate_mask(m_local: np.ndarray) -> Optional[np.ndarray]:
        area = float(np.count_nonzero(m_local))
        if area < gt_area * 0.65 or area > min(rw * rh * 0.78, gt_area * 4.2):
            return None
        gt_cov = float(np.count_nonzero(m_local[gt_ly1:gt_ly2, gt_lx1:gt_lx2])) / max(1.0, gt_area)
        if gt_cov < 0.65:
            return None
        border_touch = (
            int(np.count_nonzero(m_local[0, :]))
            + int(np.count_nonzero(m_local[-1, :]))
            + int(np.count_nonzero(m_local[:, 0]))
            + int(np.count_nonzero(m_local[:, -1]))
        )
        if border_touch > 2 * (rw + rh) * 0.08:
            return None
        ys, xs = np.nonzero(m_local)
        bb_area = float((xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1))
        if area / max(1.0, bb_area) < 0.52:
            return None
        full = np.zeros((H, W), dtype=np.uint8)
        full[ry1:ry2, rx1:rx2] = (m_local > 0).astype(np.uint8) * 255
        return full

    blur = cv2.GaussianBlur(roi_gray, (3, 3), 0)
    edges = cv2.Canny(blur, 55, 130)
    edges = cv2.dilate(edges, np.ones((3, 3), np.uint8), iterations=1)
    if edges[seed_y, seed_x] == 0:
        ff_mask = np.zeros((rh + 2, rw + 2), np.uint8)
        ff_img = edges.copy()
        cv2.floodFill(ff_img, ff_mask, (seed_x, seed_y), 128, flags=4)
        res = validate_mask((ff_img == 128).astype(np.uint8))
        if res is not None:
            return res

    ff_mask2 = np.zeros((rh + 2, rw + 2), np.uint8)
    ff_img2 = blur.copy()
    cv2.floodFill(ff_img2, ff_mask2, (seed_x, seed_y), 128, loDiff=16, upDiff=16, flags=4 | cv2.FLOODFILL_FIXED_RANGE)
    return validate_mask((ff_mask2[1:-1, 1:-1] > 0).astype(np.uint8))


def _carve_bright_bubble_obstacles(
    crop: np.ndarray,
    safe: np.ndarray,
    clean_rgb: np.ndarray,
    bx1: int,
    by1: int,
    bx2: int,
    by2: int,
    gt_bbox: List[int],
) -> Tuple[np.ndarray, np.ndarray, bool]:
    """Carve residual dark printed ink/artwork (e.g. retained '150万' or hearts) out of bright bubbles."""
    bw, bh = bx2 - bx1, by2 - by1
    min_dim = min(bw, bh)
    gray_crop = cv2.cvtColor(clean_rgb[by1:by2, bx1:bx2], cv2.COLOR_RGB2GRAY)
    crop_vals = gray_crop[crop > 0]
    if crop_vals.size == 0 or float(np.median(crop_vals)) <= 205.0:
        return crop, safe, False

    dark_inner = ((crop > 0) & (safe > 0) & (gray_crop < 145)).astype(np.uint8)
    if not np.any(dark_inner):
        return crop, safe, False

    n_obs, obs_lbl, obs_st, _ = cv2.connectedComponentsWithStats(dark_inner, connectivity=8)
    min_obs_px = max(60, int(round(min_dim * 0.45)))
    obs_mask = np.zeros_like(crop, dtype=np.uint8)
    for oi in range(1, n_obs):
        if int(obs_st[oi, cv2.CC_STAT_AREA]) >= min_obs_px:
            obs_mask[obs_lbl == oi] = 1
    if not np.any(obs_mask):
        return crop, safe, False

    obs_pad = max(5, min(18, int(round(min_dim * 0.035))))
    obs_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * obs_pad + 1, 2 * obs_pad + 1))
    obs_dil = cv2.dilate(obs_mask, obs_ker)
    safe_cand = ((safe > 0) & (obs_dil == 0)).astype(np.uint8)
    nl_s, lbl_s, st_s, _ = cv2.connectedComponentsWithStats(safe_cand, connectivity=8)
    if nl_s < 2:
        return crop, safe, False

    gx1 = max(0, min(bw, int(gt_bbox[0]) - bx1))
    gy1 = max(0, min(bh, int(gt_bbox[1]) - by1))
    gx2 = max(gx1 + 1, min(bw, int(gt_bbox[2]) - bx1))
    gy2 = max(gy1 + 1, min(bh, int(gt_bbox[3]) - by1))
    roi_s = lbl_s[gy1:gy2, gx1:gx2]
    u_s, c_s = np.unique(roi_s, return_counts=True)
    best_sid, best_ov = 0, 0
    for uid_s, cnt_s in zip(u_s, c_s):
        if uid_s != 0 and int(cnt_s) > best_ov:
            best_ov = int(cnt_s)
            best_sid = int(uid_s)

    gt_local_area = max(1, (gx2 - gx1) * (gy2 - gy1))
    if best_sid <= 0 or int(st_s[best_sid, cv2.CC_STAT_AREA]) < max(120, int(gt_local_area * 0.35)):
        return crop, safe, False

    new_safe = (lbl_s == best_sid).astype(np.uint8)
    crop_open = ((crop > 0) & (obs_dil == 0)).astype(np.uint8)
    _, lbl_c = cv2.connectedComponents(crop_open, connectivity=8)
    u_c, c_c = np.unique(lbl_c[new_safe > 0], return_counts=True)
    c_pairs = [(int(cnt), int(uid)) for uid, cnt in zip(u_c, c_c) if uid != 0]
    new_crop = (lbl_c == max(c_pairs)[1]).astype(np.uint8) if c_pairs else crop_open
    return new_crop, new_safe, True


def _build_rotated_geometry(geom: Dict[str, Any], angle_deg: float) -> Dict[str, Any]:
    """Un-rotate a tilted bubble/box safe mask by +angle_deg (CCW) so layout runs straight."""
    safe_u8 = (geom["safe"] > 0).astype(np.uint8) * 255
    pil_m = Image.fromarray(safe_u8, mode="L")
    rot_m = pil_m.rotate(float(angle_deg), expand=True, resample=Image.Resampling.NEAREST)
    rot_arr = (np.array(rot_m) > 127).astype(np.uint8)
    rh, rw = rot_arr.shape[:2]

    # Map original optical center (opt_cx, opt_cy) into the un-rotated canvas
    bw, bh = geom["bw"], geom["bh"]
    dx = geom["opt_cx"] - bw / 2.0
    dy = geom["opt_cy"] - bh / 2.0
    rad = math.radians(float(angle_deg))
    # PIL.Image.rotate(+angle) rotates CCW in image coords: x' = x cos + y sin, y' = -x sin + y cos
    rcx = rw / 2.0 + dx * math.cos(rad) + dy * math.sin(rad)
    rcy = rh / 2.0 - dx * math.sin(rad) + dy * math.cos(rad)

    sy, sx = np.nonzero(rot_arr)
    if sx.size > 0:
        sx1, sx2 = int(sx.min()), int(sx.max()) + 1
        sy1, sy2 = int(sy.min()), int(sy.max()) + 1
    else:
        sx1, sy1, sx2, sy2 = 0, 0, rw, rh
    rcx = float(np.clip(rcx, sx1 + (sx2 - sx1) * 0.2, sx2 - (sx2 - sx1) * 0.2))
    rcy = float(np.clip(rcy, sy1 + (sy2 - sy1) * 0.2, sy2 - (sy2 - sy1) * 0.2))

    out = dict(geom)
    out.update({
        "rot_bw": rw,
        "rot_bh": rh,
        "bw": rw,
        "bh": rh,
        "safe": rot_arr,
        "safe_rect": (sx1, sy1, sx2, sy2),
        "opt_cx": rcx,
        "opt_cy": rcy,
        "safe_area": float(np.sum(rot_arr)),
        "angle": float(angle_deg),
        "orig_bw": bw,
        "orig_bh": bh,
        "orig_opt_cx": geom["opt_cx"],
        "orig_opt_cy": geom["opt_cy"],
    })
    return out


def compute_bubble_geometry(
    full_bubble_mask: np.ndarray,
    gt_bbox: List[int],
    is_bubble: bool,
    direction: str,
    custom_mask: Optional[np.ndarray] = None,
    clean_rgb: Optional[np.ndarray] = None,
    other_bboxes: Optional[List[List[int]]] = None,
    use_bbox_only: bool = False,
) -> Dict[str, Any]:
    """Extract exact safe interior mask, optical center, and scanline profile."""
    recovered_container = False
    carved_obstacle = False
    if use_bbox_only:
        bmask, (bx1, by1, bx2, by2) = extract_bubble_interior_mask(full_bubble_mask, gt_bbox, False)
        enclosed = False
    elif custom_mask is not None and np.any(custom_mask > 127):
        ys_m, xs_m = np.nonzero(custom_mask > 127)
        bx1, by1, bx2, by2 = int(xs_m.min()), int(ys_m.min()), int(xs_m.max()) + 1, int(ys_m.max()) + 1
        bmask = custom_mask
        enclosed = True
    elif is_bubble:
        bmask, (bx1, by1, bx2, by2) = extract_bubble_interior_mask(full_bubble_mask, gt_bbox, True)
        enclosed = True
    else:
        rec = detect_enclosed_container(clean_rgb, gt_bbox) if clean_rgb is not None else None
        if rec is not None:
            ys_m, xs_m = np.nonzero(rec > 127)
            bx1, by1, bx2, by2 = int(xs_m.min()), int(ys_m.min()), int(xs_m.max()) + 1, int(ys_m.max()) + 1
            bmask = rec
            enclosed = True
            recovered_container = True
        else:
            bmask, (bx1, by1, bx2, by2) = extract_bubble_interior_mask(full_bubble_mask, gt_bbox, False)
            enclosed = False

    bw = max(1, bx2 - bx1)
    bh = max(1, by2 - by1)
    min_dim = min(bw, bh)
    H_img, W_img = full_bubble_mask.shape[:2]

    crop = (bmask[by1:by2, bx1:bx2] > 127).astype(np.uint8)
    if not enclosed:
        max_px = 0 if use_bbox_only else min(6, max(2, int(round(bw * 0.07))))
        max_py = 0 if use_bbox_only else min(6, max(2, int(round(bh * 0.07))))
        pad_l, pad_r, pad_t, pad_b = max_px, max_px, max_py, max_py

        if other_bboxes and not use_bbox_only:
            for ob in other_bboxes:
                ox1, oy1, ox2, oy2 = ob
                if min(by2, oy2) - max(by1, oy1) > -6:
                    if ox2 <= bx1:
                        pad_l = min(pad_l, max(0, (bx1 - ox2) // 2 - 2))
                    elif ox1 >= bx2:
                        pad_r = min(pad_r, max(0, (ox1 - bx2) // 2 - 2))
                if min(bx2, ox2) - max(bx1, ox1) > -6:
                    if oy2 <= by1:
                        pad_t = min(pad_t, max(0, (by1 - oy2) // 2 - 2))
                    elif oy1 >= by2:
                        pad_b = min(pad_b, max(0, (oy1 - by2) // 2 - 2))

        if clean_rgb is not None and not use_bbox_only:
            gray_full = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2GRAY)
            reg_med = float(np.median(gray_full[by1:by2, bx1:bx2])) if (by2 > by1 and bx2 > bx1) else 255.0
            if reg_med > 110:
                for step in range(1, pad_t + 1):
                    y = by1 - step
                    if y >= 0 and np.mean(gray_full[y, bx1:bx2] < 65) > 0.55:
                        pad_t = max(0, step - 2)
                        break
                for step in range(1, pad_b + 1):
                    y = by2 + step - 1
                    if y < H_img and np.mean(gray_full[y, bx1:bx2] < 65) > 0.55:
                        pad_b = max(0, step - 2)
                        break
                for step in range(1, pad_l + 1):
                    x = bx1 - step
                    if x >= 0 and np.mean(gray_full[by1:by2, x] < 65) > 0.55:
                        pad_l = max(0, step - 2)
                        break
                for step in range(1, pad_r + 1):
                    x = bx2 + step - 1
                    if x < W_img and np.mean(gray_full[by1:by2, x] < 65) > 0.55:
                        pad_r = max(0, step - 2)
                        break

        sym_x = min(pad_l, pad_r)
        sym_y = min(pad_t, pad_b)
        gt_cx = 0.5 * (bx1 + bx2)
        gt_cy = 0.5 * (by1 + by2)
        bx1 = max(0, bx1 - sym_x)
        by1 = max(0, by1 - sym_y)
        bx2 = min(W_img, bx2 + sym_x)
        by2 = min(H_img, by2 + sym_y)
        bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
        crop = np.ones((bh, bw), dtype=np.uint8)
        safe = crop
        opt_cx = gt_cx - bx1
        opt_cy = gt_cy - by1
        sx1, sy1, sx2, sy2 = 0, 0, bw, bh
    else:
        crop = _fill_small_mask_holes(crop)
        pad = max(4, min(24, int(round(min_dim * (0.065 if recovered_container else 0.085)))))
        is_split_lobe = (custom_mask is not None) and np.any(custom_mask > 127) and (not use_bbox_only)
        dt_real: Optional[np.ndarray] = None
        if is_split_lobe:
            # Differentiate real black bubble walls (full `pad`) from open internal split seams (`seam_pad`)
            seam_pad = max(4, min(9, pad // 2))
            mg = pad + 4
            fx1, fy1 = max(0, bx1 - mg), max(0, by1 - mg)
            fx2, fy2 = min(W_img, bx2 + mg), min(H_img, by2 + mg)
            f_sub = _fill_small_mask_holes((full_bubble_mask[fy1:fy2, fx1:fx2] > 127).astype(np.uint8))
            dt_real_full = cv2.distanceTransform(
                np.pad(f_sub, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
            )[1:-1, 1:-1].astype(np.float64)
            dt_real = dt_real_full[(by1 - fy1):(by2 - fy1), (bx1 - fx1):(bx2 - fx1)]
            dt_lobe_init = cv2.distanceTransform(
                np.pad(crop, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
            )[1:-1, 1:-1].astype(np.float64)
            safe = ((crop > 0) & (dt_real >= pad) & (dt_lobe_init >= seam_pad)).astype(np.uint8)
            if np.sum(safe) < max(80, int(np.sum(crop) * 0.18)):
                pad2 = max(3, int(round(min_dim * 0.04)))
                safe = ((crop > 0) & (dt_real >= pad2) & (dt_lobe_init >= min(seam_pad, pad2))).astype(np.uint8)
            if np.sum(safe) < 40:
                safe = crop
        else:
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
            safe = cv2.erode(crop, ker)
            if np.sum(safe) < max(80, int(np.sum(crop) * 0.18)):
                pad = max(3, int(round(min_dim * 0.04)))
                ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
                safe = cv2.erode(crop, ker)
            if np.sum(safe) < 40:
                safe = crop

        if clean_rgb is not None:
            crop, safe, carved_obstacle = _carve_bright_bubble_obstacles(
                crop, safe, clean_rgb, bx1, by1, bx2, by2, gt_bbox
            )

        padded = np.pad(crop, 1, mode="constant", constant_values=0)
        dist_map = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1].astype(np.float64)
        if dt_real is not None and not carved_obstacle:
            # Halve artificial wall-repulsion along open internal split seams while keeping quadratic real-wall repulsion
            weights = np.maximum(dist_map, 0.0) * np.maximum(dt_real, 0.0) * crop
        else:
            weights = np.maximum(dist_map, 0.0) ** 2
        w_sum = float(np.sum(weights))
        ys, xs = np.indices(crop.shape, dtype=np.float64)
        if np.isfinite(w_sum) and w_sum > 1e-6:
            opt_cy = float(np.sum(ys * weights) / w_sum)
            opt_cx = float(np.sum(xs * weights) / w_sum)
        else:
            opt_cy, opt_cx = bh / 2.0, bw / 2.0

        if carved_obstacle:
            gt_cy_loc = 0.5 * (gt_bbox[1] + gt_bbox[3]) - by1
            opt_cy = 0.5 * opt_cy + 0.5 * gt_cy_loc

        sy, sx = np.nonzero(safe)
        if sx.size > 0:
            sx1, sx2 = int(sx.min()), int(sx.max()) + 1
            sy1, sy2 = int(sy.min()), int(sy.max()) + 1
        else:
            sx1, sy1, sx2, sy2 = 0, 0, bw, bh

        opt_cx = float(np.clip(opt_cx, sx1 + (sx2 - sx1) * 0.25, sx2 - (sx2 - sx1) * 0.25))
        opt_cy = float(np.clip(opt_cy, sy1 + (sy2 - sy1) * 0.25, sy2 - (sy2 - sy1) * 0.25))

    return {
        "bx1": bx1,
        "by1": by1,
        "bw": bw,
        "bh": bh,
        "gt_bbox": gt_bbox,
        "enclosed": enclosed,
        "recovered_container": recovered_container,
        "carved_obstacle": carved_obstacle,
        "safe": safe,
        "safe_rect": (sx1, sy1, sx2, sy2),
        "opt_cx": opt_cx,
        "opt_cy": opt_cy,
        "safe_area": float(np.sum(safe)),
        "angle": 0.0,
    }


def vertical_chord_at_band(safe: np.ndarray, x_left: float, x_right: float, ref_cy: float) -> Tuple[float, float]:
    H, W = safe.shape
    xl = max(0, int(math.floor(x_left)))
    xr = min(W, int(math.ceil(x_right)))
    if xl >= xr:
        return (ref_cy, ref_cy)
    col_valid = np.all(safe[:, xl:xr] > 0, axis=1)
    if not np.any(col_valid):
        return (ref_cy, ref_cy)
    padded = np.concatenate(([False], col_valid, [False]))
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)) != 0)
    runs = list(zip(edges[0::2], edges[1::2]))
    best = None
    best_score = -1e9
    for r_top, r_bot in runs:
        length = r_bot - r_top
        mid = 0.5 * (r_top + r_bot)
        contains = 1.0 if (r_top <= ref_cy <= r_bot) else 0.0
        sc = contains * 1000.0 + length - abs(mid - ref_cy) * 0.5
        if sc > best_score:
            best_score = sc
            best = (float(r_top), float(r_bot))
    return best if best else (ref_cy, ref_cy)


def dp_balance_vertical(
    tokens: List[VToken],
    penalties: List[float],
    col_capacities: List[float],
) -> Optional[Tuple[float, List[List[VToken]]]]:
    n = len(tokens)
    k = len(col_capacities)
    if k <= 0 or k > n or min(col_capacities) < 0.99:
        return None
    total_cells = sum(t.cells for t in tokens)
    if total_cells > sum(col_capacities) + 1e-6:
        return None

    pref = [0.0] * (n + 1)
    for i, t in enumerate(tokens):
        pref[i + 1] = pref[i] + t.cells

    INF = 1e12
    dp = [[INF] * (n + 1) for _ in range(k + 1)]
    prev = [[-1] * (n + 1) for _ in range(k + 1)]
    dp[0][0] = 0.0
    avg_target = total_cells / k

    for col in range(1, k + 1):
        cap = col_capacities[col - 1]
        min_start = col - 1
        max_end = n - (k - col)
        for end in range(col, max_end + 1):
            for start in range(min_start, end):
                if dp[col - 1][start] >= INF * 0.5:
                    continue
                span_cells = pref[end] - pref[start]
                if span_cells > cap + 1e-6:
                    continue
                brk_pen = penalties[start - 1] if col > 1 else 0.0
                if brk_pen >= 5e5:
                    continue

                rel_dev = ((span_cells - avg_target) / max(1.0, avg_target)) ** 2 * 140.0
                cap_ratio = span_cells / max(1.0, cap)
                sparse_pen = max(0.0, 0.35 - cap_ratio) * 80.0
                orphan_pen = 0.0
                alnum_cjk = sum(1 for t in tokens[start:end] if t.kind in ("char", "tcy", "latin_rot"))
                total_alnum_cjk = sum(1 for t in tokens if t.kind in ("char", "tcy", "latin_rot"))
                if total_alnum_cjk >= 2 and alnum_cjk == 0:
                    orphan_pen = 650.0
                elif n >= 5:
                    if alnum_cjk <= 1:
                        orphan_pen = 520.0
                    elif alnum_cjk == 2 and avg_target >= 4.5 and (col == 1 or col == k):
                        orphan_pen = 220.0
                elif (end - start) == 1 and n >= 4:
                    orphan_pen = 360.0 if col == k else 240.0

                cost = dp[col - 1][start] + brk_pen + rel_dev + sparse_pen + orphan_pen
                if cost < dp[col][end]:
                    dp[col][end] = cost
                    prev[col][end] = start

    if dp[k][n] >= INF * 0.5:
        return None

    cols: List[List[VToken]] = []
    cur = n
    for col in range(k, 0, -1):
        st = prev[col][cur]
        cols.append(tokens[st:cur])
        cur = st
    cols.reverse()
    return (dp[k][n], cols)


def _solve_vertical_col_ys(
    col_chords: List[Tuple[float, float]],
    col_heights: List[float],
    cy: float,
    cell: float,
    ink_bias: float = 0.50,
) -> Tuple[List[float], float, float, int]:
    """Solve vertical top-Y positions for all columns, prioritizing strict top alignment.

    Each column i has a safe feasible top-Y interval [L_i, U_i] = [top_i, bot_i - ch_i].
    - Whenever the intersection [max(L_i), min(U_i)] is non-empty, ALL columns share an
      exact common top baseline Y (zero stagger), chosen closest to the optical center.
    - Only when bubble curvature makes a single top baseline geometrically impossible
      (max(L_i) > min(U_i)) do we pick a consensus baseline Y* and clamp each column by
      the minimum unavoidable displacement into [L_i, U_i].
    """
    k = len(col_heights)
    L = [float(t) for t, _ in col_chords]
    U = [max(float(t), float(b) - float(ch)) for (t, b), ch in zip(col_chords, col_heights)]

    group_h = max(col_heights)
    total_ch = sum(col_heights)
    bbox_half = 0.5 * group_h
    ink_half = sum(ch * ch for ch in col_heights) / (2.0 * max(1e-6, total_ch))
    target_half = (1.0 - ink_bias) * bbox_half + ink_bias * ink_half
    y_opt = cy - target_half

    L_max = max(L)
    U_min = min(U)
    if L_max <= U_min + 1e-6:
        hi_shared = max(L_max, U_min)
        y_shared = max(L_max, min(hi_shared, y_opt))
        ys = [max(L[i], min(U[i], y_shared)) for i in range(k)]
        return ys, 0.0, 0.0, 0

    candidates = {y_opt}
    for i in range(k):
        candidates.add(L[i])
        candidates.add(U[i])
        candidates.add(max(L[i], min(U[i], y_opt)))

    best_score = 1e18
    best_res: Tuple[List[float], float, float, int] = (L, 0.0, 0.0, 0)
    for y_ref in sorted(candidates):
        ys = [max(L[i], min(U[i], y_ref)) for i in range(k)]
        align_l1 = sum(abs(ys[i] - y_ref) for i in range(k))
        align_spread = max(ys) - min(ys)
        n_disp = sum(1 for i in range(k) if abs(ys[i] - y_ref) > 1e-3)
        blk_min = min(ys)
        blk_max = max(ys[i] + col_heights[i] for i in range(k))
        center_err = abs(0.5 * (blk_min + blk_max) - cy)
        sc = (
            align_l1
            + 0.35 * align_spread
            + n_disp * (cell * 0.15)
            + 0.08 * center_err
        )
        if sc < best_score:
            best_score = sc
            best_res = (ys, align_l1, align_spread, n_disp)
    return best_res


def plan_vertical_layout(
    tokens: List[VToken],
    penalties: List[float],
    geom: Dict[str, Any],
    font_size: int,
    col_gap_ratio: float = 0.24,
    char_gap_ratio: float = 0.04,
) -> Optional[Dict[str, Any]]:
    if not tokens:
        return None
    safe = geom["safe"]
    cx, cy = geom["opt_cx"], geom["opt_cy"]
    sx1, sy1, sx2, sy2 = geom["safe_rect"]
    safe_w = sx2 - sx1
    safe_h = sy2 - sy1

    cell = float(font_size)
    col_step = cell * (1.0 + col_gap_ratio)
    char_step = cell * (1.0 + char_gap_ratio)
    max_k = min(len(tokens), max(1, int((safe_w + cell * col_gap_ratio) // col_step)))
    if max_k < 1:
        return None

    best_plan = None
    best_total_cost = 1e15
    total_cells = sum(t.cells for t in tokens)
    ideal_k = max(1, min(max_k, round(math.sqrt(total_cells * max(0.35, safe_w / max(1.0, safe_h))))))

    def _eval_k_at_x(k: int, block_w: float, x_start_left: float) -> Optional[Dict[str, Any]]:
        if x_start_left < sx1 - 0.5 or x_start_left + block_w > sx2 + 0.5:
            return None
        col_xs, col_chords, col_caps = [], [], []
        for ci in range(k):
            col_right = x_start_left + block_w - ci * col_step
            col_left = col_right - cell
            top_y, bot_y = vertical_chord_at_band(safe, col_left, col_right, cy)
            avail_h = bot_y - top_y
            cap_cells = (avail_h + cell * char_gap_ratio) / char_step
            if cap_cells < 1.0:
                return None
            col_xs.append(0.5 * (col_left + col_right))
            col_chords.append((top_y, bot_y))
            col_caps.append(cap_cells)

        if k >= 2 and min(col_caps) < max(col_caps) * 0.48 and total_cells >= 5:
            return None

        res = dp_balance_vertical(tokens, penalties, col_caps)
        if res is None:
            return None
        dp_cost, cols = res

        col_heights = [sum(t.cells for t in c) * char_step - cell * char_gap_ratio for c in cols]
        col_ys, align_l1, align_spread, n_disp = _solve_vertical_col_ys(col_chords, col_heights, cy, cell)
        actual_min_y = min(col_ys)
        actual_max_y = max(y0 + ch for y0, ch in zip(col_ys, col_heights))

        aspect_pen = abs(k - ideal_k) * 45.0
        blk_cx = x_start_left + block_w / 2.0
        blk_cy = 0.5 * (actual_min_y + actual_max_y)
        total_ch = max(1e-6, sum(col_heights))
        ink_cy = sum(ch * (y0 + 0.5 * ch) for y0, ch in zip(col_ys, col_heights)) / total_ch
        min_safe = max(1.0, min(safe_w, safe_h))
        drift_pen = math.hypot(blk_cx - cx, blk_cy - cy) / min_safe * 180.0
        ink_drift_norm = math.hypot(blk_cx - cx, ink_cy - cy) / min_safe
        align_pen = (align_l1 / max(1.0, cell)) * 90.0 + (align_spread / max(1.0, cell)) * 120.0
        total_cost = dp_cost + aspect_pen + drift_pen + align_pen
        return {
            "font_size": font_size,
            "direction": "v",
            "cols": cols,
            "col_xs": col_xs,
            "col_ys": col_ys,
            "cell": cell,
            "char_step": char_step,
            "block_w": block_w,
            "block_h": actual_max_y - actual_min_y,
            "cost": total_cost,
            "dp_cost": dp_cost,
            "align_l1": align_l1,
            "align_spread": align_spread,
            "displaced_cols": n_disp,
            "ink_drift_norm": ink_drift_norm,
            "_blk_cy": blk_cy,
        }

    for k in range(1, max_k + 1):
        block_w = k * cell + (k - 1) * cell * col_gap_ratio
        x_base = max(float(sx1), min(float(sx2) - block_w, cx - block_w / 2.0))
        if x_base < sx1 - 0.5:
            continue

        base_cand = _eval_k_at_x(k, block_w, x_base)
        cands = [base_cand] if base_cand is not None else []
        # If an outer column brushed a concave conjoined cusp or slanted wall and shoved the block
        # vertically off-center, probe modest horizontal shifts around `cx` to dodge the cusp.
        if k >= 2 and (base_cand is None or abs(base_cand["_blk_cy"] - cy) > 0.45 * cell):
            tried_x = {round(x_base, 2)}
            for frac in (-0.35, 0.35, -0.65, 0.65):
                x_try = max(float(sx1), min(float(sx2) - block_w, cx - block_w / 2.0 + frac * cell))
                xk = round(x_try, 2)
                if xk in tried_x:
                    continue
                tried_x.add(xk)
                c_try = _eval_k_at_x(k, block_w, x_try)
                if c_try is not None:
                    cands.append(c_try)

        for cand in cands:
            if cand["cost"] < best_total_cost:
                best_total_cost = cand["cost"]
                cand_clean = {kk: vv for kk, vv in cand.items() if not kk.startswith("_")}
                best_plan = cand_clean
    return best_plan


def plan_horizontal_layout(
    text: str,
    geom: Dict[str, Any],
    font_size: int,
    font_path: str,
    line_gap_ratio: float = 0.22,
) -> Optional[Dict[str, Any]]:
    """Balanced horizontal layout supporting `|` soft breaks & explicit `\n`."""
    cx, cy = geom["opt_cx"], geom["opt_cy"]
    sx1, sy1, sx2, sy2 = geom["safe_rect"]
    safe_w = sx2 - sx1
    safe_h = sy2 - sy1
    font = ImageFont.truetype(font_path, font_size)

    def measure_w(s: str) -> float:
        if not s:
            return 0.0
        bbox = font.getbbox(s)
        return float(bbox[2] - bbox[0])

    raw_lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(raw_lines) > 1:
        lines = [ln.replace("|", "") for ln in raw_lines]
    else:
        s_raw = raw_lines[0] if raw_lines else ""
        s = s_raw.replace("|", "")
        if not s:
            return None
        w_full = measure_w(s)
        if w_full <= safe_w * 0.94 and font_size <= safe_h * 0.92:
            lines = [s]
        elif (len(s) <= 10 and safe_w >= safe_h * 1.35) or (len(s) <= 18 and safe_w >= safe_h * 2.8):
            return None
        elif "|" in s_raw:
            # Prefer LLM-provided soft phrase breaks when multi-line is needed
            segs = [seg.strip() for seg in s_raw.split("|") if seg.strip()]
            # Greedily pack segments into lines that fit safe_w * 0.94
            lines = []
            cur_ln = ""
            for seg in segs:
                cand = (cur_ln + seg) if cur_ln else seg
                if cur_ln and measure_w(cand) > safe_w * 0.94:
                    lines.append(cur_ln)
                    cur_ln = seg
                else:
                    cur_ln = cand
            if cur_ln:
                lines.append(cur_ln)
        else:
            n_lines = max(2, min(4, math.ceil(w_full / max(1.0, safe_w * 0.85))))
            target = len(s) / n_lines
            lines = []
            cur = 0
            for li in range(n_lines - 1):
                ideal = int(round((li + 1) * target))
                best_p = ideal
                for delta in range(0, 4):
                    for cand in (ideal + delta, ideal - delta):
                        if cur < cand < len(s) and s[cand] not in FORBIDDEN_START and s[cand - 1] not in FORBIDDEN_END:
                            if s[cand - 1] == " " or s[cand] == " ":
                                best_p = cand
                                break
                    else:
                        continue
                    break
                lines.append(s[cur:best_p].strip())
                cur = best_p
            lines.append(s[cur:].strip())
            lines = [ln for ln in lines if ln]

    row_h = float(font_size)
    row_step = row_h * (1.0 + line_gap_ratio)
    total_h = len(lines) * row_h + (len(lines) - 1) * row_h * line_gap_ratio
    max_h_ratio = 0.94 if len(lines) == 1 else 0.88
    if total_h > safe_h * max_h_ratio:
        return None
    line_ws = [measure_w(ln) for ln in lines]
    if max(line_ws) > safe_w * 0.96:
        return None

    y0 = max(float(sy1), min(float(sy2) - total_h, cy - total_h / 2.0))
    row_ys = [y0 + i * row_step + row_h / 2.0 for i in range(len(lines))]
    return {
        "font_size": font_size,
        "direction": "h",
        "lines": lines,
        "row_ys": row_ys,
        "center_x": cx,
        "block_w": max(line_ws),
        "block_h": total_h,
        "cost": 0.0,
    }


def detect_ink_and_stroke(
    clean_rgb: np.ndarray,
    geom: Dict[str, Any],
    style: str,
    has_bubble: bool,
    stroke_override: str = "auto",
    ink_override: str = "auto",
) -> Tuple[Tuple[int, int, int], Optional[Tuple[int, int, int]], float]:
    """Choose contrast-aware ink & concentric fill-holes stroke, honoring explicit Agent overrides."""
    H, W = clean_rgb.shape[:2]
    enclosed = bool(geom.get("enclosed", has_bubble))
    core_med, core_p15, core_std = 255.0, 255.0, 0.0
    if not enclosed and "gt_bbox" in geom:
        gx1, gy1, gx2, gy2 = [max(0, int(v)) for v in geom["gt_bbox"]]
        gx2, gy2 = min(W, gx2), min(H, gy2)
        crop = clean_rgb[gy1:gy2, gx1:gx2]
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY) if crop.size else np.array([[255]], dtype=np.uint8)
        vals = gray.ravel()
        gh, gw = gray.shape[:2]
        if gw >= 18 and gh >= 18:
            ix, iy = max(2, int(round(gw * 0.14))), max(2, int(round(gh * 0.14)))
            core_vals = gray[iy : gh - iy, ix : gw - ix].ravel()
        else:
            core_vals = vals
        core_med = float(np.median(core_vals)) if core_vals.size else 255.0
        core_p15 = float(np.percentile(core_vals, 15)) if core_vals.size else 255.0
        core_std = float(np.std(core_vals)) if core_vals.size else 0.0
    else:
        bx1, by1, bw, bh = geom["bx1"], geom["by1"], geom["bw"], geom["bh"]
        crop = clean_rgb[by1 : by1 + bh, bx1 : bx1 + bw]
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        mask = geom["safe"] > 0
        vals = gray[mask] if np.any(mask) else gray.ravel()
        core_med = float(np.median(vals)) if vals.size else 255.0
        core_p15 = float(np.percentile(vals, 15)) if vals.size else 255.0
        core_std = float(np.std(vals)) if vals.size else 0.0

    med_lum = float(np.median(vals)) if vals.size else 255.0
    std_lum = float(np.std(vals)) if vals.size else 0.0

    if (enclosed and med_lum > 235 and std_lum < 16) or (core_med > 238 and core_p15 > 205 and core_std < 22):
        fg, stroke, stroke_ratio = (12, 12, 12), None, 0.0
    elif med_lum < 90 and std_lum < 22:
        fg, stroke, stroke_ratio = (250, 250, 250), None, 0.0
    elif med_lum < 128 or style == "dark_panel":
        fg, stroke, stroke_ratio = (252, 252, 252), (10, 10, 10), (0.115 if std_lum > 45 else 0.085)
    else:
        fg = (12, 12, 12)
        if core_med > 240 and core_std < 12:
            stroke, stroke_ratio = None, 0.0
        else:
            stroke, stroke_ratio = (252, 252, 252), (0.12 if std_lum > 55 else 0.09)

    if ink_override == "black":
        fg = (12, 12, 12)
    elif ink_override == "white":
        fg = (252, 252, 252)

    if stroke_override == "none":
        stroke, stroke_ratio = None, 0.0
    elif stroke_override == "white":
        stroke, stroke_ratio = (252, 252, 252), max(stroke_ratio, 0.105)
    elif stroke_override == "black":
        stroke, stroke_ratio = (10, 10, 10), max(stroke_ratio, 0.105)

    return fg, stroke, stroke_ratio


class BubbleFitCJKRenderer:
    def __init__(self, fonts: Dict[str, str], render_scale: int = 3):
        self.fonts = fonts
        self.render_scale = render_scale
        self._font_cache: Dict[Tuple[str, int], ImageFont.FreeTypeFont] = {}
        self._glyph_ok_cache: Dict[Tuple[str, str], bool] = {}

    def get_font(self, style: str, size: int) -> ImageFont.FreeTypeFont:
        path = self.fonts.get(style) or self.fonts["dialogue"]
        key = (path, int(size))
        if key not in self._font_cache:
            self._font_cache[key] = ImageFont.truetype(path, int(size))
        return self._font_cache[key]

    def get_font_path(self, style: str) -> str:
        return self.fonts.get(style) or self.fonts["dialogue"]

    def _font_has_glyph(self, font_path: str, ch: str) -> bool:
        if not ch or ch.isspace():
            return True
        key = (font_path, ch)
        if key not in self._glyph_ok_cache:
            try:
                f = self._font_cache.get((font_path, 36))
                if f is None:
                    f = ImageFont.truetype(font_path, 36)
                    self._font_cache[(font_path, 36)] = f
                m_ch = f.getmask(ch)
                bb = m_ch.getbbox()
                if bb is None:
                    self._glyph_ok_cache[key] = False
                else:
                    m_tofu = f.getmask("\uffff")
                    self._glyph_ok_cache[key] = bytes(m_ch) != bytes(m_tofu)
            except Exception:
                self._glyph_ok_cache[key] = True
        return self._glyph_ok_cache[key]

    def _is_degenerate_tilde(self, font_path: str, ch: str) -> bool:
        """Detect fonts whose U+FF5E/tilde renders as a flat overline (e.g. SIMYOU.TTF)."""
        if ch not in ("～", "~"):
            return False
        key = (font_path, f"__tilde_ok__{ch}")
        if key not in self._glyph_ok_cache:
            try:
                f = self._font_cache.get((font_path, 48))
                if f is None:
                    f = ImageFont.truetype(font_path, 48)
                    self._font_cache[(font_path, 48)] = f
                m = f.getmask(ch)
                w, h = m.size
                if w <= 0 or h <= 0:
                    self._glyph_ok_cache[key] = False
                else:
                    arr = np.frombuffer(bytes(m), dtype=np.uint8).reshape((h, w))
                    ys, _ = np.nonzero(arr > 40)
                    ink_h = int(ys.max() - ys.min() + 1) if ys.size else 0
                    self._glyph_ok_cache[key] = ink_h >= 8
            except Exception:
                self._glyph_ok_cache[key] = True
        return not self._glyph_ok_cache[key]

    def get_glyph_font(self, style: str, size: int, text: str) -> ImageFont.FreeTypeFont:
        primary_path = self.get_font_path(style)
        if all(
            self._font_has_glyph(primary_path, ch) and not self._is_degenerate_tilde(primary_path, ch)
            for ch in text
        ):
            return self.get_font(style, size)
        fb_path = self.fonts.get("dialogue", primary_path)
        if fb_path != primary_path and all(
            self._font_has_glyph(fb_path, ch) and not self._is_degenerate_tilde(fb_path, ch)
            for ch in text
        ):
            return self.get_font("dialogue", size)
        return self.get_font(style, size)

    def _draw_horizontal_line_with_fallback(
        self,
        draw: ImageDraw.ImageDraw,
        xy: Tuple[float, float],
        text: str,
        style: str,
        size: int,
        fg: Tuple[int, int, int],
        stroke_color: Optional[Tuple[int, int, int]],
        stroke_px: int,
    ) -> None:
        primary_path = self.get_font_path(style)
        if all(
            self._font_has_glyph(primary_path, ch) and not self._is_degenerate_tilde(primary_path, ch)
            for ch in text
        ):
            self._draw_text_with_concentric_stroke(
                draw, xy, text, self.get_font(style, size), fg, stroke_color, stroke_px, anchor="mm"
            )
            return
        # Mixed-glyph fallback (e.g. SIMYOU.TTF missing ♡/♥/♪): lay out runs/chars cleanly
        char_fonts = [self.get_glyph_font(style, size, ch) for ch in text]
        advs = [max(1.0, float(cf.getlength(ch))) for cf, ch in zip(char_fonts, text)]
        total_w = sum(advs)
        cur_x = xy[0] - total_w / 2.0
        for ch, cf, adv in zip(text, char_fonts, advs):
            self._draw_text_with_concentric_stroke(
                draw, (cur_x + adv / 2.0, xy[1]), ch, cf, fg, stroke_color, stroke_px, anchor="mm"
            )
            cur_x += adv

    def _draw_text_with_concentric_stroke(
        self,
        draw: ImageDraw.ImageDraw,
        xy: Tuple[float, float],
        text: str,
        font: ImageFont.FreeTypeFont,
        fg: Tuple[int, int, int],
        stroke_color: Optional[Tuple[int, int, int]],
        stroke_px: int,
        anchor: str = "mm",
    ):
        if stroke_color is not None and stroke_px > 0:
            rings = [stroke_px] if stroke_px <= 3 else [max(1, stroke_px // 2), stroke_px]
            for r in rings:
                steps = max(12, int(2 * math.pi * r))
                for k in range(steps):
                    ang = 2.0 * math.pi * k / steps
                    draw.text(
                        (xy[0] + r * math.cos(ang), xy[1] + r * math.sin(ang)),
                        text,
                        font=font,
                        fill=(*stroke_color, 255),
                        anchor=anchor,
                    )
        draw.text(xy, text, font=font, fill=(*fg, 255), anchor=anchor)

    def _snap_vertical_alignment(
        self,
        tokens: List[VToken],
        penalties: List[float],
        geom: Dict[str, Any],
        plan: Dict[str, Any],
        direction: str,
        size_min: int,
    ) -> Dict[str, Any]:
        """Step down font size gently (>=size_min) only if doing so resolves an orphan/
        mid-word break disaster (dp_cost >= 240), snaps staggered column tops into clean
        alignment, or relieves severe corner-notch off-centering."""
        if direction != "v" or len(plan.get("cols", [])) < 2:
            return plan
        cur_dp = float(plan.get("dp_cost", 0.0))
        cur_spread = float(plan.get("align_spread", 0.0))
        cur_drift = float(plan.get("ink_drift_norm", 0.0))
        has_explicit_hint = any(p <= -60.0 for p in penalties)
        missed_hint = has_explicit_hint and cur_dp > 20.0
        needs_clean_break = cur_dp >= 240.0 or missed_hint
        needs_align = cur_spread > plan["cell"] * 0.08
        needs_recenter = (not needs_align) and (not needs_clean_break) and cur_drift > 0.11
        if not needs_clean_break and not needs_align and not needs_recenter:
            return plan

        fs = int(plan["font_size"])
        ratio = 0.80 if cur_dp >= 240.0 else (0.84 if missed_hint else (0.88 if needs_align else 0.90))
        min_snap = max(size_min, int(round(fs * ratio)))
        best_partial = None
        dp_improve_req = 200.0 if cur_dp >= 240.0 else 120.0
        for sz in range(fs - 1, min_snap - 1, -1):
            cand = plan_vertical_layout(tokens, penalties, geom, sz)
            if cand is None:
                continue
            cand_dp = float(cand.get("dp_cost", 0.0))
            cand_spread = float(cand.get("align_spread", 0.0))
            cand_drift = float(cand.get("ink_drift_norm", 0.0))
            if needs_clean_break:
                cand_is_clean = cand_dp < 240.0 and (not has_explicit_hint or cand_dp <= 20.0)
                if cand_is_clean and cand_dp <= cur_dp - dp_improve_req and cand_spread <= max(cur_spread, plan["cell"] * 0.14):
                    if cand_drift > 0.11:
                        return self._snap_vertical_alignment(tokens, penalties, geom, cand, direction, size_min)
                    return cand
                if cand_dp <= cur_dp - 90.0 and cand["cost"] < plan["cost"]:
                    if best_partial is None or cand_dp < float(best_partial.get("dp_cost", 1e9)) - 40.0:
                        best_partial = cand
            elif needs_align:
                if cand_spread <= 1e-3 and cand_dp <= cur_dp + 150.0:
                    return cand
                if best_partial is None and cand_spread <= cur_spread * 0.5 and cand["cost"] < plan["cost"]:
                    best_partial = cand
            elif needs_recenter:
                if (
                    cand_spread <= max(cur_spread, 1e-3)
                    and cand_drift <= min(0.10, cur_drift * 0.65)
                    and cand_dp <= cur_dp + 60.0
                ):
                    return cand
        return best_partial if best_partial is not None else plan

    def _find_best_font_size(
        self,
        text: str,
        tokens: List[VToken],
        penalties: List[float],
        geom: Dict[str, Any],
        direction: str,
        style: str,
        page_h: int,
        size_min: int,
        size_max: int,
        align_snap: bool = True,
    ) -> Optional[Dict[str, Any]]:
        font_path = self.get_font_path(style)
        lo, hi = size_min, size_max
        best_fit = None
        while lo <= hi:
            mid = (lo + hi) // 2
            if direction == "v":
                plan = plan_vertical_layout(tokens, penalties, geom, mid)
            else:
                plan = plan_horizontal_layout(text, geom, mid, font_path)
            if plan is not None:
                best_fit = plan
                lo = mid + 1
            else:
                hi = mid - 1

        if best_fit is not None and align_snap:
            best_fit = self._snap_vertical_alignment(tokens, penalties, geom, best_fit, direction, size_min)

        if best_fit is None:
            hard_floor = max(10, int(round(page_h * 0.0112)))
            for sz in range(size_min, hard_floor - 1, -1):
                if direction == "v":
                    p = plan_vertical_layout(tokens, penalties, geom, sz, col_gap_ratio=0.16, char_gap_ratio=0.02)
                else:
                    p = plan_horizontal_layout(text, geom, sz, font_path, line_gap_ratio=0.14)
                if p is not None:
                    return p
            geom_relaxed = dict(geom)
            rw = max(geom["bw"], hard_floor + 2)
            rh = max(geom["bh"], hard_floor + 2)
            dx_off = (rw - geom["bw"]) // 2
            dy_off = (rh - geom["bh"]) // 2
            geom_relaxed["bw"] = rw
            geom_relaxed["bh"] = rh
            geom_relaxed["opt_cx"] = geom["opt_cx"] + dx_off
            geom_relaxed["opt_cy"] = geom["opt_cy"] + dy_off
            geom_relaxed["safe"] = np.ones((rh, rw), dtype=np.uint8)
            geom_relaxed["safe_rect"] = (0, 0, rw, rh)
            for sz in range(size_min, hard_floor - 1, -1):
                if direction == "v":
                    p = plan_vertical_layout(tokens, penalties, geom_relaxed, sz, col_gap_ratio=0.12, char_gap_ratio=0.0)
                else:
                    p = plan_horizontal_layout(text, geom_relaxed, sz, font_path, line_gap_ratio=0.10)
                if p is not None:
                    if dx_off or dy_off:
                        if p["direction"] == "v":
                            p["col_xs"] = [x - dx_off for x in p["col_xs"]]
                            p["col_ys"] = [y - dy_off for y in p["col_ys"]]
                        else:
                            p["center_x"] -= dx_off
                            p["row_ys"] = [y - dy_off for y in p["row_ys"]]
                    return p
        return best_fit

    def _unify_layout_groups(
        self,
        prepared: List[Dict[str, Any]],
        clean_rgb: np.ndarray,
        full_bubble_mask: np.ndarray,
        base_body: int,
        min_body: int,
    ) -> None:
        """Unify font size, spacing, and top baseline for multi-region unboxed paragraphs.

        Handles both explicit `layout_group` tags and automatically clustered unboxed
        monologue/narration blocks (e.g. evenly spaced vertical narration strips on white
        or dark backgrounds).
        """
        H, W = clean_rgb.shape[:2]
        gray_full = cv2.cvtColor(clean_rgb, cv2.COLOR_RGB2GRAY)

        explicit_groups: Dict[str, List[int]] = {}
        auto_candidates: List[int] = []

        for idx, item in enumerate(prepared):
            if item["plan"] is None:
                continue
            reg = item["reg"]
            lg = reg.get("layout_group")
            if isinstance(lg, str) and lg.strip().lower() in ("none", "off", "false"):
                continue
            if lg is not None and str(lg).strip():
                explicit_groups.setdefault(str(lg).strip(), []).append(idx)
                continue
            # Auto-group unboxed, non-rotated vertical narration/dark_panel regions without manual scale
            if (
                not item["geom"].get("enclosed", False)
                and item["direction"] == "v"
                and item["style"] in ("narration", "dark_panel")
                and not item["has_manual_scale"]
                and reg.get("font_size") is None
                and abs(float(reg.get("angle", 0.0) or 0.0)) < 0.5
            ):
                auto_candidates.append(idx)

        # Connected-component clustering for auto-candidates
        groups: List[Tuple[str, List[int]]] = [
            (gname, idxs) for gname, idxs in explicit_groups.items() if len(idxs) >= 2
        ]
        if len(auto_candidates) >= 2:
            parent = {i: i for i in auto_candidates}

            def find(x: int) -> int:
                while parent[x] != x:
                    parent[x] = parent[parent[x]]
                    x = parent[x]
                return x

            def union(a: int, b: int) -> None:
                ra, rb = find(a), find(b)
                if ra != rb:
                    parent[rb] = ra

            meta_cache: Dict[int, Tuple[List[int], float, float, Optional[int]]] = {}
            for i in auto_candidates:
                bb = prepared[i]["bbox"]
                x1, y1, x2, y2 = [max(0, int(v)) for v in bb]
                x2, y2 = min(W, x2), min(H, y2)
                med = float(np.median(gray_full[y1:y2, x1:x2])) if (x2 > x1 and y2 > y1) else 255.0
                fs_est = float(prepared[i]["orig_font_px"] or prepared[i]["plan"]["font_size"] or base_body)
                pid = prepared[i]["reg"].get("panel_id")
                meta_cache[i] = (bb, med, fs_est, pid)

            for a_pos in range(len(auto_candidates)):
                ia = auto_candidates[a_pos]
                bba, meda, fsa, pida = meta_cache[ia]
                for b_pos in range(a_pos + 1, len(auto_candidates)):
                    ib = auto_candidates[b_pos]
                    bbb, medb, fsb, pidb = meta_cache[ib]
                    if (meda < 140.0) != (medb < 140.0):
                        continue
                    avg_fs = 0.5 * (fsa + fsb)
                    # Top-aligned unboxed vertical monologue strips
                    if abs(bba[1] - bbb[1]) > max(18.0, avg_fs * 0.78):
                        continue
                    # Horizontal separation between boxes
                    if bba[2] <= bbb[0]:
                        gx = bbb[0] - bba[2]
                        mid_x1, mid_x2 = bba[2], bbb[0]
                    elif bbb[2] <= bba[0]:
                        gx = bba[0] - bbb[2]
                        mid_x1, mid_x2 = bbb[2], bba[0]
                    else:
                        gx = 0
                        mid_x1, mid_x2 = 0, 0
                    if gx > max(135.0, avg_fs * 4.2):
                        continue
                    # Do not group across a real panel frame line or dark-panel white gutter
                    if mid_x2 - mid_x1 >= 4:
                        my1 = max(0, min(bba[1], bbb[1]))
                        my2 = min(H, max(bba[3], bbb[3]))
                        if my2 > my1 + 10:
                            band = gray_full[my1:my2, mid_x1:mid_x2]
                            if meda >= 140.0 and float(np.max(np.mean(band < 65, axis=0))) > 0.75:
                                continue
                            if meda < 140.0 and float(np.max(np.mean(band > 215, axis=0))) > 0.75:
                                continue
                    union(ia, ib)

            clusters: Dict[int, List[int]] = {}
            for i in auto_candidates:
                clusters.setdefault(find(i), []).append(i)
            for c_idx, idxs in enumerate(clusters.values(), 1):
                if len(idxs) >= 2:
                    groups.append((f"auto_v_{c_idx}", idxs))

        all_bboxes = [it["bbox"] for it in prepared]
        for gname, idxs in groups:
            members = [prepared[i] for i in idxs]
            dirs = {m["direction"] for m in members}
            if len(dirs) != 1:
                continue
            gdir = next(iter(dirs))
            if gdir != "v":
                # Horizontal group: simply unify font size across members
                valid_fs = [m["plan"]["font_size"] for m in members if m["plan"]]
                if not valid_fs:
                    continue
                target_fs = min(valid_fs)
                for m in members:
                    p_new = self._find_best_font_size(
                        m["norm_text"], m["tokens"], m["penalties"],
                        m["layout_geom"], m["direction"], m["style"], H,
                        max(10, target_fs), max(10, target_fs), align_snap=False,
                    )
                    if p_new is not None:
                        m["plan"] = p_new
                        m["layout_group"] = gname
                continue

            member_set = set(idxs)
            non_group_bbs = [b for j, b in enumerate(all_bboxes) if j not in member_set]
            ys1 = [m["bbox"][1] for m in members]
            ys2 = [m["bbox"][3] for m in members]
            plan_fs = [m["plan"]["font_size"] for m in members if m["plan"]]
            if not plan_fs:
                continue
            med_fs = float(np.median(plan_fs))
            orig_sizes = [m["orig_font_px"] for m in members if m.get("orig_font_px")]
            ref_fs = float(np.median(orig_sizes)) if orig_sizes else med_fs

            g_align_pref = next(
                (str(m["reg"].get("group_align")).lower() for m in members if m["reg"].get("group_align")),
                "auto",
            )
            align_tops = (g_align_pref == "top") or (
                g_align_pref == "auto" and (max(ys1) - min(ys1)) <= max(24.0, ref_fs * 1.15)
            )
            group_y1 = int(round(float(np.median(ys1))))
            group_y2 = int(max(ys2))

            # Build harmonized vertical geometries for unboxed members so short boxes can match group height
            member_geoms: List[Dict[str, Any]] = []
            for m in members:
                if m["geom"].get("enclosed", False) or abs(float(m["reg"].get("angle", 0.0) or 0.0)) >= 0.5:
                    member_geoms.append(m["layout_geom"])
                    continue
                bx1, by1, bx2, by2 = [int(v) for v in m["bbox"]]
                ny1 = group_y1 if align_tops else by1
                ny2 = max(by2, group_y2) if align_tops else by2
                # Clamp downward expansion against non-group regions & panel frame borders
                if ny2 > by2:
                    for ob in non_group_bbs:
                        ox1, oy1, ox2, oy2 = ob
                        if min(bx2, ox2) - max(bx1, ox1) > -6 and oy1 >= by2:
                            ny2 = min(ny2, max(by2, oy1 - 6))
                    reg_med = float(np.median(gray_full[max(0, by1):min(H, by2), max(0, bx1):min(W, bx2)])) if (by2 > by1 and bx2 > bx1) else 255.0
                    if reg_med > 130.0:
                        for y_scan in range(by2, min(H, ny2)):
                            if float(np.mean(gray_full[y_scan, max(0, bx1):min(W, bx2)] < 65)) > 0.50:
                                ny2 = max(by2, y_scan - 4)
                                break
                    else:
                        # On dark background, stop before a bright white gutter/panel border
                        for y_scan in range(by2, min(H, ny2)):
                            if float(np.mean(gray_full[y_scan, max(0, bx1):min(W, bx2)] > 220)) > 0.55:
                                ny2 = max(by2, y_scan - 4)
                                break
                # Allow gentle horizontal breathing only up to midpoint between adjacent group members
                hx1, hx2 = bx1, bx2
                max_pad_x = max(2, int(round(ref_fs * 0.25)))
                pad_l, pad_r = max_pad_x, max_pad_x
                for j, ob in enumerate(all_bboxes):
                    if ob is m["bbox"]:
                        continue
                    ox1, oy1, ox2, oy2 = ob
                    if min(ny2, oy2) - max(ny1, oy1) > -6:
                        if ox2 <= bx1:
                            pad_l = min(pad_l, max(0, (bx1 - ox2) // 2 - 2))
                        elif ox1 >= bx2:
                            pad_r = min(pad_r, max(0, (ox1 - bx2) // 2 - 2))
                sym_x = min(pad_l, pad_r)
                hx1 = max(0, hx1 - sym_x)
                hx2 = min(W, hx2 + sym_x)
                ny1 = max(0, ny1)
                ny2 = min(H, max(ny1 + 10, ny2))
                gbw, gbh = max(1, hx2 - hx1), max(1, ny2 - ny1)
                safe_box = np.ones((gbh, gbw), dtype=np.uint8)
                g_new = dict(m["geom"])
                g_new.update({
                    "bx1": hx1,
                    "by1": ny1,
                    "bw": gbw,
                    "bh": gbh,
                    "safe": safe_box,
                    "safe_rect": (0, 0, gbw, gbh),
                    "opt_cx": 0.5 * (bx1 + bx2) - hx1,
                    "opt_cy": 0.5 * gbh,
                    "safe_area": float(gbw * gbh),
                })
                member_geoms.append(g_new)

            # Find largest single font_size that cleanly fits EVERY member in the group
            cand_hi = max(min_body, min(int(round(max(base_body * 1.28, ref_fs * 1.10))), max(plan_fs) + 2))
            cand_lo = max(10, min(min_body, min(plan_fs)))
            chosen_fs = None
            chosen_plans: Optional[List[Dict[str, Any]]] = None
            for sz in range(cand_hi, cand_lo - 1, -1):
                ok_plans = []
                ok = True
                for m, g_m in zip(members, member_geoms):
                    p_try = plan_vertical_layout(m["tokens"], m["penalties"], g_m, sz)
                    if p_try is None:
                        ok = False
                        break
                    ok_plans.append(p_try)
                if ok:
                    chosen_fs = sz
                    chosen_plans = ok_plans
                    break

            if chosen_plans is None:
                # Fallback with tighter spacing if needed
                for sz in range(cand_hi, 9, -1):
                    ok_plans = []
                    ok = True
                    for m, g_m in zip(members, member_geoms):
                        p_try = plan_vertical_layout(
                            m["tokens"], m["penalties"], g_m, sz, col_gap_ratio=0.18, char_gap_ratio=0.03
                        )
                        if p_try is None:
                            ok = False
                            break
                        ok_plans.append(p_try)
                    if ok:
                        chosen_fs = sz
                        chosen_plans = ok_plans
                        break

            if chosen_plans is not None and chosen_fs is not None:
                for m, g_m, p_m in zip(members, member_geoms, chosen_plans):
                    if align_tops and not m["geom"].get("enclosed", False):
                        # Lock exact top edge of every column to shared group_y1 (y0 = 0.0 inside g_m)
                        p_m["col_ys"] = [0.0] * len(p_m["cols"])
                        p_m["align_spread"] = 0.0
                        p_m["align_l1"] = 0.0
                        m["geom"] = g_m
                        m["layout_geom"] = g_m
                        m["group_layout_bbox"] = [
                            int(g_m["bx1"]),
                            int(g_m["by1"]),
                            int(g_m["bx1"] + g_m["bw"]),
                            int(g_m["by1"] + g_m["bh"]),
                        ]
                        m["group_aligned_top"] = True
                    m["plan"] = p_m
                    m["layout_group"] = gname

    def _render_single_item(
        self,
        item: Dict[str, Any],
        clean_rgb: np.ndarray,
        W: int,
        H: int,
    ) -> Optional[Dict[str, Any]]:
        """Render a single planned region into an isolated RGBA patch + exact render_bbox."""
        reg = item["reg"]
        plan = item["plan"]
        geom = item["geom"]
        layout_geom = item["layout_geom"]
        style = item["style"]
        angle = item["angle"]
        if plan is None:
            return None

        S = self.render_scale
        fg, stroke_col, stroke_ratio = detect_ink_and_stroke(
            clean_rgb,
            geom,
            style,
            item["has_bubble"],
            stroke_override=str(reg.get("stroke", "auto")).lower(),
            ink_override=str(reg.get("ink_color", "auto")).lower(),
        )
        fs = int(plan["font_size"])
        stroke_px = max(1, int(round(fs * stroke_ratio * S))) if stroke_col else 0

        off_xy = reg.get("offset_xy") or [0, 0]
        dx_nudge = int(round(float(off_xy[0]))) if len(off_xy) >= 2 else 0
        dy_nudge = int(round(float(off_xy[1]))) if len(off_xy) >= 2 else 0

        is_rotated = abs(angle) >= 0.5
        pad_c = max(14, int(fs * 0.9))
        if is_rotated:
            rw_l, rh_l = layout_geom["bw"], layout_geom["bh"]
            cw, ch = rw_l + 2 * pad_c, rh_l + 2 * pad_c
            ox = pad_c * S
            oy = pad_c * S
            cx1 = cy1 = 0
        else:
            bx1, by1, bw, bh = geom["bx1"] + dx_nudge, geom["by1"] + dy_nudge, geom["bw"], geom["bh"]
            cx1 = max(0, bx1 - pad_c)
            cy1 = max(0, by1 - pad_c)
            cx2 = min(W, bx1 + bw + pad_c)
            cy2 = min(H, by1 + bh + pad_c)
            cw, ch = max(1, cx2 - cx1), max(1, cy2 - cy1)
            ox = (bx1 - cx1) * S
            oy = (by1 - cy1) * S

        surf = Image.new("RGBA", (cw * S, ch * S), (0, 0, 0, 0))
        draw = ImageDraw.Draw(surf)

        if plan["direction"] == "h":
            lines_str = plan["lines"]
            for row_text, ry in zip(plan["lines"], plan["row_ys"]):
                px = ox + plan["center_x"] * S
                py = oy + ry * S
                self._draw_horizontal_line_with_fallback(
                    draw, (px, py), row_text, style, fs * S, fg, stroke_col, stroke_px
                )
        else:
            cols = plan["cols"]
            lines_str = ["".join(t.text for t in c if t.kind != "space") for c in cols]
            cell_s = plan["cell"] * S
            step_s = plan["char_step"] * S

            for col_tokens, col_x, col_y0 in zip(cols, plan["col_xs"], plan["col_ys"]):
                px_c = ox + col_x * S
                cur_y = oy + col_y0 * S

                ellip_dots: List[Tuple[float, float, float]] = []
                dash_bars: List[Tuple[float, float, float, float]] = []

                for tok in col_tokens:
                    if tok.kind == "space":
                        cur_y += tok.cells * step_s
                        continue
                    tok_h = tok.cells * step_s - (step_s - cell_s)
                    py_c = cur_y + tok_h / 2.0

                    if tok.kind == "ellipsis":
                        dot_r = max(1.6, fs * S * 0.064)
                        dot_sp = step_s / 3.0
                        for di in (-1, 0, 1):
                            ellip_dots.append((px_c, py_c + di * dot_sp, dot_r))

                    elif tok.kind == "dash":
                        bar_w = max(2.0, fs * S * 0.095)
                        half_h = step_s * 0.52
                        dash_bars.append((px_c, py_c, bar_w, half_h))

                    elif tok.kind == "tcy":
                        if tok.text in TCY_PAIRS:
                            c1, c2 = tok.text[0], tok.text[1]
                            tcy_fs = max(10, int(round(fs * S * 0.88)))
                            f1 = self.get_glyph_font(style, tcy_fs, c1)
                            f2 = self.get_glyph_font(style, tcy_fs, c2)
                            half_sep = cell_s * 0.215
                            p1 = (px_c - half_sep, py_c)
                            p2 = (px_c + half_sep, py_c)
                            if stroke_col and stroke_px > 0:
                                rings = [stroke_px] if stroke_px <= 3 else [max(1, stroke_px // 2), stroke_px]
                                for r in rings:
                                    steps = max(12, int(2 * math.pi * r))
                                    for k in range(steps):
                                        ang = 2.0 * math.pi * k / steps
                                        dx_r, dy_r = r * math.cos(ang), r * math.sin(ang)
                                        draw.text((p1[0] + dx_r, p1[1] + dy_r), c1, font=f1, fill=(*stroke_col, 255), anchor="mm")
                                        draw.text((p2[0] + dx_r, p2[1] + dy_r), c2, font=f2, fill=(*stroke_col, 255), anchor="mm")
                            draw.text(p1, c1, font=f1, fill=(*fg, 255), anchor="mm")
                            draw.text(p2, c2, font=f2, fill=(*fg, 255), anchor="mm")
                        else:
                            tcy_fs = max(10, int(round(fs * S * (0.76 if len(tok.text) == 2 else 0.65))))
                            tcy_font = self.get_glyph_font(style, tcy_fs, tok.text)
                            self._draw_text_with_concentric_stroke(
                                draw, (px_c, py_c), tok.text, tcy_font, fg, stroke_col, stroke_px, anchor="mm"
                            )

                    elif tok.kind == "latin_rot":
                        l_fs = max(10, int(round(fs * S * 0.85)))
                        l_font = self.get_glyph_font(style, l_fs, tok.text)
                        bb = l_font.getbbox(tok.text)
                        tw = max(4, bb[2] - bb[0] + stroke_px * 4 + 8)
                        th = max(4, bb[3] - bb[1] + stroke_px * 4 + 8)
                        tmp = Image.new("RGBA", (int(tw), int(th)), (0, 0, 0, 0))
                        td = ImageDraw.Draw(tmp)
                        self._draw_text_with_concentric_stroke(
                            td, (tw / 2, th / 2), tok.text, l_font, fg, stroke_col, stroke_px, anchor="mm"
                        )
                        rot = tmp.rotate(-90, expand=True, resample=Image.Resampling.BICUBIC)
                        surf.alpha_composite(rot, (int(round(px_c - rot.width / 2)), int(round(py_c - rot.height / 2))))

                    elif tok.text in UPPER_RIGHT_PUNCT:
                        g_font = self.get_glyph_font(style, fs * S, tok.text)
                        self._draw_text_with_concentric_stroke(
                            draw,
                            (px_c + cell_s * 0.22, py_c - cell_s * 0.22),
                            tok.text,
                            g_font,
                            fg,
                            stroke_col,
                            stroke_px,
                            anchor="mm",
                        )

                    elif tok.text in ROTATE_90_PUNCT:
                        vform = VERTICAL_FORMS.get(tok.text)
                        if vform and tok.text != "～":
                            g_font = self.get_glyph_font(style, fs * S, vform)
                            self._draw_text_with_concentric_stroke(
                                draw, (px_c, py_c), vform, g_font, fg, stroke_col, stroke_px, anchor="mm"
                            )
                        else:
                            side = int(round(cell_s * 1.4))
                            tmp = Image.new("RGBA", (side, side), (0, 0, 0, 0))
                            td = ImageDraw.Draw(tmp)
                            g_font = self.get_glyph_font(style, fs * S, tok.text)
                            self._draw_text_with_concentric_stroke(
                                td, (side / 2, side / 2), tok.text, g_font, fg, stroke_col, stroke_px, anchor="mm"
                            )
                            rot = tmp.rotate(-90, expand=True, resample=Image.Resampling.BICUBIC)
                            surf.alpha_composite(rot, (int(round(px_c - rot.width / 2)), int(round(py_c - rot.height / 2))))
                    else:
                        g_font = self.get_glyph_font(style, fs * S, tok.text)
                        self._draw_text_with_concentric_stroke(
                            draw, (px_c, py_c), tok.text, g_font, fg, stroke_col, stroke_px, anchor="mm"
                        )

                    cur_y += tok.cells * step_s

                if dash_bars:
                    if stroke_col and stroke_px > 0:
                        for dx_c, dy_c, bw_c, hh_c in dash_bars:
                            draw.rectangle(
                                (dx_c - bw_c / 2 - stroke_px, dy_c - hh_c - stroke_px,
                                 dx_c + bw_c / 2 + stroke_px, dy_c + hh_c + stroke_px),
                                fill=(*stroke_col, 255),
                            )
                    for dx_c, dy_c, bw_c, hh_c in dash_bars:
                        draw.rectangle(
                            (dx_c - bw_c / 2, dy_c - hh_c, dx_c + bw_c / 2, dy_c + hh_c),
                            fill=(*fg, 255),
                        )

                if ellip_dots:
                    if stroke_col and stroke_px > 0:
                        for ex, ey, dr in ellip_dots:
                            e_st = min(stroke_px, max(1, int(round(dr * 0.85))))
                            rr = dr + e_st
                            draw.ellipse((ex - rr, ey - rr, ex + rr, ey + rr), fill=(*stroke_col, 255))
                    for ex, ey, dr in ellip_dots:
                        draw.ellipse((ex - dr, ey - dr, ex + dr, ey + dr), fill=(*fg, 255))

        surface: Optional[Image.Image] = None
        dst_x = 0
        dst_y = 0
        alpha_np = np.zeros((0, 0), dtype=np.uint8)
        if is_rotated:
            rot_surf = surf.rotate(-angle, expand=True, resample=Image.Resampling.BICUBIC)
            dw = max(1, int(round(rot_surf.width / S)))
            dh = max(1, int(round(rot_surf.height / S)))
            down = rot_surf.resize((dw, dh), Image.Resampling.LANCZOS)
            page_cx = geom["bx1"] + geom["bw"] / 2.0 + dx_nudge
            page_cy = geom["by1"] + geom["bh"] / 2.0 + dy_nudge
            paste_x = int(round(page_cx - dw / 2.0))
            paste_y = int(round(page_cy - dh / 2.0))
            src_x1 = max(0, -paste_x)
            src_y1 = max(0, -paste_y)
            src_x2 = min(dw, W - paste_x)
            src_y2 = min(dh, H - paste_y)
            if src_x2 > src_x1 and src_y2 > src_y1:
                sub = down.crop((src_x1, src_y1, src_x2, src_y2))
                dst_x = max(0, paste_x)
                dst_y = max(0, paste_y)
                surface = sub
                alpha_np = np.array(sub.getchannel("A"))
                ay, ax = np.nonzero(alpha_np > 20)
                render_bbox = (
                    [int(dst_x + ax.min()), int(dst_y + ay.min()), int(dst_x + ax.max() + 1), int(dst_y + ay.max() + 1)]
                    if ax.size > 0
                    else [int(v) for v in item["bbox"]]
                )
            else:
                render_bbox = [int(v) for v in item["bbox"]]
        else:
            down = surf.resize((cw, ch), Image.Resampling.LANCZOS)
            surface = down
            dst_x, dst_y = cx1, cy1
            alpha_np = np.array(down.getchannel("A"))
            ay, ax = np.nonzero(alpha_np > 20)
            render_bbox = (
                [int(cx1 + ax.min()), int(cy1 + ay.min()), int(cx1 + ax.max() + 1), int(cy1 + ay.max() + 1)]
                if ax.size > 0
                else [int(v) for v in item["bbox"]]
            )

        rmeta: Dict[str, Any] = {
            "font_size": fs,
            "direction": plan["direction"],
            "lines": lines_str,
            "vertical_punct_shaped": True,
            "fg_color": list(fg),
            "has_stroke": stroke_col is not None,
            "align_spread_px": round(float(plan.get("align_spread", 0.0)), 2),
            "render_bbox": render_bbox,
        }
        if is_rotated:
            rmeta["angle"] = round(angle, 1)
        if item.get("layout_group"):
            rmeta["layout_group"] = item["layout_group"]
        if item.get("group_layout_bbox"):
            rmeta["layout_bbox"] = item["group_layout_bbox"]
        if item.get("group_aligned_top"):
            rmeta["group_aligned_top"] = True
        if geom.get("carved_obstacle"):
            rmeta["carved_obstacle"] = True

        return {
            "item": item,
            "surface": surface,
            "dst_x": dst_x,
            "dst_y": dst_y,
            "alpha": alpha_np,
            "render_bbox": render_bbox,
            "rmeta": rmeta,
        }

    @staticmethod
    def _slice_rec_alpha(rec: Dict[str, Any], ox1: int, oy1: int, ox2: int, oy2: int) -> np.ndarray:
        oh, ow = max(0, oy2 - oy1), max(0, ox2 - ox1)
        out = np.zeros((oh, ow), dtype=bool)
        alpha = rec.get("alpha")
        if alpha is None or alpha.size == 0 or oh == 0 or ow == 0:
            return out
        dx, dy = int(rec["dst_x"]), int(rec["dst_y"])
        ah, aw = alpha.shape[:2]
        sx1, sy1 = max(ox1, dx), max(oy1, dy)
        sx2, sy2 = min(ox2, dx + aw), min(oy2, dy + ah)
        if sx2 > sx1 and sy2 > sy1:
            out[sy1 - oy1 : sy2 - oy1, sx1 - ox1 : sx2 - ox1] = alpha[sy1 - dy : sy2 - dy, sx1 - dx : sx2 - dx] > 45
        return out

    @classmethod
    def _detect_rendered_overlaps(cls, rendered: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Detect pairwise text overlaps matching `qa_engine.py`'s `text_overlap` criterion."""
        overlaps: List[Dict[str, Any]] = []
        for i in range(len(rendered)):
            bi = rendered[i]["render_bbox"]
            ix1, iy1, ix2, iy2 = bi[0] + 1, bi[1] + 1, bi[2] - 1, bi[3] - 1
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            area_i = float((ix2 - ix1) * (iy2 - iy1))
            for j in range(i + 1, len(rendered)):
                bj = rendered[j]["render_bbox"]
                jx1, jy1, jx2, jy2 = bj[0] + 1, bj[1] + 1, bj[2] - 1, bj[3] - 1
                if jx2 <= jx1 or jy2 <= jy1:
                    continue
                ox1, oy1 = max(ix1, jx1), max(iy1, jy1)
                ox2, oy2 = min(ix2, jx2), min(iy2, jy2)
                if ox2 <= ox1 or oy2 <= oy1:
                    continue
                ov_area = float((ox2 - ox1) * (oy2 - oy1))
                min_area = max(1.0, min(area_i, float((jx2 - jx1) * (jy2 - jy1))))
                if ov_area < 24.0 or (ov_area / min_area) < 0.03:
                    continue
                ai = cls._slice_rec_alpha(rendered[i], ox1, oy1, ox2, oy2)
                aj = cls._slice_rec_alpha(rendered[j], ox1, oy1, ox2, oy2)
                union_px = int(np.sum(ai | aj))
                if union_px < 16:
                    continue
                both_px = int(np.sum(ai & aj))
                overlaps.append({
                    "idx_a": i,
                    "idx_b": j,
                    "id_a": int(rendered[i]["item"]["reg"]["id"]),
                    "id_b": int(rendered[j]["item"]["reg"]["id"]),
                    "overlap_box": [int(ox1), int(oy1), int(ox2), int(oy2)],
                    "overlap_area": int(ov_area),
                    "overlap_ratio": round(ov_area / min_area, 4),
                    "union_alpha_px": union_px,
                    "both_alpha_px": both_px,
                })
        return overlaps

    @staticmethod
    def _overlap_shrink_priority(rec: Dict[str, Any]) -> float:
        item = rec["item"]
        reg = item["reg"]
        score = float(rec["rmeta"].get("font_size", 0)) * 0.1
        if reg.get("bbox_override") is not None:
            score += 100.0
        if reg.get("custom", False):
            score += 50.0
        oxy = reg.get("offset_xy") or [0, 0]
        if len(oxy) >= 2 and (abs(float(oxy[0])) > 0.5 or abs(float(oxy[1])) > 0.5):
            score += 20.0
        if not item.get("has_bubble", True):
            score += 10.0
        return score

    def _shrink_rec_away_from(
        self,
        rec: Dict[str, Any],
        blocker_rb: List[int],
        clean_rgb: np.ndarray,
        full_bubble_mask: np.ndarray,
        split_masks: Dict[int, np.ndarray],
        all_bboxes: List[List[int]],
        W: int,
        H: int,
        min_body: int,
        gap: int = 4,
    ) -> Optional[Dict[str, Any]]:
        """Attempt to clip victim's box/mask away from `blocker_rb` and re-layout so overlap vanishes."""
        item = rec["item"]
        reg = item["reg"]
        cur_bb = [int(v) for v in item["bbox"]]
        v_rb = rec["render_bbox"]
        ox1, oy1, ox2, oy2 = [int(v) for v in blocker_rb]

        ix1, iy1 = max(v_rb[0], ox1), max(v_rb[1], oy1)
        ix2, iy2 = min(v_rb[2], ox2), min(v_rb[3], oy2)
        ov_w = max(0, ix2 - ix1)
        ov_h = max(0, iy2 - iy1)
        vcx, vcy = 0.5 * (v_rb[0] + v_rb[2]), 0.5 * (v_rb[1] + v_rb[3])
        ocx, ocy = 0.5 * (ox1 + ox2), 0.5 * (oy1 + oy2)

        new_bb = list(cur_bb)
        axis = "y" if ov_h <= ov_w else "x"
        if axis == "y":
            if vcy >= ocy:
                new_bb[1] = max(cur_bb[1], oy2 + gap)
            else:
                new_bb[3] = min(cur_bb[3], oy1 - gap)
        else:
            if vcx >= ocx:
                new_bb[0] = max(cur_bb[0], ox2 + gap)
            else:
                new_bb[2] = min(cur_bb[2], ox1 - gap)

        if (new_bb[2] - new_bb[0]) < 12 or (new_bb[3] - new_bb[1]) < 12:
            return None

        r_idx = int(item.get("r_idx", -1))
        other_bbs = [b for j, b in enumerate(all_bboxes) if j != r_idx]
        use_bbox_only = bool(item.get("use_bbox_only", False)) or (not item["has_bubble"])
        clipped_mask: Optional[np.ndarray] = None
        if item["has_bubble"] and not use_bbox_only:
            base_m = split_masks.get(r_idx)
            if base_m is None:
                base_m, _ = extract_bubble_interior_mask(full_bubble_mask, cur_bb, True)
            clipped_mask = base_m.copy()
            clipped_mask[max(0, oy1 - gap) : min(H, oy2 + gap), max(0, ox1 - gap) : min(W, ox2 + gap)] = 0
            if axis == "y":
                if vcy >= ocy:
                    clipped_mask[: max(0, new_bb[1]), :] = 0
                else:
                    clipped_mask[min(H, new_bb[3]) :, :] = 0
            else:
                if vcx >= ocx:
                    clipped_mask[:, : max(0, new_bb[0])] = 0
                else:
                    clipped_mask[:, min(W, new_bb[2]) :] = 0
            if int(np.count_nonzero(clipped_mask > 127)) < 100:
                clipped_mask = None
                use_bbox_only = True

        new_geom = compute_bubble_geometry(
            full_bubble_mask,
            new_bb,
            item["has_bubble"],
            item["direction"],
            custom_mask=clipped_mask,
            clean_rgb=clean_rgb,
            other_bboxes=other_bbs,
            use_bbox_only=use_bbox_only,
        )
        if new_geom.get("safe_area", 0.0) < 60.0 and not use_bbox_only:
            use_bbox_only = True
            new_geom = compute_bubble_geometry(
                full_bubble_mask,
                new_bb,
                item["has_bubble"],
                item["direction"],
                custom_mask=None,
                clean_rgb=clean_rgb,
                other_bboxes=other_bbs,
                use_bbox_only=True,
            )

        new_layout_geom = _build_rotated_geometry(new_geom, item["angle"]) if abs(item["angle"]) >= 0.5 else new_geom
        cur_fs = int(item["plan"]["font_size"])
        min_try = max(9, min(min_body, cur_fs))

        new_reg = dict(reg)
        oxy = list(reg.get("offset_xy") or [0, 0])
        if len(oxy) >= 2:
            if axis == "y":
                oxy[1] = 0
            else:
                oxy[0] = 0
            new_reg["offset_xy"] = oxy

        for scale_step in (1.0, 0.90, 0.80):
            hi_try = max(min_try, int(round(cur_fs * scale_step)))
            p_new = self._find_best_font_size(
                item["norm_text"],
                item["tokens"],
                item["penalties"],
                new_layout_geom,
                item["direction"],
                item["style"],
                H,
                min_try,
                hi_try,
                align_snap=False,
            )
            if p_new is None:
                continue
            cand_item = dict(item)
            cand_item["reg"] = new_reg
            cand_item["bbox"] = new_bb
            cand_item["use_bbox_only"] = use_bbox_only
            cand_item["geom"] = new_geom
            cand_item["layout_geom"] = new_layout_geom
            cand_item["plan"] = p_new
            cand_item.pop("group_layout_bbox", None)
            cand_item.pop("group_aligned_top", None)
            cand_rec = self._render_single_item(cand_item, clean_rgb, W, H)
            if cand_rec is None:
                continue
            cand_rb = cand_rec["render_bbox"]
            ov_x = max(0, min(cand_rb[2] - 1, ox2 - 1) - max(cand_rb[0] + 1, ox1 + 1))
            ov_y = max(0, min(cand_rb[3] - 1, oy2 - 1) - max(cand_rb[1] + 1, oy1 + 1))
            if ov_x * ov_y < 24:
                return cand_rec
        return None

    def render_page(
        self,
        clean_rgb: np.ndarray,
        full_bubble_mask: np.ndarray,
        regions: List[Dict[str, Any]],
        on_overlap: str = "shrink",
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        H, W = clean_rgb.shape[:2]
        base_body = max(14, int(round(H * 0.0215)))
        min_body = max(11, int(round(H * 0.0145)))
        max_dlg = max(base_body + 6, int(round(H * 0.032)))
        max_shout = max(base_body + 16, int(round(H * 0.068)))
        max_giant = max(max_shout, int(round(H * 0.145)))

        prepared = []
        dlg_raw_sizes = []

        # PRE-PASS: Rectangle-Distance Voronoi split for conjoined double/multi-lobe bubbles
        split_masks = split_conjoined_bubble_masks(full_bubble_mask, regions)

        # PASS 1: Independent contour-optimal sizing per region (original-size & rotation aware)
        all_bboxes = [r.get("bbox_override") or r["bbox"] for r in regions]
        for r_idx, reg in enumerate(regions):
            norm_text = normalize_chinese_text(reg["translation"])
            direction = reg.get("direction", "v")
            style = reg.get("style", "dialogue")
            has_bubble = bool(reg.get("has_bubble", True))
            use_bbox_only = bool(reg.get("use_bbox_only", False)) or (
                reg.get("bbox_override") is not None and not has_bubble
            )
            bbox = reg.get("bbox_override") or reg["bbox"]
            angle = float(reg.get("angle", 0.0) or 0.0)
            latin_mode = str(reg.get("latin_mode", "auto") or "auto").lower()
            font_scale = float(reg.get("font_scale", 1.0))
            font_scale = max(0.45, min(2.60, font_scale))
            has_manual_scale = abs(font_scale - 1.0) > 1e-3
            explicit_fs = reg.get("font_size")
            explicit_fs_int = max(10, int(round(float(explicit_fs)))) if explicit_fs is not None else None
            orig_font_px = reg.get("orig_font_px")
            if orig_font_px is not None:
                try:
                    orig_font_px = float(orig_font_px)
                    if orig_font_px <= 0:
                        orig_font_px = None
                except Exception:
                    orig_font_px = None

            other_bbs = [b for j, b in enumerate(all_bboxes) if j != r_idx]
            geom = compute_bubble_geometry(
                full_bubble_mask,
                bbox,
                has_bubble,
                direction,
                custom_mask=split_masks.get(r_idx),
                clean_rgb=clean_rgb,
                other_bboxes=other_bbs,
                use_bbox_only=use_bbox_only,
            )
            layout_geom = _build_rotated_geometry(geom, angle) if abs(angle) >= 0.5 else geom

            tokens, break_hints = tokenize_vertical(norm_text, latin_mode=latin_mode) if direction == "v" else ([], {})
            penalties = get_token_break_penalties(tokens, break_hints) if direction == "v" else []

            n_vis = max(1, len(norm_text.replace("\n", "").replace("|", "")))
            is_large_orig = (orig_font_px is not None) and (orig_font_px >= base_body * 1.55)
            is_giant_orig = (orig_font_px is not None) and (orig_font_px >= base_body * 1.90)

            if style in ("shout", "title"):
                hi_cap = max_shout
            elif style == "narration":
                hi_cap = int(round(base_body * 1.18))
            elif style == "cute":
                hi_cap = max_shout if is_large_orig else max_dlg
            else:
                if n_vis <= 4:
                    if orig_font_px is not None and orig_font_px > base_body * 1.18:
                        hi_cap = min(max_dlg, int(round(orig_font_px * 0.92)))
                    else:
                        hi_cap = int(round(base_body * 1.22))
                else:
                    hi_cap = max_dlg

            # Lift upper bound for genuinely large/dramatic original lettering (quads include ~10-15% pad/furigana)
            if is_large_orig and orig_font_px is not None:
                orig_cap_ratio = 0.94 if is_giant_orig else 0.90
                hi_cap = max(hi_cap, min(max_giant, int(round(orig_font_px * orig_cap_ratio))))
            elif (
                orig_font_px is not None
                and style == "dialogue"
                and orig_font_px <= base_body * 1.45
                and n_vis <= 5
            ):
                # Keep short normal bubbles (e.g. 2-3 chars) from ballooning above sibling bubbles
                hi_cap = min(hi_cap, max(base_body, int(round(orig_font_px * 1.05))))

            region_min = min_body
            if not layout_geom.get("enclosed", has_bubble):
                minor_ax = min(layout_geom["bw"], layout_geom["bh"])
                if style in ("dark_panel", "shout", "title") and n_vis <= 8 and minor_ax >= base_body * 2.0:
                    hi_cap = min(max_giant, max(hi_cap, int(round(minor_ax * 0.80))))
                elif is_large_orig and orig_font_px is not None:
                    hi_cap = min(max_giant, max(base_body, int(round(min(minor_ax * 0.92, orig_font_px * 1.12)))))
                elif n_vis <= 4:
                    hi_cap = min(hi_cap, max(11, int(round(minor_ax * 0.90))))
                else:
                    hi_cap = min(hi_cap, max(12, int(round(minor_ax * 0.85))))
                region_min = max(10, min(min_body, hi_cap))

            if explicit_fs_int is not None:
                plan = self._find_best_font_size(
                    norm_text, tokens, penalties, layout_geom, direction, style, H,
                    max(10, min(explicit_fs_int, region_min)), explicit_fs_int,
                    align_snap=False,
                )
            else:
                plan = self._find_best_font_size(
                    norm_text, tokens, penalties, layout_geom, direction, style, H,
                    region_min, max(region_min, hi_cap),
                    align_snap=False,
                )
                plan_fill = (
                    (float(plan["block_w"]) * float(plan["block_h"])) / max(1.0, float(layout_geom["safe_area"]))
                    if plan is not None
                    else 0.0
                )
                if (
                    plan is not None
                    and not has_manual_scale
                    and style == "dialogue"
                    and plan["font_size"] > base_body
                    and not is_large_orig
                    and plan_fill >= 0.42
                ):
                    target_sz = max(base_body, int(round(plan["font_size"] * 0.90)))
                    p2 = self._find_best_font_size(
                        norm_text, tokens, penalties, layout_geom, direction, style, H,
                        min_body, target_sz, align_snap=True,
                    )
                    if p2 is not None:
                        plan = p2
                elif plan is not None and not has_manual_scale:
                    plan = self._snap_vertical_alignment(tokens, penalties, layout_geom, plan, direction, region_min)

                # Honor explicit Agent font_scale rework override (expanded 0.45..2.60 headroom)
                if plan is not None and has_manual_scale:
                    target_sz = max(10, min(max_giant, int(round(plan["font_size"] * font_scale))))
                    p_ovr = self._find_best_font_size(
                        norm_text, tokens, penalties, layout_geom, direction, style, H,
                        max(10, min(target_sz, region_min)), max(target_sz, 10),
                        align_snap=False,
                    )
                    if p_ovr is not None:
                        plan = p_ovr

            if (
                plan is not None
                and style == "dialogue"
                and not has_manual_scale
                and explicit_fs_int is None
                and not is_large_orig
            ):
                dlg_raw_sizes.append(plan["font_size"])

            prepared.append({
                "r_idx": r_idx,
                "reg": reg,
                "bbox": bbox,
                "norm_text": norm_text,
                "direction": direction,
                "style": style,
                "has_bubble": has_bubble,
                "use_bbox_only": use_bbox_only,
                "has_manual_scale": has_manual_scale or (explicit_fs_int is not None),
                "is_large_orig": is_large_orig,
                "orig_font_px": orig_font_px,
                "angle": angle,
                "geom": geom,
                "layout_geom": layout_geom,
                "tokens": tokens,
                "penalties": penalties,
                "plan": plan,
                "layout_group": None,
            })

        # PASS 1.5: Unboxed Paragraph Group Unification (shared font_size, spacing & top alignment)
        self._unify_layout_groups(prepared, clean_rgb, full_bubble_mask, base_body, min_body)

        # PASS 2: Page-Level Font Size Harmonization (normal dialogue only; preserves giant emphasis & groups)
        if len(dlg_raw_sizes) >= 2:
            med_sz = float(np.median(dlg_raw_sizes))
            target_hi = int(round(med_sz * 1.08))
            target_lo = max(min_body, int(round(med_sz * 0.90)))
            for item in prepared:
                if (
                    item["style"] != "dialogue"
                    or item["plan"] is None
                    or item["has_manual_scale"]
                    or item["is_large_orig"]
                    or item.get("layout_group") is not None
                ):
                    continue
                cur_sz = item["plan"]["font_size"]
                orig_px = item.get("orig_font_px")
                is_med_emph = (orig_px is not None) and (orig_px >= base_body * 1.45) and (cur_sz <= orig_px * 0.94)
                if cur_sz > target_hi and not is_med_emph:
                    p_new = self._find_best_font_size(
                        item["norm_text"], item["tokens"], item["penalties"],
                        item["layout_geom"], item["direction"], item["style"], H, min_body, target_hi
                    )
                    if p_new is not None:
                        item["plan"] = p_new
                elif cur_sz < target_lo:
                    p_new = self._find_best_font_size(
                        item["norm_text"], item["tokens"], item["penalties"],
                        item["layout_geom"], item["direction"], item["style"], H, cur_sz, target_lo
                    )
                    if p_new is not None and p_new["font_size"] > cur_sz:
                        item["plan"] = p_new

        # PASS 3: 3x Supersampled Anti-Aliased Rendering + Render-time Overlap Guard (P1-6)
        rendered: List[Dict[str, Any]] = []
        for item in prepared:
            rec = self._render_single_item(item, clean_rgb, W, H)
            if rec is not None:
                rendered.append(rec)

        overlap_mode = str(on_overlap or "shrink").lower()
        overlap_resolved: List[Dict[str, Any]] = []
        overlap_unresolved: List[Dict[str, Any]] = []

        if overlap_mode != "ignore" and len(rendered) >= 2:
            cur_overlaps = self._detect_rendered_overlaps(rendered)
            if cur_overlaps and overlap_mode == "shrink":
                for _attempt in range(3):
                    if not cur_overlaps:
                        break
                    changed_any = False
                    for ov in list(cur_overlaps):
                        ia, ib = ov["idx_a"], ov["idx_b"]
                        # Verify this pair still overlaps after earlier fixes in this pass
                        still = [
                            x for x in self._detect_rendered_overlaps([rendered[ia], rendered[ib]])
                        ]
                        if not still:
                            continue
                        pa = self._overlap_shrink_priority(rendered[ia])
                        pb = self._overlap_shrink_priority(rendered[ib])
                        order = [(ia, ib), (ib, ia)] if pa >= pb else [(ib, ia), (ia, ib)]
                        fixed = False
                        for victim_i, blocker_i in order:
                            old_rec = rendered[victim_i]
                            cand = self._shrink_rec_away_from(
                                old_rec,
                                rendered[blocker_i]["render_bbox"],
                                clean_rgb,
                                full_bubble_mask,
                                split_masks,
                                all_bboxes,
                                W,
                                H,
                                min_body,
                            )
                            if cand is None:
                                continue
                            # Ensure the candidate reduces total page overlaps rather than pushing into a third bubble
                            trial = list(rendered)
                            trial[victim_i] = cand
                            if len(self._detect_rendered_overlaps(trial)) < len(cur_overlaps):
                                overlap_resolved.append({
                                    "adjusted_id": int(old_rec["item"]["reg"]["id"]),
                                    "other_id": int(rendered[blocker_i]["item"]["reg"]["id"]),
                                    "old_bbox": [int(v) for v in old_rec["item"]["bbox"]],
                                    "new_bbox": [int(v) for v in cand["item"]["bbox"]],
                                    "old_font_size": int(old_rec["rmeta"]["font_size"]),
                                    "new_font_size": int(cand["rmeta"]["font_size"]),
                                })
                                rendered[victim_i] = cand
                                all_bboxes[cand["item"]["r_idx"]] = list(cand["item"]["bbox"])
                                cur_overlaps = self._detect_rendered_overlaps(rendered)
                                changed_any = True
                                fixed = True
                                break
                        if fixed:
                            break
                    if not changed_any:
                        break
            overlap_unresolved = [
                {
                    "id_a": ov["id_a"],
                    "id_b": ov["id_b"],
                    "overlap_box": ov["overlap_box"],
                    "overlap_area": ov["overlap_area"],
                    "overlap_ratio": ov["overlap_ratio"],
                }
                for ov in cur_overlaps
            ]

        base_img = Image.fromarray(clean_rgb).convert("RGBA")
        text_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        page_meta: Dict[str, Any] = {}
        for rec in rendered:
            if rec["surface"] is not None:
                text_layer.alpha_composite(rec["surface"], (rec["dst_x"], rec["dst_y"]))
                base_img.alpha_composite(rec["surface"], (rec["dst_x"], rec["dst_y"]))
            page_meta[str(rec["item"]["reg"]["id"])] = rec["rmeta"]

        page_meta["conjoined_lobes"] = len(split_masks)
        if overlap_resolved:
            page_meta["overlap_resolved"] = overlap_resolved
        if overlap_unresolved:
            page_meta["overlap_unresolved"] = overlap_unresolved

        return np.array(base_img.convert("RGB")), np.array(text_layer), page_meta
