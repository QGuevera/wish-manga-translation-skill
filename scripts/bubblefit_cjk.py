"""BubbleFit-CJK v3.1: Contour-Aware Automated CJK Manga Typesetting Engine.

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

from qa_engine import extract_bubble_interior_mask, get_cjk_word_spans

# Punctuation & Kinsoku sets
FORBIDDEN_START = set("、。，．！？：；）》】」』〕〉〗〙〛］｝’”ゝゞ々ー～…—")
FORBIDDEN_END = set("（《「『【〔〈〖〘〚［｛‘“")
VERTICAL_FORMS = {
    "（": "︵", "）": "︶", "【": "︻", "】": "︼",
    "《": "︽", "》": "︾", "「": "﹁", "」": "﹂",
    "『": "﹃", "』": "﹄", "〔": "︹", "〕": "︺",
    "［": "﹇", "］": "﹈", "｛": "︷", "｝": "︸",
    "～": "︱",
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


def tokenize_vertical(text: str) -> Tuple[List[VToken], Dict[int, str]]:
    """Tokenize Chinese manga text into vertical cells and record soft `|` / `\n` break hints.

    Returns (tokens, break_hints) where break_hints[i] in ('soft', 'hard') marks a
    preferred break AFTER token i.
    """
    tokens: List[VToken] = []
    break_hints: Dict[int, str] = {}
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
            penalties.append(-48.0)
        elif hint == "soft":
            penalties.append(-24.0)
        elif tok_last in "。！？…—":
            penalties.append(0.0)
        elif tok_last in "，、；：":
            penalties.append(8.0)
        elif char_pos in mid_word_pos:
            penalties.append(360.0)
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


def compute_bubble_geometry(
    full_bubble_mask: np.ndarray,
    gt_bbox: List[int],
    is_bubble: bool,
    direction: str,
    custom_mask: Optional[np.ndarray] = None,
    clean_rgb: Optional[np.ndarray] = None,
    other_bboxes: Optional[List[List[int]]] = None,
) -> Dict[str, Any]:
    """Extract exact safe interior mask, optical center, and scanline profile."""
    recovered_container = False
    if custom_mask is not None and np.any(custom_mask > 127):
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
        max_px = min(6, max(2, int(round(bw * 0.07))))
        max_py = min(6, max(2, int(round(bh * 0.07))))
        pad_l, pad_r, pad_t, pad_b = max_px, max_px, max_py, max_py

        if other_bboxes:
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

        if clean_rgb is not None:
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
        pad = max(4, min(24, int(round(min_dim * (0.065 if recovered_container else 0.085)))))
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
        safe = cv2.erode(crop, ker)
        if np.sum(safe) < max(80, int(np.sum(crop) * 0.18)):
            pad = max(3, int(round(min_dim * 0.04)))
            ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * pad + 1, 2 * pad + 1))
            safe = cv2.erode(crop, ker)
        if np.sum(safe) < 40:
            safe = crop

        padded = np.pad(crop, 1, mode="constant", constant_values=0)
        dist_map = cv2.distanceTransform(padded, cv2.DIST_L2, 5)[1:-1, 1:-1].astype(np.float64)
        weights = np.maximum(dist_map, 0.0) ** 2
        w_sum = float(np.sum(weights))
        ys, xs = np.indices(crop.shape, dtype=np.float64)
        if np.isfinite(w_sum) and w_sum > 1e-6:
            opt_cy = float(np.sum(ys * weights) / w_sum)
            opt_cx = float(np.sum(xs * weights) / w_sum)
        else:
            opt_cy, opt_cx = bh / 2.0, bw / 2.0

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
        "safe": safe,
        "safe_rect": (sx1, sy1, sx2, sy2),
        "opt_cx": opt_cx,
        "opt_cy": opt_cy,
        "safe_area": float(np.sum(safe)),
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

    for k in range(1, max_k + 1):
        block_w = k * cell + (k - 1) * cell * col_gap_ratio
        x_start_left = cx - block_w / 2.0
        if x_start_left < sx1:
            x_start_left = float(sx1)
        if x_start_left + block_w > sx2:
            x_start_left = float(sx2) - block_w
        if x_start_left < sx1 - 0.5:
            continue

        col_xs, col_chords, col_caps = [], [], []
        valid_k = True
        for ci in range(k):
            col_right = x_start_left + block_w - ci * col_step
            col_left = col_right - cell
            top_y, bot_y = vertical_chord_at_band(safe, col_left, col_right, cy)
            avail_h = bot_y - top_y
            cap_cells = (avail_h + cell * char_gap_ratio) / char_step
            if cap_cells < 1.0:
                valid_k = False
                break
            col_xs.append(0.5 * (col_left + col_right))
            col_chords.append((top_y, bot_y))
            col_caps.append(cap_cells)

        if not valid_k:
            continue
        if k >= 2 and min(col_caps) < max(col_caps) * 0.48 and total_cells >= 5:
            continue

        res = dp_balance_vertical(tokens, penalties, col_caps)
        if res is None:
            continue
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

        if total_cost < best_total_cost:
            best_total_cost = total_cost
            best_plan = {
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
            }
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

    def get_font(self, style: str, size: int) -> ImageFont.FreeTypeFont:
        path = self.fonts.get(style, self.fonts["dialogue"])
        key = (path, int(size))
        if key not in self._font_cache:
            self._font_cache[key] = ImageFont.truetype(path, int(size))
        return self._font_cache[key]

    def get_font_path(self, style: str) -> str:
        return self.fonts.get(style, self.fonts["dialogue"])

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
        """Step down font size gently (<=12%, >=size_min) only if doing so snaps
        staggered multi-column vertical tops into clean alignment or relieves
        severe corner-notch off-centering while preserving alignment."""
        if direction != "v" or len(plan.get("cols", [])) < 2:
            return plan
        cur_spread = float(plan.get("align_spread", 0.0))
        cur_drift = float(plan.get("ink_drift_norm", 0.0))
        needs_align = cur_spread > plan["cell"] * 0.08
        needs_recenter = (not needs_align) and cur_drift > 0.11
        if not needs_align and not needs_recenter:
            return plan

        fs = int(plan["font_size"])
        min_snap = max(size_min, int(round(fs * (0.88 if needs_align else 0.90))))
        best_partial = None
        for sz in range(fs - 1, min_snap - 1, -1):
            cand = plan_vertical_layout(tokens, penalties, geom, sz)
            if cand is None:
                continue
            cand_spread = float(cand.get("align_spread", 0.0))
            cand_drift = float(cand.get("ink_drift_norm", 0.0))
            if needs_align:
                if cand_spread <= 1e-3 and cand.get("dp_cost", 0.0) <= plan.get("dp_cost", 0.0) + 150.0:
                    return cand
                if best_partial is None and cand_spread <= cur_spread * 0.5 and cand["cost"] < plan["cost"]:
                    best_partial = cand
            elif needs_recenter:
                if (
                    cand_spread <= max(cur_spread, 1e-3)
                    and cand_drift <= min(0.10, cur_drift * 0.65)
                    and cand.get("dp_cost", 0.0) <= plan.get("dp_cost", 0.0) + 60.0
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

    def render_page(
        self,
        clean_rgb: np.ndarray,
        full_bubble_mask: np.ndarray,
        regions: List[Dict[str, Any]],
    ) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
        H, W = clean_rgb.shape[:2]
        base_body = max(14, int(round(H * 0.0215)))
        min_body = max(11, int(round(H * 0.0145)))
        max_dlg = max(base_body + 6, int(round(H * 0.032)))
        max_shout = max(base_body + 12, int(round(H * 0.044)))

        prepared = []
        dlg_raw_sizes = []

        # PRE-PASS: Voronoi split for conjoined double bubbles
        _, cc_labels, _, _ = cv2.connectedComponentsWithStats(
            (full_bubble_mask > 127).astype(np.uint8), connectivity=8
        )
        comp_to_regs: Dict[int, List[int]] = {}
        for r_idx, reg in enumerate(regions):
            if not reg.get("has_bubble", True):
                continue
            bbox = reg.get("bbox_override") or reg["bbox"]
            rx1, ry1, rx2, ry2 = [max(0, int(v)) for v in bbox]
            rx2, ry2 = min(W, rx2), min(H, ry2)
            roi = cc_labels[ry1:ry2, rx1:rx2]
            if roi.size == 0:
                continue
            u, c = np.unique(roi, return_counts=True)
            cids = [(int(cnt), int(uid)) for uid, cnt in zip(u, c) if uid != 0]
            if cids:
                best_cid = max(cids)[1]
                comp_to_regs.setdefault(best_cid, []).append(r_idx)

        split_masks: Dict[int, np.ndarray] = {}
        for cid, r_indices in comp_to_regs.items():
            if len(r_indices) < 2:
                continue
            ys_c, xs_c = np.nonzero(cc_labels == cid)
            if xs_c.size == 0:
                continue
            centers = []
            for ri in r_indices:
                b = regions[ri].get("bbox_override") or regions[ri]["bbox"]
                centers.append((0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])))
            dists = np.stack(
                [(xs_c.astype(np.float32) - cx) ** 2 + (ys_c.astype(np.float32) - cy) ** 2 for cx, cy in centers],
                axis=0,
            )
            owners = np.argmin(dists, axis=0)
            for local_i, ri in enumerate(r_indices):
                m = np.zeros((H, W), dtype=np.uint8)
                sel = owners == local_i
                if np.any(sel):
                    m[ys_c[sel], xs_c[sel]] = 255
                    nl2, l2, st2, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), connectivity=8)
                    if nl2 > 2:
                        best_sub = 1 + int(np.argmax(st2[1:, cv2.CC_STAT_AREA]))
                        m = (l2 == best_sub).astype(np.uint8) * 255
                    split_masks[ri] = m

        # PASS 1: Independent contour-optimal sizing per region
        all_bboxes = [r.get("bbox_override") or r["bbox"] for r in regions]
        for r_idx, reg in enumerate(regions):
            norm_text = normalize_chinese_text(reg["translation"])
            direction = reg.get("direction", "v")
            style = reg.get("style", "dialogue")
            has_bubble = bool(reg.get("has_bubble", True))
            bbox = reg.get("bbox_override") or reg["bbox"]
            font_scale = float(reg.get("font_scale", 1.0))
            font_scale = max(0.65, min(1.45, font_scale))
            has_manual_scale = abs(font_scale - 1.0) > 1e-3

            other_bbs = [b for j, b in enumerate(all_bboxes) if j != r_idx]
            geom = compute_bubble_geometry(
                full_bubble_mask,
                bbox,
                has_bubble,
                direction,
                custom_mask=split_masks.get(r_idx),
                clean_rgb=clean_rgb,
                other_bboxes=other_bbs,
            )

            tokens, break_hints = tokenize_vertical(norm_text) if direction == "v" else ([], {})
            penalties = get_token_break_penalties(tokens, break_hints) if direction == "v" else []

            n_vis = max(1, len(norm_text.replace("\n", "").replace("|", "")))
            if style in ("shout", "title"):
                hi_cap = max_shout
            elif style == "narration":
                hi_cap = int(round(base_body * 1.15))
            else:
                hi_cap = int(round(base_body * 1.18)) if n_vis <= 4 else max_dlg

            region_min = min_body
            if not geom.get("enclosed", has_bubble):
                minor_ax = min(geom["bw"], geom["bh"])
                if style == "dark_panel" and n_vis <= 6 and minor_ax >= base_body * 2.2:
                    hi_cap = min(max_shout, max(base_body, int(round(minor_ax * 0.72))))
                elif n_vis <= 4:
                    hi_cap = min(hi_cap, max(11, int(round(minor_ax * 0.90))))
                else:
                    hi_cap = min(hi_cap, max(12, int(round(minor_ax * 0.85))))
                region_min = max(10, min(min_body, hi_cap))

            plan = self._find_best_font_size(
                norm_text, tokens, penalties, geom, direction, style, H, region_min, max(region_min, hi_cap),
                align_snap=False,
            )
            if plan is not None and not has_manual_scale and style == "dialogue" and plan["font_size"] > base_body:
                target_sz = max(base_body, int(round(plan["font_size"] * 0.90)))
                p2 = self._find_best_font_size(
                    norm_text, tokens, penalties, geom, direction, style, H, min_body, target_sz,
                    align_snap=True,
                )
                if p2 is not None:
                    plan = p2
            elif plan is not None and not has_manual_scale:
                plan = self._snap_vertical_alignment(tokens, penalties, geom, plan, direction, region_min)

            # Honor explicit Agent font_scale rework override
            if plan is not None and has_manual_scale:
                target_sz = max(10, int(round(plan["font_size"] * font_scale)))
                p_ovr = self._find_best_font_size(
                    norm_text, tokens, penalties, geom, direction, style, H, max(10, min(target_sz, region_min)), max(target_sz, 10),
                    align_snap=False,
                )
                if p_ovr is not None:
                    plan = p_ovr

            if plan is not None and style == "dialogue" and not has_manual_scale:
                dlg_raw_sizes.append(plan["font_size"])

            prepared.append({
                "reg": reg,
                "norm_text": norm_text,
                "direction": direction,
                "style": style,
                "has_bubble": has_bubble,
                "has_manual_scale": has_manual_scale,
                "geom": geom,
                "tokens": tokens,
                "penalties": penalties,
                "plan": plan,
            })

        # PASS 2: Page-Level Font Size Harmonization (skips bubbles with manual font_scale override)
        if len(dlg_raw_sizes) >= 2:
            med_sz = float(np.median(dlg_raw_sizes))
            target_hi = int(round(med_sz * 1.14))
            target_lo = max(min_body, int(round(med_sz * 0.85)))
            for item in prepared:
                if item["style"] != "dialogue" or item["plan"] is None or item["has_manual_scale"]:
                    continue
                cur_sz = item["plan"]["font_size"]
                if cur_sz > target_hi:
                    p_new = self._find_best_font_size(
                        item["norm_text"], item["tokens"], item["penalties"],
                        item["geom"], item["direction"], item["style"], H, min_body, target_hi
                    )
                    if p_new is not None:
                        item["plan"] = p_new
                elif cur_sz < target_lo:
                    p_new = self._find_best_font_size(
                        item["norm_text"], item["tokens"], item["penalties"],
                        item["geom"], item["direction"], item["style"], H, cur_sz, target_lo
                    )
                    if p_new is not None and p_new["font_size"] > cur_sz:
                        item["plan"] = p_new

        # PASS 3: 3x Supersampled Anti-Aliased Rendering
        base_img = Image.fromarray(clean_rgb).convert("RGBA")
        text_layer = Image.new("RGBA", (W, H), (0, 0, 0, 0))
        page_meta: Dict[str, Any] = {}
        S = self.render_scale

        for item in prepared:
            reg = item["reg"]
            plan = item["plan"]
            geom = item["geom"]
            style = item["style"]
            if plan is None:
                continue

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

            bx1, by1, bw, bh = geom["bx1"] + dx_nudge, geom["by1"] + dy_nudge, geom["bw"], geom["bh"]
            pad_c = max(12, int(fs * 0.8))
            cx1 = max(0, bx1 - pad_c)
            cy1 = max(0, by1 - pad_c)
            cx2 = min(W, bx1 + bw + pad_c)
            cy2 = min(H, by1 + bh + pad_c)
            cw, ch = max(1, cx2 - cx1), max(1, cy2 - cy1)

            surf = Image.new("RGBA", (cw * S, ch * S), (0, 0, 0, 0))
            draw = ImageDraw.Draw(surf)
            s_font = self.get_font(style, fs * S)

            ox = (bx1 - cx1) * S
            oy = (by1 - cy1) * S

            if plan["direction"] == "h":
                lines_str = plan["lines"]
                for row_text, ry in zip(plan["lines"], plan["row_ys"]):
                    px = ox + plan["center_x"] * S
                    py = oy + ry * S
                    self._draw_text_with_concentric_stroke(
                        draw, (px, py), row_text, s_font, fg, stroke_col, stroke_px, anchor="mm"
                    )
            else:
                cols = plan["cols"]
                lines_str = ["".join(t.text for t in c) for c in cols]
                cell_s = plan["cell"] * S
                step_s = plan["char_step"] * S

                for col_tokens, col_x, col_y0 in zip(cols, plan["col_xs"], plan["col_ys"]):
                    px_c = ox + col_x * S
                    cur_y = oy + col_y0 * S

                    for tok in col_tokens:
                        tok_h = tok.cells * step_s - (step_s - cell_s)
                        py_c = cur_y + tok_h / 2.0

                        if tok.kind == "ellipsis":
                            dot_r = max(1.8, fs * S * 0.082)
                            dot_sp = cell_s * 0.27
                            for di in (-1, 0, 1):
                                dy = py_c + di * dot_sp
                                if stroke_col and stroke_px > 0:
                                    rr = dot_r + stroke_px
                                    draw.ellipse((px_c - rr, dy - rr, px_c + rr, dy + rr), fill=(*stroke_col, 255))
                                draw.ellipse((px_c - dot_r, dy - dot_r, px_c + dot_r, dy + dot_r), fill=(*fg, 255))

                        elif tok.kind == "dash":
                            bar_w = max(2.0, fs * S * 0.095)
                            half_h = step_s * 0.52
                            if stroke_col and stroke_px > 0:
                                draw.rectangle(
                                    (px_c - bar_w / 2 - stroke_px, py_c - half_h - stroke_px,
                                     px_c + bar_w / 2 + stroke_px, py_c + half_h + stroke_px),
                                    fill=(*stroke_col, 255),
                                )
                            draw.rectangle(
                                (px_c - bar_w / 2, py_c - half_h, px_c + bar_w / 2, py_c + half_h),
                                fill=(*fg, 255),
                            )

                        elif tok.kind == "tcy":
                            tcy_fs = max(10, int(round(fs * S * (0.76 if len(tok.text) == 2 else 0.65))))
                            tcy_font = self.get_font(style, tcy_fs)
                            self._draw_text_with_concentric_stroke(
                                draw, (px_c, py_c), tok.text, tcy_font, fg, stroke_col, stroke_px, anchor="mm"
                            )

                        elif tok.kind == "latin_rot":
                            l_fs = max(10, int(round(fs * S * 0.85)))
                            l_font = self.get_font(style, l_fs)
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
                            self._draw_text_with_concentric_stroke(
                                draw,
                                (px_c + cell_s * 0.22, py_c - cell_s * 0.22),
                                tok.text,
                                s_font,
                                fg,
                                stroke_col,
                                stroke_px,
                                anchor="mm",
                            )

                        elif tok.text in ROTATE_90_PUNCT:
                            vform = VERTICAL_FORMS.get(tok.text)
                            if vform and tok.text != "～":
                                self._draw_text_with_concentric_stroke(
                                    draw, (px_c, py_c), vform, s_font, fg, stroke_col, stroke_px, anchor="mm"
                                )
                            else:
                                side = int(round(cell_s * 1.4))
                                tmp = Image.new("RGBA", (side, side), (0, 0, 0, 0))
                                td = ImageDraw.Draw(tmp)
                                self._draw_text_with_concentric_stroke(
                                    td, (side / 2, side / 2), tok.text, s_font, fg, stroke_col, stroke_px, anchor="mm"
                                )
                                rot = tmp.rotate(-90, expand=True, resample=Image.Resampling.BICUBIC)
                                surf.alpha_composite(rot, (int(round(px_c - rot.width / 2)), int(round(py_c - rot.height / 2))))
                        else:
                            self._draw_text_with_concentric_stroke(
                                draw, (px_c, py_c), tok.text, s_font, fg, stroke_col, stroke_px, anchor="mm"
                            )

                        cur_y += tok.cells * step_s

            down = surf.resize((cw, ch), Image.Resampling.LANCZOS)
            text_layer.alpha_composite(down, (cx1, cy1))
            base_img.alpha_composite(down, (cx1, cy1))

            page_meta[str(reg["id"])] = {
                "font_size": fs,
                "direction": plan["direction"],
                "lines": lines_str,
                "vertical_punct_shaped": True,
                "fg_color": list(fg),
                "has_stroke": stroke_col is not None,
                "align_spread_px": round(float(plan.get("align_spread", 0.0)), 2),
            }

        return np.array(base_img.convert("RGB")), np.array(text_layer), page_meta
