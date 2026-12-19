"""Self-contained Quantitative QA & Visual Defect Sheet Generator for wish-manga-translation-skill.

Implements the 6-dimension 100-point acceptance rubric, production BubblePass /
PageZeroTouch gates, localization-specific anomaly detectors (untranslated kana,
markup leaks, semantic word splits), compact Agent-actionable `qa_summary.json`,
and side-by-side Raw vs Rendered defect contact sheets (`qa_defects_sheet.png`).
"""
from __future__ import annotations

import json
import math
import platform
import re
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Optional skill-local isolated pydeps (e.g. jieba) lookup
_LOCAL_PYDEPS = Path(__file__).resolve().parent.parent / "pydeps"
if _LOCAL_PYDEPS.exists() and str(_LOCAL_PYDEPS) not in sys.path:
    sys.path.insert(0, str(_LOCAL_PYDEPS))

FORBIDDEN_START = set("、。，．！？：；）》】」』〕〉〗〙〛］｝’”ゝゞ々ー～…—!?,.:;)]}")
FORBIDDEN_END = set("（《「『【〔〈〖〘〚［｛‘“([{")
PUNCT_ONLY = FORBIDDEN_START | FORBIDDEN_END | set("・·~-—…|")
JP_KANA_RE = re.compile(r"[\u3040-\u309F\u30A0-\u30FF]")
MARKUP_LEAK_RE = re.compile(r"(\[BR\]|\*\*|```|TODO|FIXME|TBD)")

_HANLP_TOK = None
_HANLP_TRIED = False


def imread_unicode(path: Path, gray: bool = False) -> np.ndarray:
    im = Image.open(path)
    if gray:
        return np.array(im.convert("L"))
    return np.array(im.convert("RGB"))


def get_cjk_word_spans(text: str) -> List[Tuple[int, int]]:
    """Return list of (start, end) character spans of semantic words in clean text."""
    # Prefer fast CPU jieba (zero GPU VRAM, zero stdout progress noise)
    try:
        import jieba as _jieba

        _jieba.setLogLevel(40)
        spans = [(s, e) for _, s, e in _jieba.tokenize(text)]
        if spans:
            return spans
    except Exception:
        pass

    global _HANLP_TOK, _HANLP_TRIED
    if not _HANLP_TRIED:
        _HANLP_TRIED = True
        try:
            import hanlp

            cache_dir = Path.home() / "AppData" / "Roaming" / "hanlp"
            if not cache_dir.exists():
                cache_dir = Path.home() / ".hanlp"
            if cache_dir.exists() and any(cache_dir.rglob("*")):
                _HANLP_TOK = hanlp.load(hanlp.pretrained.tok.COARSE_ELECTRA_SMALL_ZH)
        except Exception:
            _HANLP_TOK = None

    if _HANLP_TOK is not None:
        try:
            words = _HANLP_TOK(text)
            spans = []
            pos = 0
            for w in words:
                idx = text.find(w, pos)
                if idx >= 0:
                    spans.append((idx, idx + len(w)))
                    pos = idx + len(w)
            if spans:
                return spans
        except Exception:
            pass

    COMMON_WORDS = {
        "什么", "怎么", "为什么", "这样", "那样", "这里", "那里", "现在", "今天", "今晚",
        "明天", "昨天", "时候", "工作", "重要", "回复", "马上", "立刻", "一点", "一下",
        "一起", "一直", "一定", "可能", "不可能", "应该", "觉得", "认为", "以为", "知道",
        "不知道", "明白", "理解", "问题", "意思", "关系", "事情", "东西", "地方", "时间",
        "大家", "自己", "别人", "老师", "学生", "美大", "班里", "感觉", "天赋", "合格",
        "做梦", "梦想", "不过", "但是", "可是", "因为", "所以", "如果", "只要", "还是",
        "已经", "正在", "经常", "每次", "家里", "女人", "回来", "回去", "过去", "过来",
        "结束", "加班", "联系", "秒回", "集中", "精力", "饶了", "难道", "找到", "赶紧",
        "赶快", "收尾", "接你", "道歉", "抱歉", "好困", "麻烦", "后面", "以后", "早安",
        "早上好", "熬夜", "夜班", "故意", "漂亮", "下次", "怎么可能", "姐姐", "叫醒",
    }
    spans = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if re.match(r"[A-Za-z0-9]", ch):
            j = i + 1
            while j < n and re.match(r"[A-Za-z0-9]", text[j]):
                j += 1
            spans.append((i, j))
            i = j
            continue
        matched = False
        for L in (4, 3, 2):
            if i + L <= n and text[i : i + L] in COMMON_WORDS:
                spans.append((i, i + L))
                i += L
                matched = True
                break
        if not matched:
            spans.append((i, i + 1))
            i += 1
    return spans


def extract_bubble_interior_mask(
    full_bubble_mask: np.ndarray,
    region_bbox: List[int],
    is_bubble: bool,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Return binary uint8 mask (H, W) of this specific bubble interior and its bbox (x1,y1,x2,y2)."""
    H, W = full_bubble_mask.shape[:2]
    rx1, ry1, rx2, ry2 = [int(round(v)) for v in region_bbox]
    rx1, ry1 = max(0, rx1), max(0, ry1)
    rx2, ry2 = min(W, rx2), min(H, ry2)

    if not is_bubble:
        m = np.zeros((H, W), dtype=np.uint8)
        m[ry1:ry2, rx1:rx2] = 255
        return m, (rx1, ry1, rx2, ry2)

    num_l, labels, stats, _ = cv2.connectedComponentsWithStats(
        (full_bubble_mask > 127).astype(np.uint8), connectivity=8
    )
    best_cid = 0
    best_ov = 0
    roi_labels = labels[ry1:ry2, rx1:rx2]
    if roi_labels.size > 0:
        uniq, counts = np.unique(roi_labels, return_counts=True)
        for u, c in zip(uniq, counts):
            if u == 0:
                continue
            if int(c) > best_ov:
                best_ov = int(c)
                best_cid = int(u)

    if best_cid > 0 and best_ov >= max(20, int((rx2 - rx1) * (ry2 - ry1) * 0.08)):
        comp = _fill_small_mask_holes((labels == best_cid).astype(np.uint8) * 255)
        bx = int(stats[best_cid, cv2.CC_STAT_LEFT])
        by = int(stats[best_cid, cv2.CC_STAT_TOP])
        bw = int(stats[best_cid, cv2.CC_STAT_WIDTH])
        bh = int(stats[best_cid, cv2.CC_STAT_HEIGHT])
        return comp, (bx, by, bx + bw, by + bh)

    m = np.zeros((H, W), dtype=np.uint8)
    m[ry1:ry2, rx1:rx2] = 255
    return m, (rx1, ry1, rx2, ry2)


def _fill_small_mask_holes(mask_u8: np.ndarray, max_hole_area: int = 260) -> np.ndarray:
    """Fill tiny internal segmentation pinholes in a binary mask without touching large art cutouts."""
    bin_m = (mask_u8 > 0).astype(np.uint8)
    if not np.any(bin_m):
        return mask_u8
    inv = (bin_m == 0).astype(np.uint8)
    n_h, lbl_h, st_h, _ = cv2.connectedComponentsWithStats(inv, connectivity=4)
    if n_h <= 2:
        return mask_u8
    H, W = bin_m.shape
    border_labels = (
        set(np.unique(lbl_h[0, :]))
        | set(np.unique(lbl_h[-1, :]))
        | set(np.unique(lbl_h[:, 0]))
        | set(np.unique(lbl_h[:, -1]))
    )
    out = mask_u8.copy()
    fill_val = 255 if int(mask_u8.max()) > 1 else 1
    for hi in range(1, n_h):
        if hi in border_labels:
            continue
        if int(st_h[hi, cv2.CC_STAT_AREA]) <= max_hole_area:
            out[lbl_h == hi] = fill_val
    return out


def split_conjoined_bubble_masks(
    full_bubble_mask: np.ndarray,
    regions: List[Dict[str, Any]],
) -> Dict[int, np.ndarray]:
    """Partition conjoined multi-lobe bubbles cleanly using Rectangle-Distance Voronoi.

    Unlike unweighted point-centroid Voronoi (which slices diagonally through the larger
    lobe whenever two conjoined bubbles have unequal sizes or L-shaped/diagonal offsets),
    exact Euclidean distance to each region's `bbox` rectangle:
      1. Guarantees zero stolen pixels inside any non-overlapping region's `bbox`.
      2. Aligns the split seam naturally with the geometric neck / step corner between lobes.
      3. Keeps `use_bbox_only` siblings as obstacles so neighboring lobes never invade them.
      4. Picks the split sub-component overlapping `bbox` (rather than blind largest-area).
    """
    H, W = full_bubble_mask.shape[:2]
    _, cc_labels, _, _ = cv2.connectedComponentsWithStats(
        (full_bubble_mask > 127).astype(np.uint8), connectivity=8
    )
    comp_to_regs: Dict[int, List[int]] = {}
    for r_idx, reg in enumerate(regions):
        if not reg.get("has_bubble", True):
            continue
        bb = reg.get("bbox_override") or reg["bbox"]
        rx1, ry1 = max(0, int(bb[0])), max(0, int(bb[1]))
        rx2, ry2 = min(W, int(bb[2])), min(H, int(bb[3]))
        roi = cc_labels[ry1:ry2, rx1:rx2]
        if roi.size == 0:
            continue
        u, c = np.unique(roi, return_counts=True)
        cids = [(int(cnt), int(uid)) for uid, cnt in zip(u, c) if uid != 0]
        if cids:
            comp_to_regs.setdefault(max(cids)[1], []).append(r_idx)

    split_masks: Dict[int, np.ndarray] = {}
    for cid, r_indices in comp_to_regs.items():
        if len(r_indices) < 2:
            continue
        comp_u8 = _fill_small_mask_holes((cc_labels == cid).astype(np.uint8) * 255)
        ys_c, xs_c = np.nonzero(comp_u8 > 127)
        if xs_c.size == 0:
            continue
        xs_f = xs_c.astype(np.float32)
        ys_f = ys_c.astype(np.float32)

        dists = []
        for ri in r_indices:
            bb = regions[ri].get("bbox_override") or regions[ri]["bbox"]
            x1, y1, x2, y2 = float(bb[0]), float(bb[1]), float(bb[2]), float(bb[3])
            dx = np.maximum(0.0, np.maximum(x1 - xs_f, xs_f - x2))
            dy = np.maximum(0.0, np.maximum(y1 - ys_f, ys_f - y2))
            cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
            hw, hh = max(1.0, 0.5 * (x2 - x1)), max(1.0, 0.5 * (y2 - y1))
            # Scale-invariant normalized tie-breaker when bboxes overlap or pixels are equidistant
            tie = 1e-4 * (((xs_f - cx) / hw) ** 2 + ((ys_f - cy) / hh) ** 2)
            dists.append(dx * dx + dy * dy + tie)

        owners = np.argmin(np.stack(dists, axis=0), axis=0)
        for local_i, ri in enumerate(r_indices):
            if regions[ri].get("use_bbox_only", False):
                # Keep `use_bbox_only` region as an obstacle for its siblings, without overriding its own bbox mode
                continue
            m = np.zeros((H, W), dtype=np.uint8)
            sel = owners == local_i
            if np.any(sel):
                m[ys_c[sel], xs_c[sel]] = 255
                nl2, l2, st2, _ = cv2.connectedComponentsWithStats((m > 0).astype(np.uint8), connectivity=8)
                if nl2 > 2:
                    bb = regions[ri].get("bbox_override") or regions[ri]["bbox"]
                    bx1, by1 = max(0, int(bb[0])), max(0, int(bb[1]))
                    bx2, by2 = min(W, int(bb[2])), min(H, int(bb[3]))
                    roi_l2 = l2[by1:by2, bx1:bx2]
                    u2, c2 = np.unique(roi_l2, return_counts=True)
                    ov2 = [(int(cnt), int(uid)) for uid, cnt in zip(u2, c2) if uid != 0]
                    best_sub = max(ov2)[1] if ov2 else (1 + int(np.argmax(st2[1:, cv2.CC_STAT_AREA])))
                    m = (l2 == best_sub).astype(np.uint8) * 255
                split_masks[ri] = m
    return split_masks


def _filter_dark_obstacles(dark_mask: np.ndarray, min_area: int = 18) -> np.ndarray:
    """Keep only non-trivial connected dark artwork/print components inside a bright bubble."""
    if not np.any(dark_mask):
        return np.zeros_like(dark_mask, dtype=bool)
    n_l, labels, stats, _ = cv2.connectedComponentsWithStats(dark_mask.astype(np.uint8), connectivity=8)
    keep = np.zeros(n_l, dtype=bool)
    for i in range(1, n_l):
        if int(stats[i, cv2.CC_STAT_AREA]) >= min_area:
            keep[i] = True
    return keep[labels]


def evaluate_region(
    rendered_rgb: np.ndarray,
    clean_rgb: np.ndarray,
    full_bubble_mask: np.ndarray,
    gt_region: Dict[str, Any],
    meta: Optional[Dict[str, Any]],
    page_h: int,
    custom_mask: Optional[np.ndarray] = None,
    text_alpha: Optional[np.ndarray] = None,
    other_panels: Optional[List[Tuple[int, int, int, int]]] = None,
    sibling_boxes: Optional[List[List[int]]] = None,
) -> Dict[str, Any]:
    H, W = rendered_rgb.shape[:2]
    is_bubble = bool(gt_region.get("has_bubble", True))
    use_bbox_only = bool(gt_region.get("use_bbox_only", False))
    gt_bbox = gt_region.get("bbox_override") or gt_region["bbox"]
    gt_dir = gt_region.get("direction", "v")
    gt_style = gt_region.get("style", "dialogue")
    gt_text = str(gt_region.get("translation", ""))
    gt_text_clean = gt_text.replace("|", "")
    self_render_bbox = meta.get("render_bbox") if (meta and isinstance(meta.get("render_bbox"), list) and len(meta["render_bbox"]) == 4) else None
    group_layout_bbox = meta.get("layout_bbox") if (meta and isinstance(meta.get("layout_bbox"), list) and len(meta["layout_bbox"]) == 4) else None
    group_aligned_top = bool(meta.get("group_aligned_top", False)) if meta else False
    eval_bbox = group_layout_bbox if ((not is_bubble) and group_layout_bbox is not None) else gt_bbox

    if use_bbox_only:
        bmask, (bx1, by1, bx2, by2) = extract_bubble_interior_mask(full_bubble_mask, eval_bbox, False)
    elif custom_mask is not None and np.any(custom_mask > 127):
        ys_cm, xs_cm = np.nonzero(custom_mask > 127)
        bmask = custom_mask
        bx1, by1, bx2, by2 = int(xs_cm.min()), int(ys_cm.min()), int(xs_cm.max()) + 1, int(ys_cm.max()) + 1
    else:
        bmask, (bx1, by1, bx2, by2) = extract_bubble_interior_mask(full_bubble_mask, eval_bbox, is_bubble)
    bw = max(1, bx2 - bx1)
    bh = max(1, by2 - by1)
    min_dim = min(bw, bh)

    pad_s = max(16, int(min_dim * 0.22))
    sx1 = max(0, min(bx1, int(gt_bbox[0])) - pad_s)
    sy1 = max(0, min(by1, int(gt_bbox[1])) - pad_s)
    sx2 = min(W, max(bx2, int(gt_bbox[2])) + pad_s)
    sy2 = min(H, max(by2, int(gt_bbox[3])) + pad_s)
    if self_render_bbox is not None:
        sx1 = min(sx1, max(0, int(self_render_bbox[0]) - 6))
        sy1 = min(sy1, max(0, int(self_render_bbox[1]) - 6))
        sx2 = max(sx2, min(W, int(self_render_bbox[2]) + 6))
        sy2 = max(sy2, min(H, int(self_render_bbox[3]) + 6))

    bmask_local = bmask[sy1:sy2, sx1:sx2] > 127
    win_h, win_w = bmask_local.shape[:2]

    # Build exclusion mask for adjacent panels and sibling rendered regions so padding never leaks across panels
    excluded_local = np.zeros((win_h, win_w), dtype=bool)
    if other_panels:
        for px1, py1, px2, py2 in other_panels:
            lx1 = max(0, int(px1) - sx1)
            ly1 = max(0, int(py1) - sy1)
            lx2 = min(win_w, int(px2) - sx1)
            ly2 = min(win_h, int(py2) - sy1)
            if lx2 > lx1 and ly2 > ly1:
                excluded_local[ly1:ly2, lx1:lx2] = True
        # Never mask pixels inside THIS region's own bubble/bbox if a bubble spans a panel border
        excluded_local &= (~bmask_local)

    if sibling_boxes:
        self_box_local = np.zeros((win_h, win_w), dtype=bool)
        if self_render_bbox is not None:
            rx1 = max(0, int(self_render_bbox[0]) - 2 - sx1)
            ry1 = max(0, int(self_render_bbox[1]) - 2 - sy1)
            rx2 = min(win_w, int(self_render_bbox[2]) + 2 - sx1)
            ry2 = min(win_h, int(self_render_bbox[3]) + 2 - sy1)
            if rx2 > rx1 and ry2 > ry1:
                self_box_local[ry1:ry2, rx1:rx2] = True
        for sb in sibling_boxes:
            lx1 = max(0, int(sb[0]) - 1 - sx1)
            ly1 = max(0, int(sb[1]) - 1 - sy1)
            lx2 = min(win_w, int(sb[2]) + 1 - sx1)
            ly2 = min(win_h, int(sb[3]) + 1 - sy1)
            if lx2 > lx1 and ly2 > ly1:
                sib_m = np.zeros((win_h, win_w), dtype=bool)
                sib_m[ly1:ly2, lx1:lx2] = True
                if self_render_bbox is not None:
                    excluded_local |= (sib_m & (~self_box_local))
                else:
                    excluded_local |= (sib_m & (~bmask_local))

    diff = np.max(
        np.abs(rendered_rgb[sy1:sy2, sx1:sx2].astype(np.int16) - clean_rgb[sy1:sy2, sx1:sx2].astype(np.int16)),
        axis=2,
    )
    ink_local = (diff > 24) & (~excluded_local)

    if is_bubble and not use_bbox_only:
        other_bubbles = (full_bubble_mask[sy1:sy2, sx1:sx2] > 127) & (bmask[sy1:sy2, sx1:sx2] == 0)
        ink_local = ink_local & (~other_bubbles)
    else:
        other_bubbles = np.zeros((win_h, win_w), dtype=bool)

    if self_render_bbox is not None:
        own_roi = np.zeros((win_h, win_w), dtype=bool)
        rx1 = max(0, int(self_render_bbox[0]) - 3 - sx1)
        ry1 = max(0, int(self_render_bbox[1]) - 3 - sy1)
        rx2 = min(win_w, int(self_render_bbox[2]) + 3 - sx1)
        ry2 = min(win_h, int(self_render_bbox[3]) + 3 - sy1)
        if rx2 > rx1 and ry2 > ry1:
            own_roi[ry1:ry2, rx1:rx2] = True
        ink_local = ink_local & own_roi

    # True rendered glyph mask from RGBA text layer when available (sees black-on-black occlusion!)
    glyph_local = None
    if text_alpha is not None:
        gl = (text_alpha[sy1:sy2, sx1:sx2] > 45) & (~excluded_local) & (~other_bubbles)
        if self_render_bbox is not None:
            gl = gl & own_roi
        if np.any(gl):
            glyph_local = gl
            # Union with ink_local so black-on-black pixels also participate in overflow/center metrics
            ink_local = ink_local | gl

    ink_px = int(np.sum(ink_local))

    erode_r = max(2, min(10, int(round(min_dim * 0.025)))) if (is_bubble and not use_bbox_only) else 0
    if erode_r > 0:
        ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_r + 1, 2 * erode_r + 1))
        safe_local = cv2.erode(bmask_local.astype(np.uint8), ker) > 0
        if np.sum(safe_local) < 50:
            safe_local = bmask_local
    else:
        safe_local = bmask_local

    ren_gray = cv2.cvtColor(rendered_rgb[sy1:sy2, sx1:sx2], cv2.COLOR_RGB2GRAY).astype(np.float32)
    cln_gray = cv2.cvtColor(clean_rgb[sy1:sy2, sx1:sx2], cv2.COLOR_RGB2GRAY).astype(np.float32)
    bg_med = float(np.median(cln_gray[bmask_local])) if np.any(bmask_local) else 255.0

    # Detect existing dark artwork/print obstacles inside bright bubbles (e.g. retained '150万')
    dark_obs_local = np.zeros((win_h, win_w), dtype=bool)
    residual_ink_px = 0
    if is_bubble and not use_bbox_only and bg_med > 205.0:
        dark_obs_local = _filter_dark_obstacles(safe_local & (cln_gray < 140.0), min_area=max(18, int(min_dim * 0.12)))
        if bg_med > 220.0:
            border_ring = bmask_local & (~safe_local)
            res_raw = bmask_local & (~excluded_local) & (~other_bubbles) & (cln_gray < 140.0)
            if np.any(res_raw):
                nr, r_lbl, r_st, _ = cv2.connectedComponentsWithStats(res_raw.astype(np.uint8), connectivity=8)
                for ri in range(1, nr):
                    r_area = int(r_st[ri, cv2.CC_STAT_AREA])
                    if r_area < 12:
                        continue
                    rx, ry, rw_c, rh_c = (
                        int(r_st[ri, cv2.CC_STAT_LEFT]),
                        int(r_st[ri, cv2.CC_STAT_TOP]),
                        int(r_st[ri, cv2.CC_STAT_WIDTH]),
                        int(r_st[ri, cv2.CC_STAT_HEIGHT]),
                    )
                    comp = r_lbl[ry:ry + rh_c, rx:rx + rw_c] == ri
                    if np.any(comp & border_ring[ry:ry + rh_c, rx:rx + rw_c]):
                        continue
                    uncov = int(np.sum(comp & (~ink_local[ry:ry + rh_c, rx:rx + rw_c])))
                    if uncov >= 12:
                        residual_ink_px += uncov

    # Compute optical center on obstacle-carved interior when a bright bubble contains large retained art
    bmask_for_center = bmask_local
    if np.sum(dark_obs_local) >= 80:
        obs_pad = max(4, min(14, int(round(min_dim * 0.03))))
        obs_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * obs_pad + 1, 2 * obs_pad + 1))
        obs_dil = cv2.dilate(dark_obs_local.astype(np.uint8), obs_ker) > 0
        carved_c = bmask_local & (~obs_dil)
        if np.sum(carved_c) >= max(100, int(np.sum(bmask_local) * 0.25)):
            nl_c, lbl_c = cv2.connectedComponents(carved_c.astype(np.uint8), connectivity=8)
            gx1 = max(0, min(win_w, int(gt_bbox[0]) - sx1))
            gy1 = max(0, min(win_h, int(gt_bbox[1]) - sy1))
            gx2 = max(gx1 + 1, min(win_w, int(gt_bbox[2]) - sx1))
            gy2 = max(gy1 + 1, min(win_h, int(gt_bbox[3]) - sy1))
            u_c, c_c = np.unique(lbl_c[gy1:gy2, gx1:gx2], return_counts=True)
            cands_c = [(int(cnt), int(uid)) for uid, cnt in zip(u_c, c_c) if uid != 0]
            if cands_c:
                bmask_for_center = lbl_c == max(cands_c)[1]

    bmask_u8 = bmask_for_center.astype(np.uint8)
    dist_map = cv2.distanceTransform(np.pad(bmask_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5)[
        1:-1, 1:-1
    ].astype(np.float64)
    is_split_lobe = (custom_mask is not None) and np.any(custom_mask > 127) and (not use_bbox_only)
    if is_split_lobe:
        full_local_u8 = (full_bubble_mask[sy1:sy2, sx1:sx2] > 127).astype(np.uint8)
        full_local_u8 = _fill_small_mask_holes(full_local_u8)
        if np.sum(dark_obs_local) >= 80:
            obs_pad = max(4, min(14, int(round(min_dim * 0.03))))
            obs_ker = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * obs_pad + 1, 2 * obs_pad + 1))
            obs_dil = cv2.dilate(dark_obs_local.astype(np.uint8), obs_ker) > 0
            full_local_u8 = (full_local_u8 > 0) & (~obs_dil)
            full_local_u8 = full_local_u8.astype(np.uint8)
        dist_real = cv2.distanceTransform(
            np.pad(full_local_u8, 1, mode="constant", constant_values=0), cv2.DIST_L2, 5
        )[1:-1, 1:-1].astype(np.float64)
        weights = np.maximum(dist_map, 0.0) * np.maximum(dist_real, 0.0) * bmask_u8
    else:
        weights = np.maximum(dist_map, 0.0) ** 2
    w_sum = float(np.sum(weights))
    ys_all, xs_all = np.indices(bmask_local.shape, dtype=np.float64)
    if np.isfinite(w_sum) and w_sum > 1e-6:
        opt_cy = float(np.sum(ys_all * weights) / w_sum)
        opt_cx = float(np.sum(xs_all * weights) / w_sum)
    else:
        opt_cy = (by1 + by2) / 2.0 - sy1
        opt_cx = (bx1 + bx2) / 2.0 - sx1

    overflow_ratio = 1.0
    occlusion_ratio = 0.0
    occluded_px = 0
    margin_clearance_ratio = 0.0
    fill_ratio = 0.0
    centroid_offset = 1.0
    contrast_delta = 0.0
    halo_penalty = 0.0
    est_font_size = float(meta["font_size"]) if (meta and meta.get("font_size")) else 0.0

    if ink_px >= 10:
        if is_bubble and not use_bbox_only:
            outside_px = int(np.sum(ink_local & (~safe_local)))
        else:
            slack = max(12, int(min_dim * 0.25))
            allow = np.zeros_like(bmask_local, dtype=bool)
            ax1 = max(0, int(eval_bbox[0]) - slack - sx1)
            ay1 = max(0, int(eval_bbox[1]) - slack - sy1)
            ax2 = min(allow.shape[1], int(eval_bbox[2]) + slack - sx1)
            ay2 = min(allow.shape[0], int(eval_bbox[3]) + slack - sy1)
            allow[ay1:ay2, ax1:ax2] = True
            outside_px = int(np.sum(ink_local & (~allow)))
        overflow_ratio = outside_px / max(1, ink_px)

        # Real occlusion check against retained dark ink/artwork inside bright bubbles
        if np.any(dark_obs_local):
            if glyph_local is not None:
                occluded_px = int(np.sum(glyph_local & dark_obs_local))
                occlusion_ratio = occluded_px / max(1, int(np.sum(glyph_local)))
            else:
                k_occ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
                ink_zone = cv2.dilate(ink_local.astype(np.uint8), k_occ) > 0
                occluded_px = int(np.sum(ink_zone & dark_obs_local))
                occlusion_ratio = occluded_px / max(1, int(np.sum(ink_zone)))

        iy, ix = np.nonzero(ink_local)
        # Optical center: blend ink-mass centroid & glyph-bbox midpoint so trailing ellipses `……` don't skew vertical center
        ink_cx = 0.5 * (float(np.mean(ix)) + 0.5 * (float(ix.min()) + float(ix.max())))
        ink_cy = 0.5 * (float(np.mean(iy)) + 0.5 * (float(iy.min()) + float(iy.max())))
        # Use obstacle-carved extent when computing aspect ratio for normalization
        cy_m, cx_m = np.nonzero(bmask_for_center)
        eff_bw = float(cx_m.max() - cx_m.min() + 1) if cx_m.size > 0 else float(bw)
        eff_bh = float(cy_m.max() - cy_m.min() + 1) if cy_m.size > 0 else float(bh)
        eff_min = max(1.0, min(eff_bw, eff_bh))
        aspect = max(eff_bw / max(1.0, eff_bh), eff_bh / max(1.0, eff_bw))
        if group_aligned_top and not is_bubble:
            # Top-aligned unboxed monologue columns intentionally anchor at shared group top
            centroid_offset = abs(ink_cx - opt_cx) / max(1.0, eff_bw)
        elif aspect > 2.5:
            # Per-axis normalization for tall narrow shout bubbles & wide horizontal banners
            centroid_offset = math.hypot((ink_cx - opt_cx) / max(1.0, eff_bw), (ink_cy - opt_cy) / max(1.0, eff_bh))
        else:
            centroid_offset = math.hypot(ink_cx - opt_cx, ink_cy - opt_cy) / eff_min

        ink_w = float(ix.max() - ix.min() + 1)
        ink_h = float(iy.max() - iy.min() + 1)
        safe_area = max(1.0, float(np.sum(safe_local)))
        fill_ratio = (ink_w * ink_h) / safe_area

        if est_font_size <= 0:
            n_chars = max(1, len(re.sub(r"\s+", "", gt_text_clean)))
            est_font_size = math.sqrt((ink_w * ink_h) / max(1, n_chars)) * 0.85

        if is_bubble and not use_bbox_only:
            ink_dists = dist_map[ink_local]
            p5_dist = float(np.percentile(ink_dists, 5))
            margin_clearance_ratio = p5_dist / max(8.0, est_font_size)
        else:
            margin_clearance_ratio = 0.45

        ink_diffs = diff[ink_local]
        thr = float(np.percentile(ink_diffs, 60))
        core_mask = ink_local & (diff >= thr)
        if np.sum(core_mask) < 5:
            core_mask = ink_local
        contrast_delta = float(np.mean(np.abs(ren_gray[core_mask] - cln_gray[core_mask])))

        if is_bubble and bg_med > 240:
            mid_grey = ink_local & (ren_gray > 140) & (ren_gray < 235)
            mid_ratio = float(np.sum(mid_grey)) / max(1, ink_px)
            halo_penalty = max(0.0, (mid_ratio - 0.35) * 2.0)

    lines = meta.get("lines") if meta else None
    used_dir = meta.get("direction", gt_dir) if meta else gt_dir
    punct_shaped = bool(meta.get("vertical_punct_shaped", True)) if meta else True

    kinsoku_violations = 0
    single_punct_col = False
    semantic_splits = 0
    total_breaks = 0
    balance_cv = 0.0
    orphan_char_col = False

    if lines and isinstance(lines, list):
        clean_lines = [ln.strip() for ln in lines if ln and ln.strip()]
        if len(clean_lines) >= 2:
            lens = [len(ln) for ln in clean_lines]
            mean_l = sum(lens) / len(lens)
            std_l = math.sqrt(sum((x - mean_l) ** 2 for x in lens) / len(lens))
            balance_cv = std_l / max(1.0, mean_l)
            if lens[-1] == 1 and max(lens[:-1]) >= 3 and clean_lines[-1] not in ("？", "！", "…"):
                orphan_char_col = True

            for idx, ln in enumerate(clean_lines):
                if idx > 0 and ln[0] in FORBIDDEN_START:
                    kinsoku_violations += 1
                if idx < len(clean_lines) - 1 and ln[-1] in FORBIDDEN_END:
                    kinsoku_violations += 1
                if all(c in PUNCT_ONLY for c in ln) and len(clean_lines) >= 2:
                    if not all(c in PUNCT_ONLY or c.isspace() for c in gt_text_clean):
                        single_punct_col = True

            joined = "".join(clean_lines)
            # Record explicit translator break positions (`|`, `\n`, or whitespace in gt_text)
            explicit_breaks: set[int] = set()
            vis_pos = 0
            pending_sep = False
            for ch in gt_text:
                if ch in ("|", "｜", "\n", "\r", " ", "\t"):
                    if vis_pos > 0:
                        pending_sep = True
                else:
                    if pending_sep:
                        explicit_breaks.add(vis_pos)
                        pending_sep = False
                    vis_pos += 1

            spans = get_cjk_word_spans(joined)
            break_pos = set()
            acc = 0
            for ln in clean_lines[:-1]:
                acc += len(ln)
                break_pos.add(acc)
            total_breaks = len(break_pos)
            for bp in break_pos:
                if bp in explicit_breaks:
                    continue
                for s, e in spans:
                    if e - s >= 2 and s < bp < e:
                        semantic_splits += 1
                        break
        elif len(clean_lines) == 1:
            balance_cv = 0.0

    dir_ok = used_dir == gt_dir
    font_ratio = est_font_size / max(1.0, float(page_h))
    orig_font_px = gt_region.get("orig_font_px")
    orig_font_ratio = (
        round(float(orig_font_px) / max(14.0, float(page_h) * 0.0215), 2)
        if orig_font_px is not None and float(orig_font_px) > 0
        else None
    )

    hard_fails = []
    if ink_px < 15:
        hard_fails.append("missing_or_invisible_text")
    elif contrast_delta < 75 and occluded_px < 35:
        hard_fails.append("low_contrast_invisible")
    if overflow_ratio > 0.05:
        hard_fails.append("severe_overflow")
    if occlusion_ratio > 0.045 and occluded_px >= 35:
        hard_fails.append("text_occludes_artwork")
    if single_punct_col:
        hard_fails.append("orphan_punctuation_column")
    if not dir_ok:
        hard_fails.append("wrong_orientation")
    if JP_KANA_RE.search(gt_text_clean):
        hard_fails.append("untranslated_jp_kana")
    if MARKUP_LEAK_RE.search(gt_text_clean):
        hard_fails.append("markup_leak")

    return {
        "region_id": gt_region["id"],
        "style": gt_style,
        "has_bubble": is_bubble,
        "jp": gt_region.get("jp", ""),
        "zh": gt_text,
        "bbox": gt_bbox,
        "render_bbox": self_render_bbox,
        "ink_px": ink_px,
        "overflow_ratio": round(overflow_ratio, 4),
        "occlusion_ratio": round(occlusion_ratio, 4),
        "occluded_px": occluded_px,
        "overlap_with": [],
        "margin_clearance": round(margin_clearance_ratio, 3),
        "fill_ratio": round(fill_ratio, 3),
        "centroid_offset": round(centroid_offset, 3),
        "balance_cv": round(balance_cv, 3),
        "orphan_char_col": orphan_char_col,
        "kinsoku_violations": kinsoku_violations,
        "single_punct_col": single_punct_col,
        "semantic_splits": semantic_splits,
        "total_breaks": total_breaks,
        "dir_ok": dir_ok,
        "punct_shaped": punct_shaped,
        "font_size": round(est_font_size, 1),
        "font_ratio": round(font_ratio, 5),
        "orig_font_px": round(float(orig_font_px), 1) if orig_font_px is not None else None,
        "orig_font_ratio": orig_font_ratio,
        "residual_ink_px": residual_ink_px,
        "contrast_delta": round(contrast_delta, 1),
        "halo_penalty": round(halo_penalty, 3),
        "lines": lines,
        "hard_fails": hard_fails,
    }


def score_system(
    system_name: str,
    gt_data: Dict[str, Any],
    clean_dir: Path,
    mask_dir: Path,
    rendered_dir: Path,
    meta_path: Optional[Path],
    engineering_meta: Dict[str, Any],
) -> Dict[str, Any]:
    layout_meta = {}
    if meta_path and meta_path.exists():
        layout_meta = json.loads(meta_path.read_text(encoding="utf-8-sig"))

    all_regions = []
    page_harmonies = []
    per_page_scores = {}

    for page_id, page_info in gt_data["pages"].items():
        clean_path = clean_dir / f"{page_id}.png"
        eff_clean_dir = rendered_dir.parent / "effective_clean"
        if (eff_clean_dir / f"{page_id}.png").exists():
            clean_path = eff_clean_dir / f"{page_id}.png"
        mask_path = mask_dir / f"{page_id}_bubbles.png"
        ren_path = rendered_dir / f"{page_id}.png"
        if not ren_path.exists():
            ren_path = rendered_dir / f"{page_id}.jpg"
        if not ren_path.exists() or not clean_path.exists():
            continue

        clean_rgb = imread_unicode(clean_path, gray=False)
        ren_rgb = imread_unicode(ren_path, gray=False)
        if ren_rgb.shape != clean_rgb.shape:
            ren_rgb = cv2.resize(ren_rgb, (clean_rgb.shape[1], clean_rgb.shape[0]), interpolation=cv2.INTER_AREA)
        bmask = imread_unicode(mask_path, gray=True) if mask_path.exists() else np.zeros(clean_rgb.shape[:2], np.uint8)
        page_h, page_w = clean_rgb.shape[:2]

        # Load RGBA text layer alpha channel when available (enables exact black-on-black occlusion check)
        text_alpha = None
        layer_path = rendered_dir.parent / "text_layers" / f"{page_id}_text.png"
        if layer_path.is_file():
            try:
                tl = np.array(Image.open(layer_path).convert("RGBA"))
                if tl.shape[:2] == (page_h, page_w):
                    text_alpha = tl[:, :, 3]
            except Exception:
                text_alpha = None

        # Detect manga panels to isolate adjacent-panel text from overflow padding (e.g. page 108)
        try:
            from reading_order import detect_manga_panels

            panels = detect_manga_panels(clean_rgb)
        except Exception:
            panels = []

        # Match BubbleFit-CJK Rectangle-Distance Voronoi split for conjoined/double bubbles
        page_regions = page_info["regions"]
        split_masks = split_conjoined_bubble_masks(bmask, page_regions)

        page_meta = layout_meta.get(page_id, {})
        all_eff_boxes: List[List[int]] = []
        for reg in page_regions:
            rm = page_meta.get(str(reg["id"]))
            rb = rm.get("render_bbox") if (rm and isinstance(rm.get("render_bbox"), list) and len(rm["render_bbox"]) == 4) else None
            all_eff_boxes.append(rb or (reg.get("bbox_override") or reg["bbox"]))

        page_regs = []
        dlg_sizes = []
        for r_idx, reg in enumerate(page_regions):
            rmeta = page_meta.get(str(reg["id"]))
            bb = reg.get("bbox_override") or reg["bbox"]
            # Identify panels belonging to this region so all OTHER panels are strictly isolated
            own_panel_ids = set()
            if len(panels) >= 2:
                bb_area = max(1.0, float((bb[2] - bb[0]) * (bb[3] - bb[1])))
                best_pi, best_ov = -1, 0.0
                for pi, (px1, py1, px2, py2) in enumerate(panels):
                    ix = max(0, min(bb[2], px2) - max(bb[0], px1))
                    iy = max(0, min(bb[3], py2) - max(bb[1], py1))
                    ov = float(ix * iy)
                    if ov > best_ov:
                        best_ov = ov
                        best_pi = pi
                    if ov / bb_area >= 0.15:
                        own_panel_ids.add(pi)
                if best_pi >= 0:
                    own_panel_ids.add(best_pi)
            other_panels = [p for pi, p in enumerate(panels) if pi not in own_panel_ids] if own_panel_ids else []
            sib_boxes = [b for j, b in enumerate(all_eff_boxes) if j != r_idx]

            res = evaluate_region(
                ren_rgb,
                clean_rgb,
                bmask,
                reg,
                rmeta,
                page_h,
                custom_mask=split_masks.get(r_idx),
                text_alpha=text_alpha,
                other_panels=other_panels,
                sibling_boxes=sib_boxes,
            )
            res["page_id"] = page_id
            page_regs.append(res)
            all_regions.append(res)
            orig_px_r = reg.get("orig_font_px")
            base_body_h = max(14.0, float(page_h) * 0.0215)
            is_emph_r = (orig_px_r is not None) and (float(orig_px_r) >= base_body_h * 1.55)
            has_manual_sz = (reg.get("font_size") is not None) or (
                abs(float(reg.get("font_scale", 1.0) or 1.0) - 1.0) > 1e-3
            )
            if (
                reg.get("style", "dialogue") == "dialogue"
                and res["font_size"] > 0
                and not is_emph_r
                and not has_manual_sz
            ):
                dlg_sizes.append(res["font_size"])

        # Pairwise sibling rendered-text overlap check (e.g. overlapping phone article paragraphs)
        for i in range(len(page_regs)):
            bi = page_regs[i].get("render_bbox")
            if not bi:
                continue
            ix1, iy1, ix2, iy2 = bi[0] + 1, bi[1] + 1, bi[2] - 1, bi[3] - 1
            if ix2 <= ix1 or iy2 <= iy1:
                continue
            area_i = float((ix2 - ix1) * (iy2 - iy1))
            for j in range(i + 1, len(page_regs)):
                bj = page_regs[j].get("render_bbox")
                if not bj:
                    continue
                jx1, jy1, jx2, jy2 = bj[0] + 1, bj[1] + 1, bj[2] - 1, bj[3] - 1
                if jx2 <= jx1 or jy2 <= jy1:
                    continue
                ox1, oy1 = max(ix1, jx1), max(iy1, jy1)
                ox2, oy2 = min(ix2, jx2), min(iy2, jy2)
                if ox2 <= ox1 or oy2 <= oy1:
                    continue
                ov_area = float((ox2 - ox1) * (oy2 - oy1))
                min_area = max(1.0, min(area_i, float((jx2 - jx1) * (jy2 - jy1))))
                if ov_area >= 24.0 and (ov_area / min_area) >= 0.03:
                    if text_alpha is not None:
                        if int(np.sum(text_alpha[oy1:oy2, ox1:ox2] > 45)) < 16:
                            continue
                    for a_idx, b_idx in ((i, j), (j, i)):
                        other_id = page_regs[b_idx]["region_id"]
                        if other_id not in page_regs[a_idx]["overlap_with"]:
                            page_regs[a_idx]["overlap_with"].append(other_id)
                        if "text_overlap" not in page_regs[a_idx]["hard_fails"]:
                            page_regs[a_idx]["hard_fails"].append("text_overlap")

        if len(dlg_sizes) >= 2:
            m_sz = sum(dlg_sizes) / len(dlg_sizes)
            s_sz = math.sqrt(sum((x - m_sz) ** 2 for x in dlg_sizes) / len(dlg_sizes))
            cv_sz = s_sz / max(1.0, m_sz)
            ratio_sz = max(dlg_sizes) / max(1.0, min(dlg_sizes))
            page_harmonies.append(
                {"page_id": page_id, "cv": round(cv_sz, 3), "max_min_ratio": round(ratio_sz, 2), "sizes": dlg_sizes}
            )

        per_page_scores[page_id] = {
            "region_count": len(page_regs),
            "hard_fails": sum(len(r["hard_fails"]) for r in page_regs),
            "avg_overflow": round(sum(r["overflow_ratio"] for r in page_regs) / max(1, len(page_regs)), 4),
            "avg_offset": round(sum(r["centroid_offset"] for r in page_regs) / max(1, len(page_regs)), 3),
            "regions": page_regs,
        }

    return aggregate_qa_report(
        system_name=system_name,
        per_page_scores=per_page_scores,
        page_harmonies=page_harmonies,
        engineering_meta=engineering_meta,
    )


def _qa_natural_key(name: str) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(name))]


def aggregate_qa_report(
    system_name: str,
    per_page_scores: Dict[str, Dict[str, Any]],
    page_harmonies: List[Dict[str, Any]],
    engineering_meta: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Compute 6-dimension scores and aggregate key_metrics deterministically from per-page QA data."""
    engineering_meta = engineering_meta or {}
    ordered_pages = {k: per_page_scores[k] for k in sorted(per_page_scores.keys(), key=_qa_natural_key)}
    ordered_harmonies = sorted(
        [h for h in page_harmonies if h.get("page_id") in ordered_pages],
        key=lambda h: _qa_natural_key(str(h.get("page_id", ""))),
    )
    all_regions = [r for pdata in ordered_pages.values() for r in pdata.get("regions", [])]
    N = max(1, len(all_regions))

    ov_scores = [
        1.0 if r["overflow_ratio"] <= 0.005 else (0.0 if r["overflow_ratio"] >= 0.10 else max(0.0, 1.0 - (r["overflow_ratio"] - 0.005) / 0.095))
        for r in all_regions
    ]
    d1_overflow = 12.0 * (sum(ov_scores) / N)

    mc_scores = [
        1.0 if r["margin_clearance"] >= 0.25 else (0.0 if r["margin_clearance"] <= 0.05 else (r["margin_clearance"] - 0.05) / 0.20)
        for r in all_regions
    ]
    d1_margin = 7.0 * (sum(mc_scores) / N)

    fill_scores = []
    for r in all_regions:
        fr = r["fill_ratio"]
        if 0.22 <= fr <= 0.72:
            fill_scores.append(1.0)
        elif fr < 0.22:
            fill_scores.append(max(0.0, (fr - 0.06) / 0.16))
        else:
            fill_scores.append(max(0.0, 1.0 - (fr - 0.72) / 0.35))
    d1_fill = 6.0 * (sum(fill_scores) / N)
    dim1 = d1_overflow + d1_margin + d1_fill

    off_scores = [
        1.0 if r["centroid_offset"] <= 0.07 else (0.0 if r["centroid_offset"] >= 0.28 else 1.0 - (r["centroid_offset"] - 0.07) / 0.21)
        for r in all_regions
    ]
    d2_center = 12.0 * (sum(off_scores) / N)

    bal_scores = []
    for r in all_regions:
        s = max(0.0, 1.0 - max(0.0, r["balance_cv"] - 0.12) / 0.45)
        if r["orphan_char_col"]:
            s *= 0.45
        bal_scores.append(s)
    d2_balance = 8.0 * (sum(bal_scores) / N)
    dim2 = d2_center + d2_balance

    total_kinsoku = sum(r["kinsoku_violations"] for r in all_regions)
    total_single_punct = sum(1 for r in all_regions if r["single_punct_col"])
    kinsoku_rate = (total_kinsoku + 2.0 * total_single_punct) / N
    d3_kinsoku = max(0.0, 8.0 * (1.0 - min(1.0, kinsoku_rate / 0.12)))

    tot_breaks = sum(r["total_breaks"] for r in all_regions)
    tot_splits = sum(r["semantic_splits"] for r in all_regions)
    split_rate = tot_splits / max(1, tot_breaks)
    if split_rate <= 0.08:
        d3_sem = 6.0
    elif split_rate >= 0.45:
        d3_sem = 0.5
    else:
        d3_sem = 6.0 - 5.5 * ((split_rate - 0.08) / 0.37)

    dir_rate = sum(1 for r in all_regions if r["dir_ok"]) / N
    punct_rate = sum(1 for r in all_regions if r["punct_shaped"]) / N
    d3_orient = 3.5 * dir_rate + 2.5 * punct_rate
    dim3 = d3_kinsoku + d3_sem + d3_orient

    read_scores = [
        1.0 if r["font_ratio"] >= 0.0135 else (0.0 if r["font_ratio"] <= 0.007 else (r["font_ratio"] - 0.007) / 0.0065)
        for r in all_regions
    ]
    d4_read = 7.0 * (sum(read_scores) / N)

    if ordered_harmonies:
        avg_cv = sum(p["cv"] for p in ordered_harmonies) / len(ordered_harmonies)
        if avg_cv <= 0.14:
            d4_harm = 8.0
        elif avg_cv >= 0.42:
            d4_harm = 1.0
        else:
            d4_harm = 8.0 - 7.0 * ((avg_cv - 0.14) / 0.28)
    else:
        avg_cv = 0.0
        d4_harm = 6.0
    dim4 = d4_read + d4_harm

    con_scores = []
    for r in all_regions:
        c = min(1.0, max(0.0, (r["contrast_delta"] - 60.0) / 140.0))
        c = max(0.0, c - r["halo_penalty"] * 0.35)
        if r["ink_px"] < 15:
            c = 0.0
        con_scores.append(c)
    d5_contrast = 6.0 * (sum(con_scores) / N)
    d5_clean = float(engineering_meta.get("cleanliness_score", 3.9))
    dim5 = d5_contrast + d5_clean
    dim6 = float(engineering_meta.get("automation_score", 9.8))

    total_score = round(dim1 + dim2 + dim3 + dim4 + dim5 + dim6, 2)
    total_hard_fails = sum(len(r["hard_fails"]) for r in all_regions)

    return {
        "system": system_name,
        "total_score": total_score,
        "dimensions": {
            "D1_boundary_fit_25": round(dim1, 2),
            "D2_center_balance_20": round(dim2, 2),
            "D3_cjk_typography_20": round(dim3, 2),
            "D4_size_harmony_15": round(dim4, 2),
            "D5_contrast_clean_10": round(dim5, 2),
            "D6_batch_workflow_10": round(dim6, 2),
        },
        "key_metrics": {
            "regions_evaluated": len(all_regions),
            "hard_fail_count": total_hard_fails,
            "avg_overflow_pct": round(100.0 * sum(r["overflow_ratio"] for r in all_regions) / N, 2),
            "occlusion_fail_count": sum(1 for r in all_regions if "text_occludes_artwork" in r["hard_fails"]),
            "overlap_fail_count": sum(1 for r in all_regions if "text_overlap" in r["hard_fails"]),
            "avg_margin_clearance": round(sum(r["margin_clearance"] for r in all_regions) / N, 3),
            "avg_fill_ratio": round(sum(r["fill_ratio"] for r in all_regions) / N, 3),
            "avg_centroid_offset": round(sum(r["centroid_offset"] for r in all_regions) / N, 3),
            "kinsoku_violations": total_kinsoku,
            "single_punct_cols": total_single_punct,
            "orphan_char_cols": sum(1 for r in all_regions if r["orphan_char_col"]),
            "semantic_split_pct": round(100.0 * split_rate, 1),
            "orientation_acc_pct": round(100.0 * dir_rate, 1),
            "avg_page_font_cv": round(avg_cv, 3),
            "avg_contrast_delta": round(sum(r["contrast_delta"] for r in all_regions) / N, 1),
        },
        "page_harmonies": ordered_harmonies,
        "pages": ordered_pages,
    }


def merge_qa_reports(
    existing_report: Dict[str, Any],
    new_report: Dict[str, Any],
    updated_pages: Optional[List[str]] = None,
    valid_pages: Optional[set[str]] = None,
) -> Dict[str, Any]:
    """Merge a partial-page QA report into an existing full-volume QA report and recompute metrics."""
    merged_pages: Dict[str, Dict[str, Any]] = dict(existing_report.get("pages", {}))
    if valid_pages is not None:
        merged_pages = {k: v for k, v in merged_pages.items() if k in valid_pages}

    new_pages = new_report.get("pages", {})
    if updated_pages is not None:
        update_set = set(updated_pages)
        for pid in update_set:
            if pid in new_pages:
                merged_pages[pid] = new_pages[pid]
    else:
        update_set = set(new_pages.keys())
        for pid, pdata in new_pages.items():
            merged_pages[pid] = pdata

    harmony_map: Dict[str, Dict[str, Any]] = {}
    for h in existing_report.get("page_harmonies", []):
        pid = h.get("page_id")
        if pid in merged_pages and pid not in update_set:
            harmony_map[str(pid)] = h
    for h in new_report.get("page_harmonies", []):
        pid = h.get("page_id")
        if pid in merged_pages and (updated_pages is None or pid in update_set):
            harmony_map[str(pid)] = h

    eng_meta = {
        "cleanliness_score": 3.9,
        "automation_score": float(new_report.get("dimensions", {}).get("D6_batch_workflow_10", 9.8)),
    }
    sys_name = str(new_report.get("system") or existing_report.get("system") or "BubbleFit-CJK")
    return aggregate_qa_report(
        system_name=sys_name,
        per_page_scores=merged_pages,
        page_harmonies=list(harmony_map.values()),
        engineering_meta=eng_meta,
    )


def build_agent_qa_summary(qa_report: Dict[str, Any]) -> Dict[str, Any]:
    """Convert raw QA report into a concise, actionable Agent defect list + production yield KPIs."""
    issues: List[Dict[str, Any]] = []
    total_bubbles = 0
    passed_bubbles = 0
    total_pages = 0
    zero_touch_pages = 0

    for page_id, pdata in qa_report.get("pages", {}).items():
        total_pages += 1
        p_all_pass = True
        for r in pdata.get("regions", []):
            total_bubbles += 1
            ov = r["overflow_ratio"]
            occ = float(r.get("occlusion_ratio", 0.0))
            occ_px = int(r.get("occluded_px", 0))
            off = r["centroid_offset"]
            passed = (
                len(r["hard_fails"]) == 0
                and ov <= 0.015
                and not (occ > 0.018 and occ_px >= 18)
                and off <= 0.15
                and r["kinsoku_violations"] == 0
                and (not r["single_punct_col"])
                and r["contrast_delta"] >= 95
                and r["font_ratio"] >= 0.011
            )
            if passed:
                passed_bubbles += 1
            else:
                p_all_pass = False

            reasons: List[str] = list(r["hard_fails"])
            hints: List[str] = []

            if "untranslated_jp_kana" in reasons:
                hints.append("译文含残留日文假名，请完整翻译为中文或若为拟声词则设 skip: true")
            if "markup_leak" in reasons:
                hints.append("译文含标记残留（如 **/[BR]/TODO），请清理")
            if "text_occludes_artwork" in reasons:
                hints.append(f"译文遮挡原图元素/保留印刷字({occ*100:.1f}%, {occ_px}px)：请用 bbox_override + use_bbox_only 或 offset_xy 避让原图元素")
            elif occ > 0.018 and occ_px >= 18:
                reasons.append("mild_occlusion")
                hints.append(f"轻微遮挡原图元素({occ*100:.1f}%)：建议微调 offset_xy 或 bbox_override 避让")
            if "text_overlap" in reasons:
                ov_ids = r.get("overlap_with") or []
                hints.append(f"与同页区域 {ov_ids} 发生叠字：请检查 bbox_override / font_scale / angle 或拆开落版区")
            if ov > 0.05:
                hints.append(f"严重溢出({ov*100:.1f}%)：建议精简译文字数、加 '|' 断句、或设 font_scale: 0.85；若非对话则设 skip: true")
            elif ov > 0.015:
                reasons.append("mild_overflow")
                hints.append(f"轻微贴边/溢出({ov*100:.1f}%)：可精简1-2字或设 font_scale: 0.90")
            if off > 0.15:
                reasons.append("off_center")
                hints.append(f"视觉偏心(offset={off:.2f})：可检查 direction/bbox 或用 offset_xy 微调")
            if r["font_ratio"] < 0.011:
                reasons.append("tiny_font")
                hints.append(f"字号偏小({r['font_size']}px)：建议精简译文字数或确认是否为极小背景字(skip: true)")
            if r["kinsoku_violations"] > 0:
                reasons.append("kinsoku_violation")
                hints.append("出现避头尾标点，请调整标点或在合适处插入 '|'")
            if r["single_punct_col"]:
                hints.append("标点单独成列，请精简标点（如去掉多余省略号）或缩短前文")
            if r["contrast_delta"] < 95 and "low_contrast_invisible" not in reasons and "missing_or_invisible_text" not in reasons:
                reasons.append("low_contrast")
                hints.append("对比度偏低，可尝试设置 stroke: 'white' 或 'black' 或 ink_color")
            if r["semantic_splits"] > 0:
                reasons.append("semantic_split")
                hints.append("存在跨列拆词，建议在译文词界插入 '|' 软断句符")
            if r["orphan_char_col"]:
                reasons.append("orphan_char_col")
                hints.append("末列仅剩1个孤立字，建议增删1字或加 '|' 平衡列长")
            res_ink = int(r.get("residual_ink_px", 0) or 0)
            if (
                r["has_bubble"]
                and res_ink >= 24
                and "text_occludes_artwork" not in reasons
                and "mild_occlusion" not in reasons
            ):
                reasons.append("residual_bubble_ink")
                hints.append(f"白气泡内存在未消暗色元素({res_ink}px)：请复核是否为残留假名/省略号（若是请用 bbox_override 扩大消字范围，若为汗滴/表情画则忽略）")
            vis_zh_len = len(re.sub(r"[\s|｜]+", "", str(r.get("zh", ""))))
            if r["has_bubble"] and r["fill_ratio"] < 0.14 and 1 <= vis_zh_len <= 5:
                reasons.append("underfilled_bubble")
                hints.append(f"气泡填充率偏低({r['fill_ratio']*100:.1f}%)：可核对原图字号，必要时调大 font_scale/font_size 或切 shout")
            ofr = r.get("orig_font_ratio")
            opx = r.get("orig_font_px")
            if ofr is not None and opx is not None and ofr >= 1.60 and r["font_size"] < opx * 0.52 and r["fill_ratio"] < 0.35:
                reasons.append("size_mismatch_with_raw")
                hints.append(f"渲染字号({r['font_size']}px)远小于原稿字号({opx}px)：建议核对是否应改用 shout/title 或增大 font_scale")

            if reasons:
                is_hard = len(r["hard_fails"]) > 0
                is_fail = not passed
                severity = "HARD_FAIL" if is_hard else ("FAIL" if is_fail else "STYLE_HINT")
                rank = (
                    (1000 if is_hard else (300 if is_fail else 50))
                    + ov * 500.0
                    + max(0.0, off - 0.12) * 150.0
                    + r["semantic_splits"] * 15.0
                )
                issue_obj: Dict[str, Any] = {
                    "page_id": page_id,
                    "id": r["region_id"],
                    "severity": severity,
                    "reasons": reasons,
                    "in_bubble": r["has_bubble"],
                    "style": r["style"],
                    "jp": r.get("jp", ""),
                    "zh": r.get("zh", ""),
                    "rendered_lines": r.get("lines") or [],
                    "font_size": r["font_size"],
                    "fill_ratio": r["fill_ratio"],
                    "overflow_pct": round(ov * 100.0, 2),
                    "occlusion_pct": round(occ * 100.0, 2),
                    "overlap_with": r.get("overlap_with") or [],
                    "centroid_offset": r["centroid_offset"],
                    "contrast_delta": r["contrast_delta"],
                    "bbox": r.get("bbox"),
                    "suggested_fix": "；".join(hints) if hints else "检查渲染效果",
                    "_rank": round(rank, 2),
                }
                if opx is not None:
                    issue_obj["orig_font_px"] = opx
                if res_ink > 0:
                    issue_obj["residual_ink_px"] = res_ink
                issues.append(issue_obj)

        if p_all_pass:
            zero_touch_pages += 1

    issues.sort(key=lambda x: x["_rank"], reverse=True)
    hard_fails = [x for x in issues if x["severity"] == "HARD_FAIL"]
    fails = [x for x in issues if x["severity"] in ("HARD_FAIL", "FAIL")]
    style_hints = [x for x in issues if x["severity"] == "STYLE_HINT"]

    bpass = round(100.0 * passed_bubbles / max(1, total_bubbles), 1)
    pzero = round(100.0 * zero_touch_pages / max(1, total_pages), 1)
    verdict = "PASS" if (len(hard_fails) == 0 and bpass >= 90.0) else "NEEDS_REWORK"

    for item in issues:
        item.pop("_rank", None)

    return {
        "verdict": verdict,
        "total_score": qa_report["total_score"],
        "bubble_pass_rate_pct": bpass,
        "page_zero_touch_rate_pct": pzero,
        "pages_evaluated": total_pages,
        "bubbles_evaluated": total_bubbles,
        "hard_fail_count": len(hard_fails),
        "fail_count": len(fails),
        "style_hint_count": len(style_hints),
        "key_metrics": qa_report["key_metrics"],
        "issues_to_fix": fails,
        "style_hints": style_hints[:20],
    }


def _load_label_font(size: int) -> ImageFont.FreeTypeFont:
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


def render_defects_contact_sheet(
    issues: List[Dict[str, Any]],
    raw_dir: Path,
    rendered_dir: Path,
    out_path: Path,
    max_items: int = 16,
) -> Optional[Path]:
    """Generate a high-clarity Raw vs Rendered side-by-side contact sheet for flagged bubbles."""
    items = [it for it in issues if it.get("bbox")][:max_items]
    if not items:
        return None

    tile_w, tile_h = 300, 260
    header_h = 54
    pair_w = tile_w * 2 + 12
    row_h = tile_h + header_h + 10
    cols = 2 if len(items) >= 4 else 1
    rows = math.ceil(len(items) / cols)
    pad = 14

    canvas_w = cols * pair_w + (cols + 1) * pad
    canvas_h = rows * row_h + (rows + 1) * pad + 36
    canvas = Image.new("RGB", (canvas_w, canvas_h), (245, 246, 250))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_label_font(18)
    f_lbl = _load_label_font(13)
    f_sub = _load_label_font(11)

    draw.text(
        (pad, 8),
        f"QA Defect Audit Sheet ({len(items)} flagged bubbles — Left: RAW | Right: RENDERED)",
        fill=(25, 28, 36),
        font=f_title,
    )

    raw_cache: Dict[str, Image.Image] = {}
    ren_cache: Dict[str, Image.Image] = {}

    def get_raw(pid: str) -> Optional[Image.Image]:
        if pid not in raw_cache:
            cands = list(raw_dir.glob(f"{pid}.*"))
            raw_cache[pid] = Image.open(cands[0]).convert("RGB") if cands else None
        return raw_cache[pid]

    def get_ren(pid: str) -> Optional[Image.Image]:
        if pid not in ren_cache:
            p = rendered_dir / f"{pid}.png"
            if not p.exists():
                p = rendered_dir / f"{pid}.jpg"
            ren_cache[pid] = Image.open(p).convert("RGB") if p.exists() else None
        return ren_cache[pid]

    def fit_crop(im: Image.Image, bbox: List[int], tw: int, th: int) -> Image.Image:
        W, H = im.size
        x1, y1, x2, y2 = bbox
        bw, bh = max(1, x2 - x1), max(1, y2 - y1)
        m = max(24, int(max(bw, bh) * 0.45))
        cx1, cy1 = max(0, x1 - m), max(0, y1 - m)
        cx2, cy2 = min(W, x2 + m), min(H, y2 + m)
        crop = im.crop((cx1, cy1, cx2, cy2))
        scale = min(tw / max(1, crop.width), th / max(1, crop.height))
        nw, nh = max(1, int(crop.width * scale)), max(1, int(crop.height * scale))
        crop = crop.resize((nw, nh), Image.Resampling.LANCZOS)
        bg = Image.new("RGB", (tw, th), (230, 232, 238))
        bg.paste(crop, ((tw - nw) // 2, (th - nh) // 2))
        return bg

    for idx, it in enumerate(items):
        r_i = idx // cols
        c_i = idx % cols
        ox = pad + c_i * (pair_w + pad)
        oy = 36 + pad + r_i * (row_h + pad)

        sev = it["severity"]
        hdr_bg = (190, 38, 38) if sev == "HARD_FAIL" else ((205, 115, 20) if sev == "FAIL" else (60, 105, 165))
        draw.rectangle((ox, oy, ox + pair_w, oy + header_h), fill=hdr_bg)
        tags = ",".join(it["reasons"][:3])
        draw.text(
            (ox + 8, oy + 4),
            f"[{sev}] {it['page_id']} #{it['id']} | {tags} | ov={it['overflow_pct']}% off={it['centroid_offset']}",
            fill=(255, 255, 255),
            font=f_lbl,
        )
        zh_short = it.get("zh", "").replace("\n", " ")[:34]
        jp_short = it.get("jp", "").replace("\n", " ")[:24]
        draw.text(
            (ox + 8, oy + 26),
            f"JP: {jp_short}  ->  ZH: {zh_short}",
            fill=(248, 248, 248),
            font=f_sub,
        )

        raw_im = get_raw(it["page_id"])
        ren_im = get_ren(it["page_id"])
        y_img = oy + header_h + 4
        if raw_im is not None:
            canvas.paste(fit_crop(raw_im, it["bbox"], tile_w, tile_h), (ox, y_img))
        if ren_im is not None:
            canvas.paste(fit_crop(ren_im, it["bbox"], tile_w, tile_h), (ox + tile_w + 12, y_img))
        draw.rectangle((ox, y_img, ox + tile_w, y_img + tile_h), outline=(140, 145, 155), width=1)
        draw.rectangle((ox + tile_w + 12, y_img, ox + pair_w, y_img + tile_h), outline=hdr_bg, width=2)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)
    return out_path
