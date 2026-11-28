"""Panel-aware Japanese manga reading-order sorter (RTL + TTB).

Uses hybrid XY-Cut white-gutter partitioning + frame-contour fallback to detect
manga panels without requiring extra deep-learning weights, then sorts detected
text regions panel-by-panel (top-to-bottom tiers, right-to-left columns) and
within each panel via geometric dominance DAG + aspect-aware tie-breaking.
"""
from __future__ import annotations

from collections import deque
from typing import Any, Dict, List, Tuple

import cv2
import numpy as np


def _find_gutter_runs(ink_ratio_1d: np.ndarray, max_ink: float, min_gap: int) -> List[Tuple[int, int]]:
    """Return list of (start, end) continuous gutter intervals where ink ratio <= max_ink."""
    is_gap = ink_ratio_1d <= max_ink
    if not np.any(is_gap):
        return []
    padded = np.concatenate(([False], is_gap, [False]))
    edges = np.flatnonzero(np.diff(padded.astype(np.int8)) != 0)
    runs: List[Tuple[int, int]] = []
    for s, e in zip(edges[0::2], edges[1::2]):
        if (e - s) >= min_gap:
            runs.append((int(s), int(e)))
    return runs


def _trim_outer_margins(ink_bin: np.ndarray, box: Tuple[int, int, int, int]) -> Tuple[int, int, int, int]:
    x1, y1, x2, y2 = box
    sub = ink_bin[y1:y2, x1:x2]
    if sub.size == 0:
        return box
    ys, xs = np.nonzero(sub)
    if xs.size == 0:
        return box
    return (x1 + int(xs.min()), y1 + int(ys.min()), x1 + int(xs.max()) + 1, y1 + int(ys.max()) + 1)


def _xy_cut_panels(
    ink_bin: np.ndarray,
    box: Tuple[int, int, int, int],
    page_w: int,
    page_h: int,
    depth: int = 0,
    max_depth: int = 4,
) -> List[Tuple[int, int, int, int]]:
    """Recursively partition page into reading-order panels (top->bottom, right->left)."""
    box = _trim_outer_margins(ink_bin, box)
    x1, y1, x2, y2 = box
    bw, bh = x2 - x1, y2 - y1
    if depth >= max_depth or bw < max(40, int(page_w * 0.14)) or bh < max(40, int(page_h * 0.10)):
        return [box]

    sub = ink_bin[y1:y2, x1:x2]
    min_h_gap = max(4, int(round(page_h * 0.0055)))
    min_v_gap = max(4, int(round(page_w * 0.0055)))
    min_tier_h = max(36, int(round(page_h * 0.09)))
    min_col_w = max(36, int(round(page_w * 0.12)))

    # 1. Try horizontal white gutters first (manga tiers: TOP -> BOTTOM)
    row_ink = np.mean(sub > 0, axis=1)
    h_gaps = _find_gutter_runs(row_ink, max_ink=0.018, min_gap=min_h_gap)
    # Keep interior gaps that produce non-trivial top and bottom pieces
    valid_h_cuts = [int((s + e) // 2) for s, e in h_gaps if s >= min_tier_h and (bh - e) >= min_tier_h]
    if valid_h_cuts:
        pts = [0] + valid_h_cuts + [bh]
        children: List[Tuple[int, int, int, int]] = []
        for a, b in zip(pts[:-1], pts[1:]):
            if b - a >= min_tier_h * 0.7:
                children.extend(_xy_cut_panels(ink_bin, (x1, y1 + a, x2, y1 + b), page_w, page_h, depth + 1, max_depth))
        if len(children) >= 2:
            return children

    # 2. Try vertical white gutters (within a tier: RIGHT -> LEFT!)
    col_ink = np.mean(sub > 0, axis=0)
    v_gaps = _find_gutter_runs(col_ink, max_ink=0.018, min_gap=min_v_gap)
    valid_v_cuts = [int((s + e) // 2) for s, e in v_gaps if s >= min_col_w and (bw - e) >= min_col_w]
    if valid_v_cuts:
        pts = [0] + valid_v_cuts + [bw]
        slices = [(x1 + a, y1, x1 + b, y2) for a, b in zip(pts[:-1], pts[1:]) if (b - a) >= min_col_w * 0.7]
        # Manga reads RIGHT column first, LEFT column second!
        slices.reverse()
        children = []
        for sl in slices:
            children.extend(_xy_cut_panels(ink_bin, sl, page_w, page_h, depth + 1, max_depth))
        if len(children) >= 2:
            return children

    return [box]


def _contour_panel_fallback(gray: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Fallback for dark-gutter or bleed pages using enclosed frame contours."""
    H, W = gray.shape[:2]
    page_area = float(H * W)
    # Detect dark ink/frame connected components
    ink = (gray < 235).astype(np.uint8) * 255
    k = max(3, int(round(min(H, W) * 0.004)) | 1)
    closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((k, k), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes: List[Tuple[int, int, int, int]] = []
    for cnt in contours:
        x, y, w, h = cv2.boundingRect(cnt)
        area = float(w * h)
        if area < page_area * 0.035 or area > page_area * 0.88:
            continue
        if w < W * 0.14 or h < H * 0.09:
            continue
        boxes.append((x, y, x + w, y + h))
    if len(boxes) < 2:
        return [(0, 0, W, H)]
    # Sort detected frame boxes in manga tier order (top->bottom tiers, right->left inside tier)
    return _sort_boxes_manga_order(boxes, (0, 0, W, H))


def _sort_boxes_manga_order(
    boxes: List[Tuple[int, int, int, int]],
    container: Tuple[int, int, int, int],
) -> List[Tuple[int, int, int, int]]:
    """Sort arbitrary boxes inside a container using Japanese manga RTL+TTB dominance DAG."""
    n = len(boxes)
    if n <= 1:
        return list(boxes)

    cx1, cy1, cx2, cy2 = container
    cw = max(1.0, float(cx2 - cx1))
    ch = max(1.0, float(cy2 - cy1))
    wide_container = cw >= ch * 1.15

    # Tie-breaker priority (smaller = read earlier)
    def base_score(b: Tuple[int, int, int, int]) -> float:
        bx1, by1, bx2, by2 = b
        mx = 0.5 * (bx1 + bx2)
        my = 0.5 * (by1 + by2)
        xr = 1.0 - (mx - cx1) / cw  # 0 at right, 1 at left
        yr = (my - cy1) / ch        # 0 at top, 1 at bottom
        if wide_container:
            return 1.35 * xr + 0.65 * yr
        return 0.72 * xr + 1.28 * yr

    adj: List[List[int]] = [[] for _ in range(n)]
    indeg = [0] * n

    for i in range(n):
        ax1, ay1, ax2, ay2 = boxes[i]
        aw, ah = max(1, ax2 - ax1), max(1, ay2 - ay1)
        acx, acy = 0.5 * (ax1 + ax2), 0.5 * (ay1 + ay2)
        for j in range(n):
            if i == j:
                continue
            bx1, by1, bx2, by2 = boxes[j]
            bw, bh = max(1, bx2 - bx1), max(1, by2 - by1)
            bcx, bcy = 0.5 * (bx1 + bx2), 0.5 * (by1 + by2)

            v_ov = min(ay2, by2) - max(ay1, by1)
            h_ov = min(ax2, bx2) - max(ax1, bx1)
            min_h = min(ah, bh)
            min_w = min(aw, bw)

            # Case 1: i is strictly ABOVE j (and either horizontally overlaps OR is to the right of j)
            above = (ay2 <= by1 + 0.18 * min_h) and (h_ov > -0.15 * min_w or acx >= bcx - 0.12 * cw)
            # Case 2: i is strictly RIGHT of j (and vertically overlaps, or is above j)
            right_of = (ax1 >= bx2 - 0.18 * min_w) and (v_ov > -0.15 * min_h or acy <= bcy + 0.12 * ch)

            if above or right_of:
                adj[i].append(j)
                indeg[j] += 1

    # Kahn's topological sort breaking ties by base_score (with graceful cycle breaking)
    scores = [base_score(b) for b in boxes]
    ordered_idx: List[int] = []
    used = [False] * n

    while len(ordered_idx) < n:
        ready = [i for i in range(n) if not used[i] and indeg[i] == 0]
        if ready:
            pick = min(ready, key=lambda idx: scores[idx])
        else:
            # Break cycle cleanly by picking lowest remaining indeg then base_score
            rem = [i for i in range(n) if not used[i]]
            pick = min(rem, key=lambda idx: (indeg[idx], scores[idx]))
        used[pick] = True
        ordered_idx.append(pick)
        for nxt in adj[pick]:
            if not used[nxt]:
                indeg[nxt] = max(0, indeg[nxt] - 1)

    return [boxes[i] for i in ordered_idx]


def detect_manga_panels(raw_rgb: np.ndarray) -> List[Tuple[int, int, int, int]]:
    """Detect ordered manga panels [(x1, y1, x2, y2), ...] on a raw RGB manga page."""
    gray = cv2.cvtColor(raw_rgb, cv2.COLOR_RGB2GRAY)
    H, W = gray.shape[:2]

    # Build clean ink binary image (ignoring tiny JPEG dust)
    ink_bin = (gray < 236).astype(np.uint8)
    k_open = cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2))
    ink_bin = cv2.morphologyEx(ink_bin, cv2.MORPH_OPEN, k_open)

    panels = _xy_cut_panels(ink_bin, (0, 0, W, H), W, H, depth=0, max_depth=4)
    if len(panels) <= 1:
        fb = _contour_panel_fallback(gray)
        if len(fb) >= 2:
            panels = fb
    return panels


def sort_regions_reading_order(
    raw_rgb: np.ndarray,
    regions: List[Dict[str, Any]],
) -> Tuple[List[Dict[str, Any]], List[Tuple[int, int, int, int]]]:
    """Sort regions into Japanese manga reading order and attach 1-based `panel_id`.

    Returns (sorted_regions, panels).
    """
    if not regions:
        return [], []

    H, W = raw_rgb.shape[:2]
    panels = detect_manga_panels(raw_rgb)
    if not panels:
        panels = [(0, 0, W, H)]

    # Assign each region to its best matching panel (max intersection area, fallback nearest center)
    panel_buckets: Dict[int, List[Dict[str, Any]]] = {pi: [] for pi in range(len(panels))}
    for reg in regions:
        rx1, ry1, rx2, ry2 = reg["bbox"]
        rcx, rcy = 0.5 * (rx1 + rx2), 0.5 * (ry1 + ry2)
        best_pi = -1
        best_ov = 0.0
        for pi, (px1, py1, px2, py2) in enumerate(panels):
            ix = max(0, min(rx2, px2) - max(rx1, px1))
            iy = max(0, min(ry2, py2) - max(ry1, py1))
            ov = float(ix * iy)
            if ov > best_ov:
                best_ov = ov
                best_pi = pi
        if best_pi < 0:
            # Nearest panel box distance
            best_d = 1e18
            for pi, (px1, py1, px2, py2) in enumerate(panels):
                dx = max(px1 - rcx, 0.0, rcx - px2)
                dy = max(py1 - rcy, 0.0, rcy - py2)
                d = dx * dx + dy * dy
                if d < best_d:
                    best_d = d
                    best_pi = pi
        panel_buckets[best_pi].append(reg)

    sorted_regions: List[Dict[str, Any]] = []
    for pi, pbox in enumerate(panels):
        bucket = panel_buckets[pi]
        if not bucket:
            continue
        if len(bucket) == 1:
            ordered_bucket = bucket
        else:
            b_tuples = [tuple(int(v) for v in r["bbox"]) for r in bucket]
            # Sort indices via dominance DAG inside this panel
            sorted_tuples = _sort_boxes_manga_order(b_tuples, pbox)
            # Map back cleanly preserving duplicate-bbox safety
            remaining = list(range(len(bucket)))
            ordered_bucket = []
            for bt in sorted_tuples:
                for ri in remaining:
                    if b_tuples[ri] == bt:
                        ordered_bucket.append(bucket[ri])
                        remaining.remove(ri)
                        break
        for r in ordered_bucket:
            r_copy = dict(r)
            r_copy["panel_id"] = pi + 1
            sorted_regions.append(r_copy)

    return sorted_regions, panels
