"""MTU subprocess entry point for detector-mask capture and selective cleanup."""

from __future__ import annotations

import argparse
import asyncio
import gc
import json
import runpy
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np


class CTDMask:
    def __init__(self, model_path, device="cuda"):
        import onnxruntime as ort
        from manga_translator.utils.onnx_runtime import create_inference_session, create_session_options

        opts = create_session_options(ort, intra_op_num_threads=3)
        cuda_opts = {"arena_extend_strategy": "kSameAsRequested"} if device == "cuda" else None
        self.session, self.device = create_inference_session(
            ort,
            model_path,
            device="cuda" if device == "cuda" else "cpu",
            sess_options=opts,
            cuda_options=cuda_opts,
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = next((out.name for out in self.session.get_outputs() if out.shape == [1, 1, 1024, 1024]), None)
        if self.output_name is None:
            raise ValueError(f"Invalid CTD segmentation output: {model_path}")

    def close(self):
        self.session = None

    def _score(self, bgr):
        from manga_translator.detection.ctd_utils.utils.imgproc_utils import letterbox

        sized, _, (dw, dh) = letterbox(bgr, new_shape=1024, auto=False, stride=64)
        tensor = cv2.dnn.blobFromImage(sized, scalefactor=1 / 255.0, size=(1024, 1024))
        score = self.session.run([self.output_name], {self.input_name: tensor})[0][0, 0]
        return score[:1024 - dh, :1024 - dw]

    def __call__(self, rgb):
        height, width = rgb.shape[:2]
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        score = (self._score(bgr).clip(0, 1) * 255).astype(np.uint8)
        return cv2.resize(score, (width, height), interpolation=cv2.INTER_LINEAR)


@dataclass
class RegionMask:
    region_id: int
    box: tuple[int, int, int, int]
    mask: np.ndarray
    core: np.ndarray
    guard: np.ndarray
    route: str
    fill_color: Optional[np.ndarray] = None


def ellipse(radius):
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (radius * 2 + 1, radius * 2 + 1))


def window(box, shape, pad=0):
    x1, y1, x2, y2 = box
    h, w = shape[:2]
    return max(0, x1 - pad), max(0, y1 - pad), min(w, x2 + pad), min(h, y2 + pad)


def slices(box):
    x1, y1, x2, y2 = box
    return np.s_[y1:y2, x1:x2]


def geometry(region, shape, extra_pad=0):
    bbox = tuple(int(v) for v in region["bbox"])
    lines = [np.asarray(line, dtype=np.float32) for line in region.get("lines", []) if len(line) >= 3]
    widths = [min(cv2.minAreaRect(line)[1]) for line in lines]
    width = float(np.median(widths)) if widths else min(bbox[2] - bbox[0], bbox[3] - bbox[1])
    margin = min(18, max(8, round(width * 0.32)))
    win_pad = max(margin, int(extra_pad))
    bounds = window(bbox, shape, win_pad)
    x1, y1, x2, y2 = bounds
    polygon = np.zeros((max(0, y2 - y1), max(0, x2 - x1)), np.uint8)
    if polygon.size:
        if lines:
            for line in lines:
                quad = np.rint(line - [x1, y1]).astype(np.int32)
                cv2.fillConvexPoly(polygon, quad, 1)
        else:
            cv2.rectangle(polygon, (bbox[0] - x1, bbox[1] - y1), (bbox[2] - x1, bbox[3] - y1), 1, -1)
    return bounds, polygon, width, margin


def stroke_mask(probability, allowed, radius):
    """Keep low-probability edges connected to a confident text prediction."""
    possible = (probability >= 35) & allowed
    confident = (probability >= 112) & possible
    n_labels, labels = cv2.connectedComponents(possible.astype(np.uint8), connectivity=8)
    keep = np.zeros(n_labels, dtype=bool)
    keep[labels[confident]] = True
    support = cv2.morphologyEx(keep[labels].astype(np.uint8), cv2.MORPH_CLOSE, ellipse(1))
    return (cv2.dilate(support, ellipse(radius)) > 0) & allowed, confident


def combine_probabilities(primary, auxiliary):
    return np.maximum(primary, (auxiliary.astype(np.float32) * 0.88).astype(np.uint8))


def _detect_bubble_flat_color(raw_crop, page_prob, bubble, polygon, guard):
    """Detect whether a speech bubble interior has a flat solid background color."""
    b_inner = cv2.erode(bubble.astype(np.uint8), ellipse(3)) > 0
    if np.count_nonzero(b_inner) < 48:
        b_inner = bubble
    poly_dil = cv2.dilate((polygon > 0).astype(np.uint8), ellipse(2)) > 0
    ring = b_inner & guard & (~poly_dil) & (page_prob < 25)
    samples = raw_crop[ring]
    if len(samples) < 48:
        samples = raw_crop[b_inner & (page_prob < 25)]
    if len(samples) < 48:
        return None
    low, median, high = np.percentile(samples, [10, 50, 90], axis=0)
    if np.max(high - low) > 6:
        return None
    inliers = np.max(np.abs(samples.astype(np.int16) - np.rint(median).astype(np.int16)), axis=1) <= 8
    if float(np.mean(inliers)) >= 0.90:
        return np.rint(median).astype(np.uint8)
    return None


def _bubble_flat_residual_ink(raw_crop, b_flat, page_prob, bubble, guard, bbox_rect, width, direction):
    """Catch furigana and overhanging punctuation (`……`, `！！`, `！？`) inside flat-colored speech bubbles
    without touching bubble outlines, protruding artwork, or large interior drawings."""
    bh, bw = bubble.shape[:2]
    bubble_inner = cv2.erode(bubble.astype(np.uint8), ellipse(3)) > 0
    if np.count_nonzero(bubble_inner) < 48:
        return np.zeros((bh, bw), dtype=bool)
    border_ring = bubble & (~bubble_inner)
    ink_diff = (np.max(np.abs(raw_crop.astype(np.int16) - b_flat.astype(np.int16)), axis=2) > 18) & bubble
    if not np.any(ink_diff):
        return np.zeros((bh, bw), dtype=bool)

    ruby_zone = np.zeros((bh, bw), dtype=bool)
    ruby_zone |= bbox_rect
    ys_p, xs_p = np.nonzero(bbox_rect)
    if xs_p.size > 0:
        px1, px2 = int(xs_p.min()), int(xs_p.max()) + 1
        py1, py2 = int(ys_p.min()), int(ys_p.max()) + 1
        ruby_pad = min(24, max(10, round(width * 0.58)))
        trail_pad = min(24, max(12, round(width * 0.65)))
        if str(direction or "v").lower() != "h":
            # Vertical Japanese: furigana sits to the right; ellipses/punctuation at top or bottom
            ruby_zone[max(0, py1 - 6):min(bh, py2 + 6), px2:min(bw, px2 + ruby_pad)] = True
            ruby_zone[py2:min(bh, py2 + trail_pad), max(0, px1 - 4):min(bw, px2 + 6)] = True
            ruby_zone[max(0, py1 - trail_pad):py1, max(0, px1 - 4):min(bw, px2 + 6)] = True
        else:
            # Horizontal Japanese: furigana sits above; ellipses/punctuation at left or right
            ruby_zone[max(0, py1 - ruby_pad):py1, max(0, px1 - 6):min(bw, px2 + 6)] = True
            ruby_zone[max(0, py1 - 4):min(bh, py2 + 6), px2:min(bw, px2 + trail_pad)] = True
            ruby_zone[max(0, py1 - 4):min(bh, py2 + 6), max(0, px1 - trail_pad):px1] = True
    ruby_zone &= bubble_inner
    allowed_ext = (guard | bbox_rect | ruby_zone) & bubble_inner

    max_det_area = max(2000, int(round(width * width * 1.8)))
    max_ruby_w = max(22, int(round(width * 0.68)))
    max_ruby_h = max(26, int(round(width * 0.78)))
    max_ruby_area = max(280, int(round(width * width * 0.42)))

    n_d, d_lbl, d_st, _ = cv2.connectedComponentsWithStats(ink_diff.astype(np.uint8), connectivity=8)
    extra = np.zeros((bh, bw), dtype=bool)
    for ci in range(1, n_d):
        cx, cy, cw, ch, area = (
            int(d_st[ci, cv2.CC_STAT_LEFT]),
            int(d_st[ci, cv2.CC_STAT_TOP]),
            int(d_st[ci, cv2.CC_STAT_WIDTH]),
            int(d_st[ci, cv2.CC_STAT_HEIGHT]),
            int(d_st[ci, cv2.CC_STAT_AREA]),
        )
        cc = d_lbl[cy:cy + ch, cx:cx + cw] == ci
        if np.any(cc & border_ring[cy:cy + ch, cx:cx + cw]):
            continue
        if np.any(cc & allowed_ext[cy:cy + ch, cx:cx + cw]) and area <= max_det_area:
            prob_win = page_prob[max(0, cy - 2):min(bh, cy + ch + 2), max(0, cx - 2):min(bw, cx + cw + 2)]
            if prob_win.size and int(prob_win.max()) >= 20:
                extra[cy:cy + ch, cx:cx + cw] |= cc
                continue
        if (
            cw <= max_ruby_w
            and ch <= max_ruby_h
            and area <= max_ruby_area
            and float(np.mean(ruby_zone[cy:cy + ch, cx:cx + cw][cc])) >= 0.75
        ):
            extra[cy:cy + ch, cx:cx + cw] |= cc
    return extra


def plan_page(probability, bubble_mask, raw, mtu_clean, regions, erase_ids, *, stroke_probability):
    """Assign pixel masks and preserve regions whose edits conflict or lack text pixels."""
    protected = np.zeros(raw.shape[:2], dtype=bool)
    changed_by_mtu = np.any(raw != mtu_clean, axis=2)
    has_mtu_clean = bool(np.any(changed_by_mtu))
    proposals = []
    held = {}

    for region in regions:
        region_id = int(region["id"])
        extra_pad = 26 if (region_id in erase_ids and region.get("has_bubble")) else 0
        bounds, polygon, width, margin = geometry(region, raw.shape, extra_pad=extra_pad)
        if not np.any(polygon):
            if region_id in erase_ids:
                held[region_id] = "invalid_text_geometry"
            continue
        area = slices(bounds)
        guard = cv2.dilate(polygon, ellipse(margin)) > 0
        if region_id not in erase_ids:
            protected[area] |= guard
            continue

        page_prob = probability[area]
        bubble = bubble_mask[area] > 127
        interior = (polygon > 0) & bubble
        bx1, by1, bx2, by2 = region["bbox"]
        x1, y1, _, _ = bounds
        bbox_rect = np.zeros_like(polygon, dtype=bool)
        bbox_rect[max(0, by1 - y1):max(0, by2 - y1), max(0, bx1 - x1):max(0, bx2 - x1)] = True
        reg_angle = abs(float(region.get("angle") or 0.0))
        fill_color = None

        if region.get("has_bubble") and np.count_nonzero(interior) >= 0.65 * np.count_nonzero(polygon):
            if has_mtu_clean:
                bbox_text = bbox_rect & bubble & (cv2.dilate((page_prob >= 35).astype(np.uint8), ellipse(3)) > 0)
                mask = changed_by_mtu[area] & (guard | bbox_text) & (bubble | (polygon > 0))
                core = (page_prob >= 112) & (polygon > 0)
                route = "bubble"
            else:
                allowed = (guard | bbox_rect) & bubble
                b_flat = _detect_bubble_flat_color(raw[area], page_prob, bubble, polygon, guard)
                if b_flat is not None:
                    radius = min(6, max(3, round(width * 0.14)))
                    mask_p, core_p = stroke_mask(page_prob, allowed, radius)
                    bubble_safe = cv2.erode(bubble.astype(np.uint8), ellipse(2)) > 0
                    if np.count_nonzero(bubble_safe) < 64:
                        bubble_safe = cv2.erode(bubble.astype(np.uint8), ellipse(1)) > 0
                    if np.count_nonzero(bubble_safe) < 64:
                        bubble_safe = bubble
                    poly_near = (cv2.dilate(polygon, ellipse(6)) > 0) & bubble_safe
                    ink_diff = np.max(np.abs(raw[area].astype(np.int16) - b_flat.astype(np.int16)), axis=2) > 18
                    ink_local = poly_near & ink_diff
                    ink_dil = (cv2.dilate(ink_local.astype(np.uint8), ellipse(2)) > 0) & bubble_safe
                    res_extra = _bubble_flat_residual_ink(
                        raw[area], b_flat, page_prob, bubble, guard, bbox_rect, width, region.get("direction", "v")
                    )
                    res_dil = (cv2.dilate(res_extra.astype(np.uint8), ellipse(2)) > 0) & bubble_safe if np.any(res_extra) else res_extra
                    mask = mask_p | ink_dil | res_dil
                    core = core_p | ink_local
                    if np.count_nonzero(mask) < 8:
                        mask, core = stroke_mask(stroke_probability()[area], allowed, radius)
                    fill_color = b_flat
                    route = "bubble_flat"
                else:
                    radius = min(5, max(2, round(width * 0.12)))
                    mask, core = stroke_mask(stroke_probability()[area], allowed, radius)
                    route = "stroke"
        elif region.get("has_bubble") and reg_angle >= 10.0 and np.count_nonzero(bbox_rect & bubble) >= 200:
            # Tilted/diagonal speech bubble: restrict cleanup strictly to the enclosing bubble CC
            n_b, b_lbl, b_st, _ = cv2.connectedComponentsWithStats((bubble & bbox_rect).astype(np.uint8), connectivity=8)
            if n_b >= 2:
                best_b = 1 + int(np.argmax(b_st[1:, cv2.CC_STAT_AREA]))
                allowed_cc = b_lbl == best_b
            else:
                allowed_cc = bubble & bbox_rect
            radius = min(6, max(3, round(width * 0.06)))
            mask, core = stroke_mask(stroke_probability()[area], allowed_cc, radius)
            if has_mtu_clean:
                mask |= changed_by_mtu[area] & allowed_cc & (page_prob >= 25)
            else:
                b_flat = _detect_bubble_flat_color(raw[area], page_prob, allowed_cc, np.zeros_like(polygon), allowed_cc)
                if b_flat is not None and np.any(mask):
                    # Catch isolated punctuation dots (e.g. '!' / '?' dots) near detected diagonal text
                    cc_safe = cv2.erode(allowed_cc.astype(np.uint8), ellipse(2)) > 0
                    near_txt = (cv2.dilate(mask.astype(np.uint8), ellipse(18)) > 0) & cc_safe
                    ink_dot = near_txt & (np.max(np.abs(raw[area].astype(np.int16) - b_flat.astype(np.int16)), axis=2) > 22)
                    mask |= (cv2.dilate(ink_dot.astype(np.uint8), ellipse(2)) > 0) & cc_safe
            guard = allowed_cc
            route = "stroke"
        else:
            radius = min(5, max(2, round(width * 0.12)))
            mask, core = stroke_mask(stroke_probability()[area], guard, radius)
            route = "stroke"
        if np.count_nonzero(mask) < 8 or (route == "stroke" and np.count_nonzero(core) < 8):
            held[region_id] = "no_reliable_text_mask"
            protected[area] |= guard
            continue
        proposals.append(RegionMask(region_id, bounds, mask, core, guard, route, fill_color=fill_color))

    while True:
        conflicts = []
        for proposal in proposals:
            if proposal.region_id in held:
                continue
            blocked = protected[slices(proposal.box)]
            overlap = np.count_nonzero(proposal.core & blocked)
            if not np.any(proposal.mask & ~blocked) or overlap > max(10, np.count_nonzero(proposal.core) * 0.08):
                conflicts.append(proposal)
        if not conflicts:
            break
        for proposal in conflicts:
            held[proposal.region_id] = "overlap_with_preserved_text"
            protected[slices(proposal.box)] |= proposal.guard

    approved = []
    for proposal in proposals:
        if proposal.region_id not in held:
            proposal.mask &= ~protected[slices(proposal.box)]
            approved.append(proposal)
    return approved, held, protected


def flat_color(image, probability, mask, all_masks):
    ring = (cv2.dilate(mask, ellipse(7)) > 0) & (cv2.dilate(mask, ellipse(2)) == 0)
    samples = image[ring & (probability < 25) & ~all_masks]
    if len(samples) < 48:
        return None
    low, median, high = np.percentile(samples, [5, 50, 95], axis=0)
    if np.max(high - low) <= 5 and np.max(np.std(samples, axis=0)) <= 4:
        return np.rint(median).astype(np.uint8)
    return None


async def repair_page(raw, mtu_clean, probability, approved, inpaint, *, allow_flat=True):
    """Composite only accepted pixels, with enough surrounding context for LaMa."""
    output = raw.copy()
    all_masks = np.zeros(raw.shape[:2], dtype=bool)
    for region in approved:
        all_masks[slices(region.box)] |= region.mask
    applied = np.zeros_like(all_masks)
    routes = {}

    for region in approved:
        area = slices(region.box)
        if region.route == "bubble":
            output[area][region.mask] = mtu_clean[area][region.mask]
            applied[area] |= region.mask
            routes[region.region_id] = "bubble"
        elif region.route == "bubble_flat" and region.fill_color is not None:
            output[area][region.mask] = region.fill_color
            applied[area] |= region.mask
            routes[region.region_id] = "bubble_flat"

    for region in approved:
        if region.route in ("bubble", "bubble_flat"):
            continue
        area = slices(region.box)
        selected = region.mask & ~applied[area]
        if not np.any(selected):
            routes[region.region_id] = "overlapping_active_mask"
            continue
        ex1, ey1, ex2, ey2 = window(region.box, raw.shape, 112)
        crop = np.s_[ey1:ey2, ex1:ex2]
        x1, y1, x2, y2 = region.box
        inside = np.s_[y1 - ey1:y2 - ey1, x1 - ex1:x2 - ex1]
        local_mask = np.zeros((ey2 - ey1, ex2 - ex1), np.uint8)
        local_mask[inside] = selected.astype(np.uint8) * 255
        color = flat_color(output[crop], probability[crop], local_mask, all_masks[crop]) if allow_flat else None
        if color is None:
            repaired = await inpaint(np.ascontiguousarray(output[crop]), local_mask)
            output[area][selected] = repaired[inside][selected]
            routes[region.region_id] = "lama"
        else:
            output[area][selected] = color
            routes[region.region_id] = "flat"
        applied[area] |= selected

    return output, routes, applied


def capture(native_dir, mtu_args):
    from manga_translator import MangaTranslator

    inpaint = MangaTranslator._run_inpainting

    async def capture_inpainting(self, config, ctx):
        source = getattr(ctx, "image_name", None) or getattr(getattr(ctx, "input", None), "name", None)
        if source:
            mask = ctx.mask_raw
            if mask is None:
                mask = np.zeros(ctx.img_rgb.shape[:2], dtype=np.uint8)
            success, png = cv2.imencode(".png", mask)
            if not success:
                raise RuntimeError(f"Could not encode detector mask for {source}")
            target = native_dir / f"{Path(source).stem}.png"
            target.write_bytes(png.tobytes())
        if str(getattr(config.inpainter, "inpainter", "")).lower().endswith("original"):
            return ctx.img_rgb
        return await inpaint(self, config, ctx)

    MangaTranslator._run_inpainting = capture_inpainting
    sys.argv = ["manga_translator", *mtu_args]
    runpy.run_module("manga_translator", run_name="__main__", alter_sys=True)


async def repair(config_path, request_path, result_dir, ctd_path):
    import torch
    from PIL import Image
    from manga_translator.config import Config
    from manga_translator.inpainting import dispatch
    from manga_translator.utils.onnx_runtime import set_onnx_gpu_disabled

    settings = json.loads(config_path.read_text(encoding="utf-8-sig"))
    config = Config(**settings)
    cli = settings["cli"]
    set_onnx_gpu_disabled(bool(cli.get("disable_onnx_gpu", False)))
    device = "cpu"
    if cli.get("use_gpu"):
        if torch.cuda.is_available():
            device = "cuda"
        elif torch.backends.mps.is_available():
            device = "mps"
    if device == "cuda" and str(config.inpainter.inpainting_precision).lower() == "bf16":
        if not (hasattr(torch.cuda, "is_bf16_supported") and torch.cuda.is_bf16_supported()):
            config.inpainter.inpainting_precision = "fp32"
    cv2.setNumThreads(3)

    async def inpaint(crop, mask):
        opts = config.inpainter
        return await dispatch(opts.inpainter, crop, mask, opts, opts.inpainting_size, device)

    def read(path, mode):
        with Image.open(path) as image:
            return np.array(image.convert(mode))

    requests = json.loads(request_path.read_text(encoding="utf-8-sig"))

    # Phase 1: Plan every page and run CTD strictly before PyTorch LaMa is loaded,
    # then destroy the ONNX Runtime CUDA session so ORT Arena and PyTorch never coexist in VRAM.
    planned = []
    ctd = None
    ctd_device_used = None
    for page_id, page in requests.items():
        raw = read(page["raw_path"], "RGB")
        mtu_clean = read(page["clean_path"], "RGB")
        bubble = read(page["mask_path"], "L")
        probability = read(page["text_mask_path"], "L")
        if probability.shape != raw.shape[:2]:
            probability = cv2.resize(probability, raw.shape[:2][::-1], interpolation=cv2.INTER_LINEAR)
        if mtu_clean.shape != raw.shape or bubble.shape != raw.shape[:2]:
            raise ValueError(f"Cleanup inputs are not aligned for {page_id}")

        fused = None

        def stroke_probability():
            nonlocal ctd, ctd_device_used, fused
            if fused is None:
                try:
                    if ctd is None:
                        ctd = CTDMask(ctd_path, device=device)
                        ctd_device_used = ctd.device
                    fused = combine_probabilities(probability, ctd(raw))
                except Exception as exc:
                    raise RuntimeError(f"Required CTD inference failed on page {page_id} using {ctd_path}: {exc}") from exc
            return fused

        approved, held, _ = plan_page(probability, bubble, raw, mtu_clean, page["regions"], set(page["erase_ids"]),
                                      stroke_probability=stroke_probability)
        used_ctd = fused is not None
        needs_prob = any(r.route == "stroke" for r in approved)
        prob_for_repair = (fused if used_ctd else probability) if needs_prob else None
        planned.append((page_id, page, approved, held, used_ctd, prob_for_repair))

    if ctd is not None:
        ctd.close()
        del ctd
        ctd = None
        gc.collect()
        if device == "cuda":
            torch.cuda.empty_cache()

    # Phase 2: Repair every page (flat fills first; lazy-load PyTorch LaMa bf16 only if a complex crop needs it).
    results = {}
    for page_id, page, approved, held, used_ctd, prob_for_repair in planned:
        raw = read(page["raw_path"], "RGB")
        mtu_clean = read(page["clean_path"], "RGB")
        prob_arr = prob_for_repair if prob_for_repair is not None else np.zeros(raw.shape[:2], dtype=np.uint8)
        cleaned, routes, applied = await repair_page(raw, mtu_clean, prob_arr, approved, inpaint)
        Image.fromarray(cleaned).save(result_dir / f"{page_id}.png")
        results[page_id] = {
            "held": held,
            "routes": routes,
            "mask_pixels": int(np.count_nonzero(applied)),
            "ctd_device": ctd_device_used if used_ctd else None,
        }

    if device == "cuda":
        torch.cuda.empty_cache()
    (result_dir / "cleanup.json").write_text(json.dumps(results, ensure_ascii=False), encoding="utf-8")


def main():
    # The backend runs this worker in the external MTU directory.
    sys.path.insert(0, str(Path.cwd()))
    if sys.argv[1:2] == ["capture"]:
        capture(Path(sys.argv[2]), sys.argv[3:])
        return
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["repair"])
    parser.add_argument("config", type=Path)
    parser.add_argument("requests", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("ctd_model", type=Path)
    args = parser.parse_args()
    asyncio.run(repair(args.config, args.requests, args.output, args.ctd_model))


if __name__ == "__main__":
    main()
