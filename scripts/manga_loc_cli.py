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
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import re
import sys
import time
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

VALID_STYLES = {"dialogue", "shout", "narration", "title", "dark_panel"}
VALID_DIRS = {"v", "h"}
VALID_STROKES = {"auto", "white", "black", "none"}
VALID_INKS = {"auto", "black", "white"}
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
    med = float(np.median(gray))
    std = float(np.std(gray))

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


def _ocr_flags(jp: str, has_bubble: bool, bbox: List[int], page_h: int) -> List[str]:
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
    return flags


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

    rt = resolve_runtime_config({
        "backend": args.backend,
        "mtu_dir": args.mtu_dir,
        "device": args.device,
    })
    backend = _get_visual_backend(rt)
    extracted = backend.extract_batch(imgs, work_dir=work_dir, device=rt["device"])

    # Panel-aware reading order + rich metadata + numbered preview sheets
    ocr_work: Dict[str, Any] = {"pages": {}}
    manifest: Dict[str, Any] = {
        "source_dir": str(in_dir),
        "work_dir": str(work_dir),
        "backend": backend.name,
        "pages": {},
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
            bg_type, style_hint, char_budget = _classify_bg_and_budget(clean_rgb, bmask, bbox, has_bubble, H)
            jp_text = str(r.get("text", "")).strip()
            oflags = _ocr_flags(jp_text, has_bubble, bbox, H)
            parsed_regs.append({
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
            })

        sorted_regs, panels = sort_regions_reading_order(raw_rgb, parsed_regs)

        page_llm_items = []
        page_manifest_regs = []
        for idx, r in enumerate(sorted_regs, 1):
            r["id"] = idx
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

    sheet_paths = _build_contact_sheets(preview_items, sheets_dir, prefix="preview_sheet", per_sheet=6, cols=3)

    ocr_work_path = work_dir / "ocr_work.json"
    manifest_path = work_dir / "project_manifest.json"
    ocr_work_path.write_text(json.dumps(ocr_work, ensure_ascii=False, indent=2), encoding="utf-8")
    manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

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


def cmd_validate(args: argparse.Namespace) -> None:
    from qa_engine import JP_KANA_RE, MARKUP_LEAK_RE

    work_dir = Path(args.work).resolve()
    trans_path = Path(args.translations).resolve()
    manifest = _load_project_manifest(work_dir)
    trans_pages = _normalize_trans_payload(json.loads(trans_path.read_text(encoding="utf-8-sig")))

    errors: List[Dict[str, Any]] = []
    warnings: List[Dict[str, Any]] = []
    stats = {"pages_expected": len(manifest["pages"]), "pages_present": 0, "translated": 0, "skipped": 0, "missing": 0}

    for pid, pinfo in manifest["pages"].items():
        if pid not in trans_pages:
            errors.append({"page_id": pid, "error": "missing_page"})
            stats["missing"] += len(pinfo["regions"])
            continue
        stats["pages_present"] += 1
        t_by_id = {int(it["id"]): it for it in trans_pages[pid] if "id" in it}
        expected_ids = {int(r["id"]) for r in pinfo["regions"]}
        unknown_ids = sorted(set(t_by_id.keys()) - expected_ids)
        if unknown_ids:
            warnings.append({"page_id": pid, "warning": f"unknown_ids: {unknown_ids}"})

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
            zh_clean = zh.replace("|", "")
            stats["translated"] += 1
            if JP_KANA_RE.search(zh_clean):
                errors.append({"page_id": pid, "id": bid, "error": "untranslated_jp_kana", "zh": zh})
            if MARKUP_LEAK_RE.search(zh_clean):
                errors.append({"page_id": pid, "id": bid, "error": "markup_leak", "zh": zh})
            if "style" in ti and ti["style"] not in VALID_STYLES:
                errors.append({"page_id": pid, "id": bid, "error": f"invalid_style: {ti['style']}"})
            if "direction" in ti and ti["direction"] not in VALID_DIRS:
                errors.append({"page_id": pid, "id": bid, "error": f"invalid_direction: {ti['direction']}"})
            if "stroke" in ti and str(ti["stroke"]).lower() not in VALID_STROKES:
                errors.append({"page_id": pid, "id": bid, "error": f"invalid_stroke: {ti['stroke']}"})
            if "ink_color" in ti and str(ti["ink_color"]).lower() not in VALID_INKS:
                errors.append({"page_id": pid, "id": bid, "error": f"invalid_ink_color: {ti['ink_color']}"})

            budget = int(r.get("char_budget", 20))
            if len(zh_clean) > max(12, int(round(budget * 1.85))):
                warnings.append({
                    "page_id": pid,
                    "id": bid,
                    "warning": "over_char_budget",
                    "zh_len": len(zh_clean),
                    "char_budget": budget,
                    "zh": zh,
                })

    ok = len(errors) == 0
    emit_json({
        "status": "ok" if ok else "failed",
        "command": "validate",
        "valid": ok,
        "stats": stats,
        "error_count": len(errors),
        "warning_count": len(warnings),
        "errors": errors[:30],
        "warnings": warnings[:30],
    })
    if not ok:
        sys.exit(2)


def _select_render_regions(regions, translations):
    edits = {int(item["id"]): item for item in translations if "id" in item}
    active, erase_ids = [], []
    for region in regions:
        bid = int(region["id"])
        edit = edits.get(bid, {})
        translation = str(edit.get("zh", "")).strip()
        if edit.get("skip") is True or not translation:
            if edit.get("restore_raw") is False:
                erase_ids.append(bid)
            continue
        item = dict(region, translation=translation)
        for key in ("direction", "style", "font_scale", "offset_xy", "stroke", "ink_color", "bbox_override"):
            if edit.get(key) is not None:
                item[key] = edit[key]
        active.append(item)
        erase_ids.append(bid)
    return active, erase_ids


def _cleanup_key(page, config_and_code):
    digest = config_and_code.copy()
    for name in ("raw_path", "clean_path", "mask_path", "text_mask_path"):
        digest.update(hashlib.sha256(Path(page[name]).read_bytes()).digest())
    geometry = [[r["id"], r["bbox"], r.get("lines"), r.get("has_bubble")] for r in page["regions"]]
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
        active, erase_ids = _select_render_regions(pinfo["regions"], trans_pages.get(page_id, []))
        selections[page_id] = active
        skipped_bubbles += len(pinfo["regions"]) - len(active)
        requests[page_id] = dict(pinfo, erase_ids=erase_ids)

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
                      for r in pinfo["regions"] if str(r["id"]) in held]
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

    tile_w, tile_h = 340, 300
    hdr_h = 34
    cols = 3 if out_dir and (out_dir / "final").exists() else 2
    row_w = cols * tile_w + (cols - 1) * 10
    pad = 12
    canvas = Image.new("RGB", (row_w + 2 * pad, len(targets) * (tile_h + hdr_h + pad) + pad), (244, 246, 250))
    draw = ImageDraw.Draw(canvas)
    f_hdr = _load_ui_font(15)

    def crop_fit(im: Image.Image, bbox: List[int]) -> Image.Image:
        W, H = im.size
        x1, y1, x2, y2 = bbox
        m = max(32, int(max(x2 - x1, y2 - y1) * 0.55))
        c = im.crop((max(0, x1 - m), max(0, y1 - m), min(W, x2 + m), min(H, y2 + m)))
        s = min(tile_w / max(1, c.width), tile_h / max(1, c.height))
        c = c.resize((max(1, int(c.width * s)), max(1, int(c.height * s))), Image.Resampling.LANCZOS)
        bg = Image.new("RGB", (tile_w, tile_h), (228, 230, 236))
        bg.paste(c, ((tile_w - c.width) // 2, (tile_h - c.height) // 2))
        return bg

    for idx, (pid, bid) in enumerate(targets):
        pinfo = manifest["pages"].get(pid)
        if not pinfo:
            continue
        reg = next((r for r in pinfo["regions"] if int(r["id"]) == bid), None)
        if not reg:
            continue
        oy = pad + idx * (tile_h + hdr_h + pad)
        draw.rectangle((pad, oy, pad + row_w, oy + hdr_h), fill=(38, 45, 58))
        draw.text(
            (pad + 8, oy + 7),
            f"{pid} #{bid} | in_bubble={reg['has_bubble']} | jp={reg['jp'][:28]}",
            fill=(255, 255, 255),
            font=f_hdr,
        )
        raw_im = Image.open(pinfo["raw_path"]).convert("RGB")
        clean = out_dir / "effective_clean" / f"{pid}.png" if out_dir is not None else None
        cln_im = Image.open(clean if clean is not None and clean.is_file() else pinfo["clean_path"]).convert("RGB")
        canvas.paste(crop_fit(raw_im, reg["bbox"]), (pad, oy + hdr_h))
        canvas.paste(crop_fit(cln_im, reg["bbox"]), (pad + tile_w + 10, oy + hdr_h))
        if cols == 3 and out_dir is not None:
            ren_p = out_dir / "final" / f"{pid}.png"
            if ren_p.exists():
                ren_im = Image.open(ren_p).convert("RGB")
                canvas.paste(crop_fit(ren_im, reg["bbox"]), (pad + 2 * (tile_w + 10), oy + hdr_h))

    out_png = Path(args.out).resolve()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_png)
    emit_json({"status": "ok", "command": "crop", "crop_image": str(out_png), "items": len(targets)})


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
    p1.add_argument("--backend", default=None, help="Vision backend override (default: mtu)")
    p1.add_argument("--mtu-dir", default=None, help="Override MTU directory for this run")
    p1.add_argument("--device", default=None, choices=["auto", "cuda", "cpu"], help="Override inference device")

    p2 = sub.add_parser("merge-trans", help="Safely merge batch/patch JSON into master translations JSON")
    p2.add_argument("-t", "--translations", required=True, help="Master translations JSON path")
    p2.add_argument("-p", "--patch", required=True, help="Batch or rework patch JSON path")

    p3 = sub.add_parser("validate", help="Validate translations JSON before rendering")
    p3.add_argument("-w", "--work", required=True)
    p3.add_argument("-t", "--translations", required=True)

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
    }
    dispatch[args.cmd](args)


if __name__ == "__main__":
    main()
