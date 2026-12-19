"""Localized diffusion redraw pipeline for special manga text (P1-5).

Supports signs, phone screens, blackboards, notebooks, posters, and perspective/brush lettering:
  1. Direct API mode: crop with context padding -> call Gemini Nano Banana 3/2.1 Interactions API
     (or OpenAI GPT Image / `gemini-api` CLI) -> align & slice target bbox -> blend & register
     into `<work_dir>/overlays.json`.
  2. Two-phase Agent-tool mode (for Gemini/GPT/Antigravity agents with native image-gen tools):
     - `--export-crop`: export padded crop + edit mask + `.meta.json`
     - `--apply-image`: align generated image back to exact bbox, feather/mask-blend, save patch
       into `<work_dir>/overlays/`, register in `overlays.json`, and composite onto render output.
"""
from __future__ import annotations

import base64
import io
import json
import os
import shutil
import subprocess
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
from PIL import Image

from overlays import (
    OVERLAYS_ASSET_DIR,
    apply_page_overlays,
    load_overlays,
    overlays_asset_dir,
    sanitize_overlay_id,
    upsert_overlay,
)

DEFAULT_GEMINI_REDRAW_MODEL = "gemini-nano-banana-3"
GEMINI_INTERACTIONS_ENDPOINT = "https://generativelanguage.googleapis.com/v1beta/interactions"
GEMINI_API_REVISION = "2026-05-20"
DEFAULT_OPENAI_REDRAW_MODEL = "gpt-image-1"


def parse_bbox_arg(raw: str) -> List[int]:
    parts = [p.strip() for p in str(raw).replace(" ", ",").split(",") if p.strip()]
    if len(parts) != 4:
        raise ValueError(f"Expected 4 numbers `x1,y1,x2,y2`, got: {raw!r}")
    vals = [int(round(float(p))) for p in parts]
    if vals[2] <= vals[0] or vals[3] <= vals[1]:
        raise ValueError(f"Invalid bbox (x2<=x1 or y2<=y1): {vals}")
    return vals


def compute_padded_bbox(
    bbox: List[int],
    img_w: int,
    img_h: int,
    pad: int = 48,
) -> Tuple[List[int], List[int]]:
    """Clamp target bbox and expand by `pad` pixels within page bounds."""
    x1 = max(0, min(img_w - 1, int(bbox[0])))
    y1 = max(0, min(img_h - 1, int(bbox[1])))
    x2 = max(x1 + 1, min(img_w, int(bbox[2])))
    y2 = max(y1 + 1, min(img_h, int(bbox[3])))
    p = max(0, int(pad))
    px1 = max(0, x1 - p)
    py1 = max(0, y1 - p)
    px2 = min(img_w, x2 + p)
    py2 = min(img_h, y2 + p)
    return [x1, y1, x2, y2], [px1, py1, px2, py2]


def build_crop_edit_mask(
    bbox: List[int],
    padded_bbox: List[int],
    custom_mask_path: Optional[Path] = None,
    page_size: Optional[Tuple[int, int]] = None,
) -> Image.Image:
    """Create a lossless L-mode PNG mask matching padded_bbox (white=255 edit region, black=0 preserve)."""
    x1, y1, x2, y2 = bbox
    px1, py1, px2, py2 = padded_bbox
    pw, ph = px2 - px1, py2 - py1
    bw, bh = x2 - x1, y2 - y1

    mask_arr = np.zeros((ph, pw), dtype=np.uint8)
    rel_x1, rel_y1 = x1 - px1, y1 - py1
    rel_x2, rel_y2 = rel_x1 + bw, rel_y1 + bh

    if custom_mask_path is not None and custom_mask_path.is_file():
        with Image.open(custom_mask_path) as mim:
            m_l = mim.convert("L")
            if page_size and m_l.size == page_size:
                m_crop = m_l.crop((px1, py1, px2, py2))
                return m_crop
            if m_l.size == (pw, ph):
                return m_l.copy()
            if m_l.size != (bw, bh):
                m_l = m_l.resize((bw, bh), Image.Resampling.BILINEAR)
            mask_arr[rel_y1:rel_y2, rel_x1:rel_x2] = np.array(m_l, dtype=np.uint8)
            return Image.fromarray(mask_arr, mode="L")

    mask_arr[rel_y1:rel_y2, rel_x1:rel_x2] = 255
    return Image.fromarray(mask_arr, mode="L")


def find_overlapping_manifest_regions(
    manifest_page: Optional[Dict[str, Any]],
    bbox: List[int],
) -> List[int]:
    if not manifest_page or not isinstance(manifest_page.get("regions"), list):
        return []
    x1, y1, x2, y2 = bbox
    hits: List[int] = []
    for reg in manifest_page["regions"]:
        rb = reg.get("bbox")
        if not (isinstance(rb, (list, tuple)) and len(rb) == 4):
            continue
        ix1, iy1 = max(x1, int(rb[0])), max(y1, int(rb[1]))
        ix2, iy2 = min(x2, int(rb[2])), min(y2, int(rb[3]))
        if ix2 <= ix1 or iy2 <= iy1:
            continue
        ov = float((ix2 - ix1) * (iy2 - iy1))
        r_area = max(1.0, float((rb[2] - rb[0]) * (rb[3] - rb[1])))
        if ov / r_area >= 0.25:
            hits.append(int(reg["id"]))
    return sorted(hits)


def export_redraw_crop(
    source_image: Path,
    page_id: str,
    bbox: List[int],
    out_crop_path: Path,
    pad: int = 48,
    custom_mask_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Export padded crop PNG, matching lossless edit mask PNG, and `.meta.json` for Agent diffusion tools."""
    with Image.open(source_image) as im:
        rgb = im.convert("RGB")
        W, H = rgb.size
        clamped_bb, padded_bb = compute_padded_bbox(bbox, W, H, pad=pad)
        crop_im = rgb.crop(tuple(padded_bb))

    out_crop_path = out_crop_path.resolve()
    out_crop_path.parent.mkdir(parents=True, exist_ok=True)
    crop_im.save(out_crop_path)

    mask_im = build_crop_edit_mask(clamped_bb, padded_bb, custom_mask_path=custom_mask_path, page_size=(W, H))
    mask_out_path = out_crop_path.with_name(f"{out_crop_path.stem}_mask.png")
    mask_im.save(mask_out_path)

    meta = {
        "page": page_id,
        "source_image": str(source_image.resolve()),
        "source_size": [W, H],
        "bbox": clamped_bb,
        "padded_bbox": padded_bb,
        "pad": int(pad),
        "crop_size": [crop_im.width, crop_im.height],
        "crop_path": str(out_crop_path),
        "mask_path": str(mask_out_path),
    }
    meta_out_path = out_crop_path.with_suffix(out_crop_path.suffix + ".meta.json")
    meta_out_path.write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    meta["meta_path"] = str(meta_out_path)
    return meta


def _extract_image_bytes_from_interaction_dict(resp: Dict[str, Any]) -> Optional[bytes]:
    # Direct convenience field if returned by proxy/SDK serializer
    oi = resp.get("output_image")
    if isinstance(oi, dict) and oi.get("data"):
        return base64.b64decode(oi["data"])
    # Standard Interactions API `steps` or `outputs` layout
    for container_key in ("steps", "outputs"):
        items = resp.get(container_key)
        if not isinstance(items, list):
            continue
        for item in reversed(items):
            if not isinstance(item, dict):
                continue
            if item.get("type") == "image" and item.get("data"):
                return base64.b64decode(item["data"])
            content = item.get("content")
            if isinstance(content, list):
                for part in reversed(content):
                    if isinstance(part, dict) and part.get("type") == "image" and part.get("data"):
                        return base64.b64decode(part["data"])
    return None


def _call_gemini_redraw(
    crop_png_bytes: bytes,
    mask_png_bytes: Optional[bytes],
    prompt: str,
    model: str = DEFAULT_GEMINI_REDRAW_MODEL,
    api_key: Optional[str] = None,
    image_size: str = "2K",
    timeout_sec: int = 180,
) -> bytes:
    """Invoke Gemini Nano Banana Interactions API (SDK >= 3.8 if present, else official REST v1beta)."""
    key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
    if not key:
        raise RuntimeError(
            "GEMINI_API_KEY (or GOOGLE_API_KEY) is not set. "
            "Set GEMINI_API_KEY, pass `--api-key`, use `--provider gemini-cli`, "
            "or use the two-phase Agent-tool flow: `--export-crop` -> native image tool -> `--apply-image`."
        )

    use_hard_mask = bool(mask_png_bytes is not None and "nano-banana-3" in model)
    base_b64 = base64.b64encode(crop_png_bytes).decode("ascii")
    input_parts: List[Dict[str, Any]] = []
    if use_hard_mask and mask_png_bytes is not None:
        mask_b64 = base64.b64encode(mask_png_bytes).decode("ascii")
        input_parts.append({
            "type": "image",
            "mime_type": "image/png",
            "data": base_b64,
            "annotations": [{"type": "image_metadata", "reference_type": "base_image"}],
        })
        input_parts.append({
            "type": "image",
            "mime_type": "image/png",
            "data": mask_b64,
            "annotations": [{"type": "image_metadata", "reference_type": "mask"}],
        })
    else:
        input_parts.append({
            "type": "image",
            "mime_type": "image/png",
            "data": base_b64,
        })
    input_parts.append({"type": "text", "text": prompt})

    # Prefer official google-genai SDK >= 3.8 when available
    try:
        from google import genai  # type: ignore

        sdk_ver_s = str(getattr(genai, "__version__", "0"))
        sdk_major = int(sdk_ver_s.split(".")[0]) if sdk_ver_s and sdk_ver_s[0].isdigit() else 0
        if sdk_major >= 3 and hasattr(genai, "Client"):
            client = genai.Client(api_key=key, http_options={"api_version": "v1beta", "timeout": timeout_sec * 1000})
            if hasattr(client, "interactions"):
                kwargs: Dict[str, Any] = {
                    "model": model,
                    "input": input_parts,
                    "response_modalities": ["image"],
                }
                if "nano-banana-3" in model:
                    kwargs["response_format"] = {
                        "type": "image",
                        "mime_type": "image/png",
                        "image_size": image_size,
                    }
                interaction = client.interactions.create(**kwargs)
                oi = getattr(interaction, "output_image", None)
                if oi is not None and getattr(oi, "data", None):
                    return base64.b64decode(oi.data)
                if hasattr(interaction, "model_dump"):
                    raw_b = _extract_image_bytes_from_interaction_dict(interaction.model_dump())
                    if raw_b:
                        return raw_b
    except ImportError:
        pass
    except Exception:
        # Fall through to direct official REST Interactions endpoint for older SDKs / compat edge cases
        pass

    payload: Dict[str, Any] = {
        "model": model,
        "input": input_parts,
        "response_modalities": ["image"],
    }
    if "nano-banana-3" in model:
        payload["response_format"] = {
            "type": "image",
            "mime_type": "image/png",
            "image_size": image_size,
        }

    req = urllib.request.Request(
        GEMINI_INTERACTIONS_ENDPOINT,
        data=json.dumps(payload).encode("utf-8"),
        method="POST",
        headers={
            "x-goog-api-key": key,
            "Content-Type": "application/json",
            "Api-Revision": GEMINI_API_REVISION,
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:800]
        raise RuntimeError(f"Gemini Interactions API error HTTP {exc.code}: {detail}") from exc

    img_bytes = _extract_image_bytes_from_interaction_dict(body)
    if not img_bytes:
        raise RuntimeError(f"Gemini Interactions API returned no image output: {json.dumps(body)[:600]}")
    return img_bytes


def _call_gemini_cli_redraw(
    crop_path: Path,
    prompt: str,
    out_path: Path,
    model: Optional[str] = None,
    timeout_sec: int = 180,
) -> bytes:
    cli_bin = shutil.which("gemini-api")
    if not cli_bin:
        raise RuntimeError("`gemini-api` CLI not found on PATH. Install the Gemini API CLI or set GEMINI_API_KEY.")
    cmd = [cli_bin, "image", prompt, "-i", str(crop_path), "--out", str(out_path)]
    if model:
        cmd.extend(["--model", model])
    proc = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout_sec)
    if proc.returncode != 0 or not out_path.is_file():
        raise RuntimeError(
            f"`gemini-api image` failed (exit {proc.returncode}): {(proc.stderr or proc.stdout).strip()[:600]}"
        )
    return out_path.read_bytes()


def _call_openai_redraw(
    crop_png_bytes: bytes,
    prompt: str,
    model: str = DEFAULT_OPENAI_REDRAW_MODEL,
    api_key: Optional[str] = None,
    timeout_sec: int = 180,
) -> bytes:
    key = api_key or os.environ.get("OPENAI_API_KEY")
    if not key:
        raise RuntimeError("OPENAI_API_KEY is not set. Set OPENAI_API_KEY or pass `--api-key`.")
    boundary = "----MangaLocRedrawBoundary7MA4YWxkTrZu0gW"
    parts: List[bytes] = []

    def add_field(name: str, val: str) -> None:
        parts.append(
            f"--{boundary}\r\nContent-Disposition: form-data; name=\"{name}\"\r\n\r\n{val}\r\n".encode("utf-8")
        )

    def add_file(name: str, filename: str, content_type: str, data: bytes) -> None:
        header = (
            f"--{boundary}\r\n"
            f"Content-Disposition: form-data; name=\"{name}\"; filename=\"{filename}\"\r\n"
            f"Content-Type: {content_type}\r\n\r\n"
        ).encode("utf-8")
        parts.append(header + data + b"\r\n")

    add_field("model", model)
    add_field("prompt", prompt)
    add_file("image", "crop.png", "image/png", crop_png_bytes)
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    body_bytes = b"".join(parts)

    req = urllib.request.Request(
        "https://api.openai.com/v1/images/edits",
        data=body_bytes,
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
        },
    )
    try:
        with urllib.request.urlopen(req, timeout=timeout_sec) as resp:
            body = json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:800]
        raise RuntimeError(f"OpenAI Images API error HTTP {exc.code}: {detail}") from exc

    data_list = body.get("data") or []
    if data_list and isinstance(data_list[0], dict):
        if data_list[0].get("b64_json"):
            return base64.b64decode(data_list[0]["b64_json"])
        if data_list[0].get("url"):
            with urllib.request.urlopen(data_list[0]["url"], timeout=60) as r2:
                return r2.read()
    raise RuntimeError(f"OpenAI Images API returned no image output: {json.dumps(body)[:600]}")


def extract_and_register_redraw_patch(
    work_dir: Path,
    page_id: str,
    bbox: List[int],
    padded_bbox: List[int],
    generated_image: Image.Image,
    overlay_id: Optional[str] = None,
    input_is_bbox: bool = False,
    custom_mask_path: Optional[Path] = None,
    page_size: Optional[Tuple[int, int]] = None,
    feather_px: int = 4,
    opacity: float = 1.0,
    z_order: int = 10,
    prompt: Optional[str] = None,
    model: Optional[str] = None,
    note: Optional[str] = None,
    apply_target_image: Optional[Path] = None,
) -> Dict[str, Any]:
    """Slice exact bbox patch from a generated image, save in `work/overlays/`, register in `overlays.json`."""
    x1, y1, x2, y2 = bbox
    px1, py1, px2, py2 = padded_bbox
    bw, bh = x2 - x1, y2 - y1
    pw, ph = px2 - px1, py2 - py1

    gen_mode = "RGBA" if (generated_image.mode in ("RGBA", "LA") or "transparency" in generated_image.info) else "RGB"
    gen_im = generated_image.convert(gen_mode)
    if input_is_bbox:
        patch_im = gen_im.resize((bw, bh), Image.Resampling.LANCZOS) if gen_im.size != (bw, bh) else gen_im
    else:
        if gen_im.size != (pw, ph):
            gen_im = gen_im.resize((pw, ph), Image.Resampling.LANCZOS)
        rel_x1, rel_y1 = x1 - px1, y1 - py1
        patch_im = gen_im.crop((rel_x1, rel_y1, rel_x1 + bw, rel_y1 + bh))

    oid = sanitize_overlay_id(overlay_id or f"redraw_{page_id}_{x1}_{y1}_{x2}_{y2}")
    adir = overlays_asset_dir(work_dir)
    adir.mkdir(parents=True, exist_ok=True)
    patch_filename = f"{page_id}_{oid}.png"
    patch_abs = (adir / patch_filename).resolve()
    patch_im.save(patch_abs)
    patch_rel = f"{OVERLAYS_ASSET_DIR}/{patch_filename}"

    mask_rel: Optional[str] = None
    if custom_mask_path is not None and custom_mask_path.is_file():
        with Image.open(custom_mask_path) as mim:
            m_l = mim.convert("L")
            if page_size and m_l.size == page_size:
                m_l = m_l.crop((x1, y1, x2, y2))
            elif m_l.size == (pw, ph):
                m_l = m_l.crop((x1 - px1, y1 - py1, x2 - px1, y2 - py1))
            elif m_l.size != (bw, bh):
                m_l = m_l.resize((bw, bh), Image.Resampling.BILINEAR)
            mask_filename = f"{page_id}_{oid}_mask.png"
            mask_abs = (adir / mask_filename).resolve()
            m_l.save(mask_abs)
            mask_rel = f"{OVERLAYS_ASSET_DIR}/{mask_filename}"

    entry: Dict[str, Any] = {
        "id": oid,
        "page": page_id,
        "kind": "patch",
        "bbox": [x1, y1, x2, y2],
        "patch_path": patch_rel,
        "mask_path": mask_rel,
        "feather_px": max(0, int(feather_px)),
        "opacity": float(opacity),
        "z_order": int(z_order),
        "locked": True,
        "enabled": True,
        "source_mode": "redraw",
    }
    if prompt:
        entry["prompt"] = prompt
    if model:
        entry["model"] = model
    if note:
        entry["note"] = note

    saved_entry = upsert_overlay(work_dir, entry)

    applied_to_path: Optional[str] = None
    if apply_target_image is not None and apply_target_image.is_file():
        with Image.open(apply_target_image) as tim:
            base_rgb = np.array(tim.convert("RGB"))
        ov_data = load_overlays(work_dir)
        comp_rgb, _ = apply_page_overlays(base_rgb, page_id, work_dir, overlays_data=ov_data)
        Image.fromarray(comp_rgb).save(apply_target_image)
        applied_to_path = str(apply_target_image.resolve())

    return {
        "overlay": saved_entry,
        "patch_abs_path": str(patch_abs),
        "applied_to": applied_to_path,
    }


def run_diffusion_redraw(
    work_dir: Path,
    source_image: Path,
    page_id: str,
    bbox: List[int],
    prompt: str,
    provider: str = "gemini",
    model: Optional[str] = None,
    api_key: Optional[str] = None,
    pad: int = 48,
    custom_mask_path: Optional[Path] = None,
    feather_px: int = 4,
    opacity: float = 1.0,
    z_order: int = 10,
    overlay_id: Optional[str] = None,
    image_size: str = "2K",
    note: Optional[str] = None,
    apply_target_image: Optional[Path] = None,
) -> Dict[str, Any]:
    """Full one-shot diffusion redraw: crop -> call model -> extract patch -> register in overlays.json."""
    with Image.open(source_image) as im:
        rgb = im.convert("RGB")
        W, H = rgb.size
        clamped_bb, padded_bb = compute_padded_bbox(bbox, W, H, pad=pad)
        crop_im = rgb.crop(tuple(padded_bb))

    mask_im = build_crop_edit_mask(clamped_bb, padded_bb, custom_mask_path=custom_mask_path, page_size=(W, H))

    crop_buf = io.BytesIO()
    crop_im.save(crop_buf, format="PNG")
    crop_bytes = crop_buf.getvalue()

    mask_buf = io.BytesIO()
    mask_im.save(mask_buf, format="PNG")
    mask_bytes = mask_buf.getvalue()

    prov = str(provider or "gemini").lower()
    if prov == "gemini":
        used_model = model or DEFAULT_GEMINI_REDRAW_MODEL
        gen_bytes = _call_gemini_redraw(
            crop_bytes,
            mask_bytes if pad > 0 or custom_mask_path else None,
            prompt=prompt,
            model=used_model,
            api_key=api_key,
            image_size=image_size,
        )
    elif prov == "gemini-cli":
        used_model = model or DEFAULT_GEMINI_REDRAW_MODEL
        from tempfile import TemporaryDirectory

        with TemporaryDirectory(prefix="redraw_cli_", dir=work_dir) as tmpd:
            tmp_crop = Path(tmpd) / "crop.png"
            tmp_out = Path(tmpd) / "out.png"
            tmp_crop.write_bytes(crop_bytes)
            gen_bytes = _call_gemini_cli_redraw(tmp_crop, prompt=prompt, out_path=tmp_out, model=model)
    elif prov == "openai":
        used_model = model or DEFAULT_OPENAI_REDRAW_MODEL
        gen_bytes = _call_openai_redraw(crop_bytes, prompt=prompt, model=used_model, api_key=api_key)
    else:
        raise ValueError(f"Unsupported redraw provider: {provider!r}. Choose 'gemini', 'gemini-cli', or 'openai'.")

    gen_im = Image.open(io.BytesIO(gen_bytes))
    res = extract_and_register_redraw_patch(
        work_dir=work_dir,
        page_id=page_id,
        bbox=clamped_bb,
        padded_bbox=padded_bb,
        generated_image=gen_im,
        overlay_id=overlay_id,
        input_is_bbox=False,
        custom_mask_path=custom_mask_path,
        page_size=(W, H),
        feather_px=feather_px,
        opacity=opacity,
        z_order=z_order,
        prompt=prompt,
        model=used_model,
        note=note,
        apply_target_image=apply_target_image,
    )
    res["provider"] = prov
    res["model"] = used_model
    res["padded_bbox"] = padded_bb
    res["bbox"] = clamped_bb
    return res
