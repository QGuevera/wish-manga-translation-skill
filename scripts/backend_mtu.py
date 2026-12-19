"""Subprocess-only adapter for the external `manga-translator-ui` (MTU) vision backend.

Maintains a strict process boundary: `wish-manga-translation-skill` never imports GPL-licensed
`manga_translator` modules inside its own Python process. Both MangaLens bubble
segmentation and MTU text detection/OCR/inpainting run in isolated subprocesses
using MTU's own Python interpreter, which also guarantees clean GPU VRAM release.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Dict, List, Optional

from backend_base import ExtractedPageData, VisualBackend
from config_loader import find_mtu_python, load_models_manifest

# Minimal fallback MTU config in case a freshly cloned MTU repo has no config/config.json yet
DEFAULT_MTU_CONFIG: Dict[str, Any] = {
    "filter_text_enabled": False,
    "kernel_size": 3,
    "mask_dilation_offset": 50,
    "translator": {
        "translator": "original",
        "target_lang": "CHS",
    },
    "ocr": {
        "ocr": "mocr",
        "use_hybrid_ocr": False,
        "secondary_ocr": "mocr",
        "min_text_length": 0,
        "ignore_bubble": 0.0,
        "use_model_bubble_filter": False,
        "limit_mask_dilation_to_bubble_mask": False,
        "prob": 0.1,
    },
    "detector": {
        "detector": "default",
        "detection_size": 2048,
        "text_threshold": 0.5,
        "box_threshold": 0.5,
        "unclip_ratio": 2.5,
        "use_yolo_obb": True,
        "use_sfx_filter": False,
        "yolo_obb_conf": 0.4,
        "yolo_obb_overlap_threshold": 0.1,
    },
    "inpainter": {
        "inpainter": "lama_large",
        "inpainting_size": 1024,
        "inpainting_precision": "bf16",
        "force_use_torch_inpainting": False,
        "solid_fill_pure_bubbles": False,
        "per_block_inpainting": True,
    },
    "render": {
        "renderer": "none",
        "layout_mode": "smart_scaling",
        "center_text_in_bubble": False,
    },
    "cli": {
        "use_gpu": True,
        "batch_size": 1,
        "overwrite": True,
        "save_text": True,
        "load_text": False,
        "export_editable_psd": False,
        "format": "png",
    },
}

# Inline script executed strictly inside MTU's own Python subprocess
_MANGALENS_SUBPROCESS_SCRIPT = r"""
import json, sys
from pathlib import Path
import numpy as np
from PIL import Image

raw_stage = Path(sys.argv[1])
mask_dir = Path(sys.argv[2])
stems_json = sys.argv[3]
file_names = json.loads(stems_json)

mask_dir.mkdir(parents=True, exist_ok=True)
use_mtu_helper = True
try:
    from manga_translator.utils.mangalens_detector import (
        build_bubble_mask_from_mangalens_result,
        detect_bubbles_with_mangalens,
    )
except Exception:
    use_mtu_helper = False

if use_mtu_helper:
    for fname in file_names:
        p = raw_stage / fname
        rgb = np.array(Image.open(p).convert("RGB"))
        res = detect_bubbles_with_mangalens(rgb, return_annotated=False, verbose=False)
        comb = build_bubble_mask_from_mangalens_result(res, rgb.shape[:2])
        comb = (comb > 0).astype(np.uint8) * 255 if comb is not None else np.zeros(rgb.shape[:2], dtype=np.uint8)
        Image.fromarray(comb, mode="L").save(mask_dir / f"{p.stem}_bubbles.png")
else:
    import cv2
    from ultralytics import YOLO
    model = YOLO(str(Path("models") / "detection" / "mangalens.pt"))
    for fname in file_names:
        p = raw_stage / fname
        rgb = np.array(Image.open(p).convert("RGB"))
        H, W = rgb.shape[:2]
        comb = np.zeros((H, W), dtype=np.uint8)
        results = model.predict(rgb, imgsz=1600, conf=0.25, iou=0.7, verbose=False)
        for r in results:
            if getattr(r, "masks", None) is not None and r.masks is not None:
                for m in r.masks.data.cpu().numpy():
                    mr = cv2.resize(m.astype(np.float32), (W, H), interpolation=cv2.INTER_LINEAR)
                    comb[mr > 0.5] = 255
        Image.fromarray(comb, mode="L").save(mask_dir / f"{p.stem}_bubbles.png")
"""


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


class MTUVisionBackend(VisualBackend):
    """External `manga-translator-ui` backend invoked exclusively via subprocess."""

    name = "mtu"

    def __init__(self, mtu_dir: Optional[str | Path], mtu_python: Optional[str | Path] = None) -> None:
        self.mtu_dir: Optional[Path] = Path(mtu_dir).expanduser().resolve() if mtu_dir else None
        if mtu_python:
            self.mtu_python: Optional[Path] = Path(mtu_python).expanduser().resolve()
        elif self.mtu_dir:
            self.mtu_python = find_mtu_python(self.mtu_dir)
        else:
            self.mtu_python = None

    def require_ctd_model(self) -> Path:
        if self.mtu_dir is None:
            raise SystemExit("MTU is required. Run `manga-loc doctor`.")
        spec = next(m for m in load_models_manifest()["models"] if m["id"] == "comic_text_detector")
        path = self.mtu_dir / spec["target_relpath"]
        if not path.is_file() or path.stat().st_size <= 1024:
            raise SystemExit(f"Required CTD model missing: {path}. Run `manga-loc doctor` for setup details.")
        return path

    def probe_gpu(self) -> Dict[str, Any]:
        """Probe torch/CUDA/MPS availability inside the MTU Python interpreter."""
        if not self.mtu_python or not self.mtu_python.is_file():
            return {"probed": False, "cuda_available": False, "device_name": None, "error": "mtu_python not found"}
        code = (
            "import json\n"
            "info = {'torch': None, 'cuda_available': False, 'mps_available': False, 'device_name': None, 'vram_gb': None}\n"
            "try:\n"
            "    import torch\n"
            "    info['torch'] = torch.__version__\n"
            "    info['cuda_available'] = bool(torch.cuda.is_available())\n"
            "    if info['cuda_available']:\n"
            "        info['device_name'] = torch.cuda.get_device_name(0)\n"
            "        props = torch.cuda.get_device_properties(0)\n"
            "        info['vram_gb'] = round(props.total_memory / (1024**3), 2)\n"
            "    info['mps_available'] = bool(getattr(torch.backends, 'mps', None) and torch.backends.mps.is_available())\n"
            "except Exception as e:\n"
            "    info['error'] = str(e)\n"
            "print(json.dumps(info))\n"
        )
        try:
            proc = subprocess.run(
                [str(self.mtu_python), "-c", code],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=20,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                data = json.loads(proc.stdout.strip().splitlines()[-1])
                data["probed"] = True
                return data
            return {
                "probed": False,
                "cuda_available": False,
                "error": (proc.stderr or proc.stdout).strip()[:300],
            }
        except Exception as e:
            return {"probed": False, "cuda_available": False, "error": str(e)}

    def check_health(self, verify_hash: bool = False) -> Dict[str, Any]:
        manifest = load_models_manifest()
        mtu_ok = bool(self.mtu_dir and self.mtu_dir.is_dir() and (self.mtu_dir / "manga_translator").is_dir())
        py_ok = bool(self.mtu_python and self.mtu_python.is_file())
        gpu = self.probe_gpu() if py_ok else {"probed": False, "cuda_available": False}

        model_statuses: List[Dict[str, Any]] = []
        missing_models: List[str] = []
        hash_mismatches: List[str] = []

        for m in manifest.get("models", []):
            rel = m["target_relpath"]
            target = (self.mtu_dir / rel) if self.mtu_dir else None
            present = False
            size_mb: Optional[float] = None
            hash_ok: Optional[bool] = None
            missing_files: List[str] = []

            if target is not None:
                if m["kind"] == "hf_dir":
                    req_files = m.get("files", [])
                    missing_files = [fn for fn in req_files if not (target / fn).is_file()]
                    present = target.is_dir() and len(missing_files) == 0
                    if target.is_dir():
                        total_b = sum(f.stat().st_size for f in target.glob("*") if f.is_file())
                        size_mb = round(total_b / (1024 * 1024), 2)
                else:
                    present = target.is_file() and target.stat().st_size > 1024
                    if present:
                        size_mb = round(target.stat().st_size / (1024 * 1024), 2)
                        if verify_hash and m.get("sha256"):
                            actual = _sha256_file(target)
                            hash_ok = actual == m["sha256"].lower()
                            if not hash_ok:
                                hash_mismatches.append(m["id"])

            if m.get("required", True) and not present:
                missing_models.append(m["id"])

            entry: Dict[str, Any] = {
                "id": m["id"],
                "name": m["name"],
                "required": m.get("required", True),
                "target": str(target) if target else rel,
                "present": present,
                "size_mb": size_mb,
                "upstream_repo": m.get("upstream_repo"),
                "license": m.get("license"),
            }
            if missing_files:
                entry["missing_files"] = missing_files
            if verify_hash and hash_ok is not None:
                entry["hash_ok"] = hash_ok
            model_statuses.append(entry)

        ready = mtu_ok and py_ok and len(missing_models) == 0 and len(hash_mismatches) == 0
        return {
            "backend": self.name,
            "ready": ready,
            "mtu_dir": str(self.mtu_dir) if self.mtu_dir else None,
            "mtu_dir_valid": mtu_ok,
            "mtu_python": str(self.mtu_python) if self.mtu_python else None,
            "mtu_python_valid": py_ok,
            "gpu": gpu,
            "models": model_statuses,
            "missing_models": missing_models,
            "hash_mismatches": hash_mismatches,
        }

    def _load_base_mtu_config(self) -> Dict[str, Any]:
        assert self.mtu_dir is not None
        for rel in ("config/config.json", "config/config-example.json"):
            p = self.mtu_dir / rel
            if p.is_file():
                try:
                    return copy.deepcopy(json.loads(p.read_text(encoding="utf-8-sig")))
                except Exception:
                    pass
        return copy.deepcopy(DEFAULT_MTU_CONFIG)

    def extract_batch(
        self,
        imgs: List[Path],
        work_dir: Path,
        device: str = "auto",
    ) -> Dict[str, ExtractedPageData]:
        if not self.mtu_dir or not (self.mtu_dir / "manga_translator").is_dir():
            raise SystemExit(
                "MTU vision backend directory not found or invalid.\n"
                "Run `manga-loc doctor` to inspect your environment, or `manga-loc setup --mtu-dir <path>` "
                "(or `manga-loc setup --install-mtu`) to configure it."
            )
        if not self.mtu_python or not self.mtu_python.is_file():
            raise SystemExit(
                f"Python interpreter not found inside MTU directory: {self.mtu_dir}\n"
                "Run `manga-loc setup --mtu-dir <path> --mtu-python <python>` or `manga-loc doctor`."
            )

        self.require_ctd_model()
        raw_stage = work_dir / "raw_stage"
        mtu_out = work_dir / "mtu_stage_out"
        clean_dir = work_dir / "clean"
        mask_dir = work_dir / "bubble_masks"
        text_mask_dir = work_dir / "text_masks"
        for d in (raw_stage, mtu_out, clean_dir, mask_dir, text_mask_dir):
            d.mkdir(parents=True, exist_ok=True)

        # Preserve existing raw_stage files from prior runs (important for incremental `extract --pages`)
        for p in imgs:
            shutil.copy2(p, raw_stage / p.name)
            (text_mask_dir / f"{p.stem}.png").unlink(missing_ok=True)

        # Determine whether to pass --use-gpu
        if device == "cpu":
            use_gpu = False
        elif device in ("cuda", "gpu"):
            use_gpu = True
        else:
            gpu_info = self.probe_gpu()
            use_gpu = bool(gpu_info.get("cuda_available") or gpu_info.get("mps_available"))

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        with TemporaryDirectory(prefix="mtu_batch_", dir=work_dir) as batch_tmp:
            batch_stage = Path(batch_tmp)
            for p in imgs:
                shutil.copy2(raw_stage / p.name, batch_stage / p.name)

            # Step 1: MangaLens bubble segmentation in isolated MTU subprocess (clean GPU memory release)
            ml_proc = subprocess.run(
                [
                    str(self.mtu_python),
                    "-c",
                    _MANGALENS_SUBPROCESS_SCRIPT,
                    str(batch_stage),
                    str(mask_dir),
                    json.dumps([p.name for p in imgs], ensure_ascii=False),
                ],
                cwd=str(self.mtu_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            (work_dir / "mangalens_extract.log").write_text(
                f"EXIT={ml_proc.returncode}\n--- STDOUT ---\n{ml_proc.stdout}\n--- STDERR ---\n{ml_proc.stderr}",
                encoding="utf-8",
            )
            if ml_proc.returncode != 0:
                raise SystemExit(
                    f"MangaLens bubble segmentation failed (exit {ml_proc.returncode}). "
                    f"See {work_dir / 'mangalens_extract.log'}"
                )

            # Step 2: MTU detection + MangaOCR + raw text mask capture (subprocess)
            # P0 + P1 VRAM optimization:
            # - Disable duplicate MangaLens loading inside MTU (Step 1 already produced bubble_masks).
            # - Skip full-page LaMa Large during extract (`inpainter: "original"`); all selective
            #   cleanup runs on-demand per-region during `render` using flat-fill + bf16 local-crop LaMa.
            cfg = self._load_base_mtu_config()
            cfg.setdefault("translator", {})["translator"] = "original"
            cfg["translator"]["target_lang"] = "CHS"
            cfg.setdefault("render", {})["renderer"] = "none"
            cfg["render"]["layout_mode"] = "smart_scaling"
            cfg["render"]["center_text_in_bubble"] = False
            cfg.setdefault("detector", {})["use_yolo_obb"] = True
            cfg.setdefault("ocr", {})["ocr"] = "mocr"
            cfg["ocr"]["use_model_bubble_filter"] = False
            cfg["ocr"]["use_model_bubble_repair_intersection"] = False
            cfg["ocr"]["limit_mask_dilation_to_bubble_mask"] = False
            cfg.setdefault("inpainter", {})["inpainter"] = "lama_large"
            cfg["inpainter"]["inpainting_size"] = 1024
            cfg["inpainter"]["inpainting_precision"] = "bf16" if use_gpu else "fp32"
            cfg["inpainter"]["per_block_inpainting"] = True
            cfg["inpainter"]["solid_fill_pure_bubbles"] = False
            cfg.setdefault("cli", {})["use_gpu"] = use_gpu
            cfg["cli"]["batch_size"] = 1
            cfg["cli"]["overwrite"] = True
            cfg["cli"]["save_text"] = True
            cfg["cli"]["load_text"] = False
            cfg["cli"]["export_editable_psd"] = False
            cfg["cli"]["format"] = "png"

            # `extract_config.json` is consumed later by `render` selective cleanup (uses lama_large + bf16).
            cfg_path = work_dir / "extract_config.json"
            cfg_path.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")

            # `capture_config.json` lives strictly inside batch_tmp so it auto-cleans after extract.
            capture_cfg = copy.deepcopy(cfg)
            capture_cfg["inpainter"]["inpainter"] = "original"
            capture_cfg_path = batch_stage / "capture_config.json"
            capture_cfg_path.write_text(json.dumps(capture_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

            mtu_cmd = [
                str(self.mtu_python),
                str(Path(__file__).with_name("mtu_cleanup_worker.py")),
                "capture",
                str(text_mask_dir),
                "local",
                "-i",
                str(batch_stage),
                "-o",
                str(mtu_out),
                "--config",
                str(capture_cfg_path),
                "--overwrite",
            ]
            if use_gpu:
                mtu_cmd.append("--use-gpu")

            proc = subprocess.run(
                mtu_cmd,
                cwd=str(self.mtu_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
            (work_dir / "mtu_extract.log").write_text(
                f"EXIT={proc.returncode}\n--- STDOUT ---\n{proc.stdout}\n--- STDERR ---\n{proc.stderr}",
                encoding="utf-8",
            )
            if proc.returncode != 0:
                raise SystemExit(f"MTU extraction failed (exit {proc.returncode}). See {work_dir / 'mtu_extract.log'}")

            # Step 3: Collect masks, raw OCR regions, and clean baseline placeholder
            from PIL import Image

            json_dir = batch_stage / "manga_translator_work" / "json"
            extracted: Dict[str, ExtractedPageData] = {}
            for p in imgs:
                stem = p.stem
                raw_staged = raw_stage / p.name
                clean_dst = clean_dir / f"{stem}.png"
                if raw_staged.suffix.lower() == ".png":
                    shutil.copy2(raw_staged, clean_dst)
                else:
                    Image.open(raw_staged).convert("RGB").save(clean_dst)

                jf = json_dir / f"{stem}_translations.json"
                raw_regs: List[Dict[str, Any]] = []
                if jf.exists():
                    data = json.loads(jf.read_text(encoding="utf-8-sig"))
                    val = next(iter(data.values()))
                    raw_regs = val.get("regions", []) if isinstance(val, dict) else val

                text_mask = text_mask_dir / f"{stem}.png"
                if not text_mask.is_file():
                    if raw_regs:
                        raise SystemExit(f"MTU produced OCR without a detector mask for {stem}. See {work_dir / 'mtu_extract.log'}")
                    with Image.open(raw_staged) as source:
                        Image.new("L", source.size).save(text_mask)
                extracted[stem] = ExtractedPageData(
                    stem=stem,
                    raw_path=raw_staged,
                    clean_path=clean_dst,
                    mask_path=mask_dir / f"{stem}_bubbles.png",
                    raw_regions=raw_regs,
                    text_mask_path=text_mask,
                )
        return extracted

    def segment_bubbles_batch(
        self,
        imgs: List[Path],
        mask_dir: Path,
        log_path: Optional[Path] = None,
    ) -> Dict[str, Path]:
        """Run MangaLens bubble segmentation in an isolated MTU subprocess (fast ~14s / 150 pages)."""
        if not self.mtu_dir or not (self.mtu_dir / "manga_translator").is_dir():
            raise SystemExit(
                "MTU vision backend directory not found or invalid.\n"
                "Run `manga-loc doctor` to inspect your environment, or `manga-loc setup --mtu-dir <path>`."
            )
        if not self.mtu_python or not self.mtu_python.is_file():
            raise SystemExit(
                f"Python interpreter not found inside MTU directory: {self.mtu_dir}\n"
                "Run `manga-loc setup --mtu-dir <path> --mtu-python <python>` or `manga-loc doctor`."
            )
        mask_dir.mkdir(parents=True, exist_ok=True)
        if not imgs:
            return {}

        env = os.environ.copy()
        env["PYTHONUTF8"] = "1"
        env["PYTHONDONTWRITEBYTECODE"] = "1"

        # If all source images live in the same parent folder, avoid copying them to a temp stage
        unique_parents = {p.parent.resolve() for p in imgs}
        if len(unique_parents) == 1:
            src_dir = next(iter(unique_parents))
            ml_proc = subprocess.run(
                [
                    str(self.mtu_python),
                    "-c",
                    _MANGALENS_SUBPROCESS_SCRIPT,
                    str(src_dir),
                    str(mask_dir),
                    json.dumps([p.name for p in imgs], ensure_ascii=False),
                ],
                cwd=str(self.mtu_dir),
                env=env,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
            )
        else:
            with TemporaryDirectory(prefix="mangalens_scan_") as tmp_s:
                stage = Path(tmp_s)
                names = []
                for p in imgs:
                    shutil.copy2(p, stage / p.name)
                    names.append(p.name)
                ml_proc = subprocess.run(
                    [
                        str(self.mtu_python),
                        "-c",
                        _MANGALENS_SUBPROCESS_SCRIPT,
                        str(stage),
                        str(mask_dir),
                        json.dumps(names, ensure_ascii=False),
                    ],
                    cwd=str(self.mtu_dir),
                    env=env,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                )

        if log_path is not None:
            log_path.parent.mkdir(parents=True, exist_ok=True)
            log_path.write_text(
                f"EXIT={ml_proc.returncode}\n--- STDOUT ---\n{ml_proc.stdout}\n--- STDERR ---\n{ml_proc.stderr}",
                encoding="utf-8",
            )
        if ml_proc.returncode != 0:
            err_tail = (ml_proc.stderr or ml_proc.stdout or "").strip()[-600:]
            raise SystemExit(
                f"MangaLens bubble segmentation failed (exit {ml_proc.returncode})."
                + (f" See {log_path}" if log_path else f"\n{err_tail}")
            )
        return {p.stem: mask_dir / f"{p.stem}_bubbles.png" for p in imgs}

    def repair_batch(self, pages: Dict[str, Any], config_path: Path, result_dir: Path,
                     ctd_model: Path) -> Dict[str, Any]:
        if not self.mtu_dir or not self.mtu_python:
            raise SystemExit("MTU is required for selective cleanup. Run `manga-loc doctor`.")

        requests = result_dir / "requests.json"
        requests.write_text(json.dumps(pages, ensure_ascii=False), encoding="utf-8")
        cmd = [str(self.mtu_python), str(Path(__file__).with_name("mtu_cleanup_worker.py")),
               "repair", str(config_path), str(requests), str(result_dir), str(ctd_model)]
        proc = subprocess.run(
            cmd,
            cwd=str(self.mtu_dir), env={**os.environ, "PYTHONUTF8": "1", "PYTHONDONTWRITEBYTECODE": "1"},
            capture_output=True, text=True, encoding="utf-8", errors="replace",
        )
        log = config_path.parent / "mtu_cleanup.log"
        log.write_text(f"EXIT={proc.returncode}\n{proc.stdout}\n{proc.stderr}", encoding="utf-8")
        if proc.returncode != 0:
            raise SystemExit(f"MTU selective cleanup failed (exit {proc.returncode}). See {log}")
        return json.loads((result_dir / "cleanup.json").read_text(encoding="utf-8"))
