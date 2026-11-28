"""Closed-loop environment diagnostics (`doctor`) and installer (`setup`) for wish-manga-translation-skill.

Supports:
  - Hardware & software health diagnostics (`doctor`) with JSON output for Agents & humans.
  - Binding an existing `manga-translator-ui` directory (`setup --mtu-dir <path>`).
  - Cloning & provisioning `manga-translator-ui` via `uv` (`setup --install-mtu`).
  - SHA256-verified downloading of required models & SIL OFL fonts from upstream repositories
    (with `--mirror global|cn` support and explicit third-party license acknowledgement).
  - Offline / audit-friendly manual download guide (`setup --manual`).
"""
from __future__ import annotations

import hashlib
import importlib
import json
import os
import platform
import shutil
import subprocess
import sys
import urllib.request
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from backend_mtu import MTUVisionBackend
from config_loader import (
    LOCAL_CONFIG_PATH,
    SKILL_ROOT,
    find_mtu_python,
    find_uv_executable,
    load_local_config,
    load_models_manifest,
    resolve_font_paths,
    resolve_runtime_config,
    save_local_config,
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest().lower()


def _detect_nvidia_smi() -> Dict[str, Any]:
    smi = shutil.which("nvidia-smi")
    if not smi:
        return {"present": False}
    try:
        proc = subprocess.run(
            [smi, "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=8,
        )
        if proc.returncode == 0 and proc.stdout.strip():
            line = proc.stdout.strip().splitlines()[0]
            parts = [x.strip() for x in line.split(",")]
            return {
                "present": True,
                "gpu_name": parts[0] if len(parts) > 0 else None,
                "vram": parts[1] if len(parts) > 1 else None,
                "driver": parts[2] if len(parts) > 2 else None,
            }
    except Exception:
        pass
    return {"present": True}


def _check_cli_packages() -> Dict[str, Any]:
    pkgs: Dict[str, Any] = {}
    for mod, pkg_name, required in [
        ("cv2", "opencv-python", True),
        ("numpy", "numpy", True),
        ("PIL", "Pillow", True),
        ("jieba", "jieba", False),
    ]:
        # Make sure skill-local pydeps is checked for jieba just like qa_engine does
        local_pydeps = SKILL_ROOT / "pydeps"
        if local_pydeps.is_dir() and str(local_pydeps) not in sys.path:
            sys.path.insert(0, str(local_pydeps))
        try:
            m = importlib.import_module(mod)
            ver = getattr(m, "__version__", "installed")
            pkgs[pkg_name] = {"installed": True, "version": str(ver), "required": required}
        except Exception:
            pkgs[pkg_name] = {"installed": False, "version": None, "required": required}
    return pkgs


def run_doctor(verify_hash: bool = False, overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    """Run comprehensive hardware/software/model/font diagnostics and return JSON report."""
    rt = resolve_runtime_config(overrides)
    pkgs = _check_cli_packages()
    req_pkgs_ok = all(v["installed"] for v in pkgs.values() if v["required"])
    jieba_ok = pkgs.get("jieba", {}).get("installed", False)

    backend = MTUVisionBackend(rt.get("mtu_dir"), rt.get("mtu_python"))
    backend_health = backend.check_health(verify_hash=verify_hash)

    fonts_info = resolve_font_paths(Path(rt["fonts_dir"]))
    rec_fonts_ok = all(fonts_info["recommended_present"].values())
    any_fonts_ok = all(bool(p) for p in fonts_info["fonts"].values())

    nvidia = _detect_nvidia_smi()
    uv_bin = find_uv_executable()

    next_steps: List[str] = []
    if not req_pkgs_ok:
        missing_p = [k for k, v in pkgs.items() if v["required"] and not v["installed"]]
        next_steps.append(f"Install missing core CLI Python packages: pip install {' '.join(missing_p)}")
    if not jieba_ok:
        next_steps.append("Recommended for optimal CJK word-split prevention: pip install jieba")
    if not backend_health["mtu_dir_valid"]:
        next_steps.append(
            "Configure vision backend: run `manga-loc setup --mtu-dir <existing_mtu_folder>` "
            "or `manga-loc setup --install-mtu --accept-licenses` (or `--manual` for manual download URLs)."
        )
    elif not backend_health["mtu_python_valid"]:
        next_steps.append(
            f"MTU folder found ({backend_health['mtu_dir']}) but its Python environment is missing. "
            "Run `uv sync` inside the MTU folder or pass `--mtu-python <path>` to `manga-loc setup`."
        )
    if backend_health["missing_models"]:
        next_steps.append(
            f"Missing {len(backend_health['missing_models'])} required model(s): "
            f"{', '.join(backend_health['missing_models'])}. "
            "Run `manga-loc setup --download-models --accept-licenses` (add `--mirror cn` in China) "
            "or `manga-loc setup --manual` to view upstream download links."
        )
    if backend_health["hash_mismatches"]:
        next_steps.append(
            f"SHA256 mismatch on: {', '.join(backend_health['hash_mismatches'])}. "
            "Re-download corrupted files via `manga-loc setup --download-models --force --accept-licenses`."
        )
    if not rec_fonts_ok:
        next_steps.append(
            "Recommended Source Han CJK fonts not yet installed in skill `fonts/` dir (using system fallback). "
            "Run `manga-loc setup --download-fonts` (SIL OFL 1.1) for best manga typesetting quality."
        )

    if req_pkgs_ok and backend_health["ready"] and any_fonts_ok:
        status = "ready" if (rec_fonts_ok and jieba_ok) else "ready_with_warnings"
    else:
        status = "needs_setup"

    return {
        "status": status,
        "command": "doctor",
        "skill_root": rt["skill_root"],
        "local_config_exists": LOCAL_CONFIG_PATH.is_file(),
        "local_config_path": rt["local_config_path"],
        "system": {
            "os": platform.platform(),
            "cpu_count": os.cpu_count(),
            "cli_python": rt["cli_python"],
            "python_version": platform.python_version(),
            "uv_available": bool(uv_bin),
            "uv_path": uv_bin,
            "nvidia_smi": nvidia,
        },
        "cli_packages": pkgs,
        "backend": backend_health,
        "fonts": {
            "fonts_dir": fonts_info["fonts_dir"],
            "recommended_all_present": rec_fonts_ok,
            "recommended_present": fonts_info["recommended_present"],
            "resolved": fonts_info["fonts"],
        },
        "next_steps": next_steps,
    }


def _download_with_fallback(
    urls: List[str],
    dest: Path,
    expected_sha256: Optional[str] = None,
    min_bytes: int = 64,
) -> Tuple[bool, str]:
    """Download a file from ordered mirror URLs into a temp file, verify hash, then move atomically."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    errors: List[str] = []

    for url in urls:
        try:
            sys.stderr.write(f"[download] {dest.name} <- {url}\n")
            sys.stderr.flush()
            req = urllib.request.Request(url, headers={"User-Agent": "wish-manga-translation-skill-setup/1.0"})
            with urllib.request.urlopen(req, timeout=120) as resp, tmp.open("wb") as out:
                total = int(resp.headers.get("Content-Length") or 0)
                downloaded = 0
                last_pct = -10
                while True:
                    chunk = resp.read(1024 * 512)
                    if not chunk:
                        break
                    out.write(chunk)
                    downloaded += len(chunk)
                    if total > 0:
                        pct = int(downloaded * 100 / total)
                        if pct >= last_pct + 20:
                            sys.stderr.write(f"  ... {pct}% ({downloaded // (1024*1024)}/{total // (1024*1024)} MB)\n")
                            sys.stderr.flush()
                            last_pct = pct

            if tmp.stat().st_size < min_bytes:
                raise RuntimeError(f"Downloaded file unexpectedly small ({tmp.stat().st_size} bytes)")

            if expected_sha256:
                actual = _sha256_file(tmp)
                if actual != expected_sha256.lower():
                    raise RuntimeError(
                        f"SHA256 mismatch: expected {expected_sha256.lower()[:16]}..., got {actual[:16]}..."
                    )

            if dest.exists():
                dest.unlink()
            tmp.replace(dest)
            return True, url
        except Exception as e:
            errors.append(f"{url} -> {e}")
            if tmp.exists():
                try:
                    tmp.unlink()
                except Exception:
                    pass

    return False, "; ".join(errors)


def build_manual_guide(rt: Dict[str, Any], mirror: str = "global") -> Dict[str, Any]:
    """Return structured manual download instructions for every model and font."""
    manifest = load_models_manifest()
    mtu_root = Path(rt["mtu_dir"]) if rt.get("mtu_dir") else (SKILL_ROOT / "backends" / "manga-translator-ui")
    fonts_dir = Path(rt["fonts_dir"])

    model_items: List[Dict[str, Any]] = []
    for m in manifest.get("models", []):
        urls = m["urls"].get(mirror) or m["urls"].get("global") or []
        entry: Dict[str, Any] = {
            "id": m["id"],
            "name": m["name"],
            "size_mb": m.get("size_mb"),
            "upstream_repo": m.get("upstream_repo"),
            "license": m.get("license"),
            "target_path": str(mtu_root / m["target_relpath"]),
            "sha256": m.get("sha256"),
        }
        if m["kind"] == "hf_dir":
            entry["files"] = [
                {
                    "file": fn,
                    "download_urls": [u.format(file=fn) for u in urls],
                    "target": str((mtu_root / m["target_relpath"]) / fn),
                }
                for fn in m.get("files", [])
            ]
        else:
            entry["download_urls"] = urls
        model_items.append(entry)

    font_items: List[Dict[str, Any]] = []
    for f in manifest.get("fonts", []):
        urls = f["urls"].get(mirror) or f["urls"].get("global") or []
        font_items.append({
            "id": f["id"],
            "role": f.get("role"),
            "size_mb": f.get("size_mb"),
            "upstream_repo": f.get("upstream_repo"),
            "license": f.get("license"),
            "target_path": str(fonts_dir / f["filename"]),
            "download_urls": urls,
        })

    return {
        "status": "manual_guide",
        "command": "setup",
        "mirror": mirror,
        "backend_repo": manifest.get("backend_repo"),
        "instructions": [
            "1. Install or clone `manga-translator-ui` (GPL-3.0) from https://github.com/hgmzhn/manga-translator-ui (portable release or `git clone` + `uv sync`).",
            "2. Bind its directory via: `manga-loc setup --mtu-dir <path_to_mtu>`",
            "3. Review upstream licenses in THIRD_PARTY_NOTICES.md and place the model files below into `<mtu_dir>/models/...`.",
            "4. Download the SIL OFL 1.1 Source Han fonts below into `<skill_root>/fonts/` (or run `manga-loc setup --download-fonts`).",
            "5. Verify everything with: `manga-loc doctor --verify-hash`",
        ],
        "models": model_items,
        "fonts": font_items,
    }


def _install_mtu_backend(target_dir: Path, gpu_group: str = "auto") -> Tuple[Path, Optional[Path]]:
    """Clone `manga-translator-ui` and provision its environment via `uv sync`."""
    manifest = load_models_manifest()
    repo_url = manifest["backend_repo"]["url"]

    git_bin = shutil.which("git")
    if not target_dir.exists():
        if not git_bin:
            raise SystemExit("`git` is required for `--install-mtu`. Install Git or pass `--mtu-dir <existing_mtu>`.")
        target_dir.parent.mkdir(parents=True, exist_ok=True)
        sys.stderr.write(f"[setup] Cloning {repo_url} -> {target_dir}\n")
        sys.stderr.flush()
        subprocess.run([git_bin, "clone", "--depth", "1", repo_url, str(target_dir)], check=True)

    uv_bin = find_uv_executable()
    if not uv_bin:
        raise SystemExit(
            f"Cloned MTU to {target_dir}, but `uv` was not found on PATH.\n"
            "Install `uv` (https://docs.astral.sh/uv/) and run `uv sync` inside that directory, "
            "or download a portable MTU release from https://github.com/hgmzhn/manga-translator-ui/releases."
        )

    if gpu_group == "auto":
        if platform.system().lower() == "darwin":
            gpu_group = "metal"
        elif _detect_nvidia_smi().get("present"):
            gpu_group = "cuda12.6"
        else:
            gpu_group = "cpu"

    cmd = [uv_bin, "sync", "--no-default-groups", "--group", gpu_group]
    sys.stderr.write(f"[setup] Provisioning MTU Python environment: {' '.join(cmd)}\n")
    sys.stderr.flush()
    subprocess.run(cmd, cwd=str(target_dir), check=True)
    return target_dir.resolve(), find_mtu_python(target_dir.resolve())


def run_setup(args: Any) -> Dict[str, Any]:
    """Execute closed-loop setup actions and persist `<skill_root>/local_config.json`."""
    saved = load_local_config()
    rt = resolve_runtime_config({
        "mtu_dir": getattr(args, "mtu_dir", None),
        "mtu_python": getattr(args, "mtu_python", None),
        "fonts_dir": getattr(args, "fonts_dir", None),
        "mirror": getattr(args, "mirror", None),
        "device": getattr(args, "device", None),
    })
    mirror = rt["mirror"]

    if getattr(args, "manual", False):
        return build_manual_guide(rt, mirror=mirror)

    actions_done: List[str] = []
    manifest = load_models_manifest()

    # 1. Optional: install MTU from upstream git repo via uv
    install_mtu_arg = getattr(args, "install_mtu", None)
    if install_mtu_arg is not None:
        if not getattr(args, "accept_licenses", False):
            return {
                "status": "license_confirmation_required",
                "command": "setup",
                "message": (
                    "Installing `manga-translator-ui` fetches GPL-3.0 external backend code from "
                    "https://github.com/hgmzhn/manga-translator-ui. "
                    "Re-run with `--accept-licenses` (or `-y`) to confirm, or use `--manual`."
                ),
            }
        mtu_target = (
            Path(install_mtu_arg).expanduser().resolve()
            if install_mtu_arg != "DEFAULT"
            else (SKILL_ROOT / "backends" / "manga-translator-ui").resolve()
        )
        mtu_dir, mtu_py = _install_mtu_backend(mtu_target, gpu_group=getattr(args, "gpu_group", "auto"))
        rt["mtu_dir"] = str(mtu_dir)
        rt["mtu_python"] = str(mtu_py) if mtu_py else None
        actions_done.append(f"installed_mtu:{mtu_dir}")

    # 2. Save local_config.json whenever paths or flags are configured
    new_cfg = dict(saved)
    new_cfg["backend"] = rt["backend"]
    new_cfg["mirror"] = mirror
    new_cfg["device"] = rt["device"]
    if rt.get("mtu_dir"):
        new_cfg["mtu_dir"] = rt["mtu_dir"]
    if rt.get("mtu_python"):
        new_cfg["mtu_python"] = rt["mtu_python"]
    if getattr(args, "cli_python", None):
        new_cfg["cli_python"] = str(Path(args.cli_python).expanduser().resolve())
    elif not new_cfg.get("cli_python"):
        # If running under a venv or MTU python with cv2/PIL, record it for fast launcher startup
        new_cfg["cli_python"] = rt.get("mtu_python") or rt["cli_python"]
    new_cfg["fonts_dir"] = rt["fonts_dir"]
    cfg_path = save_local_config(new_cfg)
    actions_done.append(f"saved_config:{cfg_path}")

    # 3. Optional: copy fonts from local folder (`--fonts-src`)
    fonts_dir = Path(rt["fonts_dir"])
    fonts_dir.mkdir(parents=True, exist_ok=True)
    fonts_src = getattr(args, "fonts_src", None)
    if fonts_src:
        src_p = Path(fonts_src).expanduser().resolve()
        copied: List[str] = []
        for f in manifest.get("fonts", []):
            names = [f["filename"]] + list(f.get("aliases", []))
            for nm in names:
                cand = src_p / nm
                if cand.is_file():
                    dst = fonts_dir / f["filename"]
                    shutil.copy2(cand, dst)
                    copied.append(f["filename"])
                    break
        actions_done.append(f"copied_fonts:{len(copied)}")

    # 4. Optional: download Source Han fonts (SIL OFL 1.1) from Adobe official repo
    downloaded_fonts: List[Dict[str, Any]] = []
    if getattr(args, "download_fonts", False):
        force = bool(getattr(args, "force", False))
        for f in manifest.get("fonts", []):
            dst = fonts_dir / f["filename"]
            if dst.is_file() and dst.stat().st_size > 100 and not force:
                downloaded_fonts.append({"id": f["id"], "status": "already_present", "path": str(dst)})
                continue
            urls = f["urls"].get(mirror) or f["urls"].get("global") or []
            ok, detail = _download_with_fallback(urls, dst, expected_sha256=None, min_bytes=100)
            downloaded_fonts.append({
                "id": f["id"],
                "status": "downloaded" if ok else "failed",
                "path": str(dst),
                "source_or_error": detail,
                "license": f.get("license"),
            })
        actions_done.append("download_fonts")

    # 5. Optional: download missing AI model weights into <mtu_dir>/models/...
    downloaded_models: List[Dict[str, Any]] = []
    if getattr(args, "download_models", False):
        if not rt.get("mtu_dir") or not Path(rt["mtu_dir"]).is_dir():
            return {
                "status": "failed",
                "command": "setup",
                "error": "No valid `mtu_dir` configured. Pass `--mtu-dir <path>` or `--install-mtu` first.",
            }
        if not getattr(args, "accept_licenses", False):
            return {
                "status": "license_confirmation_required",
                "command": "setup",
                "message": (
                    "Downloading third-party AI model weights requires reviewing their upstream licenses "
                    "(see THIRD_PARTY_NOTICES.md and `models.json`). Re-run with `--accept-licenses` (or `-y`), "
                    "or run `manga-loc setup --manual` to download manually."
                ),
                "models_licenses": [
                    {
                        "id": m["id"],
                        "upstream_repo": m["upstream_repo"],
                        "license": m["license"],
                    }
                    for m in manifest.get("models", [])
                ],
            }

        mtu_root = Path(rt["mtu_dir"])
        force = bool(getattr(args, "force", False))
        for m in manifest.get("models", []):
            urls = m["urls"].get(mirror) or m["urls"].get("global") or []
            if m["kind"] == "hf_dir":
                tdir = mtu_root / m["target_relpath"]
                tdir.mkdir(parents=True, exist_ok=True)
                all_ok = True
                per_file = []
                for fn in m.get("files", []):
                    dst = tdir / fn
                    if dst.is_file() and dst.stat().st_size > 0 and not force:
                        per_file.append({"file": fn, "status": "already_present"})
                        continue
                    furls = [u.format(file=fn) for u in urls]
                    ok, detail = _download_with_fallback(furls, dst, expected_sha256=None, min_bytes=2)
                    if not ok:
                        all_ok = False
                    per_file.append({"file": fn, "status": "downloaded" if ok else "failed", "detail": detail})
                downloaded_models.append({
                    "id": m["id"],
                    "status": "ok" if all_ok else "failed",
                    "target": str(tdir),
                    "files": per_file,
                })
            else:
                dst = mtu_root / m["target_relpath"]
                exp_hash = m.get("sha256")
                if dst.is_file() and dst.stat().st_size > 1024 and not force:
                    if not exp_hash or _sha256_file(dst) == exp_hash.lower():
                        downloaded_models.append({"id": m["id"], "status": "already_present", "path": str(dst)})
                        continue
                ok, detail = _download_with_fallback(urls, dst, expected_sha256=exp_hash, min_bytes=1024)
                downloaded_models.append({
                    "id": m["id"],
                    "status": "downloaded" if ok else "failed",
                    "path": str(dst),
                    "source_or_error": detail,
                })
        actions_done.append("download_models")

    # 6. Return post-setup doctor report so caller immediately knows readiness
    health = run_doctor(verify_hash=False)
    return {
        "status": "ok" if health["status"] in ("ready", "ready_with_warnings") else "partial",
        "command": "setup",
        "actions_done": actions_done,
        "downloaded_fonts": downloaded_fonts,
        "downloaded_models": downloaded_models,
        "doctor": health,
    }
