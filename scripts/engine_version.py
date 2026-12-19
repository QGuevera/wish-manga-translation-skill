"""Engine version metadata and per-page render state tracking (P0-3).

Tracks which engine version rendered each page inside `<work_dir>/render_state.json`
so algorithm upgrades can immediately identify stale/affected pages without manual scans.
"""
from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

ENGINE_VERSION = "3.2.0"
SYSTEM_NAME = f"BubbleFit-CJK-v{ENGINE_VERSION}"
ENGINE_ALGORITHM_TAGS: List[str] = [
    "conjoined_rect_voronoi_v2",
    "seam_aware_center_v2",
    "overlay_replay_v1",
    "render_overlap_guard_v1",
]
RENDER_STATE_FILENAME = "render_state.json"


def _natural_key(name: str) -> List[Any]:
    return [int(tok) if tok.isdigit() else tok.lower() for tok in re.split(r"(\d+)", str(name))]


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def parse_version(ver: Optional[str]) -> Tuple[int, int, int]:
    """Parse a semantic version string into a comparable 3-tuple; unknown/legacy -> (0, 0, 0)."""
    if not ver:
        return (0, 0, 0)
    s = str(ver).strip().lower()
    if s.startswith("v"):
        s = s[1:]
    nums = [int(x) for x in re.findall(r"\d+", s)[:3]]
    if not nums:
        return (0, 0, 0)
    while len(nums) < 3:
        nums.append(0)
    return (nums[0], nums[1], nums[2])


def compare_versions(a: Optional[str], b: Optional[str]) -> int:
    va = parse_version(a)
    vb = parse_version(b)
    if va < vb:
        return -1
    if va > vb:
        return 1
    return 0


def is_outdated(page_ver: Optional[str], target_ver: str = ENGINE_VERSION) -> bool:
    return compare_versions(page_ver, target_ver) < 0


def load_render_state(work_dir: Path) -> Dict[str, Any]:
    path = Path(work_dir) / RENDER_STATE_FILENAME
    if path.is_file():
        try:
            data = json.loads(path.read_text(encoding="utf-8-sig"))
            if isinstance(data, dict) and isinstance(data.get("pages"), dict):
                return data
        except Exception:
            pass
    return {
        "schema_version": 1,
        "current_engine_version": ENGINE_VERSION,
        "algorithm_tags": list(ENGINE_ALGORITHM_TAGS),
        "pages": {},
    }


def save_render_state(work_dir: Path, state: Dict[str, Any]) -> Path:
    path = Path(work_dir) / RENDER_STATE_FILENAME
    pages = state.get("pages", {})
    ordered_pages = {k: pages[k] for k in sorted(pages.keys(), key=_natural_key)}
    payload = {
        "schema_version": 1,
        "current_engine_version": ENGINE_VERSION,
        "algorithm_tags": list(ENGINE_ALGORITHM_TAGS),
        "updated_at": utc_now_iso(),
        "pages": ordered_pages,
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def update_render_state(
    work_dir: Path,
    page_updates: Dict[str, Dict[str, Any]],
    valid_pages: Optional[Iterable[str]] = None,
) -> Dict[str, Any]:
    """Merge per-page render/finalize provenance into `<work_dir>/render_state.json`."""
    state = load_render_state(work_dir)
    pages: Dict[str, Dict[str, Any]] = dict(state.get("pages", {}))
    if valid_pages is not None:
        valid_set = set(valid_pages)
        pages = {k: v for k, v in pages.items() if k in valid_set}
    for pid, upd in page_updates.items():
        cur = dict(pages.get(pid, {}))
        cur.update(upd)
        pages[pid] = cur
    state["pages"] = pages
    save_render_state(work_dir, state)
    return load_render_state(work_dir)


def get_page_engine_version(
    page_id: str,
    render_state: Optional[Dict[str, Any]] = None,
    layout_meta: Optional[Dict[str, Any]] = None,
) -> Optional[str]:
    if render_state and isinstance(render_state.get("pages"), dict):
        pinfo = render_state["pages"].get(page_id)
        if isinstance(pinfo, dict) and pinfo.get("engine_version"):
            return str(pinfo["engine_version"])
    if layout_meta and isinstance(layout_meta.get(page_id), dict):
        ev = layout_meta[page_id].get("engine_version")
        if ev:
            return str(ev)
    return None
