"""Read-only scanner for `debug_out/` battle history + safe path validation.

Sessions are the direct sub-folders of `debug_out/` (e.g. `bb_pro_live_3`, `farm_live`);
cycle JSON written straight into `debug_out/` belongs to session `ROOT_SESSION`.
Home Village cycles are `cycle_*.json` (main.py), Builder Base cycles are
`bb_cycle_*.json` (builder_base/pipeline.py). Corrupt/unreadable files are skipped.
"""

from __future__ import annotations

import json
import threading
from dataclasses import dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Iterable

ROOT_SESSION = "_root"
IMAGE_SUFFIXES = frozenset({".png", ".jpg", ".jpeg"})
JSON_SUFFIXES = frozenset({".json"})
HV_OVERLAY_NAME = "battle_plan_overlay.png"  # executor.config.OVERLAY_FILENAME
MAX_JSON_BYTES = 8 * 1024 * 1024
SKIP_DIRS = frozenset({"raw"})


class UnsafePathError(ValueError):
    """Path is malformed / tries to escape (HTTP 400) or resolves outside root (HTTP 403)."""

    def __init__(self, message: str, status_code: int = 400) -> None:
        super().__init__(message)
        self.status_code = status_code


def resolve_safe_path(root: Path | str, rel: str | None, allowed_suffixes: Iterable[str]) -> Path:
    """Resolve `rel` inside `root`; raise `UnsafePathError` or `FileNotFoundError`.

    Rejects empty/absolute/drive/UNC paths, `..` components, NUL bytes, disallowed
    suffixes, and anything whose resolved path (symlinks included) is not inside root.
    """
    if rel is None or not str(rel).strip():
        raise UnsafePathError("path wajib diisi")
    rel = str(rel).strip()
    if "\x00" in rel:
        raise UnsafePathError("path tidak valid")
    win = PureWindowsPath(rel)
    posix = PurePosixPath(rel.replace("\\", "/"))
    if win.drive or win.root or posix.is_absolute() or rel.startswith(("/", "\\", "~")):
        raise UnsafePathError("path absolut tidak diizinkan")
    if any(part == ".." for part in posix.parts):
        raise UnsafePathError("path tidak boleh berisi '..'")
    suffixes = {s.lower() for s in allowed_suffixes}
    if posix.suffix.lower() not in suffixes:
        raise UnsafePathError(f"ekstensi tidak diizinkan (hanya {', '.join(sorted(suffixes))})")
    root_resolved = Path(root).resolve()
    candidate = (root_resolved / Path(*posix.parts)).resolve()
    if not candidate.is_relative_to(root_resolved):
        raise UnsafePathError("path di luar debug_out", status_code=403)
    if not candidate.is_file():
        raise FileNotFoundError(rel)
    return candidate


def to_relative(root: Path, path: str | Path | None, *, session_dir: Path | None = None) -> str | None:
    """Absolute/relative artifact path -> posix path relative to root, or None.

    Paths recorded on another machine/worktree fall back to `<session_dir>/<basename>`.
    """
    if not path:
        return None
    root_resolved = root.resolve()
    try:
        p = Path(str(path))
        cand = p if p.is_absolute() else root_resolved / p
        cand = cand.resolve()
        if cand.is_relative_to(root_resolved) and cand.is_file():
            return cand.relative_to(root_resolved).as_posix()
    except (OSError, ValueError):
        pass
    if session_dir is not None:
        name = PureWindowsPath(str(path)).name
        alt = session_dir / name
        try:
            if name and alt.is_file() and alt.resolve().is_relative_to(root_resolved):
                return alt.resolve().relative_to(root_resolved).as_posix()
        except (OSError, ValueError):
            pass
    return None


def _num(value: Any) -> float | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        return float(value)
    return None


def _int(value: Any) -> int | None:
    n = _num(value)
    return int(n) if n is not None else None


@dataclass
class _CacheEntry:
    mtime_ns: int
    size: int
    item: dict[str, Any] | None


class HistoryScanner:
    """Scan `debug_out/` (cached per file mtime/size)."""

    def __init__(self, debug_out_root: Path | str) -> None:
        self.root = Path(debug_out_root)
        self._cache: dict[Path, _CacheEntry] = {}
        self._lock = threading.Lock()

    # ----- discovery -----

    def _session_dirs(self) -> list[tuple[str, Path]]:
        if not self.root.is_dir():
            return []
        out: list[tuple[str, Path]] = [(ROOT_SESSION, self.root)]
        try:
            children = sorted(p for p in self.root.iterdir() if p.is_dir() and p.name not in SKIP_DIRS
                              and not p.name.startswith("."))
        except OSError:
            children = []
        out.extend((p.name, p) for p in children)
        return out

    @staticmethod
    def _cycle_files(directory: Path) -> list[tuple[str, Path]]:
        files: list[tuple[str, Path]] = []
        try:
            files += [("home", p) for p in directory.glob("cycle_*.json") if p.is_file()]
            files += [("builder", p) for p in directory.glob("bb_cycle_*.json") if p.is_file()]
        except OSError:
            pass
        return files

    def _load_item(self, session: str, mode: str, path: Path) -> dict[str, Any] | None:
        try:
            st = path.stat()
        except OSError:
            return None
        with self._lock:
            hit = self._cache.get(path)
            if hit and hit.mtime_ns == st.st_mtime_ns and hit.size == st.st_size:
                return hit.item
        item: dict[str, Any] | None = None
        if st.st_size <= MAX_JSON_BYTES:
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError, UnicodeDecodeError):
                data = None
            if isinstance(data, dict):
                try:
                    item = (self._normalize_bb if mode == "builder" else self._normalize_hv)(session, path, data)
                except Exception:  # never let one odd file break the page
                    item = None
        with self._lock:
            self._cache[path] = _CacheEntry(st.st_mtime_ns, st.st_size, item)
        return item

    # ----- normalization -----

    def _base_item(self, session: str, path: Path, data: dict[str, Any], mode: str) -> dict[str, Any]:
        timing = data.get("timing") if isinstance(data.get("timing"), dict) else {}
        outcome = data.get("outcome") if isinstance(data.get("outcome"), dict) else {}
        rel_json = path.resolve().relative_to(self.root.resolve()).as_posix()
        return {
            "id": f"{session}/{path.stem}",
            "session": session,
            "mode": mode,
            "timestamp": str(data.get("timestamp") or ""),
            "status": str(data.get("status") or "unknown"),
            "dry_run": bool(data.get("dry_run", False)),
            "stars": _int(outcome.get("stars")),
            "destruction_pct": _int(outcome.get("destruction_pct")),
            "time_to_first_action_s": _num(timing.get("time_to_first_action")),
            "total_s": _num(timing.get("total")),
            "banner_detected": bool(data.get("banner_detected", False)),
            "json_path": rel_json,
            "error": data.get("error") if isinstance(data.get("error"), str) else None,
        }

    def _normalize_hv(self, session: str, path: Path, data: dict[str, Any]) -> dict[str, Any]:
        item = self._base_item(session, path, data, "home")
        actions = _int(data.get("action_count")) or 0
        fallback = data.get("fallback_reason")
        item.update({
            "stages_played": 1 if actions > 0 else 0,
            "action_count": actions,
            "llm_used": actions > 0 and not fallback,
            "fallback_reason": str(fallback) if fallback else None,
            "swaps_executed": False,
            "swaps_count": 0,
        })
        overlay = path.parent / HV_OVERLAY_NAME
        item["overlay_path"] = to_relative(self.root, overlay) if actions > 0 else None
        item["raw_path"] = to_relative(self.root, data.get("raw_screenshot"), session_dir=path.parent / "raw")
        return item

    def _normalize_bb(self, session: str, path: Path, data: dict[str, Any]) -> dict[str, Any]:
        item = self._base_item(session, path, data, "builder")
        s1 = _int(data.get("stage_1_action_count")) or 0
        s2 = _int(data.get("stage_2_action_count")) or 0
        reasons_raw = data.get("fallback_reasons")
        reasons = reasons_raw if isinstance(reasons_raw, list) else []
        real_reasons = [str(r) for r in reasons if r]
        planned = len(reasons) if reasons else (int(s1 > 0) + int(s2 > 0))
        swaps = data.get("stage_1_swaps") if isinstance(data.get("stage_1_swaps"), dict) else {}
        swap_list = swaps.get("swaps") if isinstance(swaps.get("swaps"), list) else []
        stages = _int(data.get("stages_played"))
        overlay = None
        for key in ("stage_2_overlay", "stage_1_overlay"):
            overlay = to_relative(self.root, data.get(key), session_dir=path.parent)
            if overlay:
                break
        raw_shots = data.get("raw_screenshots") if isinstance(data.get("raw_screenshots"), dict) else {}
        raw = None
        for key in ("stage_2", "stage_1"):
            raw = to_relative(self.root, raw_shots.get(key), session_dir=path.parent / "raw")
            if raw:
                break
        item.update({
            "stages_played": stages if stages is not None else int(s1 > 0) + int(s2 > 0),
            "action_count": s1 + s2,
            "llm_used": planned > 0 and not real_reasons,
            "fallback_reason": real_reasons[0] if real_reasons else None,
            "swaps_executed": bool(swaps.get("executed", False)),
            "swaps_count": len(swap_list),
            "overlay_path": overlay,
            "raw_path": raw,
        })
        return item

    # ----- public API -----

    def scan(self, session: str | None = None, mode: str | None = None, limit: int = 100) -> dict[str, Any]:
        session = (session or "").strip() or None
        mode = (mode or "").strip().lower() or None
        if mode in ("hv", "home_village"):
            mode = "home"
        if mode in ("bb", "builder_base"):
            mode = "builder"
        limit = max(1, min(int(limit), 5000))

        sessions: list[dict[str, Any]] = []
        all_items: list[dict[str, Any]] = []
        for name, directory in self._session_dirs():
            items = [it for m, p in self._cycle_files(directory)
                     if (it := self._load_item(name, m, p)) is not None]
            if not items and name == ROOT_SESSION:
                continue
            sessions.append({
                "name": name,
                "hv_count": sum(1 for it in items if it["mode"] == "home"),
                "bb_count": sum(1 for it in items if it["mode"] == "builder"),
                "last_timestamp": max((it["timestamp"] for it in items), default=""),
            })
            all_items.extend(items)

        filtered = [it for it in all_items
                    if (session is None or it["session"] == session) and (mode is None or it["mode"] == mode)]
        filtered.sort(key=lambda it: (it["timestamp"], it["id"]), reverse=True)
        sessions.sort(key=lambda s: s["last_timestamp"], reverse=True)
        return {"sessions": sessions, "kpis": compute_kpis(filtered), "items": filtered[:limit],
                "total_items": len(filtered)}


def compute_kpis(items: list[dict[str, Any]]) -> dict[str, Any]:
    # A "match" is a cycle that actually attacked (dry-run plans never touch the phone).
    matches = [it for it in items if (it.get("stages_played") or 0) > 0 and not it.get("dry_run")]
    with_stars = [it for it in matches if it.get("stars") is not None]
    wins = sum(1 for it in with_stars if (it.get("stars") or 0) >= 1)
    pcts = [it["destruction_pct"] for it in items if it.get("destruction_pct") is not None]
    ttfa = [it["time_to_first_action_s"] for it in items if it.get("time_to_first_action_s") is not None]
    llm = sum(1 for it in matches if it.get("llm_used"))

    def avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 2) if values else 0.0

    return {
        "total_matches": len(matches),
        "win_rate": round(100.0 * wins / len(with_stars), 1) if with_stars else 0.0,
        "avg_destruction_pct": avg(pcts),
        "avg_time_to_first_action_s": avg(ttfa),
        "auto_swaps_executed": sum(it.get("swaps_count") or 0 for it in items if it.get("swaps_executed")),
        "llm_rate_pct": round(100.0 * llm / len(matches), 1) if matches else 0.0,
        "hv_count": sum(1 for it in items if it.get("mode") == "home"),
        "bb_count": sum(1 for it in items if it.get("mode") == "builder"),
    }
