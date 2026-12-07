"""Safe `.env` store for the web UI.

Rules:
- Only whitelisted keys (`MANAGED_KEYS`) can be read for display or written.
- `LLM_API_KEY` is NEVER returned raw: only `api_key_masked` + `api_key_set`.
- Writing an empty API key or a masked one (contains `MASK`) keeps the old value.
- Writes are atomic (temp file in the same directory + `os.replace`) and preserve
  comments, blank lines, ordering and every non-managed key already in `.env`.
"""

from __future__ import annotations

import os
import re
import tempfile
import threading
from pathlib import Path
from typing import Mapping

MASK = "\u2022\u2022\u2022\u2022"  # "••••"

API_KEY = "LLM_API_KEY"
MANAGED_KEYS: tuple[str, ...] = (
    "LLM_BASE_URL",
    "LLM_MODEL",
    API_KEY,
    "LLM_TIMEOUT_S",
    "LLM_REASONING_EFFORT",
    "COCBOT_MIN_GOLD",
    "COCBOT_MIN_ELIXIR",
    "COCBOT_MIN_DARK_ELIXIR",
    "COCBOT_MAX_SKIPS",
)
INT_KEYS = frozenset({"COCBOT_MIN_GOLD", "COCBOT_MIN_ELIXIR", "COCBOT_MIN_DARK_ELIXIR", "COCBOT_MAX_SKIPS"})
REASONING_EFFORTS = frozenset({"", "none", "minimal", "low", "medium", "high"})
MAX_VALUE_LEN = 2048

_LINE_RE = re.compile(r"^\s*(?:export\s+)?([A-Za-z_][A-Za-z0-9_]*)\s*=(.*)$")


class ConfigValidationError(ValueError):
    """A submitted config value is not acceptable (mapped to HTTP 400)."""


def mask_api_key(value: str | None) -> str:
    """`"sk-abcdef...1234"` -> `"sk-••••1234"`; never reveals more than 3+4 chars.

    Short keys reveal less (or nothing) so the mask never leaks most of the secret.
    """
    value = (value or "").strip()
    if not value:
        return ""
    if len(value) >= 16:
        return f"{value[:3]}{MASK}{value[-4:]}"
    if len(value) >= 8:
        return f"{MASK}{value[-2:]}"
    return MASK


def is_masked_or_empty(value: str | None) -> bool:
    return value is None or not value.strip() or MASK in value or "\u2022" in value


def _unquote(raw: str) -> str:
    raw = raw.strip()
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in ("'", '"'):
        inner = raw[1:-1]
        if raw[0] == '"':
            inner = inner.replace('\\"', '"').replace("\\\\", "\\")
        return inner
    # strip inline comment (` # ...`) only for unquoted values
    hash_pos = raw.find(" #")
    if hash_pos >= 0:
        raw = raw[:hash_pos]
    return raw.strip()


def _quote(value: str) -> str:
    if value == "" or re.fullmatch(r"[A-Za-z0-9_./:@+\-]+", value):
        return value
    escaped = value.replace("\\", "\\\\").replace('"', '\\"')
    return f'"{escaped}"'


def parse_env_text(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        m = _LINE_RE.match(line)
        if m:
            out[m.group(1)] = _unquote(m.group(2))
    return out


def validate_value(key: str, value: str) -> str:
    """Normalize + validate one managed value; raise `ConfigValidationError`."""
    if key not in MANAGED_KEYS:
        raise ConfigValidationError(f"key tidak dikelola: {key}")
    if not isinstance(value, str):
        value = str(value)
    value = value.strip()
    if any(ch in value for ch in ("\n", "\r", "\x00")):
        raise ConfigValidationError(f"{key}: nilai tidak boleh berisi baris baru")
    if len(value) > MAX_VALUE_LEN:
        raise ConfigValidationError(f"{key}: nilai terlalu panjang")
    if value == "":
        return value
    if key == "LLM_BASE_URL" and not re.match(r"^https?://[^\s]+$", value):
        raise ConfigValidationError("LLM_BASE_URL harus diawali http:// atau https://")
    if key == "LLM_TIMEOUT_S":
        try:
            num = float(value)
        except ValueError:
            raise ConfigValidationError("LLM_TIMEOUT_S harus angka") from None
        if not (0 < num <= 600):
            raise ConfigValidationError("LLM_TIMEOUT_S harus > 0 dan <= 600")
    if key == "LLM_REASONING_EFFORT" and value.lower() not in REASONING_EFFORTS:
        raise ConfigValidationError("LLM_REASONING_EFFORT harus salah satu: none, minimal, low, medium, high")
    if key == "LLM_REASONING_EFFORT":
        value = value.lower()
    if key in INT_KEYS:
        try:
            num_i = int(value.replace("_", ""))
        except ValueError:
            raise ConfigValidationError(f"{key} harus bilangan bulat") from None
        if num_i < 0:
            raise ConfigValidationError(f"{key} tidak boleh negatif")
        value = str(num_i)
    return value


class ConfigStore:
    """Read/write whitelisted keys of one `.env` file."""

    def __init__(self, env_path: Path | str, *, environ: Mapping[str, str] | None = None) -> None:
        self.env_path = Path(env_path)
        self._environ = environ if environ is not None else os.environ
        self._lock = threading.Lock()

    # ----- read -----

    def read_file(self) -> dict[str, str]:
        try:
            return parse_env_text(self.env_path.read_text(encoding="utf-8-sig"))
        except FileNotFoundError:
            return {}
        except (OSError, UnicodeDecodeError):
            return {}

    def effective(self) -> dict[str, str]:
        """Managed values: `.env` first, else process environment, else ""."""
        file_vals = self.read_file()
        out: dict[str, str] = {}
        for key in MANAGED_KEYS:
            if key in file_vals:
                out[key] = file_vals[key]
            else:
                out[key] = (self._environ.get(key) or "").strip()
        return out

    def get(self, key: str) -> str:
        return self.effective().get(key, "")

    def public_view(self) -> dict[str, object]:
        """Display-safe view: lowercase keys, API key masked, never raw."""
        vals = self.effective()
        view: dict[str, object] = {k.lower(): v for k, v in vals.items() if k != API_KEY}
        view["api_key_masked"] = mask_api_key(vals.get(API_KEY))
        view["api_key_set"] = bool(vals.get(API_KEY))
        view["env_file_exists"] = self.env_path.is_file()
        return view

    # ----- write -----

    def update(self, changes: Mapping[str, str | None]) -> list[str]:
        """Apply `changes` (KEY -> value; None = unchanged). Returns changed keys.

        Empty/masked `LLM_API_KEY` is ignored so the stored secret is never clobbered.
        """
        clean: dict[str, str] = {}
        for key, value in changes.items():
            key_u = str(key).upper()
            if key_u not in MANAGED_KEYS:
                raise ConfigValidationError(f"key tidak dikelola: {key}")
            if value is None:
                continue
            if key_u == API_KEY:
                if is_masked_or_empty(value):
                    continue
            clean[key_u] = validate_value(key_u, value)
        with self._lock:
            try:
                text = self.env_path.read_text(encoding="utf-8-sig")
            except FileNotFoundError:
                text = ""
            current = parse_env_text(text)
            changed = [k for k, v in clean.items() if current.get(k) != v]
            if not changed:
                return []
            new_text = self._render(text, {k: clean[k] for k in changed})
            self._atomic_write(new_text)
            return changed

    @staticmethod
    def _render(text: str, updates: dict[str, str]) -> str:
        lines = text.splitlines()
        pending = dict(updates)
        out: list[str] = []
        for line in lines:
            m = _LINE_RE.match(line) if not line.strip().startswith("#") else None
            if m and m.group(1) in updates:
                key = m.group(1)
                if key in pending:
                    out.append(f"{key}={_quote(pending.pop(key))}")
                # duplicate definitions of an updated key are dropped
                continue
            out.append(line)
        for key, value in pending.items():
            out.append(f"{key}={_quote(value)}")
        return "\n".join(out) + "\n"

    def _atomic_write(self, text: str) -> None:
        self.env_path.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{self.env_path.name}.", suffix=".tmp", dir=self.env_path.parent)
        try:
            with os.fdopen(fd, "w", encoding="utf-8", newline="\n") as fh:
                fh.write(text)
                fh.flush()
                os.fsync(fh.fileno())
            os.replace(tmp, self.env_path)
            tmp = ""
        finally:
            if tmp:
                try:
                    os.remove(tmp)
                except OSError:
                    pass
