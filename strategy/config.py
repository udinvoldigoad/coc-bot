"""Konstanta modul strategy."""

from __future__ import annotations

from pathlib import Path

# ---------- LLM (9Router, OpenAI-compatible) ----------

ENV_BASE_URL = "LLM_BASE_URL"
ENV_API_KEY = "LLM_API_KEY"
ENV_MODEL = "LLM_MODEL"
ENV_TIMEOUT = "LLM_TIMEOUT_S"   # override LLM_TOTAL_TIMEOUT_S (detik)

# Worktree tidak punya .env: baca dari repo utama kalau ada, lalu .env lokal (kalau ada).
ENV_FILES: tuple[Path, ...] = (
    Path(r"D:\Poject-2026\Clash-of-Clans-AutoPilot\.env"),
    Path(__file__).resolve().parent.parent / ".env",
)

LLM_TOTAL_TIMEOUT_S = 25.0     # total semua percobaan (timer scouting ~30 dtk); env LLM_TIMEOUT_S
LLM_MIN_ATTEMPT_S = 1.0        # sisa waktu di bawah ini: jangan coba lagi
LLM_RETRIES_ON_INVALID = 1     # retry kalau JSON/plan tidak valid
LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 800          # batasi output supaya cepat

NOTE_MAX_WORDS = 6

# ---------- Target spell ----------

# PATH<n> = titik n/PATH_SEGMENTS di jalur dari spawn sisi serang ke core.
PATH_SEGMENTS = 3
PATH_TARGET_SPELLS: frozenset[str] = frozenset({"rage", "heal", "freeze"})

# ---------- hidden_bottom ----------

# Spawn point dengan y >= (y slot army teratas - margin) dianggap tertutup bar troop.
# Margin di resolusi referensi (tinggi 1080), diskalakan ke tinggi layar.
TROOP_BAR_MARGIN_REF = 90
REFERENCE_HEIGHT = 1080

# ---------- Rule-based fallback ----------

RULE_STEP_MS = 400               # jeda antar deploy
RULE_HERO_DELAY_MS = 2000        # hero setelah troop utama
RULE_SPELL_DELAY_MS = 3000       # spell setelah troop mulai jalan
RULE_ABILITY_DELAY_MS = 6000     # hero ability setelah hero di-deploy
# Spell yang diarahkan ke titik jalur (PATH) di rule-based; sisanya ke defense terdekat jalur.
RULE_PATH_SPELL_INDEX: dict[str, int] = {"rage": 2, "heal": 2}
