"""Konstanta modul strategy."""

from __future__ import annotations

from pathlib import Path

# ---------- LLM (9Router, OpenAI-compatible) ----------

ENV_BASE_URL = "LLM_BASE_URL"
ENV_API_KEY = "LLM_API_KEY"
ENV_MODEL = "LLM_MODEL"
ENV_TIMEOUT = "LLM_TIMEOUT_S"   # override LLM_TOTAL_TIMEOUT_S (detik)
# Opsional: "minimal"/"low"/... dikirim sebagai reasoning_effort (hanya kalau diisi; tidak semua model mendukung).
ENV_REASONING_EFFORT = "LLM_REASONING_EFFORT"

# Worktree tidak punya .env: baca dari repo utama kalau ada, lalu .env lokal (kalau ada).
ENV_FILES: tuple[Path, ...] = (
    Path(r"D:\Poject-2026\Clash-of-Clans-AutoPilot\.env"),
    Path(__file__).resolve().parent.parent / ".env",
)

LLM_TOTAL_TIMEOUT_S = 25.0     # total semua percobaan (timer scouting ~30 dtk); env LLM_TIMEOUT_S
LLM_MIN_ATTEMPT_S = 1.0        # sisa waktu di bawah ini: jangan coba lagi
LLM_RETRIES_ON_INVALID = 1     # retry kalau JSON/plan tidak valid
LLM_TEMPERATURE = 0.2
LLM_MAX_TOKENS = 600           # 12 action ringkas ~300 token + cadangan untuk model yang "berpikir" (diukur: 381 out)
LLM_MAX_ACTIONS = 12           # action dari LLM (sebelum ekspansi penyebaran); sisanya dipotong
NOTE_MAX_WORDS = 4
REASONING_MAX_SENTENCES = 1

# ---------- Deploy tersebar ----------

# Troop dibagi ke beberapa spawn point berjejer di satu sisi (urut sepanjang sisi).
SPREAD_MAX_POINTS = 5          # maksimal titik per deploy (target 3-5; kurang kalau spawn/count sedikit)
SPREAD_STEP_MS = 150           # jeda antartitik dalam satu deploy tersebar
SPREAD_MIN_POINTS = 3          # troop count >= 3 wajib minimal 3 titik (pakai titik sintetis kalau spawn kurang)
# Titik sintetis (spawn di sisi kurang): berjejer di garis tepi sisi itu.
SPREAD_GAP_REF = 70            # jarak antartitik (px di referensi tinggi 1080, diskalakan tinggi layar)
SPREAD_EDGE_SLOPE = 0.75       # |dy/dx| tepi belah ketupat kalau tidak bisa diturunkan dari spawn lain
SPREAD_SLOPE_RANGE = (0.4, 1.1)  # slope dari spawn lain di luar rentang ini dianggap noise
SPREAD_SCREEN_MARGIN_REF = 30  # jarak minimal titik sintetis dari tepi layar (px referensi)
SPREAD_BOTTOM_MARGIN_REF = 200 # batas bawah kalau posisi bar army tidak diketahui (px referensi dari bawah)
# Kind yang selalu 1 titik (unit tunggal).
SINGLE_POINT_KINDS: frozenset[str] = frozenset({"hero", "siege", "clan_castle"})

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
