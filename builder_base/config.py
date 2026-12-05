"""Konstanta modul Builder Base (Desa Tukang).

Sumber data statis: APK Clash of Clans 19.32.4 (asset fingerprint 19.32.2), tabel
`characters.csv`, `heroes.csv`, `buildings.csv`, `special_abilities.csv`. Data hanya
DISALIN ke `builder_base/catalog.py` sebagai tabel Python; JSON/aset APK mentah tidak
pernah di-commit.
"""

from __future__ import annotations

# ---------- Provenance data ----------

# Tabel katalog BELUM diverifikasi di serangan live (HP). Ubah ke True setelah user konfirmasi.
BB_DATA_VERIFIED_LIVE = False
BB_SOURCE_APK_VERSION = "19.32.4"
BB_ASSET_FINGERPRINT = "19.32.2"

# ---------- LLM ----------

BB_LLM_MAX_ACTIONS = 18          # action dari LLM (sebelum ekspansi sebar); sisanya dipotong
BB_LLM_MAX_TOKENS = 900
BB_LLM_TEMPERATURE = 0.2
BB_LLM_TOTAL_TIMEOUT_S = 25.0    # total semua percobaan (deadline keras)
BB_LLM_MIN_ATTEMPT_S = 1.0       # sisa waktu di bawah ini: jangan coba lagi
BB_LLM_RETRIES_ON_INVALID = 1    # retry hanya kalau JSON rusak / tidak ada deploy valid
BB_REASONING_MAX_SENTENCES = 1
BB_MAX_T_MS = 180_000            # batas atas timestamp action LLM (3 menit per stage)
BB_MAX_HERO_SLOTS = 2            # Builder Base maksimal punya 1-2 slot hero

# ---------- Deploy tersebar ----------

BB_SPREAD_MAX_POINTS = 4         # maksimal titik per deploy troop (BB: army kecil)
BB_SPREAD_STEP_MS = 180          # jeda antartitik dalam satu deploy tersebar
BB_SINGLE_POINT_KINDS: frozenset[str] = frozenset({"hero"})

# ---------- Rule-based timeline ----------

BB_RULE_STEP_MS = 400            # jeda antarslot
BB_FAST_STEP_MS = 150            # jeda antarslot saat fast_deploy

# ---------- Ability ----------

# Troop ber-active-ability: re-tap slot setelah delay ini (kecuali override per unit di katalog).
BB_TROOP_ABILITY_DEFAULT_DELAY_MS = 2500
# Hero BB: ability pertama setelah hero di-deploy, lalu tiap recharge (3 level charge).
BB_HERO_FIRST_ABILITY_DELAY_MS = 4000
# APK: ActivationCooldown hero charge ability = 14000 ms; +1 dtk cadangan.
BB_HERO_ABILITY_RECHARGE_MS = 15000
BB_HERO_MAX_ABILITY_USES_PER_STAGE = 3

# ---------- Stage & loop ----------

BB_MAX_STAGE = 2                 # BH6+: stage 2 (survivor + reinforcement)
BB_STAGE_WAIT_TIMEOUT_S = 180.0
