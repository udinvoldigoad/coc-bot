"""Konstanta modul strategy."""

from __future__ import annotations

from pathlib import Path

from core.contracts import Corner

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
LLM_MAX_TOKENS = 900           # 18 action ringkas ~450 token + cadangan untuk model yang "berpikir" (diukur 12 action: 381 out)
LLM_MAX_ACTIONS = 18           # action dari LLM (sebelum ekspansi); cukup 14 slot army + 4 hero_ability; sisanya dipotong
NOTE_MAX_WORDS = 4            # (tidak dipakai lagi: note diisi kode, lihat strategy/notes.py)
REASONING_MAX_SENTENCES = 1
# Batas atas t_ms action LLM: di bawah timer battle CoC (180 dtk). Action dengan t_ms lebih
# besar (halusinasi, mis. 1e9) dibuang saat repair supaya executor tidak menunggu selamanya.
MAX_T_MS = 170_000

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
# Freeze TIDAK ke PATH: freeze diarahkan ke defense (keputusan reviewer).
PATH_TARGET_SPELLS: frozenset[str] = frozenset({"rage", "haste", "heal", "clone"})
# Spell yang diarahkan ke defense (D<i>) bila base punya defense.
DEFENSE_TARGET_SPELLS: frozenset[str] = frozenset({"freeze"})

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
RULE_PATH_SPELL_INDEX: dict[str, int] = {"rage": 2, "haste": 1, "heal": 2, "clone": 2}
# Spell PATH dari katalog (strategy/catalog.py, spell_target="path") yang tidak ada di
# RULE_PATH_SPELL_INDEX (jump/invisibility/recall): titik jalur ini.
RULE_CATALOG_PATH_INDEX = 1

# ---------- Safe-zone mask HUD (T11) ----------

# Area HUD layar scouting/battle: titik deploy/spell/hero di sini mengenai tombol/teks,
# bukan battlefield. Rect (x0, y0, x1, y1) di koordinat referensi 2400x1080, diukur dari
# tests/fixtures/bases/ (52 screenshot, bahasa Indonesia) + margin ~10-60 px untuk teks
# bahasa lain / nama pemain panjang. Bebas bahasa: posisi, bukan teks.
# Jangkar:
#   Corner.*       -> kedua sudut rect dipetakan relatif ke sudut itu (ScreenProfile.to_screen)
#   "TOP_CENTER"   -> x relatif ke tengah layar (rata-rata jangkar TOP_LEFT & TOP_RIGHT), y dari atas
#   "BOTTOM_FULL"  -> selebar layar (x0 dijangkar kiri, x1 kanan), y dari bawah
# Ukuran terukur (ref): timer 1025-1378 x 20-105; loot+nama 110-~540 x 15-300;
# resource 1880-2290 x 25-240; Akhiri Serangan 118-340 x 778-854, boost s/d x 986;
# Berikutnya 1980-2295 x 705-850; bar army mulai y 884.
HUD_MASK_REF: tuple[tuple[str, tuple[int, int, int, int], object], ...] = (
    ("timer", (900, 0, 1500, 120), "TOP_CENTER"),
    ("loot_panel", (0, 0, 580, 315), Corner.TOP_LEFT),
    ("resource_panel", (1850, 0, 2400, 255), Corner.TOP_RIGHT),
    ("end_battle_boost", (100, 765, 1010, 875), Corner.BOTTOM_LEFT),
    ("next_button", (1960, 690, 2400, 870), Corner.BOTTOM_RIGHT),
    ("army_bar", (0, 875, 2400, 1080), "BOTTOM_FULL"),
)
HUD_SHIFT_STEP_REF = 4         # langkah pencarian titik valid (px referensi)
HUD_MIN_GAP_REF = 45           # jarak minimum antartitik sebar setelah digeser (px referensi)

# ---------- Note deterministik ----------

# Note Action diisi kode (bukan LLM). Label defense disingkat di note.
NOTE_LABEL_ABBR: dict[str, str] = {"AirDefense": "AD", "TownHall": "TH", "WizardTower": "WT",
                                   "InfernoTower": "Inferno", "EagleArtillery": "Eagle"}

# ---------- Lightning ke Air Defense ----------

LIGHTNING_UNITS: frozenset[str] = frozenset({"lightning"})
AIR_DEFENSE_LABEL = "AirDefense"
# Zap per AD = ceil(HP AD level maks TH / damage lightning level user), tabel wiki di
# strategy/game_data.py (sumber + tanggal akses di sana). BELUM DIVERIFIKASI DI LIVE:
# nilai di bawah dan tabel game_data belum dicek di serangan nyata; ubah flag ke True
# setelah user konfirmasi. Selama False, log warning satu kali saat dipakai.
LIGHTNING_AD_VERIFIED_LIVE = False
# Level Lightning Spell user (terlihat di badge ikon bar army). Manual dulu; nanti bisa
# dibaca vision dari badge level slot army.
LIGHTNING_SPELL_LEVEL = 8
# Level TH musuh tidak diketahui (vision belum memberi level) -> asumsi TH tertinggi rentang
# target TH9-TH11, supaya zap tidak kurang.
LIGHTNING_ASSUMED_TH = 11
# Bila sisa lightning setelah dibagi ke AD tepat 1 (rest == 1 dan k >= 1, mis. bawa 4
# Lightning saat 1 AD butuh 3), gabungkan 1 zap cadangan ke AD pertama (count = need + 1)
# sebagai jaminan kehancuran AD dan agar tidak tampak tersebar ke TH/core. Bila rest >= 2
# (mis. bawa 5 butuh 3), tetap 3 ke AD + 2 sisa ke target lain.
LIGHTNING_SINGLE_SPARE_TO_AD = True
# Titik zap AD digeser safe-zone HUD (AD di bawah tombol/bar army). Bila geseran lebih jauh
# dari radius ini (px referensi tinggi 1080, diskalakan tinggi layar), zap tidak mengenai AD:
# AD itu dianggap tidak terjangkau (tidak diberi zap "ke AD").
LIGHTNING_REACH_REF = 80
