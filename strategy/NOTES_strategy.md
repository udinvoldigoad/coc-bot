# NOTES strategy

## T7: deploy tersebar + output LLM ringkas

Format JSON LLM baru (deploy pakai `side`):

```json
{"reasoning":"1 kalimat","actions":[
  {"t_ms":0,"type":"deploy","unit":"valkyrie","side":"BL","count":12,"note":"maks 4 kata"},
  {"t_ms":3000,"type":"spell","unit":"rage","target":"PATH1","count":1},
  {"t_ms":6000,"type":"hero_ability","unit":"barbarian_king"}]}
```

- `side`: TL/TR/BL/BR (nama Side lengkap juga diterima). Troop disebar parser ke
  maksimal `SPREAD_MAX_POINTS` (5) spawn point bersebelahan di sisi itu (urut sepanjang
  sisi, jendela di tengah sisi), jeda `SPREAD_STEP_MS` antartitik. Kurang spawn = pakai
  yang ada; tidak ada titik dengan count 0.
- `spawn_ids`: [id,...] titik persis (maks 5).
- `spawn_id` (format lama) tetap diterima: dipakai sebagai PUSAT jendela di sisinya,
  jadi troop juga tersebar ke tetangganya. Hero/siege/clan_castle tetap 1 titik
  (spawn itu sendiri / titik tengah sisi).
- Maks 12 action dari LLM (sebelum ekspansi), note maks 4 kata, reasoning 1 kalimat.

Payload user: `spawns` dikirim 1 per sisi sebagai `[id, side, x, y]`. Baris tetap
diawali id dan `army` tetap `[unit, kind, count]`, jadi `tests/replay.py::fake_llm`
(format lama spawn_id) tetap valid; TIDAK perlu perubahan di tests/replay.py.
Usulan opsional: fake_llm boleh memakai `"side": spawn[1]` untuk menguji format baru.

Env opsional `LLM_REASONING_EFFORT` (mis. `low`): dikirim sebagai `reasoning_effort`
kalau diisi. Belum diuji ke 9Router asli; default tidak dikirim.

### Revisi: wajib 3-5 titik

Jumlah titik troop = min(SPREAD_MAX_POINTS, count), jadi count >= 3 selalu >= 3 titik.
Kalau spawn di sisi itu kurang, `geometry.spread_targets` menambah titik sintetis
(SpawnPoint id=-1) berjejer di garis sisi:
- >= 2 spawn: titik berjarak sama di polyline spawn (ujung = spawn asli); kalau polyline
  < (k-1)*SPREAD_GAP_REF (diskalakan tinggi layar), garis diperpanjang searah segmen.
- 1 spawn: garis lewat spawn itu, slope = median slope sisi lain yang punya >= 2 spawn
  (tanda cocok, rentang SPREAD_SLOPE_RANGE), else SPREAD_EDGE_SLOPE 0.75.
- Semua titik digeser/dirapatkan di dalam `deploy_box`: margin layar dan di atas bar army
  (troop_bar_top; kalau army kosong pakai SPREAD_BOTTOM_MARGIN_REF).

## T11: safe-zone mask HUD + note deterministik + lightning ke AD

Mask HUD (`strategy/hud.py`, konstanta `config.HUD_MASK_REF`), rect ref 2400x1080 + jangkar:

| nama | rect ref (x0,y0,x1,y1) | jangkar |
| --- | --- | --- |
| timer | (900, 0, 1500, 120) | TOP_CENTER (x relatif tengah layar) |
| loot_panel | (0, 0, 580, 315) | Corner.TOP_LEFT |
| resource_panel | (1850, 0, 2400, 255) | Corner.TOP_RIGHT |
| end_battle_boost | (100, 765, 1010, 875) | Corner.BOTTOM_LEFT |
| next_button | (1960, 690, 2400, 870) | Corner.BOTTOM_RIGHT |
| army_bar | (0, 875, 2400, 1080) | BOTTOM_FULL (selebar layar) |

- Grup sebar satu sisi: titik di mask digeser sepanjang garis sisi ke titik valid terdekat
  (dalam layar + luar mask), jarak minimum `HUD_MIN_GAP_REF`, urutan sepanjang garis tetap.
  Garis tanpa titik valid -> titik valid terdekat 2D + log warning. Spell: titik valid
  terdekat 2D. Berlaku untuk parser LLM dan rule-based.
- Note diisi kode (`strategy/notes.py`), note LLM diabaikan, prompt tidak meminta note.
- Lightning: kalau `base.defenses` punya label `AirDefense`, SEMUA lightning di plan
  dioverride ke AD (terdekat titik deploy troop utama dulu, `LIGHTNING_PER_AD`=3 zap per AD,
  sisa ke AD berikutnya). Lightning TIDAK ditambahkan kalau LLM tidak memakainya
  (tests/test_main.py mengandalkan plan LLM palsu tanpa spell). Tanpa AD: perilaku lama.
- Tidak ada perubahan kontrak.

## T13: zap per AD dari data wiki

- `strategy/game_data.py`: damage Lightning Spell L1-14 dan HP + syarat TH Air Defense
  L1-17, dikutip dari wiki fandom (Lightning_Spell, Air_Defense; akses 2026-12-04).
  Level AD maks per TH diturunkan dari kolom "Town Hall Level Required": TH9=7, TH10=8, TH11=9.
- Zap per AD = ceil(HP AD / damage lightning `LIGHTNING_SPELL_LEVEL`=8). L8 (480):
  TH9 1100 -> 3, TH10 1210 -> 3, TH11 1300 -> 3. TH tidak terdeteksi / level tidak
  diketahui -> TH11 (`LIGHTNING_ASSUMED_TH`). Level TH opsional: argumen `th_level` atau
  angka di label TH (mis. "TownHall10") bila vision nanti menyediakannya; kontrak tidak berubah.
- Lightning < zap 1 AD: tidak ke AD (target lain + note alasan). Sisa yang tidak cukup
  untuk AD berikutnya -> target lain + note.
- `LIGHTNING_AD_VERIFIED_LIVE = False`: log warning satu kali saat dipakai, sampai user konfirmasi.
- Usulan vision: baca badge level Lightning Spell dari slot army dan level TH musuh.

## T25: katalog unit Home Village + integrasi

- `strategy/catalog.py` (di-re-export dari `game_data.py`): `UnitInfo` frozen (name, kind,
  role, movement, target_preference, spell_target, deployable, housing_space, aliases +
  category, note) dan `lookup_unit(name)` (tahan kapital/spasi/tanda hubung/titik/alias,
  akhiran `_spell`). Isi: troop Elixir 18 (termasuk yeti, troop Elixir permanen TH12),
  Dark 12, Super 16, event 7; spell 16; hero 5; siege 8; pet 12 (deployable=False);
  clan_castle 1. API lightning/AD di game_data tidak berubah.
- Sumber: Clash of Clans Wiki (fandom) + ringkasan pencarian web untuk unit baru, akses
  2026-12-05. BELUM DIVERIFIKASI DI LIVE (`CATALOG_VERIFIED_LIVE=False`); angka yang lebih
  ragu ditandai di `note`. Totem Spell, Super Yeti, Sky Wagon sengaja tidak dimasukkan.
- Rule-based: di antara troop, peran tank/tank_damage (yeti, pekka, golem, ...) di
  gelombang awal; urutan army dipertahankan untuk sisanya. Troop tetap disebar 3-5 titik.
- Spell: aturan config tetap (lightning/freeze -> defense, rage/haste/heal/clone -> PATH).
  Spell katalog `path` (jump/invisibility/recall) -> PATH `RULE_CATALOG_PATH_INDEX`=1 dan
  boleh target PATH di parser/prompt; spell katalog `defense` (earthquake/poison/...) masuk
  tips "ke defense". Spell spell_target None (revive, ice_block) = perilaku lama.
- Prompt: hanya `"tank":[...]` (troop tank di army) + tips "troop di tank dulu"; tidak ada
  katalog penuh. Panjang (system+user, sample_base): deck sekarang 1379 -> 1398,
  deck+yeti 1399 -> 1425 karakter.
