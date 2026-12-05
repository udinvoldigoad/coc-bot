# Template Vision & UI Builder Base (`builder_base/templates/`)

Direktori `builder_base/templates/ui/` berisi **3 template ikon UI bebas teks** yang dipotong
langsung dari tangkapan layar Builder Base 2.0 asli dan dinormalisasi ke skala referensi
`2400x1080` melalui `builder_base.calibrate.crop_ui_template` (`BB_UI_CALIBRATED = True`).

Dengan kalibrasi ini:
- `BBScreenStateDetector().available == True` (`--auto-nav` siap pakai).
- `BBScreenStateDetector().result_available == True` (`--live` siap pakai).
- `BBScreenStateDetector().stage2_available == True` (deteksi struktural Tahap 2 aktif tanpa
  peringatan palsu).
- `BB_ABILITY_CALIBRATED` di `builder_base/ui_config.py` tetap `False` (dicadangkan untuk
  kalibrasi kilau *active ability* mid-battle).
- `BB_SWAP_CALIBRATED` di `builder_base/swapper.py` kini `True`: `builder_base/templates/swap/`
  memuat 7 crop potret ikon troop bebas teks/level/kilau Power Potion (`114x78`–`116x78` px
  @2400x1080 ref) + `manifest.json` ber-SHA-256 (`popup_region=[240, 570, 1920, 275]`,
  `dismiss=[1200, 70]`) untuk auto-swap camp Stage 1 Scouting.

---

## Tabel Template Ikon UI Terkalibrasi (`builder_base/templates/ui/`)

Seluruh template mematuhi batas ukuran `<= 150x150` piksel, **0 teks / 0 OCR**, dan **0 data
pribadi** (tanpa nama akun, klan, tag, bintang, maupun kartu pasukan):

| Nama File | State | Ukuran (`2400x1080`) | SHA-256 | Jangkar (`ScreenProfile`) | Search Region Ref | Target / Offset Ref |
| --- | --- | --- | --- | --- | --- | --- |
| `bb_home_attack_icon.png` | `bb_home` | `144x106` | `65035d6bccaeef5ec889cb9d26535126636e1008445b65b4be78a1cd1c8c02d3` | `Corner.BOTTOM_LEFT` | `(80, 820, 420, 1075)` | Offset `(0, 24)` -> pusat tombol kuning `(217, 965)` |
| `bb_find_now_icon.png` | `bb_attack_menu` | `140x120` | `ae934cc409aef6f8154d76e3b8ddbf0805dc29ea54a5eafe56de7e3be0b00784` | `TOP_CENTER` | `(460, 80, 820, 320)` | Offset `(1029, 503)` -> pusat tombol hijau `(1664, 711)` |
| `bb_result_return_icon.png` | `bb_result` | `140x135` | `b2107ff82c0241d479381feb0d6b1538e53fe4b832d705af51db9a50fae863b7` | `TOP_CENTER` | `(420, 280, 780, 620)` | `bottom_center(profile, 1200, 914)` + verifikasi tombol hijau |
| `bb_stage2_banner_icon.png` *(opsional)* | `bb_stage_2_scouting` | — | — | `TOP_CENTER` | `(750, 0, 1650, 280)` | Opsional; Stage 2 dideteksi secara struktural (lihat di bawah) |

### Prioritas Modal & Verifikasi Ganda
1. **Prioritas Modal (`bb_result > bb_attack_menu > bb_home`)**:
   Pada modal pencarian lawan (`bb_attack_menu`), tombol kuning *Tempur* di pojok kiri bawah
   masih tampak redup di belakang modal dan tetap cocok pada korelasi ternormalisasi. Urutan
   prioritas `bb_result > bb_attack_menu > bb_home` memastikan modal aktif selalu menang atas
   tombol latar belakang.
2. **Verifikasi Layar Hasil Tahan Redup (`bb_result`)**:
   Pencocokan torso barel kayu berpaku *Battle Machine* (`bb_result_return_icon.png`, invarian
   terhadap jumlah bintang 1-stage maupun 2-stage) dipasangkan dengan verifikasi warna HSV +
   bentuk persegi panjang lebar pada tombol hijau kembali di `bottom_center (1060, 855, 1340, 975)`
   (`_has_bb_green_return_button`). Deteksi tetap akurat pada peredupan layar `0.55x–0.65x`
   maupun ketika tombol abu-abu kanan tidak muncul.

---

## Deteksi Bebas Bahasa: Scouting Tahap 1 vs Mid-Battle vs Scouting Tahap 2

Builder Base 2.0 tidak menampilkan spanduk statis khusus "Tahap 2" di bagian atas tengah saat
scouting Tahap 2 (hanya pewaktu hitung mundur seperti Tahap 1). Saat `scouting_army_fn`
menyatakan bar pasukan siap, `BBScreenStateDetector.classify()` membedakan ketiga kondisi
secara struktural tanpa OCR:

- **Scouting Tahap 1 (`bb_scouting`, `stage=1`)**:
  Tidak ada tombol merah di `Corner.BOTTOM_LEFT (115, 708, 345, 792)` dan tidak ada panel
  kerusakan di `Corner.BOTTOM_RIGHT (1975, 735, 2305, 855)`.
- **Pertarungan Berjalan / Mid-Battle (`unknown`, `stage=None`)**:
  Memiliki tombol merah *Menyerah* di `Corner.BOTTOM_LEFT (115, 708, 345, 792)` **DAN** panel
  gelap persentase kerusakan putih di `Corner.BOTTOM_RIGHT (1975, 735, 2305, 855)`
  (`white_frac >= 0.025`). Mengembalikan `unknown` agar `wait_stage_outcome()` tidak salah
  memicu Tahap 2 saat pertarungan Tahap 1 masih berlangsung.
- **Scouting Tahap 2 (`bb_stage_2_scouting`, `stage=2`)**:
  Memiliki pil merah *Akhiri Serangan* di `Corner.BOTTOM_LEFT (115, 708, 345, 792)`
  (`red_frac >= 0.18`), **tanpa** panel kerusakan di kanan bawah (`white_frac < 0.02`), dan
  **tanpa** tombol oranye *Berikutnya* khas Home Village di `Corner.BOTTOM_RIGHT (1980, 700, 2310, 855)`.

---

## Aturan Ketat Bebas Teks & Privasi

1. **100% Bebas Bahasa (Zero Teks / Zero OCR)**:
   - Jangan pernah memasukkan huruf atau kata terlokalisasi (*Tempur*, *Attack*, *Cari Sekarang*,
     *Find Now*, *Ke Beranda*, *Return Home*, *Tahap 2*) ke dalam crop PNG.
2. **Privasi Akun & Klan**:
   - Jangan pernah meng-commit tangkapan layar penuh yang memuat nama pemain, nama klan, tag
     akun, atau chat. Hanya simpan potongan ikon UI kecil (`<= 150x150` px) bebas informasi
     pribadi di `builder_base/templates/ui/`.
3. **Alur Kalibrasi & Verifikasi Offline (`builder_base/calibrate.py`)**:
   ```powershell
   # 1. Crop ikon bebas teks & normalisasi otomatis ke skala referensi 2400x1080:
   D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe -m builder_base.calibrate crop `
       path\ke\screenshot.png --rect X Y W H --name nama_ikon.png --overwrite

   # 2. Verifikasi skor multi-skala & observasi secara offline (tanpa menyentuh HP):
   D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe -m builder_base.calibrate verify `
       path\ke\screenshot.png
   ```
