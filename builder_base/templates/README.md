# Template Vision & UI Builder Base (`builder_base/templates/`)

Direktori `builder_base/templates/ui/` **sengaja dibiarkan kosong** sampai screenshot
Builder Base (Desa Tukang) asli dari HP tersedia. Sesuai aturan proyek (**ZERO gambar
sintetis/palsu**), tidak boleh ada PNG buatan tangan atau mock di folder ini.

Selama template UI asli belum terpasang:
- `BBScreenStateDetector().available` bernilai `False` (gerbang pengaman `--auto-nav`).
- `BBScreenStateDetector().result_available` bernilai `False` (gerbang pengaman `--live`).
- `BBScreenStateDetector().classify(...)` mengembalikan `unknown` tanpa crash dan hanya
  mencatat satu `WARNING` per template yang belum tersedia saat inisialisasi.

---

## Daftar Screenshot Builder Base Asli yang Dibutuhkan (5–8 Gambar)

Silakan ambil tangkapan layar **landscape** asli dari Clash of Clans (disarankan PNG
lossless lewat `adb exec-out screencap -p > nama_file.png`):

1. **`bb_home.png`** — Desa Tukang (Builder Base) saat idle, memperlihatkan tombol kuning
   **Serang!** (*Attack!*) di pojok kiri bawah secara utuh.
2. **`bb_attack_menu.png`** — Modal pencarian lawan Desa Tukang setelah menekan *Serang!*,
   memperlihatkan kartu/susunan troop BB dan tombol oranye **Cari Sekarang!** (*Find Now!*).
3. **`bb_stage1_scouting.png`** — Layar scouting base musuh **Tahap 1** (*Stage 1*) pada
   **zoom out maksimal**, batas merah deploy terlihat dan bar pasukan BB tampil utuh di bawah.
4. **`bb_stage1_zoomed.png`** *(opsional, disarankan)* — Layar scouting Tahap 1 saat kamera
   masih ter-zoom masuk (batas kiri/kanan/atas terpotong) untuk regresi `zoom_ok=False`.
5. **`bb_stage2_scouting.png`** — Layar persiapan **Tahap 2** (*Stage 2*, BH6+) sebelum
   menurunkan bala bantuan, memperlihatkan indikator Stage 2 di bagian atas tengah serta
   bar pasukan survivor + reinforcement di bawah.
6. **`bb_battle_ability.png`** *(opsional, disarankan)* — Layar saat pertarungan berjalan
   ketika *Battle Machine* / *Battle Copter* memiliki kilau *charge ability* siap pakai
   untuk memverifikasi ambang `BB_ABILITY_GLOW_*`.
7. **`bb_result.png`** (atau sepasang **`bb_result_victory.png`** & **`bb_result_defeat.png`**)
   — Layar hasil akhir serangan Builder Base yang menampilkan tombol kembali ke Desa Tukang
   dan ikon bebas teks di bagian bawah tengah.

---

## Target Template Ikon UI (`builder_base/templates/ui/`)

| Nama File | State | Jangkar (`ScreenProfile`) | Isi Crop (WAJIB Bebas Teks) |
| --- | --- | --- | --- |
| `bb_home_attack_icon.png` | `bb_home` | `Corner.BOTTOM_LEFT` | Ikon pedang/kapak di dalam tombol kuning *Serang* (tanpa tulisan *Serang*/*Attack*) |
| `bb_find_now_icon.png` | `bb_attack_menu` | `Corner.BOTTOM_RIGHT` | Ikon grafis bebas teks pada tombol/kartu *Cari Sekarang* (*Find Now*) |
| `bb_result_return_icon.png` | `bb_result` | `BOTTOM_CENTER` | Ikon bebas teks pada dialog layar hasil (dipetakan ke pusat tombol *Kembali* via `BB_RESULT_ACTION_OFFSET_REF`) |
| `bb_stage2_banner_icon.png` | `bb_stage_2_scouting` | `TOP_CENTER` | Ikon indikator bintang/tahap ke-2 di bagian atas tengah tanpa kata *Tahap*/*Stage* |

---

## Aturan Ketat Bebas Teks & Privasi

1. **100% Bebas Bahasa (Zero Teks / Zero OCR)**:
   - Jangan pernah memasukkan huruf atau kata terlokalisasi (*Serang*, *Attack*, *Cari Sekarang*,
     *Find Now*, *Ke Beranda*, *Return Home*, *Tahap 2*) ke dalam crop PNG.
   - Jika tombol klik hanya memuat teks, crop ikon grafis terdekat yang selalu muncul bersama
     dialog tersebut, lalu isi jarak piksel `(dx, dy)` ke titik tengah tombol pada skala
     referensi `2400x1080` di `builder_base/ui_config.py`.
2. **Privasi Akun & Klan**:
   - Template di `builder_base/templates/ui/` hanya boleh berisi potongan ikon UI kecil tanpa
     nama akun, nama klan, tag pemain, atau isi chat.
   - Untuk screenshot penuh yang disimpan ke `tests/fixtures/`, pastikan tidak ada informasi
     pribadi sensitif yang tidak diinginkan sebelum di-commit.
3. **Alur Kalibrasi Offline (`builder_base/calibrate.py`)**:
   ```powershell
   # 1. Crop ikon bebas teks & normalisasi otomatis ke skala referensi 2400x1080:
   D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe -m builder_base.calibrate crop `
       path\ke\bb_result.png --rect X Y W H --name bb_result_return_icon.png

   # 2. Verifikasi skor multi-skala & observasi secara offline (tanpa menyentuh HP):
   D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe -m builder_base.calibrate verify `
       path\ke\bb_result.png
   ```
   Setelah keempat ikon terkalibrasi dan diuji pada screenshot asli, perbarui koordinat ROI /
   offset bila diperlukan lalu ubah `BB_UI_CALIBRATED = True` di `builder_base/ui_config.py`.
