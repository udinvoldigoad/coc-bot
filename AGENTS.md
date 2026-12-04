# cocbot — aturan untuk semua AI agent

Bot Clash of Clans: ambil screenshot dari HP lewat ADB, analisis base musuh pakai OpenCV,
LLM menyusun strategi, lalu eksekusi serangan lewat tap ADB.

## Pembagian folder (WAJIB dipatuhi)


| Folder      | Owner   | Isi                                                                 |
| ----------- | ------- | ------------------------------------------------------------------- |
| `core/`     | Claude  | `contracts.py` (format data + interface). Agent lain DILARANG edit. |
| `strategy/` | Claude  | Prompt LLM, pemilihan spawn point, battle timeline (`Strategy`)     |
| `vision/`   | Codex   | Deteksi TH, defense, spawn point, troops/spells, loot (`Vision`)    |
| `device/`   | Copilot | Wrapper ADB: screenshot, tap, swipe (`Device`)                      |
| `executor/` | Copilot | Menjalankan `BattlePlan` ke device, loop cari base (`Executor`)     |
| `main.py`   | Claude  | Menyambungkan pipeline (fase integrasi)                             |


- Kerjakan HANYA folder milikmu. Butuh perubahan di folder lain atau di `contracts.py`?
Tulis usulannya di `NOTES_<folder>.md` di folder kamu, jangan edit langsung.
- Semua data antar modul pakai tipe dari `core/contracts.py`. Jangan bikin format sendiri.
- Folder lain belum jadi? Pakai `core/fakes.py`: `FakeDevice`, `FakeVision`,
`FakeStrategy`, `FakeExecutor`, plus `sample_base()` / `sample_army()` /
`scale_point()` (koordinat referensi 2400x1080 diskalakan ke ukuran layar).
Frame default `FakeDevice` hanya buffer hitam; test vision tetap pakai fixture asli.

## Teknis

- Python 3.11+, virtualenv di `.venv/`, dependensi di `requirements.txt`.
- Test pakai `pytest`. Jalankan `pytest -q` sebelum selesai; semua harus lulus.
- Data uji ada di `tests/fixtures/`:
  - `bases/` = screenshot base musuh zoom out maksimal (`zoom_ok=True`; di 20:9 ujung
  bawah biasanya tertutup bar troop, `hidden_bottom=True`, itu normal). Screenshot ini
  SUDAH memuat bar troop di bagian bawah, jadi vision boleh memakai `bases/` juga
  untuk deteksi army (`detect_army`).
  - `bases_zoomed/` = screenshot base musuh masih terzoom, batas kiri/kanan/atas
  terpotong (`zoom_ok=False`)
  - `army/` = (opsional) screenshot tambahan khusus bar troop

  Resolusi referensi 2400x1080. Jangan hardcode koordinat absolut; skalakan dari ukuran layar.
- **Zoom out sebelum analisis.** Pipeline memanggil `device.zoom_out()` sebelum screenshot
base. Vision WAJIB mengisi `BaseAnalysis.zoom_ok` dan `BaseAnalysis.hidden_bottom`:
  - `zoom_ok=False` (batas deploy kiri/kanan/atas terpotong) → pipeline `zoom_out()` lagi,
  screenshot ulang, analisis ulang.
  - `hidden_bottom=True` (ujung bawah tertutup bar troop) → NORMAL di 20:9, jangan
  memicu zoom out. Kalau perlu melihat bagian bawah, pakai `device.pan(dx, dy)`
  (swipe pelan tanpa fling).
- **Bebas bahasa game.** Bot harus jalan di bahasa game apa pun. DILARANG deteksi UI
lewat teks/OCR kata. Pakai template IKON (crop tanpa teks), warna + bentuk tombol,
dan posisi relatif. Angka (loot, biaya) dibaca pakai template digit 0-9.
- Fixture sekarang bahasa Indonesia (`tests/fixtures/bases/`, dst.). Fixture bahasa lain
taruh di `tests/fixtures/<lang>/` (mis. `tests/fixtures/en/bases/`) untuk menguji bahwa
deteksi tidak bergantung bahasa.
- **Siap multi-device.** Target awal 1 device (20:9, 2400x1080), tapi desain harus siap
multi-device:
  - Posisi UI relatif ke SUDUT terdekat (`ScreenProfile.to_screen`), bukan diregangkan
  proporsional terhadap lebar/tinggi.
  - Template matching multi-skala (`ScreenProfile.template_scales()`).
  - Skala/offset kalibrasi disimpan di satu objek `ScreenProfile` (`core/contracts.py`);
  jangan simpan faktor skala di tempat lain.
- Konstanta (threshold, path template, delay) taruh di `config.py` di folder masing-masing.
- Executor WAJIB default `dry_run=True` (hanya log/gambar overlay, tidak tap).
- Jangan commit API key. Baca dari environment variable (`.env` sudah di-.gitignore).

## Git

- Commit kecil dan jelas, format: `vision: deteksi town hall pakai template matching`.
- Jangan tambahkan trailer `Co-Authored-By` atau atribusi AI apa pun di commit/PR.

## Environment (Windows + Orca worktree)

- Kamu bekerja di git worktree terpisah. Folder `.venv/` TIDAK ada di worktree ini  
karena di-gitignore. JANGAN bikin venv baru dan JANGAN `pip install` ke Python global.
- Selalu pakai interpreter venv dari repo utama dengan path absolut:
  - Python : `D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe`
  - Test   : `D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe -m pytest -q`
  - Install: `D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe -m pip install <pkg>`  
  lalu tambahkan paketnya ke `requirements.txt`.
- Data uji ada di `tests/fixtures/` (sudah di-commit ke main). Kalau fixture kurang  
atau tidak ada, BERHENTI dan minta user menambahkan screenshot. JANGAN membuat  
gambar palsu/sintetis sebagai pengganti screenshot asli.

## Aturan orkestrasi (Fase 2)

- Koordinator boleh merge branch worker ke branch integrasinya sendiri, tapi TIDAK BOLEH merge ke main. Merge ke main selalu dilakukan user.

- DILARANG menjalankan perintah yang men-tap HP (adb input, mode live). Agent hanya boleh menjalankan dry\_run dan test dengan FakeDevice/fixture.

- Setiap worker wajib menjalankan pytest dan melaporkan hasilnya di worker\_done.

- Butuh keputusan user (fixture baru, desain kontrak, perilaku game)? Pakai ask/gate, jangan menebak.

- Commit tanpa trailer atribusi AI. Merge pakai `git merge --no-edit`.

## Aturan integrasi

- Bot hanya jalan kalau layar landscape. Kalau screen\_size() portrait, berhenti dengan pesan "Buka Clash of Clans dulu".

- Action "end" = executor berhenti kirim aksi, BUKAN menekan Akhiri Serangan. Battle selesai dideteksi dari layar hasil (ikon tombol kembali ke desa).

- zoom\_ok=False -&gt; minta user zoom out manual (zoom\_out belum diimplementasi).

- Client LLM dibuat sekali saat start, bukan per serangan.