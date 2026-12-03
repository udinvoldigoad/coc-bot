# cocbot — aturan untuk semua AI agent

Bot Clash of Clans: ambil screenshot dari HP lewat ADB, analisis base musuh pakai OpenCV,
LLM menyusun strategi, lalu eksekusi serangan lewat tap ADB.

## Pembagian folder (WAJIB dipatuhi)

| Folder | Owner | Isi |
|---|---|---|
| `core/` | Claude | `contracts.py` (format data + interface). Agent lain DILARANG edit. |
| `strategy/` | Claude | Prompt LLM, pemilihan spawn point, battle timeline (`Strategy`) |
| `vision/` | Codex | Deteksi TH, defense, spawn point, troops/spells, loot (`Vision`) |
| `device/` | Copilot | Wrapper ADB: screenshot, tap, swipe (`Device`) |
| `executor/` | Copilot | Menjalankan `BattlePlan` ke device, loop cari base (`Executor`) |
| `main.py` | Claude | Menyambungkan pipeline (fase integrasi) |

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
- Data uji ada di `tests/fixtures/` (`bases/` = screenshot base musuh, `army/` = bar troop).
  Resolusi referensi 2400x1080. Jangan hardcode koordinat absolut; skalakan dari ukuran layar.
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