# Status Fase 2 (2026-12-04)

Branch integrasi: `udinvoldigoad/integration`. Belum di-merge ke `main` (merge ke main dilakukan user).
Tidak ada tap HP oleh agent. Pytest penuh terakhir di integration (8fbaaa4): 476 passed, 1 skipped.

## Selesai (sudah di-merge ke integration)

| Task | Isi | Commit |
|---|---|---|
| T1 | `main.py` pipeline: landscape -> screenshot -> vision -> zoom_ok -> loot -> army -> strategy -> executor (default dry-run), `--once/--loop/--live` (ketik "ya"), log waktu per tahap, JSON per siklus | 9198e45 |
| T2 | Loot filter + tombol Berikutnya (relatif sudut kanan bawah), dry-run hanya log | 8c80e1d |
| T3 | State machine SCOUTING/ATTACKING/RESULT/HOME + kerangka detektor layar hasil (belum aktif) | bad5131, 035ec6f |
| T4 | Replay test end-to-end (ReplayDevice + LLM palsu) | c7b1eb6 |
| T5 | `--live` ditolak tanpa detektor layar hasil; `--live-wait-fixed` (tunggu 185 dtk, simpan screenshot ke tests/fixtures/results/, tanpa tap Return Home) | 5a6b2ed |
| T6 | Screencap raw (HP: 2277 -> 929 ms), screen_size tanpa screenshot | 6b9528c |
| T7 | Deploy tersebar 3-5 titik per sisi, output LLM max 12 action | a9fbba3 |
| T8 | Ukuran dari screenshot pipeline, simpan raw + meta ke debug_out/raw/, `time_to_first_action`, `--report-timing` | ba637ff |
| T9 | Prompt hanya tawarkan target yang ada; repair action invalid (bukan retry) | f86608b |
| T10 | `--report-timing` hanya menghitung tahap yang dijalankan | a020901 |
| T11 | Safe-zone mask HUD (timer, loot, resource, Akhiri Serangan+boost, Berikutnya, bar army); note deterministik; lightning ke AD | d72a09d, a1ea5e3 |
| T13 | Zap per AD dari data wiki (strategy/game_data.py); Lightning L8 -> 3 zap untuk TH9-TH11; `LIGHTNING_AD_VERIFIED_LIVE = False` | 10a12b6, 8fbaaa4 |

Hasil dry-run HP terakhir (user): `time_to_first_action` 12.3 dtk (target < 15), plan_attack 9.7 dtk.

## Menunggu review / keputusan user

1. **Review label Air Defense** (T12, branch `udinvoldigoad/t12-buildings`, BELUM di-merge):
   `D:\Orca-Project\Clash-of-Clans-AutoPilot\t12-buildings\vision\debug_out\buildings_review.png`
   12 kandidat (base_001-004), semua tebakan "AirDefense", level belum diketahui, approved=false.
   Jawab: `ok`, atau nomor salah + label benar / `reject` (+ level bila tahu).
   Catatan: #12 kemungkinan Air Sweeper; #5, #7, #10, #11 tampilannya beda dari kandidat lain.
2. **Review Town Hall TH9-TH11**: BELUM dibuat. Worker T12 dihentikan sebelum laptop dimatikan;
   kerja tersimpan di `udinvoldigoad/t12-buildings` commit `ad873a0` (git bersih, tidak ada label disetujui).
   Pytest di branch itu (laporan worker): 484 passed, 4 skipped; baseline analyze_base 0.647 dtk.
   Sesi berikutnya: lanjutkan T12 (kirim follow-up ke worker / start worker baru di worktree `t12-buildings`)
   untuk membuat `vision/debug_out/buildings_review_th.png`.
3. **Verifikasi live angka lightning** (3 zap per AD untuk L8) -> lalu set `LIGHTNING_AD_VERIFIED_LIVE = True`.
4. **Fixture layar hasil battle**: jalankan `--live --live-wait-fixed` sekali untuk mengumpulkan screenshot
   ke `tests/fixtures/results/`, lalu crop ikon tombol kembali ke desa (lihat `vision/templates/result/README.md`).
   Sampai itu ada, `--live` (tanpa wait-fixed) sengaja ditolak.
5. **Kasus zoom salah**: pindahkan screenshot dari `debug_out/raw/` (lihat `_meta.json` zoom_ok) ke
   `tests/fixtures/bases/` atau `bases_zoomed/` untuk kalibrasi ulang.

## Langkah berikutnya (setelah review AD/TH)

- T12: approve label sesuai jawaban user -> runtime deteksi AD/TH di `analyze_base` -> evaluasi
  precision/recall pada fixture terpisah -> merge ke integration.
- Strategy otomatis memakai `defenses` AirDefense untuk lightning (sudah siap di T11/T13).
- Vision membaca level TH (label mis. "TownHall10") agar zap per AD tidak selalu asumsi TH11.
- Main.py: tulis `strategy.last_repairs` ke JSON siklus.

## Log keputusan tanpa user (REVIEWER.md bagian 4)

| Tanggal | Keputusan | Alasan |
|---|---|---|
| 2026-12-04 | T12 dijalankan ulang (retry, dispatch ctx_b56874c7b754) di worktree `t12-buildings` dari `ad873a0`, untuk menyiapkan review TH9-TH11 dan kandidat AD tambahan (nomor >= 13). | Urutan task; tidak mengubah review AD 1-12 yang menunggu user, tidak ada label disetujui. |
| 2026-12-04 | User approve AD #1-12 (semua AirDefense; #5 #7 #10 #11 #12 grup level rendah). Level angka disimpan null, tidak ditebak. | Keputusan user; level angka tidak diberikan. |
| 2026-12-04 | Reviewer T12: TIDAK merge dulu. Blocker P1 = approval bypass (render ulang review bisa mengaktifkan PNG yang diganti tanpa approval). Dikirim balik ke worker bersama P2 (regresi bases_zoomed produksi, mask HUD penuh, base_005 recall 0, kandidat crop manual FN nomor >= 13). | REVIEWER.md bagian 1 & 4: perbaikan bug + tambah test. Laporan: `debug_out/review_t12/reviewer_report.txt` (gitignored). |
| 2026-12-04 | Threshold matching AD tetap 0.78 (tidak diturunkan demi recall). | Reviewer: 6 FN punya skor 0.47-0.73 dan perluasan skala 0.5-1.6 tidak memulihkannya; menurunkan threshold berisiko FP yang membuang zap lightning. |
| 2026-12-04 | Estimasi time_to_first_action dengan deteksi AD: 12.3 + 0.27 = ~12.6 dtk (< 15). Tidak perlu run HP untuk perbaikan ini. | Reviewer; belum diukur ulang di HP. |
| 2026-12-04 | Review ulang T12 (54ae2f5): P2 diterima; P1 lanjutan (approve lembar review lama bisa mengaktifkan PNG baru) dikirim balik ke worker. Migrasi approval #1-12 sah tanpa approval ulang; #13-18 tetap pending. | Reviewer; laporan `debug_out/review_t12/reviewer_report_2.txt`. |
| 2026-12-04 | Audit holdout base_005-007 dicatat sebagai provisional (TP 6 / FP 0 / FN 6, recall 50%); precision 100% bukan jaminan produksi. | Anotasi holdout belum disetujui user. |

## Perintah

```powershell
cd D:\Orca-Project\Clash-of-Clans-AutoPilot\integration
D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe main.py --once          # dry-run
D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe main.py --report-timing debug_out
D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe -m pytest -q
```
Memori PC sempit: kalau pytest crash alokasi, set `$env:OPENBLAS_NUM_THREADS=1; $env:OMP_NUM_THREADS=1`.

