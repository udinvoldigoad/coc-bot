# Status Fase 2 (2026-12-04)

Branch integrasi: `udinvoldigoad/integration`. Belum di-merge ke `main` (merge ke main dilakukan user).
Tidak ada tap HP oleh agent. Pytest penuh terakhir di integration (a238a7c, setelah gelombang 4): 814 passed, 0 skipped, 0 failed.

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
| T12 | Deteksi Air Defense (18 template) + Town Hall TH9-TH11 (5 template, label TownHall<level>) yang disetujui user (approval terikat manifest per lembar review, tidak bisa di-bypass); audit holdout provisional TP6/FP0/FN6; +0.33 dtk analyze_base | 549716a (merge c646c95) |
| T13 | Zap per AD dari data wiki (strategy/game_data.py); Lightning L8 -> 3 zap untuk TH9-TH11; `LIGHTNING_AD_VERIFIED_LIVE = False` | 10a12b6, 8fbaaa4 |

Hasil dry-run HP terakhir (user): `time_to_first_action` 12.3 dtk (target < 15), plan_attack 9.7 dtk.

## Menunggu review / keputusan user

1. **Anotasi evaluasi independen (usulan reviewer)**: `debug_out\review_t12\base_008_annotation_proposal.png`, `base_009_...`, `base_012_...` (P1-P4 = AD, T1 = TH10 usulan). Hanya untuk evaluasi, bukan template. Default: pending.
2. **Trailer atribusi di 6 commit STATUS** (00abb60..9585d4f) melanggar AGENTS.md; belum di-push. Perlu keputusan user: biarkan atau rewrite history sebelum merge ke main.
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
| 2026-12-04 | Review ke-3 T12 lulus -> merge ke integration (c646c95). #13-18 dan anotasi holdout tetap pending user. Pytest integration 557 passed, 1 skipped. | Reviewer debug_out/review_t12/reviewer_report_3.txt. |
| 2026-12-04 | Review T12 bagian TH (15d5cc5): approval TH aman (#19-23 pending, manifest valid, crop bebas teks/HUD); bug audit AD (source_names belum difilter AirDefense, approve TH membuang base_006 dari holdout) dikirim balik ke worker. Belum merge. | Reviewer `debug_out/review_t12/reviewer_report_th.txt`. |
| 2026-12-04 | Review ulang audit AD (d9d46c1) lulus -> merge kandidat TH + perbaikan audit ke integration (0337534). TH #19-23 dan AD #13-18 tetap nonaktif sampai user approve. Pytest integration 559 passed, 1 skipped. | Reviewer `debug_out/review_t12/reviewer_report_auditfix.txt`. |
| 2026-12-04 | Aktivasi T12 lulus reviewer -> merge (6890a6d): 18 AD + TH9 x2/TH10 x2/TH11 x1 sesuai approval user. Holdout independen AD hanya base_007 (4/4), TH 5/5 semuanya in-sample: belum klaim generalisasi. Timing +0.27 dtk (estimasi 12.6 dtk < 15). Pytest 563 passed, 1 skipped. | Reviewer `debug_out/review_t12/reviewer_report.txt`. |
| 2026-12-04 | **Keputusan user:** agent REVIEWER diganti dari codex ke **antigravity** (`agy` 1.5.23 via winget `Google.AntigravityCLI`, akun Google AI Ultra). Alasan user: kuota besar dan model berbeda dari koordinator (Claude) dan worker (Codex/Claude). Instruksi tetap REVIEWER.md; agy membaca AGENTS.md. Start: `orca orchestration worker-start --agent antigravity ...`. | Berlaku untuk review berikutnya; review T12 sebelumnya dilakukan codex. |
| 2026-12-04 | **Usulan user:** worktree khusus reviewer `D:\Orca-Project\Clash-of-Clans-AutoPilot\reviewer` (branch `udinvoldigoad/reviewer`, tampil "reviewer (supervisor)") jadi induk; `integration` jadi child-nya; worktree worker tetap child dari `integration`. Reviewer memeriksa via `git checkout --detach <sha>` di worktree-nya sendiri, tidak commit. Bisa dibalik: `orca worktree set --worktree path:...\integration --no-parent`. | Reviewer tidak lagi berbagi worktree dengan worker; satu sesi reviewer bisa dipakai ulang (keep-open). |
| 2026-12-04 | Reviewer (agy) audit integration 3ecf82f: pytest 562 passed, **1 failed** (budget matching bangunan 0.4078s < 0.4s), 1 skipped. Ditemukan 2 bug: clone/haste diarahkan ke AD + freeze ke PATH (strategy); detect_army membuang hero/spell di 18/52 fixture (vision). Rencana: `debug_out/review_plan/rencana_reviewer_3ecf82f.md`. | Reviewer, tanpa HP. |
| 2026-12-04 | Gelombang 1 paralel: T14 spell targeting (strategy/, claude), T15 detect_army + budget + scope TemplateMatcher (vision/, codex), T16 `repairs` di JSON siklus (main.py, codex). Gelombang 2 setelah T14+T15 merge: replay e2e dengan Vision aktif, benchmark bersih. | Urutan task (REVIEWER.md bagian 4). |
| 2026-12-04 | Dicoret reviewer: kecilkan PNG review di vision/debug_out (terikat SHA-256 manifest approval; ubah byte = approval ulang); baca level spell dari badge (butuh field kontrak + fixture variasi level). LIGHTNING_SPELL_LEVEL = 8 tetap manual. Lembar review baru dikompres sebelum di-hash. | Reviewer. |
| 2026-12-04 | Pemetaan spell: lightning/freeze ke defense; rage/haste/heal/clone ke jalur pasukan (PATH). Backlog: executor belum break eksplisit pada action end. | Reviewer, sesuai REVIEWER.md bagian 3. |
| 2026-12-04 | T14 (afb4a6d) lulus reviewer agy -> merge ke integration: freeze ke defense, rage/haste/heal/clone ke PATH; strategy/tests 157 passed; pytest penuh 575 passed, 1 failed (budget vision, T15), 1 skipped. Minor non-blocker: docstring strategy/rules.py:8 masih sebut rage/heal. | Reviewer agy. |
| 2026-12-04 | T16 (f4991b6) lulus reviewer agy -> merge: field `repairs` (list[str]) di JSON siklus, tidak bocor antar siklus/early stop; tests/test_main.py 39 passed. Minor: last_repairs=None eksplisit bisa TypeError (aman untuk LLMStrategy). | Reviewer agy. |
| 2026-12-04 | T15 (52b03e9) lulus reviewer agy -> merge (41cdb9e): detect_army 52/52 fixture 8 slot; TemplateMatcher 24 template; BuildingMatcher 23 (18 AD + 5 TH, approval utuh); thread pool persisten, budget matching median 0.218 dtk max 0.317 (batas 0.4 tetap). Pytest integration 643 passed, 1 skipped, 0 failed. | Reviewer agy. |
| 2026-12-04 | Gelombang 1 selesai. **Gelombang 2 (replay e2e dengan Vision aktif, benchmark bersih) BELUM dimulai** atas permintaan user (istirahat setelah integration selesai). Rincian: `debug_out/review_plan/rencana_reviewer_3ecf82f.md` Task 4 dan 5. | Permintaan user. |
| 2026-12-05 | User minta lanjut (lewat sesi reviewer): gelombang 2 dimulai paralel. T17 replay e2e (tests/replay.py, tests/test_replay_e2e.py, codex), T18 benchmark offline (tests/benchmark_main.py, tests/test_benchmark_main.py, codex). | Permintaan user. |
| 2026-12-05 | T17 (7c81d72) lulus reviewer agy -> merge ke integration (fast-forward): TH9/10/11 terbaca, base_005 TH None + 4 AD, 3 zap ke bbox AD, clone/haste ke PATH, HUD aman, taps kosong, zoom_required. Threshold loot 0 test-lokal diterima (sama dengan test_main). Pytest 646 passed, 1 skipped. | Reviewer agy. |
| 2026-12-05 | Temuan reviewer: pembacaan loot salah. Gold tak terbaca 46/52 fixture, elixir 28/52, DE 6/52 (salju latar dianggap digit; batas overlap 2 px terlalu sempit). Dimulai T19 (vision/, codex) untuk perbaikan, offline tanpa user. | Reviewer agy (bagian 4). |
| 2026-12-05 | T18 (27782ac) lulus reviewer agy -> merge: benchmark offline --fixtures/--warmup/--out, smoke test ke tmp_path; flag --revision lama dihapus (tak dipakai). PC offline median: analyze_base 1.04-1.36 dtk, time_to_first_action 1.4-1.8 dtk (bukan angka HP). Gelombang 2 selesai. | Reviewer agy. |
| 2026-12-05 | Bottleneck analyze_base: vision/boundary.py::oversized_landmark ~0.98 dtk (>70%), 24 matchTemplate serial BGR. Usulan T20 optimasi, dijalankan SETELAH T19 (sama-sama vision/). | Reviewer agy (bagian 4). |
| 2026-12-05 | T19 (0b83858) lulus reviewer agy -> merge (ca96ffe): loot terbaca gold 51/52, elixir 52/52, DE 52/52; cek visual reviewer 155/156 cocok persis, 0 salah baca, 1 None (base_021 gold, digit 7 skor 0.865 < 0.88; threshold dipertahankan). 650/650 uji hapus-digit -> None. Pytest 711 passed, 1 skipped. | Reviewer agy. |
| 2026-12-05 | User kirim screenshot layar hasil menang asli (1600x720, SHA-256 B75B3CCE...6A06) ke sesi reviewer, disalin ke debug_out/user_uploads/. User izinkan sampai 3 worker antigravity. Gelombang 3 paralel (antigravity, claude-opus-5-5-high): T21 aktifkan ResultScreenDetector dari ikon abu-abu bebas teks (bukan tombol teks Ke Beranda), anchor bottom-center; T20 optimasi oversized_landmark; T22 executor break pada end. --live tetap keputusan user. | Permintaan user + reviewer agy. |
| 2026-12-05 | T22 (2b14121) lulus reviewer agy -> merge: execute(), _tap_points(), _validate_units() berhenti di end pertama; end tidak tap/sleep. Pytest reviewer 723 passed, 1 skipped. Test budget matching < 0.4 dtk sempat gagal saat 3 worker paralel (beban CPU); batas dipertahankan, verifikasi final serial. | Reviewer agy. |
| 2026-12-05 | T21 (5eaadbc) lulus reviewer agy -> merge: ResultScreenDetector aktif (ikon abu-abu bebas teks, threshold 0.80, anchor bottom_center, geser +-150 px ref tetap lolos, 0/58 FP, positif in-sample 0.99/0.97). Akibat: gerbang penolak --live terbuka (tetap wajib ketik ya, tidak tap Ke Beranda, timeout 240 dtk aman). Belum diuji layar kalah / PNG 2400x1080 / bahasa lain. Usulan kontrak anchor tengah di ScreenProfile dicatat, tidak diubah. Pytest reviewer 732 passed. | Reviewer agy; info ke user. |
| 2026-12-05 | T20 (5074e1d) lulus reviewer agy -> merge (09e9b13): oversized_landmark coarse-to-fine + pool 8 thread; 0 mismatch vs exhaustive di 174 frame; analyze_base offline PC ~1.37 -> 0.35 dtk, time_to_first_action ~1.68 -> 0.65 dtk. Gelombang 3 selesai; pytest integration 742 passed. | Reviewer agy. |
| 2026-12-05 | User minta merge ke main + push ke origin. Trailer atribusi AI di 6 commit STATUS (00abb60..9585d4f) dibersihkan dulu atas pilihan user (pesan commit ditulis ulang, isi file sama), lalu main di-fast-forward ke integration. | Keputusan user. |
| 2026-12-05 | Dry-run HP pertama di Home Village: vision menganggap desa sendiri sebagai base (zoom_ok True, loot 0), main.py akan tap Next. T23 (4a330a5) lulus reviewer agy -> merge: detect_army sebelum check_loot, tanpa slot ready -> not_scouting, exit 1, 0 tap; TIMING_VERSION=2 + kompatibilitas JSON lama. Verifikasi lokal 4 skenario di screenshot desa user (tidak di-commit, privasi). Pytest 755 passed. | Reviewer agy. |
| 2026-12-05 | Live pertama user (--once --live, 8cda5d4, TH10, menang 2 bintang): time_to_first_action 14.7 dtk (< 15), plan_attack 13.2 dtk (LLM, tanpa fallback/repair), execute 18.1 dtk 21 action, stop di end; ResultScreenDetector terbukti di live PNG 2400x1080 (ATTACKING -> RESULT -> HOME, 0 tap Ke Beranda). Layar kalah belum teruji. LIGHTNING_AD_VERIFIED_LIVE tetap False (user lupa apakah AD hancur). Temuan: troop yeti x30 tanpa template, tidak di-deploy. | Laporan reviewer dari sesi user. |
| 2026-12-05 | Gelombang 4 paralel (izin user: yeti + cara C): T24 vision template yeti + count_digit 3/0 dari crop live (screenshot penuh tidak di-commit); T25 strategy katalog unit CoC + lookup_unit + integrasi rules/prompt hemat token. | Permintaan user + reviewer agy. |
| 2026-12-05 | T24 (c71bad6) lulus reviewer agy -> merge: TemplateMatcher 27 template (+yeti, +count_digit 3/0); deck live 9/9 ready di 2400/1600/1200, yeti x30; 0/52 FP (negatif tertinggi 0.48). Batasan: digit 3/0 dikalibrasi dari header kartu event terang; di latar gelap bisa gagal (fail-closed: count 0, tidak salah baca) -> tambah varian bila muncul. Pytest 763 passed. | Reviewer agy. |
| 2026-12-05 | T25 (d2c432f) lulus reviewer agy -> merge (a238a7c): katalog 95 unit (strategy/catalog.py, CATALOG_VERIFIED_LIVE=False, unit baru ditandai sumber sekunder). Tank (yeti, pekka) gelombang awal sebelum dragon di fallback rule-based + hint LLM; dinilai bagian 4 (bisa dibalik via EARLY_WAVE_ROLES), user diberi tahu. Spell katalog: jump/invisibility/recall -> PATH; earthquake/poison/overgrowth/skeleton/bat -> defense. Prompt +27 char. Minor backlog: earthquake/poison bisa menimpa AD yang sama dengan lightning; pesan error parse.py:377. Pytest integration 814 passed. | Reviewer agy. |
| 2026-12-04 | Timing deteksi bangunan: 3 benchmark baru delta median 0.336/0.318/0.454 dtk; estimasi konservatif time_to_first_action 12.75 dtk (< 15). | Reviewer; baseline HP lama 12.3 dtk, belum diukur ulang di HP. |
| 2026-12-04 | Audit holdout base_005-007 dicatat sebagai provisional (TP 6 / FP 0 / FN 6, recall 50%); precision 100% bukan jaminan produksi. | Anotasi holdout belum disetujui user. |

## Perintah

```powershell
cd D:\Orca-Project\Clash-of-Clans-AutoPilot\integration
D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe main.py --once          # dry-run
D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe main.py --report-timing debug_out
D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe -m pytest -q
```
Memori PC sempit: kalau pytest crash alokasi, set `$env:OPENBLAS_NUM_THREADS=1; $env:OMP_NUM_THREADS=1`.

