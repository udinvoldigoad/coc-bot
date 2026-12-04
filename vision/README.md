# OpenCV Vision

Jalankan dari root worktree yang berisi core/, tests/, vision/.

## Persiapan otomatis dan satu review

```powershell
& 'D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe' -m vision.tools.auto_prepare
```

Konfigurasi: LLM_BASE_URL, LLM_API_KEY, LLM_MODEL dari environment dengan fallback
ke D:\Poject-2026\Clash-of-Clans-AutoPilot\.env. Client stdlib memakai endpoint
OpenAI-compatible /chat/completions. Key dan body error provider tidak dicetak.

1. Verifikasi input gambar memakai challenge angka dari fixture asli. Jika gagal,
   berhenti sebelum labeling; kemampuan vision tidak diasumsikan.
2. auto_army.py memotong ikon slot bawah-tengah melalui ScreenProfile, menolak
   slot kosong dari warna header, serta menghindari jumlah dan badge level.
   Clustering memakai SSIM dan histogram HSV. Satu contoh paling tajam setiap
   kelompok dilabeli LLM dengan JSON. PNG masuk templates/army/.
3. auto_digits.py membaca strip angka loot memakai LLM. Threshold dan connected
   components memisahkan glyph, lalu label dipasangkan menurut urutan. Baris
   yang jumlah glyph-nya berbeda dari panjang jawaban dilewati. Ulangi sampai
   digit 0-9 lengkap. Quantity army dicrop terpisah. PNG masuk templates/digits/.
4. templates/labels.json menyimpan asal fixture, ROI, label, nomor review, hash,
   dan approved=false. SATU gambar review: debug_out/labels_review.png.
   Crop PEKKA manual tetap dipertahankan.

Pengguna cukup menjawab **ok**, atau nomor cell salah + nama benarnya. Setelah
persetujuan eksplisit pengguna, agent menjalankan:

```powershell
& 'D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe' -m vision.tools.review_labels --approve
# Koreksi bersamaan dengan persetujuan: tambahkan --correct 4=dragon
```

Approval memeriksa hash gambar review dan semua PNG. File berubah tidak dapat
disetujui diam-diam. Koreksi cell digit berlaku pada varian loot/count dalam
cell yang sama. Buat ulang instance Vision setelah approval.

Hasil API dicache menurut isi gambar/prompt/model/endpoint di debug_out/llm_cache/.
Cache dan overlay massal diabaikan git; hanya gambar review ikut di-commit.
Alat individual: -m vision.tools.auto_army atau -m vision.tools.auto_digits,
kemudian -m vision.tools.review_labels. Regenerasi mereset persetujuan.

## Produksi

```python
from core.contracts import ScreenProfile
from vision import Vision
vision = Vision(profile=ScreenProfile((2400, 1080)))
base = vision.analyze_base(bgr_screenshot)
army = vision.detect_army(bgr_screenshot)
```

Vision produksi TIDAK memanggil LLM. Template otomatis hanya dimuat bila katalog
dan entri approved=true serta hash PNG sesuai. approved=false tidak bisa dipakai
melalui manifest lama. Crop manual langsung di manifest lama, termasuk PEKKA,
tetap dipercaya kecuali ditandai tidak disetujui secara eksplisit.

Sebelum approval, loot bernilai 0 dengan diagnostik; army otomatis belum
terdeteksi. Count tidak terbaca menghasilkan count=0, ready=False. Hero ability
masih None karena belum ada fixture ability. Multi-scale matching memakai
ScreenProfile.template_scales() dan NMS. Kalibrasi hanya disimpan di ScreenProfile.

AD/TH memakai `BuildingMatcher` terpisah. Hanya entri `origin=auto_buildings`,
`approved=true` dan hash PNG cocok yang aktif. Scope `building_review` mencatat
review tersendiri. Tanpa approval bangunan, hasil tetap town_hall=None, defenses=[].
Template manual legacy tidak otomatis mengaktifkan deteksi bangunan.
Approval bangunan terikat `approved_signature` (hash PNG, label, level/grup,
ROI, sumber, ukuran, path, threshold, dan anggota cluster). Runtime memeriksa
tanda tangan itu terpisah dari hash proposal. Render ulang hanya memperbarui
proposal; perubahan byte atau identitas mencabut flag approval tanpa mengganti
bukti approval lama. Identitas yang berubah setelah render juga tidak bisa
disetujui tanpa render baru. Approval AD #1-12 yang sama tetap berlaku.
Setiap lembar memiliki manifest ID->signature tersendiri di
`templates/building_reviews/manifest_<hash>.json`, terikat hash gambar dan truth
lembar itu. Truth dan manifest disimpan menurut hash isi dan tidak ditimpa.
Approval memvalidasi terhadap manifest lembar yang dipilih, sehingga approval
lembar lama tetap ditolak setelah render scoped baru mengubah proposal global.
Manifest yang hilang atau rusak ditolak; approve tidak membuat atau memigrasikannya.
Migrasi satu kali `python -m vision.tools.migrate_building_reviews` memverifikasi
identitas dan byte terhadap commit a668ded (#1-12 approved) dan 54ae2f5 (#13-18
pending), tanpa memberikan approval baru atau mengubah gambar review. Ini alat
migrasi historis, bukan untuk dijalankan ulang setelah aktivasi berikutnya.
Pengguna kini menyetujui seluruh 23 template: 18 AD (#1-18, level angka null)
dan 5 TH (#19-23). Level TH dikonfirmasi pengguna: #19=10, #20=10, #21=11,
#22=9, #23=9, dengan `level_origin=user` yang ikut ditandatangani saat approval.
Runtime mengeluarkan Detection berlabel TownHall9/10/11 agar strategy dapat
membaca level dari akhiran label tanpa perubahan core/contracts.py.
Gambar review TH tetap mempertahankan teks proposal asli sebagai bukti review;
keputusan pengguna tersimpan pada katalog dan metadata review per lembar.
Review PNG memakai kompresi lossless level 9 (sekitar 1,73 MB).
Audit AD offline:
`python -m vision.tools.audit_buildings` menghasilkan `vision/buildings_audit.json`.
Anotasi AD lengkap base_005/006/007 kini disetujui pengguna secara terpisah dari
template. Holdout independen tinggal base_007 (4 AD); base_005/006 termasuk
in-sample. Snapshot memisahkan holdout, in_sample_complete, dan kandidat sumber
yang tidak exhaustif; akurasi TH pada lima sumber template bukan bukti generalisasi.
Laporan menyimpan best local correlation per FN; skor ini diagnostik, tidak
menjadi detection atau alasan menurunkan threshold. Regresi base_005 mengikuti
status approval katalog, disertai uji paralel-versus-serial yang hasilnya identik.

Review tambahan offline: `vision/debug_out/buildings_review_ad2.png`, nomor
#13-18 dari FN base_005/006, kini approved. Tool
`python -m vision.tools.manual_building_candidates` memakai crop manual fixture
asli tanpa API dan menolak menimpa review yang sudah ada. Setelah pengguna
menyetujui gambar tambahan, gunakan `review_labels --buildings --approve --out
vision/debug_out/buildings_review_ad2.png`; approval anotasi holdout terpisah.
Audit AD hanya mengeluarkan sumber template AirDefense approved dan valid dari
holdout; approval TownHall tidak mengubah sumber atau agregat holdout AD. Setelah
approval #13-18, base_005/006 tidak boleh diklaim sebagai fixture uji terpisah.
Snapshot audit memuat `ad_template_sources` dan `holdout_fixture_sources`, serta
jumlah template AD aktif tersendiri; fixture incomplete tidak masuk agregat.
Overlay anotasi evaluator permanen: `vision/debug_out/base_005_holdout_review.png`,
`base_006_holdout_review.png`, `base_007_holdout_review.png` (salinan reviewer).
Approval evaluasi menggunakan `review_labels --prepare-holdout-review` untuk
mengikat tiga overlay dan anotasi ke manifest, kemudian `--approve-holdout`
hanya setelah konfirmasi pengguna; ini tidak mengaktifkan template. Audit
memverifikasi manifest tersebut sebelum memakai anotasi yang berstatus approved.

## Persiapan bangunan (Air Defense dahulu)

```powershell
& 'D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe' -m vision.tools.auto_buildings --limit 4
```

Probe input gambar memakai challenge asli yang sama dengan auto_prepare. Grid
bernomor mencari kandidat, grid lokal memperbaiki pusat, lalu LLM memeriksa crop
sekali lagi sebelum clustering SSIM/HSV. Respons dicache di debug_out/llm_cache.
Level yang belum dapat dibaca tetap null; tidak dipaksakan menjadi level tertentu.
Review: `vision/debug_out/buildings_review.png`, berisi crop, konteks sumber,
dan posisi kandidat per fixture. Review AD awal memakai base_001 sampai base_004.

Setelah persetujuan eksplisit pengguna:

```powershell
& 'D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe' -m vision.tools.review_labels --buildings --approve
# Koreksi kelas: --correct 4=TownHall, atau buang salah deteksi: --correct 4=reject
```

Approval ini terpisah dari army/digit dan memeriksa hash review, truth, serta PNG.
Truth menyimpan `complete=false` karena kandidat LLM dapat melewatkan bangunan;
approval crop tidak membuktikan semua AD telah ditemukan. Precision/recall penuh
memerlukan anotasi lengkap yang disetujui pengguna, khususnya fixture uji yang
tidak dipakai sebagai sumber template. Tahap TH sesudah review AD memakai
`--classes TownHall` (TH9-TH11); entri AD dipertahankan saat tahap itu dijalankan.
`--refine-tiles` menambahkan pilihan crop asli bernomor di sekitar kandidat
untuk mengurangi kesalahan koordinat LLM. Kandidat tetap dikonfirmasi ulang;
level TH di luar 9-11 yang dinyatakan model tidak dimasukkan ke template.
Jika review AD sudah dikirim, gunakan `--classes TownHall --review-out
vision/debug_out/buildings_review_th.png` agar gambar AD dan nomor lama tetap.
Truth review lama dibekukan ke snapshot terpisah sebelum kandidat TH ditambahkan.
Approval masing-masing gambar hanya mengaktifkan template dalam gambar tersebut;
untuk TH gunakan `review_labels --buildings --approve --out
vision/debug_out/buildings_review_th.png --level 19=10 --level 20=10 --level 21=11
--level 22=9 --level 23=9` sesuai jawaban pengguna pada aktivasi ini.
Runtime memakai grayscale downsample, ScreenProfile.template_scales(), NMS,
diamond dari core_center boundary, dan pengecualian seluruh area HUD. Matching
per template memakai empat thread OpenCV dengan urutan NMS sama seperti serial;
threshold tetap 0.78. Benchmark snapshot memakai tiga putaran paired, lima sampel
per mode, baseline building matcher nonaktif versus katalog aktif (constructor
tidak dihitung); raw samples dan median ada di buildings_audit.json.

```powershell
& 'D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe' -m vision.tools.debug_overlay tests/fixtures/bases
```

PNG dan JSON setiap fixture ada di vision/debug_out/. Laporan menyertakan template
yang dikecualikan dari produksi. Sebelum approval, overlay hanya memakai crop
manual yang dipercaya. Tidak ada mode otomatis yang melewati gerbang approval.

Spawn memakai warna/segmen garis deploy, digeser keluar convex hull, lalu
disaring dari UI. hidden_bottom independen dari zoom_ok agar bar army tidak
memicu zoom out. Zoom memakai dua sisi atas yang didukung segmen deploy;
posisi lateral dinilai pada tengah tinggi referensi sehingga sisi bawah yang
tertutup UI tidak wajib terdeteksi. Puncak hasil ekstrapolasi dibolehkan sampai
240 piksel referensi di atas layar karena garis deploy bergerigi. Clearance
lateral minimal 150 piksel referensi; keduanya mengikuti ScreenProfile.scale.
Garis internal bangunan dapat menyerupai sisi atas base. Pemeriksaan tambahan
menolak kamera terzoom bila ikon gold storage atau laras mortar cocok pada
ukuran yang membesar. Crop tanpa teks berasal dari base_001; ROI sumber dicatat
di templates/zoom/sources.json. Skala device memakai ScreenProfile.template_scales(),
lalu pengali pembesaran kamera diuji terpisah. Ikon ini hanya menjadi bukti
zoom yang salah, tidak mengisi town_hall/defenses dalam BaseAnalysis.
Varian bangunan yang belum dikenal tetap bergantung pada pemeriksaan geometri;
hasil kalibrasi ini belum menjamin semua level bangunan, scenery, dan device.
Tidak ada OCR kata dalam deteksi spawn/zoom.

Hasil kalibrasi saat ini: bases/ 52/52 True dan bases_zoomed/ 6/6 False.
Tabel per file dan batas validasi ada di zoom_report.md. Keempat false positive
awal juga diuji pada resolusi 1200x540 dari screenshot asli.

Audit yang dapat diulang (hasil snapshot ada di zoom_calibration.json):

```powershell
& 'D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe' -m vision.tools.audit_zoom
```

## Test

```powershell
& 'D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe' -m pytest -q
```

Semua test memakai screenshot asli dan LLM palsu. Fixture autouse melarang HTTP
asli. Test end-to-end menyimulasikan approval hanya dalam direktori sementara,
lalu memeriksa army/count/loot terhadap nilai fixture yang diketahui. Katalog
produksi sudah disetujui pengguna; seluruh 24 entri approved=true. Test setiap
fixture bases/ mewajibkan zoom_ok=True, dan setiap fixture bases_zoomed/ wajib
zoom_ok=False. Folder negatif kosong sekarang membuat test gagal, bukan skip.
Tidak ada screenshot sintetis untuk mengganti data asli.
