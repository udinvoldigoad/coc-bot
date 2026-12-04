# Catatan integrasi

## T21: ResultScreenDetector aktif (kalibrasi 1 sampel)

- Template `vision/templates/result/return_home_icon.png` = crop tombol ikon abu-abu
  bebas teks di kanan tombol hijau "Ke Beranda" dari SATU screenshot asli user
  `tests/fixtures/results/result_victory_001.jpg` (menang 3 bintang, JPEG 1600x720,
  20:9, scale 2/3), dinormalisasi x1.5 ke skala referensi. Tombol hijau berisi teks
  sehingga tidak dipakai. Asal crop (bbox, hash) ada di README template.
- `RESULT_SEARCH_REGION_REF` sekarang dijangkar bottom-center (x relatif ke tengah
  layar, y dari tepi bawah) memakai `bottom_center` yang sama dengan army bar,
  bukan `Corner.BOTTOM_LEFT` lagi. Threshold 0.80.
- Skor TM_CCOEFF_NORMED: positif 0.9946 (asli 1600x720, in-sample), 0.9703 (resize
  2400x1080); crop simetris 16:9 memberi skor sama. Negatif tertinggi 0.2387
  (bases/base_041.png); 0/52 bases dan 0/6 bases_zoomed positif palsu. Margin
  positif terendah ke threshold 0.17, negatif tertinggi ke threshold 0.56.
- Keterbatasan jujur: hanya 1 sampel menang JPEG 1600x720, dan skor positif adalah
  in-sample (template diambil dari gambar yang sama). Belum ada sampel kalah,
  tangkapan lossless 2400x1080, device 16:9 sungguhan, atau bahasa game lain. Uji
  16:9 hanya aproksimasi crop tepi kiri/kanan dan mengasumsikan dialog hasil
  terpusat. Crop asimetris (dialog bergeser) memberi skor 0.20 = tidak terdeteksi.
- Usulan kontrak (tidak diubah): `Corner` di core/contracts.py belum punya anchor
  tengah (BOTTOM_CENTER/TOP_CENTER). Saat ini vision menyusunnya dari dua sudut
  bawah lewat `vision.tools.auto_army.bottom_center`; usul tambah anchor tengah di
  `ScreenProfile.to_screen` agar tidak ada helper anchor di luar kontrak.
- `--live` tidak diaktifkan/diuji di T21; tidak ada ADB, tap HP, atau LLM.

Status aktivasi terbaru (jawaban pengguna diteruskan koordinator): anotasi AD
P1-P4 base_005/006/007 disetujui lengkap dan terikat manifest evaluasi tersendiri;
AD #13-18 approved dengan level angka null; TH #19=10 #20=10 #21=11 #22=9 #23=9
approved dengan level_origin=user. Total runtime 18 AD + 5 TH; label TH keluar
sebagai TownHall9/10/11 untuk pembacaan level oleh strategy. Kontrak tidak diubah.
Persetujuan tiap lembar memverifikasi manifest/gambar/truth/identitas; bukti
review awal tidak ditimpa. Status dan waktu dalam catatan lebih bawah adalah
riwayat tahap sebelumnya, bukan katalog aktif sekarang.

Audit baru: holdout independen base_007 TP4 FP0 FN0 (P/R=1, satu base saja),
in-sample lengkap base_005/006 TP8 FP0 FN0; source base_001..004 cocok 12/12
kandidat tetapi ada 1 deteksi belum berlabel, sehingga bukan FP terkonfirmasi.
TH tepat label dan posisi 5/5, seluruhnya sumber template (tidak independen).
Usulan saja: anotasi AD lengkap dan TH level/pusat pada base_008/009/012 yang
sudah tersedia, tanpa menambah template dari gambar itu sebelum evaluasi holdout.

Matching empat thread menjaga hasil identik dengan serial (regresi tiga fixture)
dan mempertahankan target matching <0.4s untuk katalog baru. Satu snapshot paired
3 putaran x 5 sampel: median analyze_base before=0.7399s after=0.9987s delta=0.2588s;
matcher=0.2641s. Baseline adalah instance sama tanpa building matcher, constructor
tidak dihitung. Semua angka berasal dari satu run audit baru, tanpa mencampur
pengukuran sebelumnya dan tanpa mengklaim latency HP atau p95.
Pytest penuh katalog aktif: 563 passed, 1 skipped (202.94s), dengan
OPENBLAS_NUM_THREADS=1 dan OMP_NUM_THREADS=1. Tidak ada LLM, ADB, atau tap HP
pada aktivasi, evaluasi, dan pengukuran ini.

- Perubahan hanya di vision/. Kontrak core/contracts.py tidak diubah.
- from vision import Vision menyediakan output kontrak asli. Runtime tidak
  memakai API LLM; 9Router hanya untuk persiapan template offline.
- T12 memasang deteksi AD/TH yang tetap fail closed sebelum approval bangunan.
  Perbaikan audit setelah review TH: sumber AD berasal hanya dari record
  AirDefense yang benar-benar diterima BuildingMatcher, termasuk verifikasi
  signature, hash PNG, dan validitas crop. Approval TH di salinan sementara
  mempertahankan holdout AD base_005/006/007 dan TP6 FP0 FN6; approval AD dari
  base_006 barulah mengecualikan base_006. Tidak ada approval katalog produksi.
  Snapshot mencantumkan daftar sumber AD, daftar fixture agregat holdout, jumlah
  AD aktif, dan limitation bahwa TH tersedia sebagai proposal pending dan
  akurasi runtime TH belum diukur. Filter complete=True tetap dipertahankan.
  Snapshot audit terbaru: AD aktif 12, sumber base_001..004, holdout lengkap
  sementara base_005..007, TP6 FP0 FN6; before=0.8241s after=1.1454s delta=0.3213s
  matcher=0.3719s (5 iterasi median, bukan pengukuran pipeline HP).
  Validasi perbaikan audit: pytest penuh 559 passed, 1 skipped (202.69s),
  OPENBLAS_NUM_THREADS=1 dan OMP_NUM_THREADS=1; seluruh approval hanya pada tmp
  dalam regresi, tidak ada panggilan LLM atau HP pada pekerjaan ini.
  Lanjutan TH setelah 9Router aktif: probe vision baru tanpa cache lulus.
  Dua belas fixture awal dipindai memakai grid; konfirmasi menolak crop yang
  meleset. Pilihan tile bernomor memperbaiki TH9 base_001/002 tanpa menggambar
  screenshot sintetis. Hasil akhir lima template pending #19-23: TH9=2
  (base_001/002), TH10=2 (base_006/011), TH11=1 (base_010), semuanya level_origin
  llm_proposal untuk keputusan pengguna. Review terpisah buildings_review_th.png
  beserta manifest immutable; PNG terkompresi lossless 1.728.308 byte.
  Semua 18 record AD dan metadata review AD tetap identik; #1-12 approved,
  #13-18 pending, anotasi holdout tidak berubah. TownHall runtime tetap None.
  Pytest penuh: 558 passed, 1 skipped (191.36s), OPENBLAS_NUM_THREADS=1 dan
  OMP_NUM_THREADS=1. Audit mengabaikan fixture TH-only tanpa anotasi AD lengkap
  pada agregat holdout; data TH tidak boleh menghasilkan false positive AD semu.
  Perbaikan reviewer P1: approved_signature membekukan byte dan identitas yang
  disetujui; render proposal baru tidak memperbarui bukti approval. AD lama
  dimigrasikan setelah verifikasi hash PNG, review asli, dan snapshot truth.
  Regresi mencakup 12 -> 11 setelah PNG berubah -> tetap 11 setelah render ->
  12 hanya setelah approve eksplisit, identitas berubah, dan review TH terpisah.
  Review ulang menemukan celah approval lembar lama setelah render scoped baru:
  reviewed_signature global tidak mengikat record ke gambar yang dipilih.
  Kini setiap lembar memiliki manifest immutable ID->signature dengan hash
  gambar dan truth sendiri; global reviewed_signature dihapus dan tidak dipakai.
  Approve lembar lama setelah render scoped harus ValueError dan tetap 11;
  hanya approve lembar baru eksplisit yang mengembalikan 12 dalam regresi tmp.
  Ada regresi identitas berubah, dua lembar tumpang tindih, manifest rusak,
  dan scope AD/TH mandiri. Manifest produksi dimigrasi dari byte/identitas
  a668ded serta 54ae2f5 yang diverifikasi; #13-18 dan anotasi tetap pending.
  P2: mask HUD sama dengan strategy HUD_MASK_REF (salinan konstanta, tanpa
  import lintas owner); test produksi seluruh 52 base dan enam base zoomed.
  Audit menyimpan keenam best local correlation FN (sekitar 0.471-0.733),
  semuanya di bawah threshold global 0.78 yang tidak diturunkan.
  Review AD tambahan #13-18 dibuat manual dari enam FN base_005/006, pending;
  gambar di debug_out/buildings_review_ad2.png. Tiga overlay holdout reviewer
  disalin ke debug_out/base_00{5,6,7}_holdout_review.png. Approval crop baru dan
  approval anotasi evaluasi adalah dua keputusan terpisah.
  Validasi perbaikan reviewer: pytest penuh 555 passed, 1 skipped (151.94s),
  OPENBLAS_NUM_THREADS=1 dan OMP_NUM_THREADS=1. Audit terbaru sebelum=0.6100s,
  sesudah=0.9379s, tambahan=0.3279s, matcher=0.3751s; file JSON menjadi snapshot
  timing terbaru, sedangkan angka di bawah merekam pengukuran tahap awal.
  Scope `building_review` tidak mereset approval army/digit. Persiapan awal
  menghasilkan 12 crop AD dari base_001..004, kini approved=true setelah pengguna
  menyetujui #1-12. Nomor 5,7,10,11,12 grup low; 7 lainnya high; level angka null.
  Gambar review AD dan nomornya tidak berubah. Truth review asli dibekukan agar
  review TH terpisah nanti tidak membatalkan persetujuan AD.
  Kandidat bukan ground truth lengkap: buildings_truth.json complete=false.
  Pengukuran recall penuh belum sah; tahap TH kini menunggu review pengguna.
  Audit holdout sementara base_005..007 (anotasi visual agent, BUKAN approval user):
  TP=6 FP=0 FN=6, precision=1.0 recall=0.5; base_005 tidak terdeteksi sama sekali.
  Lihat buildings_audit.json dan templates/buildings_holdout_provisional.json.
  Angka ini bukan precision/recall terhadap ground truth lengkap yang disetujui user.
  Pengukuran ulang baseline 0.6322s, AD aktif 0.8999s, tambahan 0.2677s;
  matcher 12 template median 0.2942s. Semua timing 5 iterasi pada base_001.
  TH sempat tertunda saat 9Router mati (WinError 10061); kini layanan kembali
  aktif dan lima kandidat TH sudah disiapkan. Tidak beralih provider.
  Baseline analyze_base (5 iterasi base_001, median) 0.64655 detik pada mesin ini.
- Pengguna telah menyetujui semua label pada debug_out/labels_review.png.
  templates/labels.json dan seluruh 24 entri approved=true; hash PNG tidak
  berubah. PEKKA manual dipertahankan. Buat ulang instance Vision untuk memuat
  katalog yang sudah disetujui.
- Loot tidak terbaca direpresentasikan sebagai 0 plus diagnostik. Usulan untuk
  owner core: status keterbacaan/confidence per resource agar unknown berbeda
  dari nol asli. ability_ready=None karena fixture scouting belum memvalidasinya.
- Fixture bases_zoomed kini tersedia (6 screenshot asli). Test negatif aktif
  per file; folder kosong menghasilkan kegagalan eksplisit.
- Kalibrasi zoom pada 52 fixture bases/: 36 false negative sebelum perubahan,
  0 setelah perubahan. Snapshot angka dan daftar file: zoom_calibration.json.
  Perpotongan empat sisi penuh diganti pemeriksaan dua sisi atas pada tengah
  layar; sisi bawah sering tertutup UI. Allowance ekstrapolasi atas 240px dan
  clearance samping 150px pada skala referensi berasal dari set kalibrasi:
  puncak terendah -224.22px, clearance terkecil 180.65px. Tidak ada pengecualian
  menurut nama file atau path dalam detector. Perangkat memakai ScreenProfile.
- Pemeriksaan geometri awal menghasilkan 4/6 false positive pada kamera terzoom.
  Ikon gold storage dan laras mortar dari base_001 kini memberi veto bila
  terdeteksi terlalu besar; ini tidak mengaktifkan deteksi defense yang ditunda.
  Perangkat memakai ScreenProfile.template_scales(); pengali kamera terpisah
  dari kalibrasi device. Varian bangunan tak dikenal masih bergantung geometri.
  Hasil akhir: bases/ 52/52 True, bases_zoomed/ 6/6 False. Lihat zoom_report.md.
  Test aljabar menolak sisi
  yang tidak didukung, koefisien invalid, viewport terlalu sempit, dan crop di
  luar allowance; ini bukan pengganti validasi pada screenshot terzoom asli.
  Owner pipeline tetap sebaiknya membatasi jumlah retry zoom_out. File pipeline
  dan device tidak diubah.
