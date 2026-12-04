# Catatan integrasi

- Perubahan hanya di vision/. Kontrak core/contracts.py tidak diubah.
- from vision import Vision menyediakan output kontrak asli. Runtime tidak
  memakai API LLM; 9Router hanya untuk persiapan template offline.
- T12 memasang deteksi AD/TH yang tetap fail closed sebelum approval bangunan.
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
  Pengukuran recall penuh belum sah dan tahap TH belum dijalankan.
  Audit holdout sementara base_005..007 (anotasi visual agent, BUKAN approval user):
  TP=6 FP=0 FN=6, precision=1.0 recall=0.5; base_005 tidak terdeteksi sama sekali.
  Lihat buildings_audit.json dan templates/buildings_holdout_provisional.json.
  Angka ini bukan precision/recall terhadap ground truth lengkap yang disetujui user.
  Pengukuran ulang baseline 0.6322s, AD aktif 0.8999s, tambahan 0.2677s;
  matcher 12 template median 0.2942s. Semua timing 5 iterasi pada base_001.
  TH dan kandidat AD tambahan menunggu 9Router localhost:20128 aktif kembali;
  koneksi terakhir ditolak WinError 10061. Tidak beralih provider.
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
