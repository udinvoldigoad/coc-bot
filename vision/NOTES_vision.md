# Catatan integrasi

- Perubahan hanya di vision/. Kontrak core/contracts.py tidak diubah.
- from vision import Vision menyediakan output kontrak asli. Runtime tidak
  memakai API LLM; 9Router hanya untuk persiapan template offline.
- T12 memasang deteksi AD/TH yang tetap fail closed sebelum approval bangunan.
  Scope `building_review` tidak mereset approval army/digit. Persiapan awal
  menghasilkan 12 crop AD dari base_001..004, approved=false; level LLM masih
  null. Review di debug_out/buildings_review.png perlu keputusan pengguna.
  Kandidat bukan ground truth lengkap: buildings_truth.json complete=false.
  Pengukuran recall penuh belum sah dan tahap TH belum dijalankan.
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
