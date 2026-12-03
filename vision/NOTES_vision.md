# Catatan integrasi

- Perubahan hanya di vision/. Kontrak core/contracts.py tidak diubah.
- from vision import Vision menyediakan output kontrak asli. Runtime tidak
  memakai API LLM; 9Router hanya untuk persiapan template offline.
- TH/defense sengaja ditunda: town_hall=None, defenses=[], TODO di detector.
- Semua label otomatis menunggu satu review debug_out/labels_review.png.
  templates/labels.json belum disetujui; runtime dilarang memakainya. PEKKA manual
  tetap dipertahankan dan dipercaya. Setelah pengguna menjawab ok/koreksi,
  jalankan approval lalu buat ulang instance Vision.
- Loot tidak terbaca direpresentasikan sebagai 0 plus diagnostik. Usulan untuk
  owner core: status keterbacaan/confidence per resource agar unknown berbeda
  dari nol asli. ability_ready=None karena fixture scouting belum memvalidasinya.
- Pengguna mengizinkan lanjut tanpa bases_zoomed: test skip dengan alasan jelas.
  Tidak boleh mengganti fixture dengan screenshot sintetis.
- Zoom masih konservatif: pada base_001, ekstrapolasi batas deploy atas jatuh di
  luar gambar walaupun aturan fixture menandainya zoom maksimal. Garis bergerigi
  atau occlusion UI bisa memberi false negative. Test smoke belum merupakan
  pengukuran akurasi zoom yang tuntas. Usulan untuk owner pipeline: batasi retry
  zoom_out agar kamera yang sudah maksimal tidak menyebabkan retry tanpa batas.
  File pipeline/device tidak diubah.
