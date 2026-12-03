# Catatan integrasi

- Perubahan hanya di vision/. Kontrak core/contracts.py tidak diubah.
- from vision import Vision menyediakan output kontrak asli. Runtime tidak
  memakai API LLM; 9Router hanya untuk persiapan template offline.
- TH/defense sengaja ditunda: town_hall=None, defenses=[], TODO di detector.
- Pengguna telah menyetujui semua label pada debug_out/labels_review.png.
  templates/labels.json dan seluruh 24 entri approved=true; hash PNG tidak
  berubah. PEKKA manual dipertahankan. Buat ulang instance Vision untuk memuat
  katalog yang sudah disetujui.
- Loot tidak terbaca direpresentasikan sebagai 0 plus diagnostik. Usulan untuk
  owner core: status keterbacaan/confidence per resource agar unknown berbeda
  dari nol asli. ability_ready=None karena fixture scouting belum memvalidasinya.
- Pengguna mengizinkan lanjut tanpa bases_zoomed: test skip dengan alasan jelas.
  Tidak boleh mengganti fixture dengan screenshot sintetis.
- Kalibrasi zoom pada 52 fixture bases/: 36 false negative sebelum perubahan,
  0 setelah perubahan. Snapshot angka dan daftar file: zoom_calibration.json.
  Perpotongan empat sisi penuh diganti pemeriksaan dua sisi atas pada tengah
  layar; sisi bawah sering tertutup UI. Allowance ekstrapolasi atas 240px dan
  clearance samping 150px pada skala referensi berasal dari set kalibrasi:
  puncak terendah -224.22px, clearance terkecil 180.65px. Tidak ada pengecualian
  menurut nama file atau path dalam detector. Perangkat memakai ScreenProfile.
- Hasil 0/52 belum mengukur false positive pada kamera terzoom. Belum ada fixture
  negatif asli, jadi test negatif gambar tetap skip. Test aljabar menolak sisi
  yang tidak didukung, koefisien invalid, viewport terlalu sempit, dan crop di
  luar allowance; ini bukan pengganti validasi pada screenshot terzoom asli.
  Owner pipeline tetap sebaiknya membatasi jumlah retry zoom_out. File pipeline
  dan device tidak diubah.
