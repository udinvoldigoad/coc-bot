Alur utama sekarang otomatis: `python -m vision.tools.auto_prepare`.
Ikon otomatis berada di `army/`, digit di `digits/`, label di `labels.json`.
Semua hasil otomatis harus direview sebelum dipakai produksi. `pekka.png`
manual tetap digunakan. Lihat `../README.md`.

Alat manual opsional tetap tersedia:
Template ikon dan digit asli disimpan di sini oleh `vision.tools.crop_templates`.
`manifest.json` dibuat otomatis; jangan mengganti label melalui nama file saja.

Contoh dari root repo (PowerShell):

```powershell
& 'D:\Poject-2026\Clash-of-Clans-AutoPilot\.venv\Scripts\python.exe' -m vision.tools.crop_templates tests/fixtures/bases/base_001.png --name dragon_v1 --category troop --label dragon --region 420 890 1140 185
```

Drag kotak, Enter/Space untuk menerima, C untuk reset, Esc untuk batal.
Tanpa `--name` alat mengulang pilihan dan meminta nama/kategori/label setiap crop.
`--region X Y W H` membatasi tampilan agar digit/ikon kecil bisa dipilih presisi;
koordinatnya dalam piksel screenshot asli. Gambar yang disimpan tetap crop asli,
dinormalisasi ke skala UI referensi menggunakan `ScreenProfile` bila tinggi berbeda.

Kategori dan label:

| Kategori | Label | Isi crop |
| --- | --- | --- |
| troop / spell / hero / siege / clan_castle | nama unit, misalnya dragon, lightning, archer_queen | wajah/ikon stabil di dalam slot; hindari jumlah dan badge level |
| loot_digit | satu digit 0–9 | angka loot kiri atas beserta outline; hindari digit tetangga |
| count_digit | satu digit 0–9 | angka jumlah bagian atas slot; hindari huruf x |
| town_hall | TownHall | bangunan TH; hindari bangunan tetangga |
| defense | Cannon / XBow / AirDefense / ... | satu defense |
| button | next / end / ... | ikon saja; jangan crop kata pada tombol |

Simpan varian level/skin/ukuran sebagai nama file berbeda dengan label yang sama.
Contoh: `dragon_v1`, `dragon_v2` sama-sama berlabel `dragon`.
Ikon abu-abu boleh disimpan sebagai varian untuk mengenali slot tidak ready.
Crop digit loot dan count secara terpisah karena ukuran/gayanya dapat berbeda.
Template bukan model universal: hasil pada level/skin yang belum dicrop perlu dicek
dengan debug overlay. Tidak ada OCR kata ataupun template teks bahasa tertentu.
