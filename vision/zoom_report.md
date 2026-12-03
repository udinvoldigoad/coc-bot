# Audit zoom fixture asli

Dijalankan melalui `Vision.analyze_base`, dengan katalog produksi dan ScreenProfile default.

Hasil awal: bases/ 52/52 True; bases_zoomed/ 2/6 False. False positive awal: zoom_001, zoom_002, zoom_003, zoom_005.

Hasil akhir: bases/ 52/52 True; bases_zoomed/ 6/6 False (58/58 benar).

Garis internal bangunan dapat lolos pemeriksaan geometri. Crop ikon gold storage dan laras mortar tanpa teks digunakan sebagai veto saat ukuran dunia terlalu besar. Crop berasal dari base_001; koordinat sumber ada di templates/zoom/sources.json.

Batas validasi: ini set kalibrasi yang tersedia, belum set holdout. Varian bangunan, scenery, dan device lain belum dijamin. Ikon yang tidak dikenal tetap mengandalkan geometri.

| File | zoom_ok |
| --- | --- |
| bases_zoomed/zoom_001.png | False |
| bases_zoomed/zoom_002.png | False |
| bases_zoomed/zoom_003.png | False |
| bases_zoomed/zoom_004.png | False |
| bases_zoomed/zoom_005.png | False |
| bases_zoomed/zoom_006.png | False |
| bases/base_001.png | True |
| bases/base_002.png | True |
| bases/base_003.png | True |
| bases/base_004.png | True |
| bases/base_005.png | True |
| bases/base_006.png | True |
| bases/base_007.png | True |
| bases/base_008.png | True |
| bases/base_009.png | True |
| bases/base_010.png | True |
| bases/base_011.png | True |
| bases/base_012.png | True |
| bases/base_013.png | True |
| bases/base_014.png | True |
| bases/base_015.png | True |
| bases/base_016.png | True |
| bases/base_017.png | True |
| bases/base_018.png | True |
| bases/base_021.png | True |
| bases/base_022.png | True |
| bases/base_023.png | True |
| bases/base_024.png | True |
| bases/base_025.png | True |
| bases/base_026.png | True |
| bases/base_027.png | True |
| bases/base_028.png | True |
| bases/base_029.png | True |
| bases/base_030.png | True |
| bases/base_031.png | True |
| bases/base_032.png | True |
| bases/base_033.png | True |
| bases/base_034.png | True |
| bases/base_035.png | True |
| bases/base_036.png | True |
| bases/base_037.png | True |
| bases/base_038.png | True |
| bases/base_039.png | True |
| bases/base_040.png | True |
| bases/base_041.png | True |
| bases/base_042.png | True |
| bases/base_043.png | True |
| bases/base_044.png | True |
| bases/base_045.png | True |
| bases/base_046.png | True |
| bases/base_047.png | True |
| bases/base_048.png | True |
| bases/base_049.png | True |
| bases/base_050.png | True |
| bases/base_051.png | True |
| bases/base_052.png | True |
| bases/base_053.png | True |
| bases/base_054.png | True |

Validasi: `python -m pytest -q` memakai interpreter venv repo utama: **242 passed**. Test negatif per fixture aktif dan fixture negatif kosong sekarang menggagalkan test. Empat regresi false positive juga diuji pada screenshot asli yang diperkecil menjadi 1200x540.
