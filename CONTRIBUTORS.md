# Contributors

Daftar kontributor resmi proyek **Clash of Clans AutoPilot (`cocbot`)**, dicatat atas persetujuan eksplisit pemilik proyek.

## Project Owner & Lead Architect

- **`@udinvoldigoad`** — Pemilik proyek, perancang arsitektur sistem, pengujian perangkat nyata (Home Village & Builder Base), kurasi fixture & kalibrasi template bebas-bahasa, serta pengambil keputusan integrasi.

## AI Engineering Team

Pengembangan sistem dijalankan melalui orkestrasi multi-agen terisolasi berdasarkan kepemilikan modul yang ketat:

- **Antigravity**
  - **Gemini 4 Neon** — Orkestrasi gelombang integrasi, *code review* independen, kalibrasi UI & deteksi bangunan multi-level Builder Base (`builder_base/`).
  - **Gemini 4 Carbon** — Recall deteksi bangunan Home Village (`vision/`), kalibrasi layar hasil/UI, serta verifikasi QA multi-perangkat, bebas-bahasa, dan *offline E2E replay* (`tests/`).
  - **Claude Opus 5.5** — Ketahanan perangkat & *pipeline* terhadap gangguan sistem Android (*heads-up notification guard*, *zoom resilience*, serta penanganan pemulihan siklus).
- **Claude / Claude Code** — Kontrak arsitektur inti (`core/contracts.py`), strategi serangan LLM & *fallback rule-based* (`strategy/`, `builder_base/strategy.py`), doktrin *pro playbook*, *pre-attack troop swapper*, serta memori taktik episodik (`StrategyMemory`).
- **Codex** — Inti visi komputer OpenCV (`vision/`, `builder_base/boundary.py`), geometri batas *deployment* isometrik gua/hutan & deteksi bar pasukan fleksibel, ekstraksi tabel referensi game, serta disiplin GitOps.
- **GitHub Copilot** — Pembungkus komunikasi perangkat ADB (`device/`), mesin eksekutor serangan (`executor/`, `builder_base/executor.py`), proteksi *timing drift*, batas aman bidang tempur, dan visualisasi *overlay* berlabel.
