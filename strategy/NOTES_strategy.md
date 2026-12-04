# NOTES strategy

## T7: deploy tersebar + output LLM ringkas

Format JSON LLM baru (deploy pakai `side`):

```json
{"reasoning":"1 kalimat","actions":[
  {"t_ms":0,"type":"deploy","unit":"valkyrie","side":"BL","count":12,"note":"maks 4 kata"},
  {"t_ms":3000,"type":"spell","unit":"rage","target":"PATH1","count":1},
  {"t_ms":6000,"type":"hero_ability","unit":"barbarian_king"}]}
```

- `side`: TL/TR/BL/BR (nama Side lengkap juga diterima). Troop disebar parser ke
  maksimal `SPREAD_MAX_POINTS` (5) spawn point bersebelahan di sisi itu (urut sepanjang
  sisi, jendela di tengah sisi), jeda `SPREAD_STEP_MS` antartitik. Kurang spawn = pakai
  yang ada; tidak ada titik dengan count 0.
- `spawn_ids`: [id,...] titik persis (maks 5).
- `spawn_id` (format lama) tetap diterima: dipakai sebagai PUSAT jendela di sisinya,
  jadi troop juga tersebar ke tetangganya. Hero/siege/clan_castle tetap 1 titik
  (spawn itu sendiri / titik tengah sisi).
- Maks 12 action dari LLM (sebelum ekspansi), note maks 4 kata, reasoning 1 kalimat.

Payload user: `spawns` dikirim 1 per sisi sebagai `[id, side, x, y]`. Baris tetap
diawali id dan `army` tetap `[unit, kind, count]`, jadi `tests/replay.py::fake_llm`
(format lama spawn_id) tetap valid; TIDAK perlu perubahan di tests/replay.py.
Usulan opsional: fake_llm boleh memakai `"side": spawn[1]` untuk menguji format baru.

Env opsional `LLM_REASONING_EFFORT` (mis. `low`): dikirim sebagai `reasoning_effort`
kalau diisi. Belum diuji ke 9Router asli; default tidak dikirim.
