# Result screen templates

`ResultScreenDetector` supports two language-independent, text-free paths so every
Clash of Clans battle-result screen (1/2/3-star victory or 0-star defeat, with or
without the right-hand gray icon button, in any game language) is detected:

1. **`return_home_icon.png`** — the text-free gray icon button to the right of the
   green Return-Home button when present.
2. **`result_ribbon_left.png` + bottom-center green Return-Home button verification** —
   the text-free left golden swallowtail wing of the top result banner paired with
   HSV color + rectangular shape verification of the bright-green Return-Home button
   at bottom-center (`RESULT_GREEN_BTN_*` in `vision/config.py`). This covers result
   screens where the right-hand gray button is absent while directly returning the
   bounding-box center of the green Return-Home button.

Neither path uses OCR or text templates.

## 1. `return_home_icon.png` provenance

| Field | Value |
| --- | --- |
| Source file | `tests/fixtures/results/result_victory_001.jpg` (real user screenshot, 3-star victory, Indonesian UI) |
| Source SHA-256 | `B75B3CCE68E8D068B50295393EA102D41BC36F4A15BC56DED3E94568AB106A06` |
| Source size | 1600x720 (20:9), JPEG, `ScreenProfile.scale` = 2/3 |
| Button bbox in source | x=944..1031, y=585..657 (ref 2400x1080 about x=1416..1546, y=878..986, center (1481, 932)) |
| Crop in source | `img[588:655, 947:1029]` (82x67 px, inset ~3 px inside the button so no battlefield background is included) |
| Normalization | resized by 1 / `ScreenProfile((1600, 720)).scale` = 1.5 with `cv2.INTER_CUBIC` to reference UI scale |
| Template size | 123x100 px (BGR PNG) |
| Template SHA-256 | `641207dd42111b38f8f8dcc529849984190a46b2958d2d5e3c9b3b803815a30f` |

Reproduce (from the repo root):

```python
import cv2
from core.contracts import ScreenProfile
img = cv2.imread("tests/fixtures/results/result_victory_001.jpg")
crop = img[588:655, 947:1029]
f = 1 / ScreenProfile((img.shape[1], img.shape[0])).scale
tpl = cv2.resize(crop, (round(crop.shape[1] * f), round(crop.shape[0] * f)),
                 interpolation=cv2.INTER_CUBIC)
cv2.imwrite("vision/templates/result/return_home_icon.png", tpl)
```

## 2. `result_ribbon_left.png` provenance

| Field | Value |
| --- | --- |
| Source file | `result_no_gray_btn_001.png` (real battle-result screenshot vs enemy base `Manuel`, 2-star 72% victory without right gray button; also saved as `tests/fixtures/results/result_victory_002.jpg` at 1600x720 JPEG q=90, SHA-256 `42100757a0bdca0c2427cae36c1757952632ed0637be7838aa7fdbab2fd65127`) |
| Source SHA-256 | `afc7a36ba4967e01b7bf967c45947ad4398b04ed14742fb78976a07d24dd94c8` |
| Source size | 2400x1080 (20:9), PNG, `ScreenProfile.scale` = 1.0 |
| Crop in source | `img[235:355, 760:895]` (135x120 px, pure left golden ribbon tail, 0 text glyphs, clear of the left star) |
| Normalization | native 2400x1080 reference UI scale (no resize required) |
| Template size | 135x120 px (BGR PNG) |
| Template SHA-256 | `cddfd641a6d5fef89e4200ea33e34dc501a62f85738c1804fa8b1d0c87fda2b5` |

Reproduce (from the repo root when local upload is present):

```python
import cv2
img = cv2.imread(r"..\integration\debug_out\user_uploads\result_no_gray_btn_001.png")
cv2.imwrite("vision/templates/result/result_ribbon_left.png", img[235:355, 760:895])
```

## Search regions, thresholds, and green-button verification

- `RESULT_SEARCH_REGION_REF = (1250, 780, 1720, 1080)`: anchored bottom-center
  (`vision.tools.auto_army.bottom_center`), `RESULT_MATCH_THRESHOLD = 0.80`.
- `RESULT_RIBBON_SEARCH_REGION_REF = (680, 180, 960, 410)`: anchored `TOP_CENTER`
  (`vision.result_screen.top_center`), `RESULT_RIBBON_MATCH_THRESHOLD = 0.80`.
- `RESULT_GREEN_BTN_REGION_REF = (1080, 882, 1320, 982)`: anchored bottom-center,
  verified via bright-green HSV (`H in [35..65], S >= 110, V >= 130`), pixel coverage
  `>= 0.55` (~0.79 on real result screens vs `<= 0.005` on enemy bases), and wide
  rectangular span (`>= 0.75` width/height of the button interior).

## Availability and fallback

`available` is `True` if at least one valid non-flat template (`return_home_icon.png`
or `result_ribbon_left.png`) is present. If both templates are missing or flat,
detection is disabled (`available` is `False`, `is_result_screen` returns `False`)
and construction logs one warning per instance.
