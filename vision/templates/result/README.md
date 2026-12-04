# Result icon template

`return_home_icon.png` is the text-free gray icon button that sits to the right of
the green return-home button on the battle-result screen. The green button only
contains text (its label changes per game language) and is deliberately NOT used.
Matching uses icon pixels and `ScreenProfile.template_scales()`, never OCR or words.

## Provenance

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

## Search region and threshold

`RESULT_SEARCH_REGION_REF` in `vision/config.py` is anchored bottom-center through
ScreenProfile (same composition as the army bar, `vision.tools.auto_army.bottom_center`):
x is measured from the screen center, y from the bottom edge, both times
`profile.scale`, including device insets. `RESULT_MATCH_THRESHOLD` = 0.80.

## Limits

Calibrated on a single real victory JPEG at 1600x720. Not yet verified on a defeat
screen, a lossless 2400x1080 capture, a real 16:9 device, or another game language.
If the template is removed or flat, detection is disabled: `available` is False,
`is_result_screen` returns False, and construction logs one warning per instance.
