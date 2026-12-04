# UI navigation icon templates (`vision/templates/ui/`)

Text-free, language-independent UI icon templates normalized to the `2400x1080`
reference scale (`core.contracts.REFERENCE_SIZE`). Neither template contains
any text, digits, or personal village/account information.

## Templates

| File | State | Source size | Source crop (`img[y0:y1, x0:x1]`) | Normalization | Final size (`WxH`) | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| `home_attack_icon.png` | `home` | `2400x1080` (PNG) | `img[876:986, 158:288]` | `1.0x` (native reference) | `130x110` | `6a0f0094d932a9c763f516156ffac21aa5e868bc3df91e085b8606fecbf709fc` |
| `attack_menu_icon.png` | `attack_menu` | `1600x720` (JPEG) | `img[125:181, 134:208]` | `1.5x` (`cv2.INTER_CUBIC`) | `111x84` | `285042319ef51e02f34d9ed00c6f96cbd73b0becd68c6019f6e8e8f8ad9e8a75` |

## Anchoring & action offsets (`vision/ui_config.py`)

- **`home` (`home_attack_icon.png`)**: Pure sword artwork inside the bottom-left yellow Attack button, cropped strictly above the button label row. Search region `(60, 810, 420, 1075)` is anchored to `Corner.BOTTOM_LEFT`; `HOME_ACTION_OFFSET_REF = (-5, 21)` maps the matched icon center to the yellow button center.
- **`attack_menu` (`attack_menu_icon.png`)**: Pure scroll-and-sword icon inside the tan badge at the top of the left normal-battle card in the Multiplayer Attack modal. Search region `(90, 110, 440, 360)` is anchored to `Corner.TOP_LEFT`; `ATTACK_MENU_ACTION_OFFSET_REF = (131, 572)` maps the matched icon center to the orange Find-a-Match button center on that **left** card (never the right Ranked Mode card).
- **`result`**: Delegated to `ResultScreenDetector` (`vision/templates/result/return_home_icon.png`, anchored bottom-center); `RESULT_RETURN_HOME_OFFSET_REF = (-281, 0)` maps the right-hand gray icon center to the green Return-Home button center.
