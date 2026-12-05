# UI navigation icon templates (`vision/templates/ui/`)

Text-free, language-independent UI icon templates normalized to the `2400x1080`
reference scale (`core.contracts.REFERENCE_SIZE`). None of the templates contain
any text, digits, or personal village/account information.

## Templates

| File | State | Source size | Source crop (`img[y0:y1, x0:x1]`) | Normalization | Final size (`WxH`) | SHA-256 |
| --- | --- | --- | --- | --- | --- | --- |
| `home_attack_icon.png` | `home` | `2400x1080` (PNG) | `img[876:986, 158:288]` | `1.0x` (native reference) | `130x110` | `6a0f0094d932a9c763f516156ffac21aa5e868bc3df91e085b8606fecbf709fc` |
| `attack_menu_icon.png` | `attack_menu` | `2400x1080` (PNG) | `img[408:528, 330:468]` | `1.0x` (native reference) | `138x120` | `2b65f36a1e579970129f1c133dcacb48ef29a0a42856759e6691f29114373801` |
| `army_confirm_icon.png` | `army_confirm` | `2400x1080` (PNG) | `img[940:1012, 1778:1862]` | `1.0x` (native reference) | `84x72` | `48e2de96b78cc1545258fb365d5dffcd167c25dd5fe8eee358a9e5e2c71ca5fb` |

## Anchoring & action offsets (`vision/ui_config.py`)

- **`home` (`home_attack_icon.png`)**: Pure sword artwork inside the bottom-left yellow Attack button, cropped strictly above the button label row. Search region `(60, 810, 420, 1075)` is anchored to `Corner.BOTTOM_LEFT`; `HOME_ACTION_OFFSET_REF = (-5, 21)` maps the matched icon center to the yellow button center.
- **`attack_menu` (`attack_menu_icon.png`)**: Pure central Barbarian/Archer character artwork on the left normal-battle card in the Multiplayer Attack modal (strictly below the Battle Log/Revenge button and above the card label, immune to the orange Revenge state / red `!` badge and screen dimming). Search region `(220, 318, 578, 618)` is anchored to `Corner.TOP_LEFT`; `ATTACK_MENU_ACTION_OFFSET_REF = (-12, 334)` maps the matched artwork center to the orange Find-a-Match button center on that **left** card (never the right Ranked Mode card).
- **`army_confirm` (`army_confirm_icon.png`)**: Pure crossed-swords artwork on the green background inside the bottom-right Attack confirmation button of the Army ("Tentaraku") modal, cropped strictly to the left of the button label. Search region `(1680, 880, 2240, 1070)` is anchored to `Corner.BOTTOM_RIGHT`; `ARMY_CONFIRM_ACTION_OFFSET_REF = (137, 0)` maps the matched icon center to the green button center.
- **`result`**: Delegated to `ResultScreenDetector` (`vision/templates/result/return_home_icon.png`, anchored bottom-center); `RESULT_RETURN_HOME_OFFSET_REF = (-281, 0)` maps the right-hand gray icon center to the green Return-Home button center.
