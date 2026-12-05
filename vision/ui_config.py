"""Constants and reference regions for language-independent UI screen detection.

All reference coordinates use `core.contracts.REFERENCE_SIZE` (2400x1080) and
are mapped through `ScreenProfile` anchored to the nearest UI corner so aspect
ratios (20:9, 16:9) and resolutions scale without stretching UI buttons.
"""

from __future__ import annotations

from pathlib import Path

from core.contracts import Corner

PACKAGE_DIR = Path(__file__).resolve().parent
UI_TEMPLATE_DIR = PACKAGE_DIR / "templates" / "ui"

HOME_ATTACK_ICON_TEMPLATE = "home_attack_icon.png"
ATTACK_MENU_ICON_TEMPLATE = "attack_menu_icon.png"
ARMY_CONFIRM_ICON_TEMPLATE = "army_confirm_icon.png"

# Offset in 2400x1080 reference pixels from the detected right-hand gray icon
# center ~(1482, 932) to the green Return-Home ("Ke Beranda") button center
# ~(1201, 932) on the battle-result dialog.
RESULT_RETURN_HOME_OFFSET_REF: tuple[int, int] = (-281, 0)

# Home Village bottom-left yellow Attack ("Tempur") sword button, anchored to
# Corner.BOTTOM_LEFT. Template is the text-free sword icon inside the button.
HOME_CORNER = Corner.BOTTOM_LEFT
HOME_SEARCH_REGION_REF: tuple[int, int, int, int] = (60, 810, 420, 1075)
HOME_ACTION_OFFSET_REF: tuple[int, int] = (-5, 21)
HOME_MATCH_THRESHOLD: float = 0.80

# Multiplayer Attack modal ("Multipemain"), anchored to Corner.TOP_LEFT.
# Template is the text-free central Barbarian/Archer character artwork on the
# LEFT normal-battle card ("Pertempuran") at 2400x1080 reference scale, immune
# to the Battle Log/Revenge button turning orange with a red "!" badge. Action
# target is the orange Find-a-Match ("Cari Lawan Tanding") button at the bottom
# of that LEFT card (never the right-hand Ranked Mode card).
ATTACK_MENU_CORNER = Corner.TOP_LEFT
ATTACK_MENU_SEARCH_REGION_REF: tuple[int, int, int, int] = (220, 318, 578, 618)
ATTACK_MENU_ACTION_OFFSET_REF: tuple[int, int] = (-12, 334)
ATTACK_MENU_MATCH_THRESHOLD: float = 0.80

# Army confirmation modal ("Tentaraku") bottom-right green Attack button,
# anchored to Corner.BOTTOM_RIGHT. Template is the text-free crossed-swords
# icon on the green background inside the left side of that button; action
# offset maps the icon center to the geometric center of the green button.
ARMY_CONFIRM_CORNER = Corner.BOTTOM_RIGHT
ARMY_CONFIRM_SEARCH_REGION_REF: tuple[int, int, int, int] = (1680, 880, 2240, 1070)
ARMY_CONFIRM_ACTION_OFFSET_REF: tuple[int, int] = (137, 0)
ARMY_CONFIRM_MATCH_THRESHOLD: float = 0.80
