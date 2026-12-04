# Result icon template

Detection is disabled until a real template is installed. `available` is False,
`is_result_screen` returns False, and construction logs one warning per instance.
Recreate the detector after adding a template.

1. Add original, landscape battle-result screenshots to `tests/fixtures/results/`.
   Include different game languages when available. Never generate substitute images.
2. From a real screenshot at reference resolution 2400x1080, crop only the icon
   on the return-to-village button. Exclude all text, numbers, and unrelated UI.
   Save the BGR-compatible PNG as `vision/templates/result/return_home_icon.png`.
   If the screenshot has another resolution, normalize the crop to reference UI
   scale using its ScreenProfile calibration before saving it.
3. Confirm the provisional lower-middle search area and threshold in
   `vision/config.py` against these screenshots. The area uses a bottom-left
   Corner anchor; coordinates map through ScreenProfile, including device insets.
4. Run `tests/test_result_screen.py`, including the real positive screenshots and
   negative base screenshots. Check multi-device calibration before live use.

Matching uses icon pixels and ScreenProfile.template_scales(), never OCR or words.
No template or positive fixture is bundled yet; this is an uncalibrated scaffold.
