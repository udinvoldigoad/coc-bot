ADB_TIMEOUT_S = 15.0
ADB_SCREENSHOT_RETRIES = 2
ADB_RETRY_DELAY_S = 0.5

PAN_DURATION_MS = 900

SCREENCAP_RAW_ARGS = ("exec-out", "screencap")
SCREENCAP_PNG_ARGS = ("exec-out", "screencap", "-p")
SCREENCAP_HEADER_SIZES = (12, 16)
SCREENCAP_RGBA_8888 = 1

# Zoom out (2-finger pinch-in via uiautomator2). Fractions of screen width/height.
# Finger 1 starts at (x, y) * size, finger 2 at the mirrored point (1-x, 1-y) * size;
# both move towards the END margin, so the finger distance shrinks (pinch-in = zoom out).
ZOOM_OUT_START_MARGIN = (0.18, 0.22)
ZOOM_OUT_END_MARGIN = (0.42, 0.44)
ZOOM_OUT_STEPS = 20
ZOOM_OUT_REPEATS = 2
ZOOM_OUT_SETTLE_S = 0.4
# Jeda singkat sebelum pipeline mencoba zoom_out() lagi setelah gesture gagal sementara
# (RuntimeError biasa, mis. sesi uiautomator2 basi). uiautomator2 tidak tersedia
# (NotImplementedError / ZoomOutUnavailableError) = fail-fast tanpa jeda/ulang.
ZOOM_OUT_RETRY_SETTLE_S = 0.3
# Safe vertical band for pinch points: below the top HUD, above the troop bar.
ZOOM_OUT_SAFE_Y = (0.18, 0.78)
