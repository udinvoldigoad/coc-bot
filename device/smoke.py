from pathlib import Path

import cv2

from . import ADBDevice


def main() -> None:
    device = ADBDevice()
    width, height = device.screen_size()
    print(f"screen_size: {width}x{height}")

    screenshot = device.screenshot()
    output = Path("debug_out") / "smoke.png"
    output.parent.mkdir(parents=True, exist_ok=True)
    if not cv2.imwrite(str(output), screenshot):
        raise OSError(f"Could not save screenshot to {output}")
    print(f"Screenshot saved: {output}")


if __name__ == "__main__":
    main()
