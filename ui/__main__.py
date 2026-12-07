"""Launcher: `python -m ui [--port 8765] [--no-browser]`.

The server is hard-locked to the loopback interface (127.0.0.1); there is no
option to bind it to the LAN because the API can start a live bot on the phone.
"""

from __future__ import annotations

import argparse
import logging
import socket
import sys
import threading
import webbrowser
from pathlib import Path

HOST = "127.0.0.1"  # hard lock: never bind non-loopback
DEFAULT_PORT = 8765

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(prog="python -m ui", description="cocbot local web command center")
    parser.add_argument("--port", type=int, default=DEFAULT_PORT, help=f"port (default {DEFAULT_PORT})")
    parser.add_argument("--no-browser", action="store_true", help="jangan buka browser otomatis")
    parser.add_argument("--log-level", default="info", choices=("critical", "error", "warning", "info", "debug"))
    args = parser.parse_args(argv)
    if not (1 <= args.port <= 65535):
        parser.error("--port harus 1..65535")
    return args


def port_available(port: int, host: str = HOST) -> bool:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        try:
            sock.bind((host, port))
        except OSError:
            return False
    return True


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=args.log_level.upper(), format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    if not port_available(args.port):
        print(f"Port {args.port} di {HOST} sudah dipakai. Pakai --port lain.", file=sys.stderr)
        return 2

    import uvicorn

    from ui.server import create_app

    app = create_app(repo_root=REPO_ROOT)
    url = f"http://{HOST}:{args.port}/"
    print(f"cocbot Command Center: {url}  (Ctrl+C untuk berhenti)")
    if not args.no_browser:
        threading.Timer(1.2, lambda: webbrowser.open(url)).start()
    uvicorn.run(app, host=HOST, port=args.port, log_level=args.log_level, ws_ping_interval=20.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
