"""Backend services for the local web command center (`python -m ui`).

- `config_store`: whitelisted, atomic `.env` read/write with absolute API-key masking.
- `history`: read-only scanner for `debug_out/` cycle JSON + safe path validation.
- `preflight`: read-only ADB / LLM / calibration diagnostics and screenshot mirror.
- `runner` (T65): `BotRunner` subprocess manager for `main.py`.
"""
