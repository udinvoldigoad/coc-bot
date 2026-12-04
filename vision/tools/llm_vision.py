"""Small OpenAI-compatible vision client, used only by offline preparation."""

from __future__ import annotations

import base64
import hashlib
import json
import os
from pathlib import Path
import urllib.error
import urllib.request

import cv2
import numpy as np
from dotenv import load_dotenv
from core.contracts import Corner, ScreenProfile

from vision import config


class VisionModelError(RuntimeError):
    """Sanitized error: never include request headers, keys or provider bodies."""


def parse_json(content: str) -> dict:
    text = content.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    result = json.loads(text)
    if not isinstance(result, dict):
        raise ValueError("Model response must be a JSON object.")
    return result


def write_json(path: Path, data: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


class VisionClient:
    def __init__(self, env_path: Path = config.LLM_ENV_PATH,
                 cache_dir: Path | None = config.LLM_CACHE_DIR):
        load_dotenv(env_path, override=False)
        missing = [name for name in ("LLM_BASE_URL", "LLM_API_KEY", "LLM_MODEL") if not os.getenv(name)]
        if missing:
            raise VisionModelError("Missing environment variables: " + ", ".join(missing))
        self.url = os.environ["LLM_BASE_URL"].rstrip("/")
        if not self.url.endswith("/chat/completions"):
            self.url += "/chat/completions"
        self.key = os.environ["LLM_API_KEY"]
        self.model = os.environ["LLM_MODEL"]
        self.cache_dir = cache_dir

    def read_json(self, image: np.ndarray, prompt: str) -> dict:
        ok, encoded = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("Cannot encode actual fixture crop.")
        signature = hashlib.sha256(encoded.tobytes() + prompt.encode() + self.model.encode() + self.url.encode()).hexdigest()
        cache = self.cache_dir / f"{signature}.json" if self.cache_dir else None
        if cache and cache.exists():
            return json.loads(cache.read_text(encoding="utf-8"))
        payload = dict(model=self.model, temperature=0, max_tokens=config.LLM_MAX_TOKENS,
                       messages=[dict(role="user", content=[
                           dict(type="text", text=prompt),
                           dict(type="image_url", image_url=dict(url="data:image/png;base64," + base64.b64encode(encoded).decode())),
                       ])])
        request = urllib.request.Request(self.url, data=json.dumps(payload).encode(), headers={
            "Authorization": "Bearer " + self.key, "Content-Type": "application/json",
        })
        for attempt in range(config.LLM_RETRIES + 1):
            try:
                with urllib.request.urlopen(request, timeout=config.LLM_TIMEOUT) as response:
                    data = json.load(response)
                message = data["choices"][0]["message"]["content"]
                if isinstance(message, list):
                    message = "".join(part.get("text", "") for part in message)
                result = parse_json(message)
                if cache:
                    write_json(cache, result)
                return result
            except urllib.error.HTTPError as exc:
                if exc.code not in (429, 500, 502, 503, 504) or attempt == config.LLM_RETRIES:
                    raise VisionModelError(f"9Router HTTP {exc.code}; image request unsuccessful.") from None
            except (OSError, KeyError, ValueError, TypeError) as exc:
                if attempt == config.LLM_RETRIES:
                    raise VisionModelError("9Router returned no valid JSON image response (" + type(exc).__name__ + ").") from None
        raise VisionModelError("9Router image request failed.")


def verify_vision(client: VisionClient, image: np.ndarray) -> dict:
    """Challenge with actual base_001 loot: a text-only answer cannot pass."""
    profile = ScreenProfile((image.shape[1], image.shape[0]))
    x, y = profile.to_screen((185, 130), Corner.TOP_LEFT)
    right, bottom = profile.to_screen((450, 300), Corner.TOP_LEFT)
    crop = image[y:bottom, x:right]
    result = client.read_json(crop, 'Read the three numeric resource values, top to bottom. Return ONLY JSON '
                              'with gold, elixir, dark_elixir as digit strings without separators. '
                              'If images cannot be viewed return {"vision_supported":false}. Do not guess.')
    expected = {"gold": "180829", "elixir": "166699", "dark_elixir": "2493"}
    if any(str(result.get(key, "")) != value for key, value in expected.items()):
        raise VisionModelError("Input gambar tidak terverifikasi: model tidak membaca challenge fixture dengan benar.")
    return {"vision_verified": True, "read_values": expected}
