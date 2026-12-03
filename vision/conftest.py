"""Vision tests may not contact a real provider, even with .env configured."""

import pytest


@pytest.fixture(autouse=True)
def forbid_real_api(monkeypatch):
    def blocked(*args, **kwargs):
        raise AssertionError("A test attempted a real HTTP request; inject a fake LLM.")
    monkeypatch.setattr("urllib.request.urlopen", blocked)
