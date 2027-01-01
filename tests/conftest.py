"""Shared test helpers. No network, no API key, no real model call."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import httpx
import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


class FakeResponse:
    """Just enough of httpx.Response for the code under test."""

    def __init__(self, status_code: int = 200, body=None, text: str | None = None, headers=None):
        self.status_code = status_code
        self._body = body
        self.text = text if text is not None else json.dumps(body or {})
        self.headers = headers or {}

    def json(self):
        if self._body is None:
            raise ValueError("no json body")
        return self._body


def completion(content: str) -> FakeResponse:
    """A 200 response shaped like an OpenAI chat completion."""
    return FakeResponse(200, {"choices": [{"message": {"role": "assistant", "content": content}}]})


class FakePost:
    """Records every call and replays a scripted list of responses/exceptions."""

    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def __call__(self, url, headers=None, json=None, timeout=None):
        self.calls.append({"url": url, "headers": headers, "payload": json, "timeout": timeout})
        if not self.script:
            raise AssertionError("FakePost ran out of scripted responses")
        item = self.script.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


@pytest.fixture
def fake_post():
    def make(*script):
        return FakePost(script)

    return make
