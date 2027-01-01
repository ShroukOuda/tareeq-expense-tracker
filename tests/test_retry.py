"""The retry wrapper: temporary failures are retried, real ones are not."""

from __future__ import annotations

import httpx
import pytest

import llm
from conftest import FakePost, FakeResponse, completion

URL = "https://example.invalid/chat/completions"
PAYLOAD = {"model": "test", "messages": []}
HEADERS = {"Authorization": "Bearer test"}


def run(post, **kwargs):
    return llm.post_with_retries(
        url=URL,
        headers=HEADERS,
        payload=PAYLOAD,
        base_delay=0.5,
        sleep=kwargs.pop("sleep", lambda seconds: None),
        http_post=post,
        **kwargs,
    )


def test_retries_timeouts_then_succeeds():
    sleeps = []
    post = FakePost(
        [
            httpx.ConnectTimeout("first"),
            httpx.ReadTimeout("second"),
            completion("ok"),
        ]
    )
    response = run(post, max_attempts=4, sleep=sleeps.append)

    assert response.status_code == 200
    assert len(post.calls) == 3
    # exponential backoff: 0.5 then 1.0
    assert sleeps == [0.5, 1.0]


def test_gives_up_after_max_attempts_with_a_clear_message():
    post = FakePost([FakeResponse(500, text="boom")] * 3)
    with pytest.raises(llm.LLMError) as caught:
        run(post, max_attempts=3)

    assert len(post.calls) == 3
    assert caught.value.user_message == llm.MSG_SERVER
    assert "nothing was saved" in caught.value.user_message.lower()


def test_does_not_retry_a_bad_request():
    post = FakePost([FakeResponse(400, text="bad model")])
    with pytest.raises(llm.LLMError) as caught:
        run(post, max_attempts=4)

    assert len(post.calls) == 1  # no retries for a request that will not change
    assert caught.value.status_code == 400
    assert caught.value.user_message == llm.MSG_BAD_REQUEST


def test_rejected_key_is_reported_as_a_key_problem():
    post = FakePost([FakeResponse(401, text="invalid key")])
    with pytest.raises(llm.LLMError) as caught:
        run(post, max_attempts=3)

    assert len(post.calls) == 1
    assert caught.value.user_message == llm.MSG_AUTH


def test_rate_limit_honours_retry_after():
    sleeps = []
    post = FakePost(
        [
            FakeResponse(429, text="slow down", headers={"retry-after": "3"}),
            completion("ok"),
        ]
    )
    run(post, max_attempts=3, sleep=sleeps.append)

    assert len(post.calls) == 2
    assert sleeps[0] >= 3.0


def test_network_failure_message():
    post = FakePost([httpx.ConnectError("dns")] * 2)
    with pytest.raises(llm.LLMError) as caught:
        run(post, max_attempts=2)

    assert caught.value.user_message == llm.MSG_NETWORK


def test_timeout_message():
    post = FakePost([httpx.ReadTimeout("slow")] * 2)
    with pytest.raises(llm.LLMError) as caught:
        run(post, max_attempts=2)

    assert caught.value.user_message == llm.MSG_TIMEOUT
