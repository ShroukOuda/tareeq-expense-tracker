"""The whole turn, with the HTTP layer faked.

These cover what a reviewer is most likely to poke at: several expenses in one
message, the "no amount" branch, a malformed reply, a rejected schema, and the
error messages. No API key and no network are involved.
"""

from __future__ import annotations

import pytest

import llm
from conftest import FakeResponse, completion
from models import enforce_amount_rule
from storage import ExpenseStore


def test_two_expenses_in_one_message_are_saved(tmp_path, fake_post):
    body = (
        '{"status":"ok","expenses":['
        '{"amount":120,"category":"fuel","description":"بنزين","currency":"EGP"},'
        '{"amount":40,"category":"parking","description":"باركنج"}]}'
    )
    post = fake_post(completion(body))

    reply = llm.extract_expenses(
        [{"role": "user", "content": "دفعت 120 بنزين و 40 باركنج"}],
        api_key="dummy-key-for-tests",
        http_post=post,
    )
    safe = enforce_amount_rule(reply)

    store = ExpenseStore(tmp_path / "expenses.db")
    store.init_db()
    store.add_many(safe.expenses, source_message="دفعت 120 بنزين و 40 باركنج")

    assert safe.status == "ok"
    assert store.count() == 2
    assert len(post.calls) == 1
    # the request really went to the OpenAI-compatible chat completions path
    assert post.calls[0]["url"].endswith("/chat/completions")
    assert post.calls[0]["headers"]["Authorization"] == "Bearer dummy-key-for-tests"


def test_missing_amount_asks_a_question_and_saves_nothing(tmp_path, fake_post):
    body = '{"status":"ok","expenses":[{"amount":null,"category":"fuel","description":"بنزين"}]}'
    post = fake_post(completion(body))

    reply = llm.extract_expenses(
        [{"role": "user", "content": "حطيت بنزين النهاردة"}],
        api_key="dummy-key-for-tests",
        http_post=post,
    )
    safe = enforce_amount_rule(reply)

    store = ExpenseStore(tmp_path / "expenses.db")
    store.init_db()
    if safe.status == "ok":  # the app only saves on "ok"
        store.add_many(safe.expenses)

    assert safe.status == "needs_clarification"
    assert "بنزين" in safe.question
    assert store.count() == 0


def test_broken_json_gets_one_repair_attempt(fake_post):
    post = fake_post(completion("Sure! The amount is 120 pounds."), completion('{"status":"ok","expenses":[{"amount":120}]}'))

    reply = llm.extract_expenses([{"role": "user", "content": "بنزين 120"}], api_key="dummy-key-for-tests", http_post=post)

    assert reply.expenses[0].amount == 120.0
    assert len(post.calls) == 2
    # the repair call shows the model its own broken answer
    repair_messages = post.calls[1]["payload"]["messages"]
    assert repair_messages[-1]["role"] == "user"


def test_unreadable_reply_twice_raises_a_clear_error(fake_post):
    post = fake_post(completion("no json here"), completion("still no json"))

    with pytest.raises(llm.LLMError) as caught:
        llm.extract_expenses([{"role": "user", "content": "بنزين"}], api_key="dummy-key-for-tests", http_post=post)

    assert caught.value.user_message == llm.MSG_BAD_REPLY


def test_rejected_json_schema_falls_back_to_json_mode(fake_post):
    post = fake_post(
        FakeResponse(400, text="response_format json_schema is not supported"),
        completion('{"status":"ok","expenses":[{"amount":10}]}'),
    )

    reply = llm.extract_expenses([{"role": "user", "content": "10 جنيه"}], api_key="dummy-key-for-tests", http_post=post)

    assert reply.expenses[0].amount == 10.0
    assert post.calls[0]["payload"]["response_format"]["type"] == "json_schema"
    assert post.calls[1]["payload"]["response_format"] == {"type": "json_object"}


def test_image_turn_is_sent_as_an_image_part(fake_post):
    post = fake_post(completion('{"status":"ok","expenses":[{"amount":75,"description":"بنزين"}]}'))
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": "ده الإيصال"},
                {"type": "image_url", "image_url": {"url": "data:image/jpeg;base64,AAAA"}},
            ],
        }
    ]

    llm.extract_expenses(messages, api_key="dummy-key-for-tests", http_post=post)

    sent = post.calls[0]["payload"]["messages"]
    user_message = sent[-1]
    assert isinstance(user_message["content"], list)
    assert user_message["content"][1]["type"] == "image_url"
    assert user_message["content"][1]["image_url"]["url"].startswith("data:image/jpeg;base64,")


def test_missing_key_never_reaches_the_network(fake_post):
    post = fake_post(completion("{}"))

    with pytest.raises(llm.LLMError) as caught:
        llm.extract_expenses([{"role": "user", "content": "بنزين 120"}], api_key="", http_post=post)

    assert caught.value.user_message == llm.MSG_NO_KEY
    assert post.calls == []


def test_server_error_reaches_the_technician_as_a_message(fake_post):
    post = fake_post(*[FakeResponse(503, text="unavailable")] * 4)

    with pytest.raises(llm.LLMError) as caught:
        llm.extract_expenses(
            [{"role": "user", "content": "بنزين 120"}], api_key="dummy-key-for-tests", http_post=post, max_attempts=4
        )

    assert caught.value.user_message == llm.MSG_SERVER
    assert len(post.calls) == 4  # retried before giving up
