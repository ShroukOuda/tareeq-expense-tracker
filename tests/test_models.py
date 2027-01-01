"""Schema parsing and the amount rule."""

from __future__ import annotations

import pytest

from models import (
    Expense,
    ModelReply,
    ModelReplyError,
    enforce_amount_rule,
    normalise_category,
    normalise_currency,
    parse_amount,
    parse_date,
    parse_reply,
)


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("120", 120.0),
        ("١٢٠", 120.0),           # Arabic-Indic digits
        ("1,200", 1200.0),        # thousands separator
        ("120,50", 120.5),        # decimal comma
        ("120 جنيه", 120.0),
        (45.5, 45.5),
        ("", None),
        (None, None),
        ("120-150", None),        # two numbers: ambiguous, so no amount
        ("120 أو 150", None),
        ("مش فاكر", None),
    ],
)
def test_parse_amount(raw, expected):
    assert parse_amount(raw) == expected


def test_category_and_currency_normalisation():
    assert normalise_category("Gas") == "fuel"
    assert normalise_category("قطع غيار") == "spare_parts"
    assert normalise_category("something odd") == "other"
    assert normalise_currency("ج.م") == "EGP"
    assert normalise_currency("egp") == "EGP"
    assert normalise_currency("pounds") is None


def test_parse_date_keeps_only_real_dates():
    assert parse_date("2026-01-01") == "2026-01-01"
    assert parse_date("31/12/2026") == "2026-12-31"
    assert parse_date("امبارح") is None
    assert parse_date(None) is None


def test_expense_accepts_loose_model_output():
    expense = Expense.model_validate(
        {"amount": "١٢٠", "category": "Gas", "description": "بنزين", "date": "31/12/2026"}
    )
    assert expense.amount == 120.0
    assert expense.category == "fuel"
    assert expense.expense_date == "2026-12-31"


def test_parse_reply_handles_a_code_fence():
    reply = parse_reply('```json\n{"status": "ok", "expenses": [{"amount": 10}]}\n```')
    assert reply.status == "ok"
    assert reply.expenses[0].amount == 10.0


def test_parse_reply_handles_a_bare_list():
    reply = parse_reply('[{"amount": 10}, {"amount": 20, "category": "meals"}]')
    assert len(reply.expenses) == 2


def test_parse_reply_rejects_garbage():
    with pytest.raises(ModelReplyError):
        parse_reply("I think this is 120 pounds")
    with pytest.raises(ModelReplyError):
        parse_reply("")


def test_amount_rule_asks_when_the_amount_is_missing():
    reply = ModelReply.model_validate(
        {"status": "ok", "expenses": [{"amount": None, "category": "fuel", "description": "بنزين"}]}
    )
    safe = enforce_amount_rule(reply)

    assert safe.status == "needs_clarification"
    assert safe.expenses == []          # nothing is offered for saving
    assert "بنزين" in safe.question     # the question names the expense
    assert safe.question.strip()


def test_amount_rule_asks_when_one_of_three_is_missing():
    reply = parse_reply(
        '{"status":"ok","expenses":[{"amount":40,"description":"باركنج"},'
        '{"amount":null,"description":"قطع غيار"},{"amount":60,"description":"أكل"}]}'
    )
    safe = enforce_amount_rule(reply)

    assert safe.status == "needs_clarification"
    assert safe.expenses == []


def test_amount_rule_asks_when_the_model_asked_something():
    reply = parse_reply('{"status":"ok","expenses":[],"question":"كم كان المبلغ؟"}')
    safe = enforce_amount_rule(reply)
    assert safe.status == "needs_clarification"
    assert safe.question == "كم كان المبلغ؟"


def test_amount_rule_asks_when_nothing_was_found():
    safe = enforce_amount_rule(parse_reply('{"status":"ok","expenses":[]}'))
    assert safe.status == "needs_clarification"
    assert safe.question.strip()


def test_amount_rule_rejects_zero_and_absurd_amounts():
    zero = enforce_amount_rule(parse_reply('{"status":"ok","expenses":[{"amount":0}]}'))
    assert zero.status == "needs_clarification"

    huge = enforce_amount_rule(parse_reply('{"status":"ok","expenses":[{"amount":900000}]}'))
    assert huge.status == "needs_clarification"


def test_amount_rule_passes_good_expenses_through():
    reply = parse_reply(
        '{"status":"ok","expenses":[{"amount":120,"description":"بنزين","category":"fuel"},'
        '{"amount":40,"description":"باركنج","category":"parking"}]}'
    )
    safe = enforce_amount_rule(reply)

    assert safe.status == "ok"
    assert len(safe.expenses) == 2
    assert all(expense.currency == "EGP" for expense in safe.expenses)  # default only
