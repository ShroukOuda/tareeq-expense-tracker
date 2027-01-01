"""Storage: the round trip, totals, and the refusal to save a guessed amount."""

from __future__ import annotations

import pytest

from models import Expense
from storage import ExpenseStore


def make_expense(**overrides):
    data = {"amount": 120.0, "currency": "EGP", "category": "fuel", "description": "بنزين"}
    data.update(overrides)
    return Expense.model_validate(data)


def test_round_trip(tmp_path):
    store = ExpenseStore(tmp_path / "nested" / "expenses.db")
    store.init_db()

    ids = store.add_many(
        [make_expense(), make_expense(amount=40.0, category="parking", description="باركنج")],
        source_message="باركنج 40، بنزين 120",
        image_count=1,
    )

    assert len(ids) == 2
    rows = store.all()
    assert store.count() == 2
    assert rows[0]["amount"] == 40.0        # newest first
    assert rows[1]["description"] == "بنزين"
    assert rows[0]["source_message"] == "باركنج 40، بنزين 120"
    assert rows[0]["image_count"] == 1
    assert rows[0]["recorded_at"]


def test_data_survives_a_restart(tmp_path):
    path = tmp_path / "expenses.db"
    first = ExpenseStore(path)
    first.init_db()
    first.add_many([make_expense()])

    second = ExpenseStore(path)  # a new object, as after restarting the app
    second.init_db()             # init_db must be safe to run again
    assert second.count() == 1
    assert second.all()[0]["amount"] == 120.0


def test_totals_by_currency(tmp_path):
    store = ExpenseStore(tmp_path / "expenses.db")
    store.init_db()
    store.add_many([make_expense(), make_expense(amount=80.0)])
    store.add_many([make_expense(amount=10.0, currency="USD")])

    totals = {row["currency"]: row for row in store.totals_by_currency()}
    assert totals["EGP"]["total"] == 200.0
    assert totals["EGP"]["count"] == 2
    assert totals["USD"]["total"] == 10.0


def test_refuses_to_store_an_expense_without_an_amount(tmp_path):
    store = ExpenseStore(tmp_path / "expenses.db")
    store.init_db()
    guessed = Expense.model_validate({"amount": None, "description": "بنزين"})

    with pytest.raises(ValueError):
        store.add_many([guessed])
    assert store.count() == 0


def test_empty_batch_is_a_no_op(tmp_path):
    store = ExpenseStore(tmp_path / "expenses.db")
    store.init_db()
    assert store.add_many([]) == []
    assert store.count() == 0
