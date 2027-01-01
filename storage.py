"""SQLite storage for saved expenses.

A single file on disk, so what was saved survives a restart of the app. The
schema keeps the amount as a required, non-null column: the database itself
refuses an expense that has no clear amount, which is the last line of the
"never guess an amount" rule.
"""

from __future__ import annotations

import sqlite3
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

import config
from models import Expense

SCHEMA = """
CREATE TABLE IF NOT EXISTS expenses (
    id             INTEGER PRIMARY KEY AUTOINCREMENT,
    recorded_at    TEXT    NOT NULL,
    amount         REAL    NOT NULL CHECK (amount > 0),
    currency       TEXT    NOT NULL,
    category       TEXT    NOT NULL,
    description    TEXT    NOT NULL DEFAULT '',
    expense_date   TEXT,
    technician     TEXT,
    vendor         TEXT,
    payment_method TEXT,
    notes          TEXT,
    source_message TEXT    NOT NULL DEFAULT '',
    image_count    INTEGER NOT NULL DEFAULT 0
);
CREATE INDEX IF NOT EXISTS idx_expenses_recorded_at ON expenses (recorded_at);
"""

INSERT_SQL = """
INSERT INTO expenses (
    recorded_at, amount, currency, category, description, expense_date,
    technician, vendor, payment_method, notes, source_message, image_count
) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
"""

COLUMNS = (
    "id", "recorded_at", "amount", "currency", "category", "description",
    "expense_date", "technician", "vendor", "payment_method", "notes",
    "source_message", "image_count",
)


class ExpenseStore:
    """Thin wrapper around one SQLite file. One connection per call, so it is
    safe to use from Streamlit's reruns."""

    def __init__(self, path: Optional[Path | str] = None) -> None:
        self.path = Path(path) if path is not None else Path(config.DB_PATH)

    # -- plumbing ---------------------------------------------------------
    def _connect(self) -> sqlite3.Connection:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.path), timeout=10)
        conn.row_factory = sqlite3.Row
        return conn

    def init_db(self) -> None:
        with closing(self._connect()) as conn:
            conn.executescript(SCHEMA)
            conn.commit()

    # -- writes -----------------------------------------------------------
    def add_many(
        self,
        expenses: Iterable[Expense],
        *,
        source_message: str = "",
        image_count: int = 0,
        recorded_at: Optional[str] = None,
    ) -> list[int]:
        """Save expenses in one transaction. Returns the new row ids."""
        rows = list(expenses)
        if not rows:
            return []
        for expense in rows:
            if expense.amount is None or expense.amount <= 0:
                raise ValueError(
                    "refusing to store an expense without a clear, positive amount"
                )
        stamp = recorded_at or datetime.now(timezone.utc).isoformat(timespec="seconds")
        ids: list[int] = []
        with closing(self._connect()) as conn:
            with conn:  # one transaction: all rows or none
                for expense in rows:
                    cursor = conn.execute(
                        INSERT_SQL,
                        (
                            stamp,
                            float(expense.amount),
                            expense.currency or config.DEFAULT_CURRENCY,
                            expense.category,
                            expense.description or "",
                            expense.expense_date,
                            expense.technician,
                            expense.vendor,
                            expense.payment_method,
                            expense.notes,
                            source_message or "",
                            int(image_count),
                        ),
                    )
                    ids.append(int(cursor.lastrowid))
        return ids

    # -- reads ------------------------------------------------------------
    def all(self) -> list[dict]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                f"SELECT {', '.join(COLUMNS)} FROM expenses ORDER BY id DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def totals_by_currency(self) -> list[dict]:
        with closing(self._connect()) as conn:
            rows = conn.execute(
                "SELECT currency, SUM(amount) AS total, COUNT(*) AS count "
                "FROM expenses GROUP BY currency ORDER BY total DESC"
            ).fetchall()
        return [dict(row) for row in rows]

    def count(self) -> int:
        with closing(self._connect()) as conn:
            return int(conn.execute("SELECT COUNT(*) FROM expenses").fetchone()[0])
