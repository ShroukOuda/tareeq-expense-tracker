"""The expense record and the shape of the model's reply.

Two things live here:

* :class:`Expense` - one expense, with the fields that may be missing marked
  optional. Missing is represented by ``None``, never by a made-up value.
* :func:`enforce_amount_rule` - the deterministic guard behind the finance
  manager's rule "if you are not sure about an amount, ask, never guess".
  It runs on every model reply before anything is saved, so the rule does not
  depend on the model behaving.
"""

from __future__ import annotations

import json
import re
from datetime import date, datetime
from typing import Any, Optional

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from config import DEFAULT_CURRENCY

# --------------------------------------------------------------------------
# Vocabulary
# --------------------------------------------------------------------------

CATEGORIES = ("fuel", "parking", "spare_parts", "meals", "tolls", "other")

CATEGORY_LABELS = {
    "fuel": ("بنزين", "Fuel"),
    "parking": ("انتظار", "Parking"),
    "spare_parts": ("قطع غيار", "Spare parts"),
    "meals": ("أكل", "Meals"),
    "tolls": ("طرق وكباري", "Tolls"),
    "other": ("أخرى", "Other"),
}

# A single expense above this is not impossible, but finance should confirm it
# before it is reimbursed. Change the number here if the company disagrees.
MAX_PLAUSIBLE_AMOUNT = 100_000.0

DEFAULT_QUESTION = (
    "محتاج أعرف المبلغ بالظبط عشان أسجله صح. كم كان المبلغ؟\n"
    "I need the exact amount before I can record this. How much was it?"
)

CATEGORY_ALIASES = {
    "gas": "fuel",
    "gasoline": "fuel",
    "petrol": "fuel",
    "diesel": "fuel",
    "fuel_cost": "fuel",
    "بنزين": "fuel",
    "parking_fee": "parking",
    "park": "parking",
    "انتظار": "parking",
    "spare": "spare_parts",
    "spare_part": "spare_parts",
    "parts": "spare_parts",
    "part": "spare_parts",
    "قطع_غيار": "spare_parts",
    "food": "meals",
    "meal": "meals",
    "أكل": "meals",
    "toll": "tolls",
    "طرق": "tolls",
}

# --------------------------------------------------------------------------
# Small parsing helpers
# --------------------------------------------------------------------------

_ARABIC_DIGITS = str.maketrans(
    "٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789"
)
_NUMBER_RE = re.compile(r"\d+(?:\.\d+)?")
_DATE_FORMATS = ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y", "%Y/%m/%d")


def to_ascii_digits(text: str) -> str:
    """Turn Arabic-Indic digits (١٢٠) into ASCII digits (120)."""
    return text.translate(_ARABIC_DIGITS)


def parse_amount(value: Any) -> Optional[float]:
    """Read an amount out of whatever the model sent.

    Returns ``None`` when the value is absent *or ambiguous* (for example
    "120-150" or "120 or 150", which contain two numbers). Returning ``None``
    is the point: the caller then asks the technician instead of picking one.
    """
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if value is None:
        return None

    text = to_ascii_digits(str(value)).strip()
    if not text:
        return None

    text = text.replace("\u066b", ".").replace("\u066c", ",")
    if "," in text and "." not in text:
        head, _, tail = text.rpartition(",")
        # "120,50" is a decimal comma; "1,200" is a thousands separator.
        text = (head + "." + tail) if len(tail) in (1, 2) else text.replace(",", "")
    text = text.replace(",", "")

    numbers = _NUMBER_RE.findall(text)
    if len(numbers) != 1:
        return None
    try:
        return float(numbers[0])
    except ValueError:
        return None


def parse_date(value: Any) -> Optional[str]:
    """Keep a date only when it was actually stated, normalised to YYYY-MM-DD."""
    if value is None:
        return None
    text = to_ascii_digits(str(value)).strip()
    if not text:
        return None
    for fmt in _DATE_FORMATS:
        try:
            return datetime.strptime(text, fmt).date().isoformat()
        except ValueError:
            continue
    try:
        return date.fromisoformat(text).isoformat()
    except ValueError:
        return None


def normalise_category(value: Any) -> str:
    if value is None:
        return "other"
    text = str(value).strip().lower().replace(" ", "_").replace("-", "_")
    text = CATEGORY_ALIASES.get(text, text)
    return text if text in CATEGORIES else "other"


def normalise_currency(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = to_ascii_digits(str(value)).strip().upper()
    aliases = {
        "ج.م": "EGP",
        "جنيه": "EGP",
        "LE": "EGP",
        "L.E": "EGP",
        "POUND": "EGP",
        "US$": "USD",
        "DOLLAR": "USD",
        "$": "USD",
        "€": "EUR",
        "SAR": "SAR",
        "ر.س": "SAR",
    }
    text = aliases.get(text, text)
    return text if len(text) == 3 and text.isalpha() else None


# --------------------------------------------------------------------------
# Schema
# --------------------------------------------------------------------------


class Expense(BaseModel):
    """One expense reported by a technician.

    ``amount`` is optional in the *schema* because a message can genuinely
    arrive without one. It is never optional in the database: the amount rule
    below decides what happens in that case.
    """

    model_config = ConfigDict(extra="ignore")

    amount: Optional[float] = Field(
        default=None,
        description="Amount as stated. Null when the message does not clearly state one.",
    )
    currency: Optional[str] = Field(
        default=None, description="ISO currency code, e.g. EGP. Null if not stated."
    )
    category: str = Field(default="other", description="One of: " + ", ".join(CATEGORIES))
    description: str = Field(default="", description="Short description of what was paid for.")
    expense_date: Optional[str] = Field(
        default=None, description="YYYY-MM-DD, only when the message states a date."
    )
    technician: Optional[str] = Field(default=None, description="Name of the technician, if stated.")
    vendor: Optional[str] = Field(default=None, description="Shop or garage, if stated.")
    payment_method: Optional[str] = Field(
        default=None, description="cash, card, wallet, etc. if stated."
    )
    notes: Optional[str] = Field(default=None, description="Anything else worth keeping.")

    # --- normalisation (runs before type checking) ---
    @model_validator(mode="before")
    @classmethod
    def _normalise(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        data = dict(data)
        data["amount"] = parse_amount(data.get("amount"))
        data["currency"] = normalise_currency(data.get("currency"))
        data["category"] = normalise_category(data.get("category"))
        data["expense_date"] = parse_date(data.get("expense_date") or data.get("date"))
        description = str(data.get("description") or "").strip()
        if not description:
            description = str(data.get("notes") or "").strip()
        data["description"] = description
        return data


class ModelReply(BaseModel):
    """What the model is asked to return for one chat turn."""

    model_config = ConfigDict(extra="ignore")

    status: str = "ok"
    expenses: list[Expense] = Field(default_factory=list)
    question: Optional[str] = None

    @model_validator(mode="before")
    @classmethod
    def _shape(cls, data: Any) -> Any:
        if isinstance(data, list):
            return {"status": "ok", "expenses": data}
        if not isinstance(data, dict):
            return data
        data = dict(data)
        if "expenses" not in data and "amount" in data:
            # A single bare expense object instead of the wrapper.
            data = {"status": "ok", "expenses": [data]}
        status = str(data.get("status") or "ok").strip().lower()
        data["status"] = status if status in ("ok", "needs_clarification") else "needs_clarification"
        if data.get("expenses") is None:
            data["expenses"] = []
        return data


class ModelReplyError(ValueError):
    """The model's text could not be read as a ModelReply."""


def _strip_code_fence(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        lines = text.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        text = "\n".join(lines).strip()
    return text


def parse_reply(text: str) -> ModelReply:
    """Parse the model's raw text into a :class:`ModelReply`."""
    if not isinstance(text, str) or not text.strip():
        raise ModelReplyError("empty model reply")
    raw = _strip_code_fence(text)
    try:
        data = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ModelReplyError(f"reply is not valid JSON: {exc}") from exc
    try:
        return ModelReply.model_validate(data)
    except ValidationError as exc:
        raise ModelReplyError(f"reply does not match the schema: {exc}") from exc


# --------------------------------------------------------------------------
# The amount rule
# --------------------------------------------------------------------------


def _describe(expense: Expense) -> str:
    label_ar, label_en = CATEGORY_LABELS.get(expense.category, CATEGORY_LABELS["other"])
    detail = (expense.description or "").strip()
    if detail:
        return f"{detail} ({label_ar} / {label_en})"
    return f"{label_ar} / {label_en}"


def enforce_amount_rule(reply: ModelReply) -> ModelReply:
    """Return a reply that is safe to save, or one that asks a question instead.

    Nothing is saved unless every expense carries a clear, positive amount.
    If anything is missing, ambiguous, or implausibly large, the whole turn
    becomes a question: no partial saves, so the technician never ends up with
    half a message recorded and half of it lost.
    """
    if reply.status == "needs_clarification" or (reply.question or "").strip():
        question = (reply.question or "").strip() or DEFAULT_QUESTION
        return ModelReply(status="needs_clarification", expenses=[], question=question)

    if not reply.expenses:
        return ModelReply(
            status="needs_clarification",
            expenses=[],
            question=(
                "مش لاقي أي مصروف في الرسالة دي. اكتب المبلغ ووصف المصروف، أو ابعت صورة الإيصال.\n"
                "I could not find an expense in that message. Please include the amount and what it was for."
            ),
        )

    missing = [e for e in reply.expenses if e.amount is None or e.amount <= 0]
    if missing:
        if len(missing) == 1:
            head = f"مش متأكد من مبلغ: {_describe(missing[0])}.\nI am not sure about the amount for {_describe(missing[0])}."
        else:
            listed = "\n".join(f"- {_describe(e)}" for e in missing)
            head = (
                f"مش متأكد من مبالغ {len(missing)} مصاريف:\n{listed}\n"
                f"I am not sure about the amount for {len(missing)} of these expenses:\n{listed}"
            )
        return ModelReply(
            status="needs_clarification",
            expenses=[],
            question=head + "\n\nاكتب المبلغ بالظبط وأنا أسجله. / Tell me the exact amount and I will record it.",
        )

    too_large = [e for e in reply.expenses if e.amount is not None and e.amount > MAX_PLAUSIBLE_AMOUNT]
    if too_large:
        listed = "\n".join(f"- {_describe(e)}: {e.amount:,.2f}" for e in too_large)
        return ModelReply(
            status="needs_clarification",
            expenses=[],
            question=(
                f"المبلغ ده كبير: \n{listed}\nتأكد من الرقم قبل ما أسجله؟\n"
                f"These amounts look unusually large:\n{listed}\n"
                "Please confirm the number before I record it."
            ),
        )

    for expense in reply.expenses:
        if not expense.currency:
            expense.currency = DEFAULT_CURRENCY
    return reply
