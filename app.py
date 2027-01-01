"""Tareeq Field Services - technician expense tracker (Sprint 1, Week 1).

The technician writes a message (and may attach receipt photos). The model
turns it into structured expenses, the app saves them in SQLite, and a second
tab lists everything that was saved.

Run it with:  streamlit run app.py
"""

from __future__ import annotations

import base64
import csv
import inspect
import io
from datetime import datetime, timezone

import streamlit as st

import config
import llm
from models import CATEGORY_LABELS, MAX_PLAUSIBLE_AMOUNT, enforce_amount_rule
from storage import ExpenseStore

IMAGE_TYPES = ["png", "jpg", "jpeg", "webp", "heic", "heif"]
CHAT_PLACEHOLDER = "اكتب المصروف… مثال: دفعت 120 جنيه بنزين  /  Type an expense…"
INTRO = """
### أهلاً
اكتب المصروف زي ما هو، بالعربي أو بالإنجليزي، وتقدر ترفق صورة الإيصال.
لو المبلغ مش واضح، هسألك عليه قبل ما أسجله.

Write the expense the way you would in a normal message, in Arabic or English,
and attach a photo of the receipt if you have one. If the amount is not clear,
I will ask you for it before recording anything.

**أمثلة / Examples**
- `دفعت 120 جنيه بنزين النهاردة`
- `باركنج 40، قطع غيار 850، وأكل 60` (three expenses in one message)
- a photo of a receipt with no text at all
"""

st.set_page_config(page_title="Tareeq · Expense Tracker", page_icon="🧾", layout="wide")


# ---------------------------------------------------------------------------
# Setup
# ---------------------------------------------------------------------------


@st.cache_resource(show_spinner=False)
def get_store(db_path: str) -> ExpenseStore:
    store = ExpenseStore(db_path)
    store.init_db()
    return store


def prepare_image(uploaded) -> dict:
    """Read an uploaded photo into base64, shrinking it if it is large.

    Gemini takes images inline as data URLs. Very large photos are scaled down
    first so the request stays small; if Pillow cannot read the file we send
    the original bytes and let the model decide.
    """
    data = uploaded.getvalue()
    mime = (getattr(uploaded, "type", "") or "image/jpeg").lower()
    name = getattr(uploaded, "name", "receipt")

    try:
        from PIL import Image

        image = Image.open(io.BytesIO(data))
        image.load()
        if len(data) > config.MAX_IMAGE_BYTES or max(image.size) > config.MAX_IMAGE_SIDE:
            image.thumbnail((config.MAX_IMAGE_SIDE, config.MAX_IMAGE_SIDE))
            buffer = io.BytesIO()
            image.convert("RGB").save(buffer, format="JPEG", quality=85)
            data = buffer.getvalue()
            mime = "image/jpeg"
    except Exception:
        pass  # keep the original bytes

    return {"name": name, "mime": mime, "b64": base64.b64encode(data).decode("ascii")}


def history_to_messages(turns: list[dict]) -> list[dict]:
    """Turn the visible chat into OpenAI-style messages for the model.

    Sending the history is what makes a follow-up answer work: after the app
    asks "how much?", the technician's "120" arrives in a conversation that
    already contains the question.
    """
    messages: list[dict] = []
    for turn in turns:
        if turn["role"] == "user":
            parts: list[dict] = []
            if turn["text"].strip():
                parts.append({"type": "text", "text": turn["text"]})
            for image in turn["images"]:
                parts.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": f"data:{image['mime']};base64,{image['b64']}"},
                    }
                )
            if not parts:
                continue
            if len(parts) == 1 and parts[0]["type"] == "text":
                messages.append({"role": "user", "content": turn["text"]})
            else:
                messages.append({"role": "user", "content": parts})
        else:
            text = turn.get("api_text") or ""
            if text.strip():
                messages.append({"role": "assistant", "content": text})
    return messages


# ---------------------------------------------------------------------------
# One turn of work
# ---------------------------------------------------------------------------


def process_turn(store: ExpenseStore, turns: list[dict]) -> dict:
    """Call the model, apply the amount rule, and save only if it is safe."""
    messages = history_to_messages(turns)
    try:
        reply = llm.extract_expenses(messages)
    except llm.LLMError as error:
        return {
            "role": "assistant",
            "kind": "error",
            "text": error.user_message,
            "detail": str(error),
            "api_text": "",
        }

    safe = enforce_amount_rule(reply)
    if safe.status == "needs_clarification":
        question = safe.question or "كم كان المبلغ؟ / How much was it?"
        return {"role": "assistant", "kind": "question", "text": question, "api_text": question}

    last_user = next((t for t in reversed(turns) if t["role"] == "user"), None)
    source = last_user["text"] if last_user else ""
    images = len(last_user["images"]) if last_user else 0

    stamp = datetime.now(timezone.utc).isoformat(timespec="seconds")
    try:
        store.add_many(
            safe.expenses, source_message=source, image_count=images, recorded_at=stamp
        )
    except Exception as error:  # storage failure: say it, do not pretend
        return {
            "role": "assistant",
            "kind": "error",
            "text": (
                "قرأت المصروف لكن مش قادر أحفظه في قاعدة البيانات. مفيش أي مصروف اتسجل.\n"
                f"Read the expense but could not save it. Nothing was saved. ({error})"
            ),
            "detail": str(error),
            "api_text": "",
        }

    count = len(safe.expenses)
    rows = [dict(expense.model_dump(), recorded_at=stamp) for expense in safe.expenses]
    return {
        "role": "assistant",
        "kind": "saved",
        "text": f"تم حفظ {count} مصروف.  Saved {count} expense(s).",
        "rows": rows,
        "api_text": "Saved: " + "; ".join(
            f"{row['amount']} {row['currency']} {row['category']} {row['description']}".strip()
            for row in rows
        ),
    }


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------


def display_rows(rows: list[dict]) -> list[dict]:
    out = []
    for row in rows:
        label_ar, label_en = CATEGORY_LABELS.get(row.get("category") or "other", CATEGORY_LABELS["other"])
        out.append(
            {
                "Amount": row.get("amount"),
                "Currency": row.get("currency"),
                "Category": f"{label_ar} / {label_en}",
                "Description": row.get("description") or "",
                "Date": row.get("expense_date") or "-",
                "Vendor": row.get("vendor") or "-",
                "Recorded": (row.get("recorded_at") or "")[:16].replace("T", " "),
            }
        )
    return out


def render_turn(turn: dict) -> None:
    if turn["role"] == "user":
        with st.chat_message("user"):
            if turn["text"].strip():
                st.markdown(turn["text"])
            images = turn.get("images") or []
            if images:
                columns = st.columns(min(len(images), 4))
                for column, image in zip(columns, images):
                    with column:
                        st.image(
                            base64.b64decode(image["b64"]),
                            caption=image["name"],
                            width=150,
                        )
        return

    with st.chat_message("assistant"):
        kind = turn.get("kind")
        if kind == "error":
            st.error(turn["text"])
            if turn.get("detail"):
                st.caption(f"technical detail: {turn['detail'][:300]}")
        elif kind == "question":
            st.markdown(turn["text"])
        else:
            st.markdown(turn["text"])
            if turn.get("rows"):
                st.dataframe(display_rows(turn["rows"]), hide_index=True)


def render_chat(store: ExpenseStore, key_ok: bool) -> None:
    turns = st.session_state.turns
    if not turns:
        st.markdown(INTRO)
    for turn in turns:
        render_turn(turn)

    if not key_ok:
        st.error(llm.MSG_NO_KEY)

    submitted = chat_input(disabled=not key_ok)
    if submitted is None:
        return
    text, files = submitted
    if not text.strip() and not files:
        return

    images = [prepare_image(file) for file in files]
    st.session_state.turns.append({"role": "user", "text": text.strip(), "images": images})

    with st.chat_message("assistant"):
        with st.spinner("بقرأ الرسالة… / Reading the message…"):
            turn = process_turn(store, st.session_state.turns)
    st.session_state.turns.append(turn)
    st.rerun()


def chat_input(disabled: bool):
    """Chat box with image attachments.

    Streamlit can attach files straight to the chat box from 1.46 onwards; on
    older versions an uploader above the box does the same job.
    """
    supports_files = "accept_file" in inspect.signature(st.chat_input).parameters
    if supports_files:
        value = st.chat_input(
            CHAT_PLACEHOLDER,
            accept_file="multiple",
            file_type=IMAGE_TYPES,
            disabled=disabled,
        )
        if not value:
            return None
        return (value.text or ""), list(value.files or [])

    files = st.file_uploader(
        "صور الإيصالات / Receipt images",
        type=IMAGE_TYPES,
        accept_multiple_files=True,
        disabled=disabled,
    )
    text = st.chat_input(CHAT_PLACEHOLDER, disabled=disabled)
    if not text:
        return None
    return text, list(files or [])


def render_saved(store: ExpenseStore) -> None:
    rows = store.all()
    if not rows:
        st.info(
            "لسه مفيش مصاريف محفوظة. ابدأ من تاب المحادثة.\n"
            "Nothing saved yet. Start in the Chat tab."
        )
        return

    totals = store.totals_by_currency()
    columns = st.columns(min(len(totals), 4) or 1)
    for column, total in zip(columns, totals):
        column.metric(
            f"Total {total['currency']} · {total['count']} expense(s)",
            f"{total['total']:,.2f}",
        )

    st.dataframe(display_rows(rows), hide_index=True)

    buffer = io.StringIO()
    writer = csv.DictWriter(buffer, fieldnames=list(display_rows(rows)[0].keys()))
    writer.writeheader()
    writer.writerows(display_rows(rows))
    st.download_button(
        "تنزيل CSV / Download CSV",
        data=buffer.getvalue().encode("utf-8-sig"),
        file_name="tareeq_expenses.csv",
        mime="text/csv",
    )


# ---------------------------------------------------------------------------
# Page
# ---------------------------------------------------------------------------


def main() -> None:
    st.session_state.setdefault("turns", [])
    store = get_store(str(config.DB_PATH))
    key_ok = bool(config.api_key())

    with st.sidebar:
        st.title("Tareeq")
        st.caption("متابعة مصاريف الفنيين · Technician expense tracker")
        if key_ok:
            st.success("API key loaded from the environment")
        else:
            st.error("API key missing")
        st.caption(f"Model: `{config.MODEL}`")
        st.caption(f"Database: `{config.DB_PATH}`")
        st.metric("Saved / محفوظ", store.count())
        if st.button("مسح المحادثة / Clear chat", use_container_width=True):
            st.session_state.turns = []
            st.rerun()
        with st.expander("إزاي بتأكد من المبلغ؟ / How amounts are checked"):
            st.write(
                "The model is asked never to guess an amount, and the app checks the "
                "reply again before saving. If any amount is missing, unclear or larger "
                f"than {MAX_PLAUSIBLE_AMOUNT:,.0f}, the whole turn becomes a question and "
                "nothing is saved. The database also refuses a row without an amount."
            )

    chat_tab, saved_tab = st.tabs(["المحادثة · Chat", "المصاريف المحفوظة · Saved expenses"])
    with chat_tab:
        render_chat(store, key_ok)
    with saved_tab:
        render_saved(store)


if __name__ == "__main__":
    main()
