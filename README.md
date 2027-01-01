# Tareeq Field Services: Technician Expense Tracker

Sprint 1, Week 1, individual task.

A small Streamlit app for the technicians of Tareeq Field Services. A technician
writes what they spent the way they normally would ("دفعت 120 بنزين"), or just
attaches a photo of the receipt. The model turns the message into structured
expenses, the app saves them, and a second page lists everything that was saved
so finance no longer has to retype it.

---

## 1. What it does

| Requirement | Where it is |
| --- | --- |
| Chat window with text and image input | `app.py` → `render_chat()` |
| Structured model response | `llm.py` + `models.py` |
| Saving expenses | `storage.py` (SQLite) |
| Viewing what was saved | `app.py` → `render_saved()` |
| Retries and failures without crashing | `llm.py` → `post_with_retries()`, `LLMError` |

The model is Gemini, called through its OpenAI-compatible endpoint
(`https://generativelanguage.googleapis.com/v1beta/openai/chat/completions`)
with `httpx`, using the same request shape as the course code.

---

## 2. Run it

You need Python 3.10 or newer, [uv](https://docs.astral.sh/uv/getting-started/installation/),
and a Gemini API key (free from <https://aistudio.google.com/apikey>).

Dependencies are declared in `pyproject.toml` and pinned in `uv.lock`, so every
machine installs exactly the same versions.

```bash
uv sync                        # creates .venv and installs from uv.lock

# copy the example file and put your own key in it
cp .env.example .env           # Windows: copy .env.example .env
# then edit .env and set GEMINI_API_KEY=...

uv run streamlit run app.py
```

Other commands:

```bash
uv run pytest -q               # run the tests
uv add <package>               # add a dependency (updates pyproject.toml and uv.lock together)
```

Streamlit opens <http://localhost:8501>. If it does not, open that address
yourself.

**No key is stored in this repository.** The app reads `GEMINI_API_KEY` from the
environment, or from a local `.env` file that is listed in `.gitignore`. The
file `.env.example` only shows the name of the variable.

Then try:

- `دفعت 120 بنزين و 40 باركنج` → two expenses are saved at once
- `باركنج في وسط البلد` (no amount) → the app asks how much, and saves nothing
- a photo of a receipt with no text at all → the expense is read from the image

---

## 3. How it works

```
technician message (+ images)
        │
        ▼
app.py  ── builds the conversation ──►  llm.extract_expenses()
                                          │  system prompt + chat history
                                          │  POST /chat/completions (httpx, with retries)
                                          │  response_format: JSON schema
                                          ▼
                                        models.parse_reply()   → ModelReply
                                          │  (pydantic validation)
                                          ▼
                                        models.enforce_amount_rule()   ← the amount rule
                                          │
                       ┌──────────────────┴──────────────────┐
                  needs_clarification                      ok
                       │                                    │
             a question in the chat              storage.add_many()
             nothing is saved                    one transaction, then a table
                                                 in the chat + the Saved page
```

The chat history is sent with every turn, so an answer to a follow-up question
arrives in the same conversation: after "how much was the parking?", the
technician's `40` is understood as the answer to that question.

---

## 4. The amount rule: never guess an amount

The finance manager's rule is enforced in three independent places, so it does
not depend on the model behaving.

**1. The prompt (`llm.system_prompt`).** The model is told, as rule 2, to set
`amount` to `null` and return `needs_clarification` with a question whenever the
amount is missing, cut off, or could be two different numbers.

**2. The code guard (`models.enforce_amount_rule`).** Every reply passes through
this before anything is saved, and it is the layer that actually decides:

- if the reply is a clarification, or contains a question, the turn becomes a
  question;
- if there are no expenses at all, it asks what the expense was;
- if **any** expense has a missing, zero or negative amount, the whole turn
  becomes a question naming that expense, and **nothing from that message is
  saved**, so there are no half-recorded messages;
- if an amount is larger than `MAX_PLAUSIBLE_AMOUNT` (100,000), it asks for
  confirmation instead of saving;
- only when every expense has a clear positive amount does it return `ok`.

The amount parser (`models.parse_amount`) is deliberately strict. `"١٢٠"` and
`"1,200"` are read correctly, but a string with two numbers in it (`"120-150"`,
`"120 أو 150"`) returns `None`, which routes the turn into a question.

**3. The database (`storage.py`).** `amount` is `NOT NULL CHECK (amount > 0)`,
and `ExpenseStore.add_many` raises before writing if an amount is missing. Even
a bug upstream cannot store a guessed amount.

Currency is the one field with a default: when the technician does not state one
it is saved as `EGP`, because the company works in Egypt. That default is in
`config.DEFAULT_CURRENCY` and is applied only after the amount rule has passed.

---

## 5. Retries and failures

`llm.post_with_retries` wraps every request:

- **Retried:** timeouts, network errors, `429`, `408`, `409`, `425`, and `5xx`.
  Up to 4 attempts (`LLM_MAX_ATTEMPTS`), with exponential backoff 0.8 s → 1.6 s
  → 3.2 s, and `Retry-After` is honoured when the server sends it.
- **Not retried:** `400`, `401`, `403`, `404`, `413`. Retrying a rejected key or
  a wrong model name only wastes time.

Every failure ends as an `LLMError` carrying a short bilingual message that the
chat shows in place of a result, for example *"السيرفر رجّع خطأ... مفيش أي مصروف
اتسجل" / "The server returned an error... nothing was saved."* A short technical
detail is shown underneath in small text, so the cause is still visible during
development. The app never shows a bare traceback and never goes quiet.

Other failure paths that are handled:

| Failure | What happens |
| --- | --- |
| No API key | The chat input is disabled and the reason is shown; nothing is sent |
| Rejected key (401) | Clear message about `GEMINI_API_KEY`, no retry |
| Timeout / offline | 4 attempts, then a message saying nothing was saved |
| Model replies with broken JSON | One repair attempt (the model is shown its own reply), then a clear message |
| Endpoint refuses the JSON schema | Falls back to `json_object` mode; local validation is the real guard anyway |
| Model returns nothing usable | A question instead of a guess |
| SQLite write fails | A message saying it could not be saved; nothing is half-written |

The whole turn fails as a unit: if the model call or the write fails, no expense
from that turn is saved, so the technician can simply resend it.

---

## 6. What is stored

SQLite, one file, `data/expenses.db` (created on first run). It survives a
restart of the app. One row per expense:

| Column | Meaning |
| --- | --- |
| `id` | row id |
| `recorded_at` | when the app saved it (always known) |
| `amount` | `NOT NULL CHECK (amount > 0)` |
| `currency` | ISO code, `EGP` when the message did not say |
| `category` | `fuel`, `parking`, `spare_parts`, `meals`, `tolls`, `other` |
| `description` | a few words, in the technician's own language |
| `expense_date` | `YYYY-MM-DD`, **only** when the message stated a date, else `NULL` |
| `technician`, `vendor`, `payment_method`, `notes` | optional, `NULL` when not stated |
| `source_message` | the original message, so a saved row can be traced back |
| `image_count` | how many photos came with that message |

Missing values stay `NULL`; they are never filled with a guess. The Saved page
shows the totals per currency, the full table, and a CSV download.

---

## 7. Images

Images are attached in the chat box (the `+` button). Each file is read into
memory, turned into a base64 data URL, and sent as an `image_url` part of the
**same** message as the text, so a photo with a caption and a photo on its own
both work. Photos larger than 6 MB or 1600 px on the long side are scaled down
to JPEG first. The model reads the receipt and returns the same expense schema;
anything it cannot read becomes a question.

---

## 8. Project layout

```
.
├── app.py               Streamlit UI: chat, saved page, image handling
├── llm.py               the model call, retries, error messages, system prompt
├── models.py            the Expense schema, reply parsing, the amount rule
├── storage.py           SQLite persistence
├── config.py            settings read from the environment
├── pyproject.toml       dependencies, and the dev group for the tests
├── uv.lock              the exact versions uv installs
├── .env.example         shows the variable name, holds no key
├── .gitignore
└── tests/               43 tests, no network and no key needed
```

---

## 9. Tests

```bash
uv sync
uv run pytest -q
```

43 tests, all passing. They cover the storage round trip and totals, the refusal
to store a missing amount, schema parsing (Arabic digits, thousands separators,
ambiguous amounts), the amount rule, the retry wrapper with a mocked failing
call, the schema fallback, and the full turn with the HTTP layer faked:

- `tests/test_storage.py`: save, read back, totals, survives a restart
- `tests/test_models.py`: parsing and the amount rule
- `tests/test_retry.py`: retries, backoff, no retry on 400/401, `Retry-After`
- `tests/test_pipeline.py`: several expenses in one message, the missing-amount
  branch, broken JSON repair, rejected schema, image part, missing key

No test touches the network or a real API key.

---

## 10. Known limits

- Real extraction needs a live API key. Without one the app says so and saves
  nothing; it does not pretend.
- `expense_date` is kept only when the technician states it. A receipt's printed
  date is read only if the model reports it in the message.
- Single user, local file. There is no login and no concurrency handling beyond
  SQLite's own; a shared deployment would need a real database and auth.
- The category list is fixed (`models.CATEGORIES`); anything else becomes `other`.
- PNG and JPEG receipts are the safest. HEIC depends on the model reading it.
