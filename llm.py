"""The model call: Gemini through its OpenAI-compatible endpoint, over httpx.

Three things happen here:

1. ``chat_completion`` sends the request and survives temporary failures by
   retrying with exponential backoff (:func:`post_with_retries`).
2. ``extract_expenses`` turns the raw text reply into a validated
   :class:`models.ModelReply`, with one repair attempt if the JSON is broken.
3. Every failure ends as an :class:`LLMError` carrying a short, plain message
   for the technician, so the UI can say what happened instead of going quiet.
"""

from __future__ import annotations

import json
import time
from datetime import datetime
from typing import Any, Callable, Optional

import httpx

import config
from models import CATEGORIES, ModelReply, ModelReplyError, parse_reply

# Status codes worth trying again: the request may well succeed next time.
RETRYABLE_STATUS = {408, 409, 425, 429, 500, 502, 503, 504}

# ---------------------------------------------------------------------------
# What the technician sees when something goes wrong. Arabic first, then
# English: the technicians write Arabic, the reviewers read English.
# ---------------------------------------------------------------------------
MSG_NO_KEY = (
    "مفيش مفتاح API متسجل. حط GEMINI_API_KEY في ملف .env أو في الـ environment "
    "وأعد تشغيل التطبيق. مفيش أي مصروف اتسجل.\n"
    "No API key found. Set GEMINI_API_KEY in .env (or the environment) and restart "
    "the app. Nothing was saved."
)
MSG_AUTH = (
    "السيرفر رفض المفتاح. راجع GEMINI_API_KEY. مفيش أي مصروف اتسجل.\n"
    "The API key was rejected. Please check GEMINI_API_KEY. Nothing was saved."
)
MSG_RATE = (
    "الخدمة مشغولة دلوقتي (طلبات كتير). جرّبت كذا مرة. مفيش أي مصروف اتسجل، جرّب تاني بعد دقيقة.\n"
    "The model service is busy right now (rate limited). I retried a few times; nothing "
    "was saved. Please try again in a minute."
)
MSG_TIMEOUT = (
    "الاتصال بالسيرفر أخد وقت طويل. مفيش أي مصروف اتسجل، جرّب تاني.\n"
    "The request timed out. Nothing was saved. Please try again."
)
MSG_NETWORK = (
    "مش قادر أوصل للسيرفر. اتأكد من الإنترنت وجرّب تاني. مفيش أي مصروف اتسجل.\n"
    "Could not reach the server. Check the internet connection and try again. "
    "Nothing was saved."
)
MSG_SERVER = (
    "السيرفر رجّع خطأ. جرّبت كذا مرة. مفيش أي مصروف اتسجل، جرّب تاني.\n"
    "The server returned an error. I retried a few times; nothing was saved. "
    "Please try again."
)
MSG_BAD_REQUEST = (
    "السيرفر رفض الطلب. راجع اسم الموديل في GEMINI_MODEL. مفيش أي مصروف اتسجل.\n"
    "The server rejected the request. Check the model name in GEMINI_MODEL. "
    "Nothing was saved."
)
MSG_BAD_REPLY = (
    "رد النموذج مش مفهوم (مش JSON صالح). مفيش أي مصروف اتسجل، جرّب تاني أو اكتب "
    "المبلغ والوصف في رسالة واحدة.\n"
    "The model reply could not be read as JSON. Nothing was saved. Please try again, "
    "or send the amount and description in one message."
)
MSG_TOO_LARGE = (
    "الصورة كبيرة أوي. صغّرها أو ابعت صورة تانية. مفيش أي مصروف اتسجل.\n"
    "The image was too large for the model. Please send a smaller photo. "
    "Nothing was saved."
)


class LLMError(Exception):
    """A failure that already has a message fit for the technician."""

    def __init__(
        self,
        message: str,
        *,
        user_message: str = MSG_SERVER,
        status_code: Optional[int] = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.user_message = user_message
        self.status_code = status_code
        self.retryable = retryable


def _snippet(response: Any, limit: int = 300) -> str:
    try:
        return str(response.text)[:limit].replace("\n", " ")
    except Exception:  # pragma: no cover - defensive
        return "<no body>"


def _error_for_status(response: Any) -> LLMError:
    code = int(response.status_code)
    body = _snippet(response)
    if code in (401, 403):
        user = MSG_AUTH
    elif code == 413:
        user = MSG_TOO_LARGE
    else:
        user = MSG_BAD_REQUEST
    return LLMError(f"HTTP {code}: {body}", user_message=user, status_code=code)


def _retry_after_seconds(response: Any) -> Optional[float]:
    try:
        headers = response.headers or {}
        value = headers.get("retry-after") or headers.get("Retry-After")
        if value is None:
            return None
        return max(0.0, float(value))
    except (TypeError, ValueError, AttributeError):
        return None


def _delay_for(attempt: int, base_delay: float, response: Any) -> float:
    delay = min(base_delay * (2 ** (attempt - 1)), 8.0)
    hinted = _retry_after_seconds(response)
    if hinted is not None:
        delay = max(delay, min(hinted, 30.0))
    return delay


def post_with_retries(
    *,
    url: str,
    headers: dict,
    payload: dict,
    max_attempts: Optional[int] = None,
    timeout: Optional[float] = None,
    base_delay: Optional[float] = None,
    sleep: Callable[[float], None] = time.sleep,
    http_post: Optional[Callable[..., Any]] = None,
) -> Any:
    """POST with retries on timeouts, network errors, 429 and 5xx.

    ``sleep`` and ``http_post`` are injectable so the retry logic can be tested
    without a network and without waiting.
    """
    attempts = max(1, int(max_attempts if max_attempts is not None else config.MAX_ATTEMPTS))
    wait = float(base_delay if base_delay is not None else config.BASE_DELAY_SECONDS)
    read_timeout = float(timeout if timeout is not None else config.REQUEST_TIMEOUT_SECONDS)
    poster = http_post or httpx.post

    last: Optional[LLMError] = None
    for attempt in range(1, attempts + 1):
        response = None
        try:
            response = poster(url, headers=headers, json=payload, timeout=read_timeout)
        except httpx.TimeoutException as exc:
            last = LLMError(f"attempt {attempt}: timeout ({exc})", user_message=MSG_TIMEOUT, retryable=True)
        except httpx.HTTPError as exc:
            last = LLMError(f"attempt {attempt}: network error ({exc})", user_message=MSG_NETWORK, retryable=True)
        else:
            code = int(response.status_code)
            if code == 200:
                return response
            if code in RETRYABLE_STATUS:
                last = LLMError(
                    f"attempt {attempt}: HTTP {code}: {_snippet(response)}",
                    user_message=MSG_RATE if code == 429 else MSG_SERVER,
                    status_code=code,
                    retryable=True,
                )
            else:
                # 400/401/404 will not fix themselves; fail straight away.
                raise _error_for_status(response)

        if attempt < attempts:
            sleep(_delay_for(attempt, wait, response))

    assert last is not None
    raise LLMError(
        f"gave up after {attempts} attempts; last error: {last}",
        user_message=last.user_message,
        status_code=last.status_code,
        retryable=True,
    )


# ---------------------------------------------------------------------------
# Request shape
# ---------------------------------------------------------------------------

REPAIR_INSTRUCTION = (
    "That reply could not be read as JSON. Reply again with one JSON object only, "
    'matching {"status": "ok" | "needs_clarification", "expenses": [...], "question": "..."} '
    "and nothing else."
)


def reply_json_schema() -> dict:
    """A small, flat JSON schema for structured output.

    Optional fields are left out of ``required`` and marked nullable, because
    "not stated" must be representable: the whole point of the amount rule is
    that a missing amount stays missing instead of being filled in.
    """
    def optional(type_name: str, description: str) -> dict:
        return {"type": type_name, "nullable": True, "description": description}

    expense = {
        "type": "object",
        "properties": {
            "amount": optional(
                "number",
                "The amount exactly as stated. Null if the message does not clearly state one.",
            ),
            "currency": optional("string", "ISO code such as EGP. Null if not stated."),
            "category": {
                "type": "string",
                "enum": list(CATEGORIES),
                "description": "Closest category.",
            },
            "description": {"type": "string", "description": "A few words, in the technician's language."},
            "expense_date": optional("string", "YYYY-MM-DD. Only when the message states a date."),
            "technician": optional("string", "Name, if stated."),
            "vendor": optional("string", "Shop or garage, if stated."),
            "payment_method": optional("string", "cash, card, wallet, if stated."),
            "notes": optional("string", "Anything else worth keeping."),
        },
        "required": ["amount", "category", "description"],
    }
    return {
        "type": "object",
        "properties": {
            "status": {
                "type": "string",
                "enum": ["ok", "needs_clarification"],
                "description": "needs_clarification whenever anything is uncertain.",
            },
            "expenses": {"type": "array", "items": expense},
            "question": optional("string", "The question to ask, in the technician's language."),
        },
        "required": ["status", "expenses"],
    }


def response_format_schema() -> dict:
    return {
        "type": "json_schema",
        "json_schema": {"name": "expense_reply", "strict": False, "schema": reply_json_schema()},
    }


def system_prompt() -> str:
    today = datetime.now(config.TIMEZONE)
    return f"""You are the expense assistant for Tareeq Field Services, an Egyptian company \
whose technicians repair equipment in the field. Technicians report expenses as short chat \
messages, in Egyptian Arabic or in English, sometimes as a photo of a receipt with no text.

Today is {today.date().isoformat()} ({today.strftime('%A')}). Use it only to resolve a date the \
technician actually states (for example "today" or "امبارح"). Never fill in a date that was \
not stated.

Answer with ONE JSON object:
{{"status": "ok" or "needs_clarification", "expenses": [ ... ], "question": "..."}}

Rules you must not break:
1. Put one object in "expenses" for every separate expense in the message. Three expenses in \
one message means three objects.
2. NEVER guess an amount. If the amount is missing, cut off, or could be two different \
numbers, set "amount" to null, set "status" to "needs_clarification", and write a short \
question in "question". Do not also list that expense in "expenses".
3. Never invent a date, a vendor, a payment method or a currency. Use null for anything that \
was not stated. Use "EGP" only when the technician states no currency at all.
4. "category" is exactly one of: {', '.join(CATEGORIES)}.
5. "description" is a few words in the technician's own language describing what was paid for.
6. If the message contains no expense, or a photo cannot be read, ask instead of guessing.
7. Write "question" in the language the technician used (Egyptian Arabic for Arabic).
8. Reply with JSON only. No explanation, no markdown, no code fence."""


def _extract_content(response: Any) -> str:
    try:
        data = response.json()
    except Exception as exc:
        raise LLMError(f"response is not JSON: {exc}", user_message=MSG_BAD_REPLY) from exc
    try:
        content = data["choices"][0]["message"]["content"]
    except (KeyError, IndexError, TypeError) as exc:
        raise LLMError(f"unexpected response shape: {_snippet(response)}", user_message=MSG_BAD_REPLY) from exc
    if isinstance(content, list):  # some providers return parts
        content = "".join(part.get("text", "") for part in content if isinstance(part, dict))
    if not isinstance(content, str) or not content.strip():
        raise LLMError("model returned an empty message", user_message=MSG_BAD_REPLY)
    return content


def chat_completion(
    messages: list[dict],
    *,
    api_key: Optional[str] = None,
    model: Optional[str] = None,
    base_url: Optional[str] = None,
    max_attempts: Optional[int] = None,
    timeout: Optional[float] = None,
    base_delay: Optional[float] = None,
    sleep: Callable[[float], None] = time.sleep,
    http_post: Optional[Callable[..., Any]] = None,
) -> str:
    """Send one chat completion and return the raw text of the reply."""
    key = (api_key if api_key is not None else config.api_key()).strip()
    if not key:
        raise LLMError("no API key in the environment", user_message=MSG_NO_KEY, status_code=401)

    url = f"{(base_url or config.BASE_URL).rstrip('/')}/chat/completions"
    headers = {"Authorization": f"Bearer {key}", "Content-Type": "application/json"}

    # Structured output first; if the endpoint refuses the schema, fall back to
    # plain JSON mode and rely on our own validation (which is the real guard).
    formats = [response_format_schema(), {"type": "json_object"}]
    last_error: Optional[LLMError] = None
    for index, response_format in enumerate(formats):
        payload = {
            "model": model or config.MODEL,
            "messages": messages,
            "temperature": 0,
            "response_format": response_format,
        }
        try:
            response = post_with_retries(
                url=url,
                headers=headers,
                payload=payload,
                max_attempts=max_attempts,
                timeout=timeout,
                base_delay=base_delay,
                sleep=sleep,
                http_post=http_post,
            )
        except LLMError as exc:
            if exc.status_code == 400 and index == 0:
                last_error = exc
                continue
            raise
        return _extract_content(response)

    raise last_error or LLMError("request rejected", user_message=MSG_BAD_REQUEST)


def extract_expenses(messages: list[dict], **kwargs: Any) -> ModelReply:
    """Ask the model to turn a conversation into structured expenses."""
    conversation = [{"role": "system", "content": system_prompt()}] + list(messages)
    raw = chat_completion(conversation, **kwargs)
    try:
        return parse_reply(raw)
    except ModelReplyError as first_error:
        # One repair attempt: show the model its own broken reply and ask again.
        repair = conversation + [
            {"role": "assistant", "content": raw},
            {"role": "user", "content": REPAIR_INSTRUCTION},
        ]
        raw_again = chat_completion(repair, **kwargs)
        try:
            return parse_reply(raw_again)
        except ModelReplyError as second_error:
            raise LLMError(
                f"unreadable reply ({second_error}); first error: {first_error}",
                user_message=MSG_BAD_REPLY,
            ) from second_error
