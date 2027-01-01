"""Settings for the expense tracker.

Everything that could change between machines lives here and is read from
environment variables. No secret is ever written in a file in this project.
"""

from __future__ import annotations

import os
from datetime import timedelta, timezone
from pathlib import Path

# Optional: if python-dotenv is installed, a local .env file is loaded so the
# key does not have to be exported by hand. It is not required.
try:  # pragma: no cover - trivial import guard
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

# --- model endpoint -------------------------------------------------------
# Gemini through its OpenAI-compatible layer, the same shape the course uses.
DEFAULT_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"
BASE_URL = os.getenv("GEMINI_BASE_URL", DEFAULT_BASE_URL).rstrip("/")
MODEL = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")
API_KEY_ENV = "GEMINI_API_KEY"

# --- retries --------------------------------------------------------------
MAX_ATTEMPTS = int(os.getenv("LLM_MAX_ATTEMPTS", "4"))
BASE_DELAY_SECONDS = float(os.getenv("LLM_BASE_DELAY_SECONDS", "0.8"))
REQUEST_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "60"))

# --- storage --------------------------------------------------------------
DB_PATH = Path(os.getenv("EXPENSE_DB_PATH", "data/expenses.db"))

# --- images ---------------------------------------------------------------
MAX_IMAGE_BYTES = 6 * 1024 * 1024  # larger photos are scaled down first
MAX_IMAGE_SIDE = 1600

# --- company defaults -----------------------------------------------------
DEFAULT_CURRENCY = "EGP"  # Tareeq works in Egypt; used only when none is stated

try:
    from zoneinfo import ZoneInfo

    TIMEZONE = ZoneInfo("Africa/Cairo")
except Exception:  # pragma: no cover - Windows without tzdata
    TIMEZONE = timezone(timedelta(hours=2), "EET")


def api_key() -> str:
    """The Gemini key from the environment, or an empty string."""
    return (os.getenv(API_KEY_ENV) or "").strip()
