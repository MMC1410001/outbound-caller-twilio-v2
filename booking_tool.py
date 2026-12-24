import ast
import asyncio
import base64
import contextvars
import json
import logging
import os
import re
import urllib.parse
from datetime import datetime, timedelta, timezone
from typing import Any, Dict, List, Optional, Tuple
from zoneinfo import ZoneInfo

import requests
from dotenv import load_dotenv
from livekit.agents.llm import function_tool
from pydantic import BaseModel, ConfigDict

from shared_utils import derive_name_from_email, is_placeholder_email, redact_email

load_dotenv(".env")

logger = logging.getLogger("1f-backend")

CALENDLY_API_KEY = os.getenv("CALENDLY_API_KEY")
CALENDLY_EVENT_TYPE_URI = os.getenv("CALENDLY_EVENT_TYPE_URI")
CALENDLY_LOCATION_KIND = os.getenv("CALENDLY_LOCATION_KIND")
CALENDLY_DEBUG_LOG_PATH = os.getenv("CALENDLY_DEBUG_LOG_PATH", "calendly_debug.log")

WHATSAPP_API_URL = os.getenv(
    "WHATSAPP_API_URL",
    "https://api.example.com/api/netcore/message/whats-app",
)
WHATSAPP_SOURCE = os.getenv("WHATSAPP_SOURCE")
WHATSAPP_TEMPLATE_ID = os.getenv("WHATSAPP_TEMPLATE_ID")
WHATSAPP_BASIC_AUTH = os.getenv("WHATSAPP_BASIC_AUTH")
WHATSAPP_USERNAME = os.getenv("WHATSAPP_USERNAME")
WHATSAPP_PASSWORD = os.getenv("WHATSAPP_PASSWORD")
WHATSAPP_TEMPLATE_VARS_JSON = os.getenv("WHATSAPP_TEMPLATE_VARS_JSON", "")
WHATSAPP_MEDIA_JSON = os.getenv("WHATSAPP_MEDIA_JSON", "")

WORKING_START_HOUR = 10
WORKING_END_HOUR = 19
WORKING_DAYS = set(range(0, 5))

_calendly_required_questions_cache: Optional[List[str]] = None

_session_email_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "session_email", default=""
)
_session_name_ctx: contextvars.ContextVar[str] = contextvars.ContextVar(
    "session_name", default=""
)
_latest_session_email: str = ""
_latest_session_name: str = ""


class CalendlyQuestionAnswer(BaseModel):
    model_config = ConfigDict(extra="forbid")
    question: str
    answer: str
    position: Optional[int] = None


def set_latest_session(email: str, name: str) -> None:
    global _latest_session_email, _latest_session_name
    _latest_session_email = email or ""
    _latest_session_name = name or ""


def push_session_context() -> Tuple[contextvars.Token, contextvars.Token]:
    email_token = _session_email_ctx.set(_latest_session_email)
    name_token = _session_name_ctx.set(_latest_session_name)
    return email_token, name_token


def pop_session_context(tokens: Tuple[contextvars.Token, contextvars.Token]) -> None:
    email_token, name_token = tokens
    _session_email_ctx.reset(email_token)
    _session_name_ctx.reset(name_token)


def _format_dt(dt: datetime) -> str:
    return dt.astimezone(timezone.utc).isoformat(timespec="seconds").replace("+00:00", "Z")


def _extract_scheduled_event_uuid(event_uri: str) -> Optional[str]:
    if not event_uri:
        return None
    try:
        parsed = urllib.parse.urlparse(event_uri)
        parts = [p for p in parsed.path.split("/") if p]
        if "scheduled_events" in parts:
            idx = parts.index("scheduled_events")
            if idx + 1 < len(parts):
                return parts[idx + 1]
        if parts:
            return parts[-1]
    except Exception:
        return None
    return None


def _extract_digits_from_words(raw: str) -> str:
    tokens = re.findall(r"[a-z]+", raw.lower())
    if not tokens:
        return ""
    digit_words = {
        "zero": "0",
        "oh": "0",
        "o": "0",
        "one": "1",
        "two": "2",
        "three": "3",
        "four": "4",
        "five": "5",
        "six": "6",
        "seven": "7",
        "eight": "8",
        "nine": "9",
    }
    multipliers = {"double": 2, "triple": 3}
    digits: List[str] = []
    idx = 0
    while idx < len(tokens):
        token = tokens[idx]
        if (
            token in multipliers
            and idx + 1 < len(tokens)
            and tokens[idx + 1] in digit_words
        ):
            digits.append(digit_words[tokens[idx + 1]] * multipliers[token])
            idx += 2
            continue
        if token in digit_words:
            digits.append(digit_words[token])
        idx += 1
    return "".join(digits)

def _normalize_phone_number(raw: str, timezone_str: str) -> Optional[str]:
    if not raw:
        return None
    raw = raw.strip()
    if not raw:
        return None
    digits = re.sub(r"\D", "", raw)
    if not digits:
        digits = _extract_digits_from_words(raw)
    if not digits:
        return None
    lower_raw = raw.lower()
    has_plus = raw.startswith("+") or bool(re.search(r"\bplus\b", lower_raw))
    if has_plus:
        normalized = f"+{digits}"
    elif raw.startswith("00") or digits.startswith("00"):
        normalized = f"+{digits[2:]}"
    else:
        if timezone_str == "Asia/Kolkata" and len(digits) == 10:
            normalized = f"+91{digits}"
        elif timezone_str == "Asia/Kolkata" and len(digits) == 11 and digits.startswith("0"):
            normalized = f"+91{digits[1:]}"
        elif timezone_str == "Asia/Kolkata" and len(digits) == 12 and digits.startswith("91"):
            normalized = f"+{digits}"
        elif timezone_str == "Asia/Kolkata" and len(digits) == 13 and digits.startswith("091"):
            normalized = f"+91{digits[3:]}"
        else:
            return None
    number = normalized[1:]
    if not number.isdigit():
        return None
    if len(number) < 8 or len(number) > 15:
        return None
    if number.startswith("0"):
        return None
    if (
        timezone_str == "Asia/Kolkata"
        and number.startswith("91")
        and len(number) == 12
        and number[2] not in "6789"
    ):
        return None
    return normalized


def _is_phone_question(text: str) -> bool:
    if not text:
        return False
    lowered = text.lower()
    return "phone" in lowered or "mobile" in lowered or "whatsapp" in lowered


def _phone_answer_from_input(raw: Optional[str], timezone_str: str) -> Optional[str]:
    if not raw:
        return None
    digits = re.sub(r"\D", "", raw)
    if not digits:
        digits = _extract_digits_from_words(raw)
    if not digits:
        return None
    if timezone_str == "Asia/Kolkata":
        if len(digits) == 11 and digits.startswith("0"):
            digits = digits[1:]
        elif len(digits) == 12 and digits.startswith("91"):
            digits = digits[2:]
        elif len(digits) == 13 and digits.startswith("091"):
            digits = digits[3:]
        if len(digits) > 10:
            digits = digits[-10:]
        if len(digits) == 10:
            return digits
        return None
    if 8 <= len(digits) <= 15:
        return digits
    return None


def _extract_first_name(name: Optional[str], email: Optional[str]) -> str:
    if not name:
        derived = derive_name_from_email(email)
        if derived:
            return derived.split()[0]
        return ""
    clean = name.strip()
    if not clean:
        derived = derive_name_from_email(email)
        if derived:
            return derived.split()[0]
        return ""
    if clean.lower() in {"unknown", "[unknown]", "user"}:
        derived = derive_name_from_email(email)
        if derived:
            return derived.split()[0]
        return ""
    return clean.split()[0]


def _format_date_display(date_str: str) -> str:
    try:
        parsed = datetime.strptime(date_str, "%Y-%m-%d")
        return f"{parsed.day} {parsed.strftime('%b %Y')}"
    except Exception:
        return date_str


def _format_weekday_display(date_str: str, timezone_str: str) -> str:
    try:
        local_tz = ZoneInfo(timezone_str)
        parsed = datetime.strptime(date_str, "%Y-%m-%d")
        local_dt = datetime(
            parsed.year,
            parsed.month,
            parsed.day,
            12,
            0,
            0,
            tzinfo=local_tz,
        )
        return local_dt.strftime("%A")
    except Exception:
        return ""


def _format_time_display(time_24h: str) -> str:
    try:
        parsed = datetime.strptime(time_24h, "%H:%M")
        return parsed.strftime("%I:%M %p").lstrip("0")
    except Exception:
        return time_24h


def _normalize_whatsapp_number(raw: Optional[str]) -> Optional[str]:
    if not raw:
        return None
    digits = re.sub(r"\D", "", raw)
    if len(digits) == 12 and digits.startswith("91"):
        digits = digits[2:]
    if len(digits) == 11 and digits.startswith("0"):
        digits = digits[1:]
    if len(digits) != 10:
        return None
    return digits


def _redact_phone(phone: Optional[str]) -> str:
    if not phone:
        return ""
    digits = re.sub(r"\D", "", phone)
    if len(digits) <= 4:
        return "*" * len(digits)
    return f"{'*' * (len(digits) - 4)}{digits[-4:]}"


class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return ""


def _build_whatsapp_auth_header() -> Optional[str]:
    if WHATSAPP_BASIC_AUTH:
        if WHATSAPP_BASIC_AUTH.lower().startswith("basic "):
            return WHATSAPP_BASIC_AUTH
        return f"Basic {WHATSAPP_BASIC_AUTH}"
    if WHATSAPP_USERNAME and WHATSAPP_PASSWORD:
        token = base64.b64encode(
            f"{WHATSAPP_USERNAME}:{WHATSAPP_PASSWORD}".encode("utf-8")
        ).decode("ascii")
        return f"Basic {token}"
    return None


def _load_whatsapp_template_vars(context: Dict[str, str]) -> List[str]:
    if not WHATSAPP_TEMPLATE_VARS_JSON:
        return []
    raw = WHATSAPP_TEMPLATE_VARS_JSON.strip()
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except Exception:
        data = [item.strip() for item in raw.split(",") if item.strip()]
    if not isinstance(data, list):
        logger.warning("[WhatsApp] WHATSAPP_TEMPLATE_VARS_JSON must be a list.")
        return []
    rendered: List[str] = []
    for item in data:
        if isinstance(item, str):
            rendered.append(item.format_map(_SafeFormatDict(context)))
        else:
            rendered.append(str(item))
    return rendered


def _load_whatsapp_media() -> Optional[Dict[str, Any]]:
    if not WHATSAPP_MEDIA_JSON:
        return None
    raw = WHATSAPP_MEDIA_JSON.strip()
    if not raw:
        return None
    try:
        data = json.loads(raw)
    except Exception:
        try:
            data = ast.literal_eval(raw)
        except Exception as exc:
            logger.warning("[WhatsApp] Invalid WHATSAPP_MEDIA_JSON: %s", exc)
            return None
    if not isinstance(data, dict):
        logger.warning("[WhatsApp] WHATSAPP_MEDIA_JSON must be an object.")
        return None
    media_type = str(data.get("type") or "").strip()
    url = str(data.get("url") or "").strip()
    file_name = str(
        data.get("fileName") or data.get("filename") or data.get("file_name") or ""
    ).strip()
    if not media_type or not url:
        logger.warning("[WhatsApp] WHATSAPP_MEDIA_JSON missing type or url.")
        return None
    media: Dict[str, Any] = {"type": media_type, "url": url}
    if file_name:
        media["fileName"] = file_name
    return media

async def _send_whatsapp_invite(
    user_phone: Optional[str],
    context: Dict[str, str],
) -> Optional[Dict[str, Any]]:
    normalized = _normalize_whatsapp_number(user_phone)
    if not normalized:
        logger.info("[WhatsApp] Missing/invalid mobile; skipping send.")
        return None
    auth_header = _build_whatsapp_auth_header()
    if not (WHATSAPP_SOURCE and WHATSAPP_TEMPLATE_ID and auth_header):
        logger.info("[WhatsApp] Not configured; skipping send.")
        return None
    variables = _load_whatsapp_template_vars(context)
    media = _load_whatsapp_media()
    payload = {
        "mobileNumber": normalized,
        "templateId": WHATSAPP_TEMPLATE_ID,
        "variables": variables,
    }
    if media:
        payload["media"] = media
    headers = {
        "Source": WHATSAPP_SOURCE,
        "Content-Type": "application/json",
        "Authorization": auth_header,
    }
    try:
        logger.info(
            "[WhatsApp] Sending template %s to %s",
            WHATSAPP_TEMPLATE_ID,
            _redact_phone(normalized),
        )
        resp = await asyncio.to_thread(
            requests.post,
            WHATSAPP_API_URL,
            headers=headers,
            json=payload,
            timeout=15,
        )
        if resp.status_code >= 400:
            logger.error("[WhatsApp] API error %s: %s", resp.status_code, resp.text)
            return {
                "success": False,
                "status_code": resp.status_code,
                "body": resp.text,
            }
        logger.info("[WhatsApp] API success %s: %s", resp.status_code, resp.text)
        try:
            data = resp.json()
        except Exception:
            data = {"body": resp.text}
        return {"success": True, "status_code": resp.status_code, "response": data}
    except Exception as exc:
        logger.error("[WhatsApp] Unexpected error: %s", exc, exc_info=True)
        return {
            "success": False,
            "error": "INTERNAL_ERROR",
        }


async def _fetch_calendly_meeting_link(
    event_uri: Optional[str],
    headers: Dict[str, str],
) -> str:
    if not event_uri:
        return ""
    try:
        resp = await asyncio.to_thread(
            requests.get,
            event_uri,
            headers=headers,
            timeout=15,
        )
        if resp.status_code >= 400:
            return ""
        data = resp.json()
    except Exception:
        return ""
    resource = data.get("resource") or data
    location = resource.get("location")
    if isinstance(location, dict):
        join_url = (
            location.get("join_url")
            or location.get("location")
            or location.get("data", {}).get("join_url")
        )
        if isinstance(join_url, str):
            return join_url
    return ""


async def _wait_for_meeting_link(
    event_uri: Optional[str],
    headers: Dict[str, str],
    attempts: int = 4,
    delay_seconds: float = 2.0,
) -> str:
    for idx in range(attempts):
        meeting_link = await _fetch_calendly_meeting_link(event_uri, headers)
        if meeting_link:
            return meeting_link
        if idx < attempts - 1:
            await asyncio.sleep(delay_seconds)
    return ""


def _extract_event_type_uuid(event_type_uri: Optional[str]) -> Optional[str]:
    if not event_type_uri:
        return None
    try:
        parsed = urllib.parse.urlparse(event_type_uri)
        parts = [p for p in parsed.path.split("/") if p]
        if parts:
            return parts[-1]
    except Exception:
        return None
    return None


def _fetch_calendly_required_questions() -> List[str]:
    global _calendly_required_questions_cache
    if _calendly_required_questions_cache is not None:
        return _calendly_required_questions_cache
    if not CALENDLY_API_KEY or not CALENDLY_EVENT_TYPE_URI:
        _calendly_required_questions_cache = []
        return _calendly_required_questions_cache

    event_type_uuid = _extract_event_type_uuid(CALENDLY_EVENT_TYPE_URI)
    if not event_type_uuid:
        _calendly_required_questions_cache = []
        return _calendly_required_questions_cache

    url = f"https://api.example.com/event_types/{event_type_uuid}"
    headers = {"Authorization": f"Bearer {CALENDLY_API_KEY}"}
    try:
        resp = requests.get(url, headers=headers, timeout=15)
    except Exception as exc:
        logger.warning("[Calendly] Failed to fetch event type questions: %s", exc)
        _calendly_required_questions_cache = []
        return _calendly_required_questions_cache

    if resp.status_code >= 400:
        logger.warning(
            "[Calendly] Event type fetch error %s: %s", resp.status_code, resp.text
        )
        _calendly_required_questions_cache = []
        return _calendly_required_questions_cache

    data = resp.json()
    resource = data.get("resource") or data
    questions: List[str] = []
    for key in ("custom_questions", "questions", "questions_and_answers"):
        items = resource.get(key)
        if not isinstance(items, list):
            continue
        for item in items:
            if not isinstance(item, dict):
                continue
            required = item.get("required")
            if required is False:
                continue
            text = (
                item.get("name")
                or item.get("question")
                or item.get("text")
                or ""
            )
            text = str(text).strip()
            if text:
                questions.append(text)
        if questions:
            break

    _calendly_required_questions_cache = questions
    return _calendly_required_questions_cache


def _load_calendly_required_qa() -> List[Dict[str, Any]]:
    raw = os.getenv("CALENDLY_REQUIRED_QA_JSON", "")
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except Exception:
        try:
            data = ast.literal_eval(raw)
        except Exception as exc:
            logger.warning("[Calendly] Invalid CALENDLY_REQUIRED_QA_JSON: %s", exc)
            return []
    if not isinstance(data, list):
        logger.warning("[Calendly] CALENDLY_REQUIRED_QA_JSON must be a list.")
        return []
    cleaned: List[Dict[str, Any]] = []
    for idx, item in enumerate(data, start=1):
        if not isinstance(item, dict):
            continue
        question = str(item.get("question", "")).strip()
        answer = str(item.get("answer", "")).strip()
        position = item.get("position") or idx
        if question and answer:
            cleaned.append({"question": question, "answer": answer, "position": position})
    return cleaned


def _qa_item_to_dict(item: Any) -> Optional[Dict[str, Any]]:
    if item is None:
        return None
    if isinstance(item, dict):
        return item
    if isinstance(item, BaseModel):
        return item.model_dump()
    if hasattr(item, "model_dump"):
        try:
            return item.model_dump()
        except Exception:
            return None
    if hasattr(item, "dict"):
        try:
            return item.dict()
        except Exception:
            return None
    return None


def _ensure_qa_positions(items: List[Any]) -> List[Dict[str, Any]]:
    normalized: List[Dict[str, Any]] = []
    for idx, item in enumerate(items, start=1):
        item_dict = _qa_item_to_dict(item)
        if not item_dict:
            continue
        question = str(item_dict.get("question", "")).strip()
        answer = str(item_dict.get("answer", "")).strip()
        position = item_dict.get("position") or idx
        if question and answer:
            normalized.append({"question": question, "answer": answer, "position": position})
    return normalized


def _load_calendly_required_questions() -> List[str]:
    raw = os.getenv("CALENDLY_REQUIRED_QA_JSON", "")
    if not raw:
        return []
    try:
        data = json.loads(raw)
    except Exception:
        try:
            data = ast.literal_eval(raw)
        except Exception as exc:
            logger.warning("[Calendly] Invalid CALENDLY_REQUIRED_QA_JSON: %s", exc)
            return []
    if not isinstance(data, list):
        return []
    questions: List[str] = []
    for item in data:
        if isinstance(item, dict):
            question = str(item.get("question", "")).strip()
        else:
            question = str(item).strip()
        if question:
            questions.append(question)
    return questions


def _normalize_date_input(date_str: str, timezone_str: str) -> Optional[str]:
    if not date_str:
        return None
    raw = date_str.strip().lower()
    if re.match(r"^\d{4}-\d{2}-\d{2}$", raw):
        return raw
    local_tz = ZoneInfo(timezone_str)
    today = datetime.now(local_tz).date()
    if raw == "today":
        return today.isoformat()
    if raw == "tomorrow":
        return (today + timedelta(days=1)).isoformat()
    return None


def _append_calendly_log(message: str) -> None:
    if not CALENDLY_DEBUG_LOG_PATH:
        return
    try:
        with open(CALENDLY_DEBUG_LOG_PATH, "a", encoding="utf-8") as fh:
            fh.write(f"{message}\n")
    except Exception as exc:
        logger.warning("[Calendly] Failed to write debug log: %s", exc)

@function_tool()
async def book_calendly_appointment(
    date: str,
    time_24h: str,
    timezone_str: str = "Asia/Kolkata",
    user_name: Optional[str] = None,
    user_email: Optional[str] = None,
    user_phone: Optional[str] = None,
    questions_and_answers: Optional[List[CalendlyQuestionAnswer]] = None,
) -> Dict[str, Any]:
    session_name = _session_name_ctx.get() or _latest_session_name or ""
    if not user_email:
        return {
            "success": False,
            "error": "EMAIL_REQUIRED",
            "message": "Please share your email so I can send the invite.",
        }
    if not user_name or user_name == "User":
        user_name = session_name or derive_name_from_email(user_email) or "User"

    if not user_name:
        user_name = "User"

    logger.info(
        "[Calendly] Booking requested: date=%s time=%s tz=%s name=%s email=%s phone=%s",
        date,
        time_24h,
        timezone_str,
        user_name,
        redact_email(user_email) or "(missing)",
        "provided" if user_phone else "missing",
    )
    _append_calendly_log(
        f"[Calendly] request date={date} time={time_24h} tz={timezone_str} "
        f"name={user_name} email={redact_email(user_email) or '(missing)'} "
        f"phone={'provided' if user_phone else 'missing'}"
    )

    normalized_date = _normalize_date_input(date, timezone_str)
    if not normalized_date:
        return {
            "success": False,
            "error": "INVALID_DATE",
            "message": "Please provide a date in YYYY-MM-DD format.",
        }

    try:
        local_tz = ZoneInfo(timezone_str)
        start_local = datetime.fromisoformat(f"{normalized_date}T{time_24h}")
        start_local = start_local.replace(tzinfo=local_tz)
    except Exception:
        return {
            "success": False,
            "error": "INVALID_DATETIME",
            "message": "Could not understand the requested date or time.",
        }

    if start_local.weekday() not in WORKING_DAYS:
        return {
            "success": False,
            "error": "OUTSIDE_WORKING_DAYS",
            "message": "Bookings are available Monday to Friday.",
        }
    if not (WORKING_START_HOUR <= start_local.hour < WORKING_END_HOUR):
        return {
            "success": False,
            "error": "OUTSIDE_WORKING_HOURS",
            "message": "Bookings are available between 10 AM and 7 PM IST.",
        }
    if is_placeholder_email(user_email):
        return {
            "success": False,
            "error": "EMAIL_REQUIRED",
            "message": "Please share a valid email so I can send the invite.",
        }

    now_local = datetime.now(local_tz)
    if start_local <= now_local + timedelta(minutes=1):
        return {
            "success": False,
            "error": "TIME_IN_PAST",
            "message": "Please choose a time in the future.",
        }

    weekday_display = _format_weekday_display(normalized_date, timezone_str)
    start_utc = start_local.astimezone(timezone.utc)
    public_link = "https://api.example.com/testuser2-acmefinance/discovery-meeting"
    if not CALENDLY_API_KEY or not CALENDLY_EVENT_TYPE_URI:
        params = {}
        if user_name:
            params["name"] = user_name
        if user_email:
            params["email"] = user_email
        public_link = (
            f"{public_link}?{urllib.parse.urlencode(params)}" if params else public_link
        )
        return {
            "success": False,
            "error": "CALENDLY_API_NOT_CONFIGURED",
            "message": "Calendly API is not configured. Share this link to book a slot.",
            "fallback_url": public_link,
            "date_display": _format_date_display(normalized_date),
            "weekday": weekday_display,
            "date_iso": normalized_date,
            "time_display": _format_time_display(time_24h),
            "time_24h": time_24h,
            "timezone": timezone_str,
            "requested_start_time_local": start_local.isoformat(),
        }

    headers = {
        "Authorization": f"Bearer {CALENDLY_API_KEY}",
        "Content-Type": "application/json",
    }
    payload: Dict[str, Any] = {
        "event_type": CALENDLY_EVENT_TYPE_URI,
        "start_time": _format_dt(start_utc),
        "invitee": {"name": user_name, "email": user_email, "timezone": timezone_str},
    }
    required_questions = _load_calendly_required_questions()
    if not required_questions:
        required_questions = _fetch_calendly_required_questions()
    required_qa: List[Dict[str, Any]] = []
    if questions_and_answers is None:
        required_qa = _load_calendly_required_qa()
    elif isinstance(questions_and_answers, list):
        required_qa = _ensure_qa_positions(questions_and_answers)
    else:
        single_item = _qa_item_to_dict(questions_and_answers)
        if single_item and single_item.get("question") and single_item.get("answer"):
            required_qa = [single_item]

    if not required_qa and required_questions and user_phone:
        phone_answer = _phone_answer_from_input(user_phone, timezone_str)
        if phone_answer:
            auto_qa: List[Dict[str, Any]] = []
            remaining_questions: List[str] = []
            for idx, question in enumerate(required_questions, start=1):
                if _is_phone_question(question):
                    auto_qa.append(
                        {"question": question, "answer": phone_answer, "position": idx}
                    )
                else:
                    remaining_questions.append(question)
            if auto_qa and not remaining_questions:
                required_qa = auto_qa
            elif auto_qa:
                required_questions = remaining_questions
                logger.info(
                    "[Calendly] Auto-answered phone question(s); missing=%s",
                    len(remaining_questions),
                )

    if required_qa:
        payload["questions_and_answers"] = _ensure_qa_positions(required_qa)
    if required_questions and not payload.get("questions_and_answers"):
        logger.warning(
            "[Calendly] Required questions missing; questions=%s",
            required_questions,
        )
        return {
            "success": False,
            "error": "CALENDLY_REQUIRED_QA_MISSING",
            "message": (
                "Calendly requires mandatory questions/answers before booking. "
                "Collect the answers and call again with questions_and_answers."
            ),
            "required_questions": required_questions,
        }
    if CALENDLY_LOCATION_KIND:
        payload["location"] = {"kind": CALENDLY_LOCATION_KIND}
    normalized_phone = None
    if user_phone:
        normalized_phone = _normalize_phone_number(user_phone, timezone_str)
        if not normalized_phone:
            raw_digits = re.sub(r"\D", "", user_phone)
            if not raw_digits:
                raw_digits = _extract_digits_from_words(user_phone)
            logger.warning(
                "[Calendly] Invalid phone format provided: digits=%s tz=%s redacted=%s",
                len(raw_digits),
                timezone_str,
                _redact_phone(user_phone) or "(missing)",
            )
            return {
                "success": False,
                "error": "INVALID_PHONE",
                "message": (
                    "Please provide a valid mobile number with country code (for India: "
                    "ten digits or +91XXXXXXXXXX)."
                ),
            }
        payload["invitee"]["text_reminder_number"] = normalized_phone
        logger.info(
            "[Calendly] Sending text_reminder_number=%s",
            _redact_phone(normalized_phone),
        )
    resp = await asyncio.to_thread(
        requests.post,
        "https://api.example.com/invitees",
        headers=headers,
        json=payload,
        timeout=15,
    )
    if resp.status_code >= 400:
        logger.warning(
            "[Calendly] API error %s: %s",
            resp.status_code,
            resp.text,
        )
        _append_calendly_log(
            f"[Calendly] error status={resp.status_code} body={resp.text}"
        )
        if resp.status_code == 400:
            try:
                err = resp.json()
                err_msg = (err.get("message") or "").lower()
                err_details = err.get("details") or []
            except Exception:
                err_msg = ""
                err_details = []
            if "required questions and answers" in err_msg:
                required_questions = _load_calendly_required_questions()
                if not required_questions:
                    required_questions = _fetch_calendly_required_questions()
                return {
                    "success": False,
                    "error": "CALENDLY_REQUIRED_QA_MISSING",
                    "status_code": resp.status_code,
                    "body": resp.text,
                    "message": (
                        "Calendly requires mandatory questions/answers. "
                        "Configure CALENDLY_REQUIRED_QA_JSON or pass questions_and_answers."
                    ),
                    "details": err_details,
                    "required_questions": required_questions,
                }
            if resp.status_code == 400 and payload.get("location"):
                if "location kind is not configured" in err_msg:
                    payload.pop("location", None)
                    resp = await asyncio.to_thread(
                        requests.post,
                        "https://api.example.com/invitees",
                        headers=headers,
                        json=payload,
                        timeout=15,
                    )
                    if resp.status_code < 400:
                        data = resp.json()
                        resource = data.get("resource") or data
                        meeting_link = await _wait_for_meeting_link(
                            resource.get("event"),
                            headers,
                        )
                        result = {
                            "success": True,
                            "message": "Consultation booked successfully.",
                            "date_display": _format_date_display(normalized_date),
                            "weekday": weekday_display,
                            "date_iso": normalized_date,
                            "time_display": _format_time_display(time_24h),
                            "time_24h": time_24h,
                            "timezone": timezone_str,
                            "invitee": {
                                "uri": resource.get("uri"),
                                "status": resource.get("status"),
                                "email": resource.get("email"),
                                "name": resource.get("name"),
                                "timezone": resource.get("timezone"),
                                "event": resource.get("event"),
                                "cancel_url": resource.get("cancel_url"),
                                "reschedule_url": resource.get("reschedule_url"),
                            },
                            "event_uri": resource.get("event"),
                            "invitee_uri": resource.get("uri"),
                        }
                        whatsapp_context = {
                            "first_name": _extract_first_name(user_name, user_email),
                            "name": user_name or "",
                            "email": user_email or "",
                            "date": _format_date_display(normalized_date),
                            "date_iso": normalized_date,
                            "weekday": weekday_display,
                            "time": _format_time_display(time_24h),
                            "time_12h": _format_time_display(time_24h),
                            "time_24h": time_24h,
                            "timezone": timezone_str,
                            "start_time_local": start_local.isoformat(),
                            "reschedule_url": resource.get("reschedule_url") or "",
                            "cancel_url": resource.get("cancel_url") or "",
                            "meeting_link": meeting_link,
                            "event_uri": resource.get("event") or "",
                            "invitee_uri": resource.get("uri") or "",
                        }
                        if meeting_link:
                            whatsapp_result = await _send_whatsapp_invite(
                                user_phone,
                                whatsapp_context,
                            )
                            if whatsapp_result is not None:
                                result["whatsapp"] = whatsapp_result
                        else:
                            logger.warning(
                                "[WhatsApp] Meeting link unavailable; skipping send."
                            )
                            result["whatsapp"] = {
                                "success": False,
                                "error": "MEETING_LINK_UNAVAILABLE",
                            }
                        if user_phone and not normalized_phone:
                            result["warning"] = (
                                "Phone number was not in E.164 format; text reminders were skipped."
                            )
                        return result
        return {
            "success": False,
            "error": "CALENDLY_API_ERROR",
            "status_code": resp.status_code,
            "body": resp.text,
            "message": "Calendly could not create the booking. Please try a different time.",
        }

    logger.info("[Calendly] API success %s: %s", resp.status_code, resp.text)
    data = resp.json()
    resource = data.get("resource") or data
    meeting_link = await _wait_for_meeting_link(
        resource.get("event"),
        headers,
    )
    result = {
        "success": True,
        "message": "Consultation booked successfully.",
        "date_display": _format_date_display(normalized_date),
        "weekday": weekday_display,
        "date_iso": normalized_date,
        "time_display": _format_time_display(time_24h),
        "time_24h": time_24h,
        "timezone": timezone_str,
        "invitee": {
            "uri": resource.get("uri"),
            "status": resource.get("status"),
            "email": resource.get("email"),
            "name": resource.get("name"),
            "timezone": resource.get("timezone"),
            "event": resource.get("event"),
            "cancel_url": resource.get("cancel_url"),
            "reschedule_url": resource.get("reschedule_url"),
        },
        "event_uri": resource.get("event"),
        "invitee_uri": resource.get("uri"),
    }
    whatsapp_context = {
        "first_name": _extract_first_name(user_name, user_email),
        "name": user_name or "",
        "email": user_email or "",
        "date": _format_date_display(normalized_date),
        "date_iso": normalized_date,
        "weekday": weekday_display,
        "time": _format_time_display(time_24h),
        "time_12h": _format_time_display(time_24h),
        "time_24h": time_24h,
        "timezone": timezone_str,
        "start_time_local": start_local.isoformat(),
        "reschedule_url": resource.get("reschedule_url") or "",
        "cancel_url": resource.get("cancel_url") or "",
        "meeting_link": meeting_link,
        "event_uri": resource.get("event") or "",
        "invitee_uri": resource.get("uri") or "",
    }
    if meeting_link:
        whatsapp_result = await _send_whatsapp_invite(
            user_phone,
            whatsapp_context,
        )
        if whatsapp_result is not None:
            result["whatsapp"] = whatsapp_result
    else:
        logger.warning("[WhatsApp] Meeting link unavailable; skipping send.")
        result["whatsapp"] = {
            "success": False,
            "error": "MEETING_LINK_UNAVAILABLE",
        }
    if user_phone and not normalized_phone:
        result["warning"] = "Phone number was not in E.164 format; text reminders were skipped."
    return result


@function_tool()
async def cancel_calendly_appointment(
    event_uri: Optional[str] = None,
    reason: Optional[str] = None,
) -> Dict[str, Any]:
    if not CALENDLY_API_KEY:
        return {
            "success": False,
            "error": "CALENDLY_API_NOT_CONFIGURED",
            "message": "Calendly API is not configured for cancellations.",
        }
    if not event_uri:
        return {
            "success": False,
            "error": "MISSING_EVENT_URI",
            "message": "Event URI is required to cancel the booking.",
        }

    event_uuid = _extract_scheduled_event_uuid(event_uri)
    if not event_uuid:
        return {
            "success": False,
            "error": "INVALID_EVENT_URI",
            "message": "Could not parse the scheduled event identifier.",
        }

    headers = {
        "Authorization": f"Bearer {CALENDLY_API_KEY}",
        "Content-Type": "application/json",
    }
    payload = {"reason": reason or "Cancelled by agent"}

    resp = await asyncio.to_thread(
        requests.post,
        f"https://api.example.com/scheduled_events/{event_uuid}/cancellation",
        headers=headers,
        json=payload,
        timeout=15,
    )
    if resp.status_code >= 400:
        return {
            "success": False,
            "error": "CALENDLY_API_ERROR",
            "status_code": resp.status_code,
            "body": resp.text,
            "message": "Calendly could not cancel the booking. Please try again.",
        }
    return {
        "success": True,
        "message": "Consultation cancelled successfully.",
        "event_uri": event_uri,
    }
