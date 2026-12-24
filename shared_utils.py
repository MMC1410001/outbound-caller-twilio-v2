# shared_utils.py
import ast
import base64
import json
import logging
import re
import uuid
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any
import os
import yaml
from dotenv import load_dotenv
from datetime import datetime, timezone
import urllib.parse
import requests
import asyncio
from livekit.agents import JobContext
from livekit.agents.llm import function_tool
from livekit.agents.voice import AgentSession
from livekit.plugins.deepgram import STT
from livekit import api

# ----------------- Logging & Environment -----------------
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger("twilio")

load_dotenv()
os.environ["GOOGLE_APPLICATION_CREDENTIALS"] = "accounts_key.json"

# ----------------- Load YAML Prompt -----------------
with open("prompt.yaml", encoding="utf-8") as fh:
    loaded_data = yaml.safe_load(fh)
    SYSTEM_PROMPT: str = loaded_data.get("prompt")
    SYSTEM_GUARDRAILS: str = loaded_data.get("guardrails", "")

# ----------------- Environment Variables -----------------
LIVEKIT_API_KEY = os.getenv("LIVEKIT_API_KEY")
LIVEKIT_API_SECRET = os.getenv("LIVEKIT_API_SECRET")
DEEPGRAM_API_KEY = os.getenv("DEEPGRAM_API_KEY")
ELEVENLABS_API_KEY = os.getenv("ELEVENLABS_API_KEY")
ELEVENLABS_VOICE_ID = os.getenv("ELEVENLABS_VOICE_ID", "")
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
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")

if not LIVEKIT_API_KEY or not LIVEKIT_API_SECRET:
    raise RuntimeError("LIVEKIT_API_KEY and LIVEKIT_API_SECRET must be set as environment variables.")

if not DEEPGRAM_API_KEY:
    raise RuntimeError("DEEPGRAM_API_KEY must be set as an environment variable.")
if not ELEVENLABS_API_KEY:
    raise RuntimeError("ELEVENLABS_API_KEY must be set as an environment variable.")

# ---------------- MongoDB Configuration ----------------
MONGO_USER = os.getenv("MONGO_USER", "admin")
MONGO_PASS = os.getenv("MONGO_PASS", "AcmeaiPharma@123")
MONGO_HOST = os.getenv("MONGO_HOST", "203.0.113.10")
MONGO_PORT = int(os.getenv("MONGO_PORT", "27017"))
MONGO_DB = os.getenv("MONGO_DB", "acmevoice_db")
MONGO_AUTHDB = os.getenv("MONGO_AUTHDB", "admin")
MONGO_COLLECTION = os.getenv("MONGO_COLLECTION", "twilio_outbound_session")

_u = urllib.parse.quote_plus(MONGO_USER)
_p = urllib.parse.quote_plus(MONGO_PASS)
MONGO_URI = f"mongodb://{_u}:{_p}@{MONGO_HOST}:{MONGO_PORT}/{MONGO_DB}?authSource={MONGO_AUTHDB}"

# ----------------- Constants -----------------
NON_ANSWER_STATUSES = {"no-answer", "busy", "failed", "canceled"}

CONFIG_PATH = "assistant_config.json"
DEFAULT_CONFIG = {
    "voice": "hi-IN-Chirp3-HD-Despina",
    "language": "hi-IN",
    "speed": 0.95,
    "stability": 0.65,
    "similarity_boost": 0.75,
    "voice_id": "XopCoWNooN3d7LfWZyX5",
    "prompt": SYSTEM_PROMPT,
    "temperature": 0.2,
    "guardrails": SYSTEM_GUARDRAILS,
    "whatsapp_message": "Hi, we tried to reach you by phone. Reply here if you want to continue.",
    "whatsapp_no_response_timeout_sec": 12,
    "whatsapp_send_on_hangup_after_pickup": True
}

# --- Temporary in-memory playground store ---
playground_sessions = {}

# ----------------- Data Models -----------------
@dataclass
class Note:
    id: str
    role: str
    content: str
    timestamp: str
    language: Optional[str] = None

@dataclass
class UserData:
    ctx: Optional[JobContext] = None
    notes: List[Note] = field(default_factory=list)
    user_name: Optional[str] = None
    sip_attrs: Dict[str, str] = field(default_factory=dict)
    started_at: Optional[str] = None
    started_at_dt: Optional[datetime] = None
    greeted: bool = False
    sip_call_answered: Optional[asyncio.Event] = None
    config: Dict[str, Any] = field(default_factory=dict)
    greeted_at_dt: Optional[datetime] = None
    user_responded: bool = False
    last_user_transcript: Optional[str] = None
    whatsapp_attempted: bool = False
    whatsapp_sent: bool = False
    whatsapp_reason: Optional[str] = None
    no_response_task: Optional[asyncio.Task] = None
    last_call_status: Optional[str] = None
    disconnect_reason: Optional[str] = None

# ----------------- Helper Classes -----------------
class _SafeFormatDict(dict):
    def __missing__(self, key: str) -> str:
        return ""

# ----------------- Utility Functions -----------------
def _utcnow() -> datetime:
    """Timezone-aware UTC now (preferred over deprecated utcnow)."""
    return datetime.now(timezone.utc)

def _utc_iso(dt: Optional[datetime] = None) -> str:
    """ISO-8601 string with Z suffix (UTC)."""
    dt = dt or _utcnow()
    return dt.isoformat(timespec="seconds").replace("+00:00", "Z")

def _hms(total_seconds: int) -> str:
    """Format seconds to HH:MM:SS (hours can exceed 24)."""
    h, rem = divmod(total_seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"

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

def redact_email(email: Optional[str]) -> str:
    if not email:
        return ""
    if "@" not in email:
        return ""
    local, _, domain = email.partition("@")
    local = local.strip()
    domain = domain.strip()
    if not local or not domain:
        return ""
    if len(local) <= 2:
        redacted_local = "*" * len(local)
    else:
        redacted_local = f"{local[0]}{'*' * (len(local) - 2)}{local[-1]}"
    return f"{redacted_local}@{domain}"

def derive_name_from_email(email: Optional[str]) -> str:
    if not email or "@" not in email:
        return ""
    local = email.split("@", 1)[0].strip().lower()
    if not local:
        return ""
    local = re.sub(r"[^a-z]+", " ", local)
    tokens = [t for t in local.split() if t]
    if not tokens:
        return ""
    return " ".join(t.capitalize() for t in tokens)

def is_placeholder_email(email: Optional[str]) -> bool:
    if not email:
        return True
    lower = email.strip().lower()
    if "@" not in lower:
        return True
    local, _, domain = lower.partition("@")
    if not local or not domain or "." not in domain:
        return True
    if not re.match(r"^[a-z0-9._%+\-]+@[a-z0-9.\-]+\.[a-z]{2,}$", lower):
        return True
    placeholder_domains = {
        "example.com",
        "example.org",
        "example.net",
        "test.com",
        "test.org",
        "mailinator.com",
    }
    placeholder_locals = {
        "test",
        "user",
        "unknown",
        "noemail",
        "example",
        "dummy",
        "na",
        "n/a",
    }
    if domain in placeholder_domains:
        return True
    if local in placeholder_locals:
        return True
    return False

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

def _build_transcript_from_history(session: AgentSession[UserData]) -> List[Dict[str, Any]]:
    """Export full user/assistant turns from LiveKit history."""
    hist = session.history.to_dict()
    items = hist.get("items", [])
    transcript = []
    turn = 1
    for it in items:
        role = it.get("role")
        content = it.get("content")
        if role in ("user", "assistant") and content:
            transcript.append({
                "id": it.get("id"),
                "role": role,
                "text": content,
                "turn": turn,
            })
            turn += 1
    return transcript

# ----------------- Config Helpers -----------------
def load_config():
    if not os.path.exists(CONFIG_PATH):
        print("Config file not found. Creating from defaults.")
        try:
            with open(CONFIG_PATH, "w", encoding="utf-8") as f:
                json.dump(DEFAULT_CONFIG, f, indent=2)
        except Exception as e:
            print(f"Error creating config file: {e}")
        return DEFAULT_CONFIG
    try:
        with open(CONFIG_PATH, "r", encoding="utf-8") as f:
            data = f.read().strip()
            if not data:
                print("Config file empty, using defaults")
                return DEFAULT_CONFIG
            
            parsed = json.loads(data)
            if not parsed:
                print("Config file has no values. Using defaults.")
                return DEFAULT_CONFIG
            return {**DEFAULT_CONFIG, **parsed}
    except Exception as e:
        print(f"Error loading config: {e}")
        return DEFAULT_CONFIG

def save_config(config):
    with open(CONFIG_PATH, "w", encoding="utf-8") as f:
        json.dump(config, f, indent=2)

def get_config_for_room(room_name):
    """Fetch config for a given room - playground or saved config.json"""
    if room_name in playground_sessions:
        return playground_sessions[room_name]
    return load_config()

# ----------------- STT Setup -----------------
def create_stt():
    """Create a new STT instance for each agent session"""
    return STT(
        model="nova-3",
        language="multi",
        api_key=DEEPGRAM_API_KEY
    )

# ----------------- WhatsApp Functions -----------------
async def _send_whatsapp_template(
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

@function_tool
async def send_whatsapp_message(
    phone_number: str,
    message: str,
    reason: str = "",
) -> Dict[str, Any]:
    """Send a WhatsApp template message via Netcore."""
    context = {
        "message": message or "",
        "reason": reason or "",
        "phone": phone_number or "",
        "phone_number": phone_number or "",
    }
    result = await _send_whatsapp_template(phone_number, context)
    ok = bool(result and result.get("success"))
    return {"ok": ok, "result": result}

async def maybe_send_whatsapp(session: AgentSession[UserData], reason: str) -> None:
    """Send WhatsApp once per session if configured and possible."""
    ud = session.userdata
    if ud.whatsapp_attempted:
        return

    phone_number = (ud.sip_attrs or {}).get("sip.phoneNumber")
    if not phone_number:
        logger.warning("WhatsApp not sent (missing sip.phoneNumber), reason=%s", reason)
        return

    ud.whatsapp_attempted = True
    config = ud.config or load_config()
    message = (config.get("whatsapp_message") or "").strip()
    if not message:
        message = "Hi, we tried to reach you by phone. Reply here if you want to continue."

    result = await send_whatsapp_message(
        phone_number=phone_number,
        message=message,
        reason=reason,
    )
    if result.get("ok"):
        ud.whatsapp_sent = True
        ud.whatsapp_reason = reason
        logger.info("WhatsApp sent to %s (reason=%s)", phone_number, reason)
    else:
        logger.warning("WhatsApp send failed (reason=%s): %s", reason, result)

# ----------------- Call Tools -----------------
async def hangup_call(ctx: JobContext):
    """Hangup the telephony call by deleting the room"""
    try:
        lk_api = api.LiveKitAPI(
            url=os.getenv("LIVEKIT_URL"),
            api_key=LIVEKIT_API_KEY,
            api_secret=LIVEKIT_API_SECRET
        )
        
        await lk_api.room.delete_room(
            api.DeleteRoomRequest(room=ctx.room.name)
        )
        
        logger.info(f"[Hangup] Successfully deleted room: {ctx.room.name}")
        await lk_api.aclose()
    except Exception as e:
        logger.error(f"[Hangup] Failed to delete room: {e}")

@function_tool
async def end_call_tool(reason: str = "user_request") -> dict:
    """
    End the current call. Use this when:
    - User confirms wrong number
    - User says No after greeting
    - User wants to end the call
    Note: You should say 'Oh, I am really very sorry.' BEFORE calling this tool
    """
    logger.info(f"[EndCall] Tool called with reason: {reason}")
    
    from livekit.agents import get_job_context
    ctx = get_job_context()
    
    if ctx is None:
        logger.warning("[EndCall] No job context available")
        return {"success": False, "error": "No context"}
    
    # Wait for agent to finish speaking
    await asyncio.sleep(2)
    
    await hangup_call(ctx)
    return {"success": True, "reason": reason}
