"""
auth.py
-------
Authentication, account recovery, and account lifecycle management
for the Wellness Ledger app.
"""

import hashlib
import json
import os
import re
import secrets
import smtplib
import tempfile
from datetime import datetime, timedelta
from email.message import EmailMessage
from pathlib import Path
from zoneinfo import ZoneInfo


# -------------------------------------------------------------------
# FILES / SETTINGS
# -------------------------------------------------------------------

USERS_FILE = str(Path(__file__).resolve().parent / "users.json")
IST = ZoneInfo("Asia/Kolkata")

OTP_EXPIRY_MINUTES = 10
OTP_MAX_ATTEMPTS = 5
RECOVERY_TOKEN_EXPIRY_MINUTES = 10

LOGIN_MAX_ATTEMPTS = 5
LOGIN_LOCKOUT_MINUTES = 15

USERNAME_RE = re.compile(r"^[a-z0-9_.-]{3,30}$")
GMAIL_RE = re.compile(r"^[A-Za-z0-9._%+-]+@(gmail|googlemail)\.com$", re.IGNORECASE)


# -------------------------------------------------------------------
# BASIC HELPERS
# -------------------------------------------------------------------

def normalize_gmail(email: str) -> str:
    cleaned = str(email or "").strip().lower()
    if cleaned.endswith("@googlemail.com"):
        cleaned = cleaned[:-15] + "@gmail.com"
    return cleaned


def is_valid_gmail(email: str) -> bool:
    return bool(GMAIL_RE.match(str(email or "").strip()))


def is_valid_username(username: str) -> bool:
    return bool(USERNAME_RE.match(str(username or "").strip().lower()))


def _load() -> dict:
    if not os.path.exists(USERS_FILE):
        return {}

    try:
        with open(USERS_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def _save(data: dict) -> None:
    """Atomically write users.json so partial writes never corrupt user records."""
    target_path = Path(USERS_FILE)
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=str(target_path.parent), suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)
        os.replace(tmp_path, target_path)
    except Exception:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)
        raise


def _hash(password: str, salt: str) -> str:
    return hashlib.pbkdf2_hmac(
        "sha256",
        password.encode("utf-8"),
        salt.encode("utf-8"),
        100_000,
    ).hex()


def _hash_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _now() -> datetime:
    return datetime.now(IST)


# -------------------------------------------------------------------
# USER LOOKUP
# -------------------------------------------------------------------

def user_exists(username: str) -> bool:
    return str(username or "").strip().lower() in _load()


def _find_username_by_email(email: str, users: dict | None = None) -> str | None:
    users = users if users is not None else _load()
    target = normalize_gmail(email)

    for uname, rec in users.items():
        if normalize_gmail(rec.get("email", "")) == target:
            return uname

    return None


# -------------------------------------------------------------------
# ACCOUNT CREATION
# -------------------------------------------------------------------

def create_user(
    username: str,
    email: str,
    password: str,
) -> tuple[bool, str]:
    username = str(username or "").strip().lower()
    raw_email = str(email or "").strip()

    if not username or not raw_email or not password:
        return False, "Username, Gmail address, and password are all required."

    if not is_valid_username(username):
        return False, (
            "Username must be 3–30 characters using only letters, numbers, "
            "dots, underscores, or hyphens."
        )

    if not is_valid_gmail(raw_email):
        return False, "Please enter a valid Gmail address (must end in @gmail.com)."

    email_norm = normalize_gmail(raw_email)

    if len(password) < 8:
        return False, "Password should be at least 8 characters."

    users = _load()

    if username in users:
        return False, "That username is already taken."

    if _find_username_by_email(email_norm, users):
        return False, "That Gmail address is already registered — try logging in instead."

    salt = secrets.token_hex(16)

    users[username] = {
        "email": email_norm,
        "salt": salt,
        "hash": _hash(password, salt),
        "created": _now().isoformat(timespec="seconds"),
        "failed_logins": 0,
        "locked_until": None,
        "history": [],
    }

    _save(users)
    return True, "Account created."


# -------------------------------------------------------------------
# LOGIN & LOCKOUT PROTECTION
# -------------------------------------------------------------------

def verify_user(username: str, password: str) -> bool:
    users = _load()
    username = str(username or "").strip().lower()
    record = users.get(username)

    if not record or not password:
        return False

    locked_until_raw = record.get("locked_until")
    if locked_until_raw:
        try:
            locked_until = datetime.fromisoformat(locked_until_raw)
            if locked_until.tzinfo is None:
                locked_until = locked_until.replace(tzinfo=IST)
            if _now() < locked_until:
                return False
        except ValueError:
            record["locked_until"] = None

    expected_hash = record.get("hash", "")
    salt = record.get("salt", "")
    is_valid = bool(expected_hash and salt) and secrets.compare_digest(
        _hash(password, salt),
        expected_hash,
    )

    if is_valid:
        if record.get("failed_logins", 0) > 0 or record.get("locked_until"):
            record["failed_logins"] = 0
            record["locked_until"] = None
            _save(users)
        return True

    attempts = int(record.get("failed_logins", 0)) + 1
    record["failed_logins"] = attempts
    if attempts >= LOGIN_MAX_ATTEMPTS:
        record["locked_until"] = (
            _now() + timedelta(minutes=LOGIN_LOCKOUT_MINUTES)
        ).isoformat()
    _save(users)
    return False


def login(
    identifier: str,
    password: str,
) -> tuple[bool, str | None]:
    identifier = str(identifier or "").strip()
    if not identifier or not password:
        return False, None

    if "@" in identifier:
        username = _find_username_by_email(identifier)
        if not username:
            return False, None
    else:
        username = identifier.lower()

    if verify_user(username, password):
        return True, username

    return False, None


# -------------------------------------------------------------------
# ACCOUNT DELETION
# -------------------------------------------------------------------

def delete_user(username: str, password: str | None = None) -> tuple[bool, str]:
    """Verify password (when supplied) and remove user credentials from users.json."""
    username = str(username or "").strip().lower()
    if not username:
        return False, "Username is required to delete an account."

    if password is not None:
        if not password or not verify_user(username, password):
            return False, "Incorrect password. Account was not deleted."

    users = _load()
    if username not in users:
        return False, "Account not found."

    users.pop(username, None)
    _save(users)
    return True, "Account credentials deleted."


# -------------------------------------------------------------------
# EMAIL CREDENTIALS & SENDING
# -------------------------------------------------------------------

def _get_email_credentials() -> tuple[str | None, str | None]:
    sender = os.getenv("WL_EMAIL_ADDRESS")
    app_password = os.getenv("WL_EMAIL_APP_PASSWORD")

    env_path = Path(__file__).resolve().parent / ".env"
    if (not sender or not app_password) and env_path.exists():
        for line in env_path.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line or line.startswith("#") or "=" not in line:
                continue
            k, v = line.split("=", 1)
            k = k.strip()
            v = v.strip().strip('"').strip("'")
            if k == "WL_EMAIL_ADDRESS" and not sender:
                sender = v
            elif k == "WL_EMAIL_APP_PASSWORD" and not app_password:
                app_password = v

    if not sender or not app_password:
        try:
            import streamlit as st
            sender = sender or st.secrets.get("WL_EMAIL_ADDRESS")
            app_password = app_password or st.secrets.get("WL_EMAIL_APP_PASSWORD")
        except Exception:
            pass

    if sender:
        sender = sender.strip()
    if app_password:
        app_password = app_password.replace(" ", "").strip()

    return sender, app_password


def _send_email(
    recipient: str,
    subject: str,
    body: str,
) -> tuple[bool, str]:
    sender, app_password = _get_email_credentials()

    if not sender or not app_password:
        return False, (
            "Email service is not configured yet. Add WL_EMAIL_ADDRESS and "
            "WL_EMAIL_APP_PASSWORD to a .env file or .streamlit/secrets.toml."
        )

    message = EmailMessage()
    message["Subject"] = subject
    message["From"] = sender
    message["To"] = recipient
    message.set_content(body)

    try:
        with smtplib.SMTP("smtp.gmail.com", 587, timeout=15) as server:
            server.starttls()
            server.login(sender, app_password)
            server.send_message(message)
        return True, ""
    except smtplib.SMTPAuthenticationError:
        return False, (
            "Gmail rejected the sender login. Make sure WL_EMAIL_APP_PASSWORD is a "
            "16-character Google App Password (not your regular Gmail password)."
        )
    except Exception as exc:
        return False, f"Could not send verification email: {exc}"


# -------------------------------------------------------------------
# OTP RECOVERY
# -------------------------------------------------------------------

def request_recovery_otp(email: str) -> tuple[bool, str]:
    raw_email = str(email or "").strip()
    generic_message = (
        "If an account exists for this Gmail address, "
        "a verification code has been sent."
    )

    if not is_valid_gmail(raw_email):
        return False, "Please enter a valid Gmail address (ending in @gmail.com)."

    email_norm = normalize_gmail(raw_email)
    users = _load()
    username = _find_username_by_email(email_norm, users)
    if not username:
        return True, generic_message

    record = users[username]
    otp = f"{secrets.randbelow(1_000_000):06d}"
    otp_salt = secrets.token_hex(16)

    record["recovery"] = {
        "otp_hash": _hash(otp, otp_salt),
        "otp_salt": otp_salt,
        "otp_expires": (_now() + timedelta(minutes=OTP_EXPIRY_MINUTES)).isoformat(),
        "otp_attempts": 0,
    }

    _save(users)

    body = f"""
Hello,

We received a request to recover your Wellness Ledger account.

Your verification code is:

{otp}

This code expires in {OTP_EXPIRY_MINUTES} minutes.

If you did not request account recovery, you can safely ignore
this email.

— Wellness Ledger
""".strip()

    sent, err_msg = _send_email(
        email_norm,
        "Wellness Ledger — Account Recovery OTP",
        body,
    )

    if not sent:
        users = _load()
        if username in users:
            users[username].pop("recovery", None)
            _save(users)
        return False, err_msg

    return True, generic_message


# -------------------------------------------------------------------
# OTP VERIFICATION
# -------------------------------------------------------------------

def verify_recovery_otp(
    email: str,
    otp: str,
) -> tuple[bool, str | None]:
    email_norm = normalize_gmail(email)
    otp = str(otp or "").strip()

    users = _load()
    username = _find_username_by_email(email_norm, users)
    if not username:
        return False, None

    record = users.get(username)
    if not record:
        return False, None

    recovery = record.get("recovery")
    if not recovery:
        return False, None

    attempts = int(recovery.get("otp_attempts", 0))
    if attempts >= OTP_MAX_ATTEMPTS:
        record.pop("recovery", None)
        _save(users)
        return False, None

    try:
        expires = datetime.fromisoformat(recovery["otp_expires"])
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=IST)
    except (KeyError, ValueError):
        record.pop("recovery", None)
        _save(users)
        return False, None

    if _now() > expires:
        record.pop("recovery", None)
        _save(users)
        return False, None

    expected_hash = recovery.get("otp_hash")
    otp_salt = recovery.get("otp_salt")
    if not expected_hash or not otp_salt:
        record.pop("recovery", None)
        _save(users)
        return False, None

    actual_hash = _hash(otp, otp_salt)
    if not secrets.compare_digest(actual_hash, expected_hash):
        recovery["otp_attempts"] = attempts + 1
        if recovery["otp_attempts"] >= OTP_MAX_ATTEMPTS:
            record.pop("recovery", None)
        _save(users)
        return False, None

    recovery_token = secrets.token_urlsafe(32)
    record["recovery"] = {
        "recovery_token_hash": _hash_token(recovery_token),
        "recovery_token_expires": (
            _now() + timedelta(minutes=RECOVERY_TOKEN_EXPIRY_MINUTES)
        ).isoformat(),
    }

    _save(users)
    return True, recovery_token


# -------------------------------------------------------------------
# RECOVERY TOKEN VALIDATION
# -------------------------------------------------------------------

def _validate_recovery_token(
    email: str,
    recovery_token: str,
) -> str | None:
    email_norm = normalize_gmail(email)
    if not email_norm or not recovery_token:
        return None

    users = _load()
    username = _find_username_by_email(email_norm, users)
    if not username:
        return None

    record = users.get(username)
    if not record:
        return None

    recovery = record.get("recovery")
    if not recovery:
        return None

    stored_hash = recovery.get("recovery_token_hash")
    if not stored_hash:
        return None

    try:
        expires = datetime.fromisoformat(recovery["recovery_token_expires"])
        if expires.tzinfo is None:
            expires = expires.replace(tzinfo=IST)
    except (KeyError, ValueError):
        return None

    if _now() > expires:
        return None

    if not secrets.compare_digest(_hash_token(recovery_token), stored_hash):
        return None

    return username


# -------------------------------------------------------------------
# RECOVER USERNAME & RESET PASSWORD
# -------------------------------------------------------------------

def recover_username(
    email: str,
    recovery_token: str,
) -> tuple[bool, str | None]:
    username = _validate_recovery_token(email, recovery_token)
    if not username:
        return False, None

    users = _load()
    if username in users:
        users[username].pop("recovery", None)
        _save(users)

    return True, username


def reset_password(
    email: str,
    recovery_token: str,
    new_password: str,
) -> tuple[bool, str]:
    if len(new_password) < 8:
        return False, "Password should be at least 8 characters."

    username = _validate_recovery_token(email, recovery_token)
    if not username:
        return False, "Your recovery session has expired. Please request a new OTP."

    users = _load()
    record = users.get(username)
    if not record:
        return False, "Account no longer exists."

    if record.get("salt") and record.get("hash"):
        if secrets.compare_digest(_hash(new_password, record["salt"]), record["hash"]):
            return False, "New password must be different from your current password."

    salt = secrets.token_hex(16)
    record["salt"] = salt
    record["hash"] = _hash(new_password, salt)
    record["failed_logins"] = 0
    record["locked_until"] = None
    record.pop("recovery", None)

    _save(users)
    return True, "Password reset successfully."


# -------------------------------------------------------------------
# HISTORY
# -------------------------------------------------------------------

def add_history_entry(
    username: str,
    score: float,
    top_factor_label: str,
) -> None:
    users = _load()
    username = str(username or "").strip().lower()

    if username not in users:
        return

    users[username].setdefault("history", []).append(
        {
            "date": _now().isoformat(timespec="seconds"),
            "score": round(score, 1),
            "top_factor": top_factor_label,
        }
    )

    _save(users)


def get_history(username: str) -> list:
    users = _load()
    username = str(username or "").strip().lower()
    return users.get(username, {}).get("history", [])