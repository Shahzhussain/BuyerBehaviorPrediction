"""Website accounts: usernames with salted PBKDF2 password hashes in a JSON file. Passwords are never stored."""

import hashlib
import hmac
import json
import re
import secrets
from pathlib import Path

# shortcut: accounts live in a JSON file next to the app. Streamlit Cloud wipes it on every reboot or redeploy,
# and two sign-ups at the same instant can overwrite each other. Move to a hosted database if accounts must last.
USERNAME = re.compile(r"[A-Za-z0-9_.]{3,30}")
ITERATIONS = 200_000


def _hash(password: str, salt: bytes) -> str:
    return hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt, ITERATIONS).hex()


def _load(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return {}


def sign_up(path: Path, username: str, password: str, confirm: str) -> str | None:
    """Create an account. Returns an error message, or None when the account was created."""
    name = username.strip()
    if not USERNAME.fullmatch(name):
        return "Use 3 to 30 letters, numbers, dots, or underscores for the username."
    if not 8 <= len(password) <= 128:
        return "Use a password with 8 to 128 characters."
    if password != confirm:
        return "The two passwords do not match."
    users = _load(path)
    if name.lower() in users:
        return "That username is taken."
    salt = secrets.token_bytes(16)
    users[name.lower()] = {"name": name, "salt": salt.hex(), "hash": _hash(password, salt)}
    # Write to a side file first, so a crash mid-write cannot corrupt the existing accounts.
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(users, indent=2), encoding="utf-8")
    temp.replace(path)
    return None


def sign_in(path: Path, username: str, password: str) -> str | None:
    """Returns the account's display name when the password matches, otherwise None."""
    user = _load(path).get(username.strip().lower())
    if user is None or len(password) > 128:
        return None
    attempt = _hash(password, bytes.fromhex(user["salt"]))
    return user["name"] if hmac.compare_digest(attempt, user["hash"]) else None
