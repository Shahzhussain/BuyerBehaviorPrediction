"""Checks for website/auth.py. Run from the repo root: python -m website.test_auth"""

import tempfile
from pathlib import Path

from website.auth import sign_in, sign_up

with tempfile.TemporaryDirectory() as folder:
    path = Path(folder) / "users.json"
    assert sign_up(path, "amna_1", "correct horse", "correct horse") is None
    assert sign_up(path, "AMNA_1", "another pass", "another pass") == "That username is taken."
    assert sign_up(path, "ab", "long enough", "long enough") is not None  # username too short
    assert sign_up(path, "bad name!", "long enough", "long enough") is not None  # bad characters
    assert sign_up(path, "bilal", "short", "short") is not None  # password too short
    assert sign_up(path, "bilal", "long enough", "different!") is not None  # passwords differ
    assert sign_in(path, "AMNA_1", "correct horse") == "amna_1"  # username is not case sensitive
    assert sign_in(path, "amna_1", "wrong password") is None
    assert sign_in(path, "nobody", "correct horse") is None
    assert "correct horse" not in path.read_text(encoding="utf-8")  # only the hash is stored
print("auth checks passed")
