"""Local hidden-input credential setup, independent of PowerShell script policy."""

import getpass
import os
from pathlib import Path
import tempfile
import warnings


def save_key(value, path):
    value = value.strip()
    if not value or any(character.isspace() for character in value):
        raise ValueError("The API key must be a nonempty single value without whitespace.")
    path = Path(path)
    descriptor, temporary = tempfile.mkstemp(dir=path.parent, prefix=".riot-key-", suffix=".tmp")
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8", newline="\n") as stream:
            stream.write("RIOT_API_KEY=" + value + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, path)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


def configure_key():
    try:
        with warnings.catch_warnings():
            # Fail rather than falling back to a visible-input prompt.
            warnings.simplefilter("error", getpass.GetPassWarning)
            value = getpass.getpass("Paste Riot development API key (hidden input), then press Enter: ")
    except getpass.GetPassWarning:
        raise RuntimeError("Hidden input is unavailable. Run this command in an interactive PowerShell terminal.") from None
    except (EOFError, KeyboardInterrupt):
        raise RuntimeError("Key entry cancelled; credential file was not changed.") from None
    save_key(value, Path(__file__).resolve().parents[1]/".env.local")
    return {"saved": True, "message": "Saved to ignored .env.local. The key was not printed. Codex does not need restarting."}
