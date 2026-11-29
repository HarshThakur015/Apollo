"""Local JSON persistence for multi-chat history."""

import json
import time
import uuid
from pathlib import Path
from typing import Any

STORAGE_FILE = Path(__file__).parent / "chat_history.json"


def load_chats() -> dict[str, dict[str, Any]]:
    """Load all saved chats from local JSON file."""
    if not STORAGE_FILE.exists():
        return {}
    try:
        data = json.loads(STORAGE_FILE.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, OSError):
        return {}


def save_chats(chats: dict[str, dict[str, Any]]) -> None:
    """Persist all chats to local JSON file."""
    STORAGE_FILE.write_text(
        json.dumps(chats, indent=2, ensure_ascii=False), encoding="utf-8"
    )


def create_chat() -> dict[str, Any]:
    """Create a new empty chat session."""
    return {
        "id": uuid.uuid4().hex[:8],
        "title": "New Chat",
        "updated_at": time.time(),
        "messages": [],
    }

