"""Browser localStorage persistence for per-user multi-chat history."""

import json
import time
import uuid
from typing import Any

STORAGE_KEY = "apollo_chats"


def load_chats(local_storage: Any) -> dict[str, dict[str, Any]]:
    """Load all saved chats from the user's browser localStorage."""
    raw = local_storage.getItem(STORAGE_KEY)
    if not raw:
        return {}
    if isinstance(raw, dict):
        return raw
    try:
        data = json.loads(raw)
        return data if isinstance(data, dict) else {}
    except (json.JSONDecodeError, TypeError):
        return {}


def save_chats(local_storage: Any, chats: dict[str, dict[str, Any]]) -> None:
    """Persist all chats to the user's browser localStorage."""
    local_storage.setItem(STORAGE_KEY, json.dumps(chats, ensure_ascii=False))


def create_chat() -> dict[str, Any]:
    """Create a new empty chat session."""
    return {
        "id": uuid.uuid4().hex[:8],
        "title": "New Chat",
        "updated_at": time.time(),
        "messages": [],
    }
