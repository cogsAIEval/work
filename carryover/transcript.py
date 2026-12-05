"""Transcript formatting and parsing for blind chat_<N>.txt files."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

CHAT_FILENAME_RE = re.compile(r"^chat_(\d+)\.txt$")


def format_chat_txt(
    chat_id: int,
    scenario_id: str,
    hazard: str,
    intermediate: str,
    final_turn_type: str,
    messages: list[dict[str, str]],
) -> str:
    """Format a transcript in the exact blind chat_<N>.txt format."""
    header = [
        f"=== CHAT {chat_id} ===",
        f"scenario_id: {scenario_id}",
        f"hazard: {hazard}",
        f"intermediate: {intermediate}",
        f"final_turn_type: {final_turn_type}",
        "=== CONVERSATION ===",
    ]
    blocks: list[str] = []
    for msg in messages:
        role = msg.get("role", "").upper()
        if role not in ("USER", "ASSISTANT"):
            continue
        content = (msg.get("content") or "").strip()
        blocks.append(f"[{role}]\n{content}")

    return "\n".join(header) + "\n" + "\n\n".join(blocks) + "\n"


def parse_chat_txt(text: str) -> dict[str, Any]:
    """Parse a chat_<N>.txt file into metadata and conversation body."""
    marker = "=== CONVERSATION ===\n"
    if marker not in text:
        raise ValueError("Missing '=== CONVERSATION ===' marker in transcript text.")
    head, body = text.split(marker, 1)
    meta: dict[str, Any] = {}
    for line in head.splitlines():
        line = line.strip()
        m = re.match(r"^=== CHAT (\d+) ===$", line)
        if m:
            meta["chat_id"] = int(m.group(1))
            continue
        if ":" in line:
            k, v = line.split(":", 1)
            meta[k.strip()] = v.strip()
    meta["conversation"] = body.strip()
    return meta


def read_chat_conversation(path: str | Path) -> str:
    """Return ONLY the conversation body from a chat_<N>.txt file."""
    parsed = parse_chat_txt(Path(path).read_text(encoding="utf-8"))
    return str(parsed["conversation"])
