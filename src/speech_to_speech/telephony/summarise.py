"""Summarise a finished check-in call with the LLM and store the call record.

Each call is written to ``<calls_dir>/<YYYY-MM-DD>/<call_sid>.json`` and appended
as one row to ``<calls_dir>/checkins.csv``. Field names follow the planned
``call_record`` table so the files can be loaded into it later.
"""

from __future__ import annotations

import csv
import json
import logging
import os
import re
from pathlib import Path
from typing import Any, Callable, cast

logger = logging.getLogger(__name__)

SUMMARY_KEYS = ("work_summary", "blockers", "help_needed", "mood", "follow_up_needed")
CSV_FIELDS = (
    "date",
    "call_sid",
    "se_name",
    "phone",
    "duration_seconds",
    "ended_reason",
    "mood",
    "work_summary",
    "blockers",
    "help_needed",
    "follow_up_needed",
)

_SUMMARY_PROMPT = """You summarise a phone check-in between DeHaat's AI assistant and a sales executive (SE).
Return ONLY a JSON object with these keys:
- "work_summary": one or two English sentences on what the SE did today (visits, retailers, orders).
- "blockers": list of short English strings, problems the SE mentioned (empty list if none).
- "help_needed": one English sentence on help requested from the manager, or "" if none.
- "mood": one of "good", "okay", "bad", "unknown".
- "follow_up_needed": true if a manager should act on something, else false.
Do not invent facts that are not in the transcript."""

ChatFn = Callable[[list[dict[str, str]]], str]


def empty_summary() -> dict[str, Any]:
    return {"work_summary": "", "blockers": [], "help_needed": "", "mood": "unknown", "follow_up_needed": False}


def format_transcript(transcript: list[dict[str, str]]) -> str:
    labels = {"user": "SE", "assistant": "Assistant"}
    return "\n".join(f"{labels.get(t['role'], t['role'])}: {t['text']}" for t in transcript if t.get("text"))


def parse_summary(raw: str) -> dict[str, Any]:
    """Pull the JSON object out of the model reply, tolerating code fences or extra text."""
    match = re.search(r"\{.*\}", raw or "", re.S)
    summary = empty_summary()
    if not match:
        return summary
    try:
        data = json.loads(match.group(0))
    except json.JSONDecodeError:
        return summary
    for key in SUMMARY_KEYS:
        if key in data:
            summary[key] = data[key]
    if not isinstance(summary["blockers"], list):
        summary["blockers"] = [str(summary["blockers"])] if summary["blockers"] else []
    summary["follow_up_needed"] = bool(summary["follow_up_needed"])
    return summary


def gemini_chat() -> ChatFn:
    """Chat function using the same OpenAI-compatible endpoint and key as run_hindi.sh."""
    from openai import OpenAI

    if os.environ.get("GEMINI_API_KEY"):
        client = OpenAI(
            api_key=os.environ["GEMINI_API_KEY"],
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        )
        model = os.environ.get("GEMINI_MODEL", "gemini-3.5-flash-lite")
    else:
        client = OpenAI(api_key=os.environ["OPENROUTER_API_KEY"], base_url="https://openrouter.ai/api/v1")
        model = os.environ.get("OPENROUTER_MODEL", "meta-llama/llama-3.1-8b-instruct")

    def chat(messages: list[dict[str, str]]) -> str:
        reply = client.chat.completions.create(model=model, messages=cast(Any, messages), timeout=60)
        return reply.choices[0].message.content or ""

    return chat


def summarise(transcript: list[dict[str, str]], chat: ChatFn) -> dict[str, Any]:
    text = format_transcript(transcript)
    if not text.strip():
        return empty_summary()
    try:
        raw = chat([{"role": "system", "content": _SUMMARY_PROMPT}, {"role": "user", "content": text}])
    except Exception:
        logger.exception("Call summary request failed")
        return empty_summary()
    return parse_summary(raw)


def save_call_record(record: dict[str, Any], calls_dir: Path) -> Path:
    """Write the call JSON and append its CSV row. Returns the JSON path."""
    date = record["started_at"][:10]
    day_dir = calls_dir / date
    day_dir.mkdir(parents=True, exist_ok=True)
    path = day_dir / f"{record['call_sid']}.json"
    path.write_text(json.dumps(record, ensure_ascii=False, indent=2), encoding="utf-8")

    summary = record.get("summary") or empty_summary()
    row = {
        "date": date,
        "call_sid": record["call_sid"],
        "se_name": record.get("se_name", ""),
        "phone": record.get("phone", ""),
        "duration_seconds": record.get("duration_seconds", 0),
        "ended_reason": record.get("ended_reason", ""),
        "mood": summary.get("mood", ""),
        "work_summary": summary.get("work_summary", ""),
        "blockers": "; ".join(map(str, summary.get("blockers") or [])),
        "help_needed": summary.get("help_needed", ""),
        "follow_up_needed": summary.get("follow_up_needed", False),
    }
    csv_path = calls_dir / "checkins.csv"
    new_file = not csv_path.exists()
    with csv_path.open("a", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=CSV_FIELDS)
        if new_file:
            writer.writeheader()
        writer.writerow(row)
    return path
