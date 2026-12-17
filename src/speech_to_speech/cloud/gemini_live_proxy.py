"""OpenAI-Realtime-compatible server backed by Gemini Live: no models run on this machine.

Speaks the same ``/v1/realtime`` WebSocket protocol as ``speech-to-speech serve``,
so the browser demo and the Exotel phone bridge work unchanged, but speech
recognition, the reply and the voice all come from one Gemini Live session.

    uvicorn speech_to_speech.cloud.gemini_live_proxy:app --host 127.0.0.1 --port 8765

Environment: ``GEMINI_API_KEY`` (required), ``GEMINI_LIVE_MODEL`` (default
gemini-4-live), ``GEMINI_VOICE`` (a Gemini voice such as Kore or Charon),
``GEMINI_MAX_SESSIONS`` (default 10).
"""

from __future__ import annotations

import asyncio
import base64
import copy
import json
import logging
import os
import uuid
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import websockets
from fastapi import FastAPI, WebSocket, WebSocketDisconnect
from fastapi.responses import JSONResponse
from openai.types.realtime import RealtimeResponse

from speech_to_speech.utils.pcm_resampler import StreamingFIR

logger = logging.getLogger("gemini_live_proxy")

GEMINI_WS_URL = (
    "wss://generativelanguage.googleapis.com/ws/"
    "google.ai.generativelanguage.v1beta.GenerativeService.BidiGenerateContent"
)
DEFAULT_MODEL = "gemini-4-live"
GEMINI_OUTPUT_RATE = 24000
# speech-to-speech serve's native rate: clients that name no format get 16 kHz.
DEFAULT_RATE = 16000
OPENAI_DEFAULT_RATE = 24000
GEMINI_VOICES = {
    "Puck",
    "Charon",
    "Kore",
    "Fenrir",
    "Aoede",
    "Leda",
    "Orus",
    "Zephyr",
}
FEMALE_VOICE = "Kore"
MALE_VOICE = "Charon"
# Keys of a JSON schema that Gemini's OpenAPI-subset function parameters accept.
_SCHEMA_KEYS = {"type", "description", "properties", "required", "enum", "items", "nullable", "format"}


def _event_id() -> str:
    return f"event_{uuid.uuid4().hex}"


def _new_id(prefix: str) -> str:
    return f"{prefix}_{uuid.uuid4().hex[:24]}"


def gemini_voice(voice: str | None) -> str:
    """Map a requested voice (a Gemini name or a Kokoro id like hf_alpha) to a Gemini voice."""
    if voice in GEMINI_VOICES:
        return voice
    override = os.environ.get("GEMINI_VOICE", "").strip()
    if override in GEMINI_VOICES:
        return override
    # Kokoro ids: the second letter is the gender (hf_alpha female, hm_omega male).
    if voice and len(voice) > 2 and voice[2] == "_" and voice[1] == "m":
        return MALE_VOICE
    return FEMALE_VOICE


def gemini_schema(schema: Any) -> Any:
    """Reduce a JSON schema to the OpenAPI subset Gemini function declarations accept."""
    if isinstance(schema, list):
        return [gemini_schema(s) for s in schema]
    if not isinstance(schema, dict):
        return schema
    out: dict[str, Any] = {}
    for key, value in schema.items():
        if key not in _SCHEMA_KEYS:
            continue
        if key == "properties" and isinstance(value, dict):
            out[key] = {name: gemini_schema(sub) for name, sub in value.items()}
        elif key == "items":
            out[key] = gemini_schema(value)
        elif key == "type" and isinstance(value, list):
            # ["string", "null"] -> string + nullable
            types = [t for t in value if t != "null"]
            out["type"] = types[0] if types else "string"
            if "null" in value:
                out["nullable"] = True
        else:
            out[key] = value
    return out


def gemini_tools(tools: list[dict[str, Any]]) -> list[dict[str, Any]]:
    declarations = []
    for tool in tools:
        if tool.get("type", "function") != "function" or not tool.get("name"):
            continue
        decl: dict[str, Any] = {"name": tool["name"], "description": tool.get("description") or tool["name"]}
        params = gemini_schema(tool.get("parameters") or {})
        # Gemini rejects an object schema without properties: leave parameters out instead.
        if params.get("properties"):
            decl["parameters"] = params
        declarations.append(decl)
    return [{"functionDeclarations": declarations}] if declarations else []


def _format_rate(fmt: Any, current: int) -> int:
    if fmt is None:
        return current
    if isinstance(fmt, str):  # legacy "pcm16"
        return OPENAI_DEFAULT_RATE
    if isinstance(fmt, dict):
        return int(fmt.get("rate") or OPENAI_DEFAULT_RATE)
    return current


@dataclass
class SessionConfig:
    instructions: str = ""
    tools: list[dict[str, Any]] = field(default_factory=list)
    tool_choice: str = "auto"
    voice: str = ""
    in_rate: int = DEFAULT_RATE
    out_rate: int = DEFAULT_RATE
    # Gemini function declarations this proxy runs itself, plus a note for the system instructions.
    server_tools: list[dict[str, Any]] = field(default_factory=list)
    server_instructions: str = ""

    def setup_key(self) -> tuple:
        """What a live Gemini session was set up with; a change needs a new session."""
        return (self.instructions, json.dumps(self.tools, sort_keys=True), self.tool_choice, gemini_voice(self.voice))

    def apply(self, session: dict[str, Any]) -> None:
        if "instructions" in session and session["instructions"] is not None:
            self.instructions = str(session["instructions"])
        if "tools" in session and session["tools"] is not None:
            self.tools = list(session["tools"])
        if session.get("tool_choice") is not None:
            choice = session["tool_choice"]
            self.tool_choice = choice if isinstance(choice, str) else "auto"
        audio = session.get("audio") or {}
        inp, outp = audio.get("input") or {}, audio.get("output") or {}
        self.in_rate = _format_rate(inp.get("format", session.get("input_audio_format")), self.in_rate)
        self.out_rate = _format_rate(outp.get("format", session.get("output_audio_format")), self.out_rate)
        voice = outp.get("voice") or session.get("voice")
        if isinstance(voice, dict):
            voice = voice.get("id")
        if voice:
            self.voice = str(voice)

    def wire(self, session_id: str, model: str) -> dict[str, Any]:
        return {
            "type": "realtime",
            "object": "realtime.session",
            "id": session_id,
            "model": model,
            "instructions": self.instructions,
            "output_modalities": ["audio"],
            "audio": {
                "input": {
                    "format": {"type": "audio/pcm", "rate": self.in_rate},
                    "turn_detection": {"type": "server_vad", "create_response": True, "interrupt_response": True},
                    "transcription": {"model": model},
                },
                "output": {"format": {"type": "audio/pcm", "rate": self.out_rate}, "voice": self.voice or None},
            },
            "tools": self.tools,
            "tool_choice": self.tool_choice,
        }

    def gemini_setup(self, model: str) -> dict[str, Any]:
        setup: dict[str, Any] = {
            "model": f"models/{model}",
            "generationConfig": {
                "responseModalities": ["AUDIO"],
                "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": gemini_voice(self.voice)}}},
            },
            "inputAudioTranscription": {},
            "outputAudioTranscription": {},
            # Long calls: without compression a Live session stops after ~15 min of audio.
            "contextWindowCompression": {"slidingWindow": {}},
        }
        instructions = self.instructions + (self.server_instructions if self.server_tools else "")
        if instructions:
            setup["systemInstruction"] = {"parts": [{"text": instructions}]}
        declarations = []
        if self.tool_choice != "none":
            for group in gemini_tools(self.tools):
                declarations += group["functionDeclarations"]
        # Server-side tools (DeHaat data) are run by this proxy, whatever the client allows.
        client_names = {d["name"] for d in declarations}
        declarations += [d for d in self.server_tools if d["name"] not in client_names]
        if declarations:
            setup["tools"] = [{"functionDeclarations": declarations}]
        return {"setup": setup}


@dataclass
class _Response:
    id: str
    output_index: int = 0
    message_id: str | None = None
    message_open: bool = False
    transcript: str = ""
    audio_started: bool = False
    resampler: StreamingFIR | None = None
    output: list[dict[str, Any]] = field(default_factory=list)


class LiveTranslator:
    """Pure protocol translation for one client: no I/O, so it is unit-testable.

    ``on_client`` takes an OpenAI Realtime client event and returns
    ``(messages for Gemini, events for the client)``; ``on_gemini`` takes a
    Gemini Live server message and returns events for the client.
    """

    def __init__(
        self,
        model: str = DEFAULT_MODEL,
        server_tools: list[dict[str, Any]] | None = None,
        server_instructions: str = "",
    ) -> None:
        self.model = model
        self.session_id = _new_id("sess")
        self.conversation_id = _new_id("conv")
        self.cfg = SessionConfig(server_tools=list(server_tools or []), server_instructions=server_instructions)
        self.live_setup_key: tuple | None = None
        self.response: _Response | None = None
        self.pending_texts: list[str] = []
        self.tool_names: dict[str, str] = {}
        self.tool_response_sent = False
        self.drop_output = False
        self.user_item_id: str | None = None
        self.user_transcript = ""
        self.items: dict[str, dict[str, Any]] = {}
        self.history: list[tuple[str, str]] = []

    # ---------- session ----------
    def session_created(self) -> dict[str, Any]:
        return {
            "type": "session.created",
            "event_id": _event_id(),
            "session": self.cfg.wire(self.session_id, self.model),
        }

    def needs_new_live_session(self) -> bool:
        return self.live_setup_key is not None and self.live_setup_key != self.cfg.setup_key()

    def live_session_opened(self) -> list[dict[str, Any]]:
        """Record what the new Gemini session was set up with; return the setup plus seeded history."""
        self.live_setup_key = self.cfg.setup_key()
        messages = [self.cfg.gemini_setup(self.model)]
        if self.history:
            turns = [
                {"role": "user" if role == "user" else "model", "parts": [{"text": text}]}
                for role, text in self.history
            ]
            messages.append({"clientContent": {"turns": turns, "turnComplete": False}})
        return messages

    def live_session_closed(self) -> None:
        self.live_setup_key = None

    # ---------- client -> Gemini ----------
    def on_client(self, event: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        kind = event.get("type", "")
        handler = getattr(self, "_c_" + kind.replace(".", "_"), None)
        if handler is None:
            return [], []
        return handler(event)

    def _c_session_update(self, event):
        self.cfg.apply(event.get("session") or {})
        return [], [
            {"type": "session.updated", "event_id": _event_id(), "session": self.cfg.wire(self.session_id, self.model)}
        ]

    def _c_input_audio_buffer_append(self, event):
        audio = event.get("audio")
        if not audio:
            return [], []
        mime = f"audio/pcm;rate={self.cfg.in_rate}"
        return [{"realtimeInput": {"audio": {"data": audio, "mimeType": mime}}}], []

    def _c_conversation_item_create(self, event):
        item = copy.deepcopy(event.get("item") or {})
        item.setdefault("id", _new_id("item"))
        item_type = item.get("type", "message")
        gemini: list[dict[str, Any]] = []
        if item_type == "message":
            text = " ".join(
                str(part.get("text") or part.get("transcript") or "")
                for part in item.get("content") or []
                if isinstance(part, dict)
            ).strip()
            if text and item.get("role") in ("user", "system"):
                self.pending_texts.append(text)
                self.history.append(("user", text))
            elif text and item.get("role") == "assistant":
                self.history.append(("assistant", text))
        elif item_type == "function_call_output":
            call_id = item.get("call_id", "")
            output = item.get("output", "")
            try:
                parsed = json.loads(output) if isinstance(output, str) else output
            except ValueError:
                parsed = output
            response = parsed if isinstance(parsed, dict) else {"output": parsed}
            gemini.append(
                {
                    "toolResponse": {
                        "functionResponses": [
                            {"id": call_id, "name": self.tool_names.get(call_id, ""), "response": response}
                        ]
                    }
                }
            )
            self.tool_response_sent = True
        item["object"] = "realtime.item"
        item.setdefault("status", "completed")
        self.items[item["id"]] = item
        created = {"type": "conversation.item.created", "event_id": _event_id(), "previous_item_id": None, "item": item}
        return gemini, [created]

    def _c_response_create(self, event):
        params = event.get("response") or {}
        gemini: list[dict[str, Any]] = []
        texts = list(self.pending_texts)
        self.pending_texts.clear()
        if params.get("instructions") and not texts:
            texts.append(str(params["instructions"]))
        if texts:
            gemini.append(
                {
                    "clientContent": {
                        "turns": [{"role": "user", "parts": [{"text": "\n".join(texts)}]}],
                        "turnComplete": True,
                    }
                }
            )
        elif not self.tool_response_sent:
            # Nothing to answer yet: Gemini replies on its own when the user stops speaking.
            return [], []
        self.tool_response_sent = False
        client = self._start_response() if self.response is None else []
        return gemini, client

    def _c_response_cancel(self, event):
        if self.response is None:
            return [], []
        self.drop_output = True
        return [], self._finish_response("cancelled", reason="client_cancelled")

    def _c_conversation_item_truncate(self, event):
        item = self.items.get(event.get("item_id", ""))
        if item is not None and item.get("role") == "assistant":
            item["status"] = "incomplete"
        return [], []

    def _c_conversation_item_retrieve(self, event):
        item = self.items.get(event.get("item_id", ""))
        if item is None:
            return [], [self._error("conversation_item_not_found", "Item not found", event.get("event_id"))]
        return [], [{"type": "conversation.item.retrieved", "event_id": _event_id(), "item": item}]

    def _c_conversation_item_delete(self, event):
        item_id = event.get("item_id", "")
        self.items.pop(item_id, None)
        return [], [{"type": "conversation.item.deleted", "event_id": _event_id(), "item_id": item_id}]

    # ---------- Gemini -> client ----------
    def split_server_calls(self, msg: dict[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
        """Take out the tool calls this proxy runs itself; the rest go on to the client."""
        calls = (msg.get("toolCall") or {}).get("functionCalls") or []
        names = {d["name"] for d in self.cfg.server_tools}
        mine = [c for c in calls if c.get("name") in names]
        if not mine:
            return msg, []
        rest = [c for c in calls if c.get("name") not in names]
        msg = {k: v for k, v in msg.items() if k != "toolCall"}
        if rest:
            msg["toolCall"] = {"functionCalls": rest}
        return msg, mine

    def on_gemini(self, msg: dict[str, Any]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        content = msg.get("serverContent")
        if content:
            events += self._g_content(content)
        if msg.get("toolCall"):
            events += self._g_tool_call(msg["toolCall"])
        return events

    def _g_content(self, content: dict[str, Any]) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        text_in = (content.get("inputTranscription") or {}).get("text")
        if text_in:
            events += self._user_speech(text_in)
        if content.get("interrupted"):
            events += self._interrupted()
        if not self.drop_output:
            for part in (content.get("modelTurn") or {}).get("parts") or []:
                data = (part.get("inlineData") or {}).get("data")
                if data:
                    events += self._audio(data)
            text_out = (content.get("outputTranscription") or {}).get("text")
            if text_out:
                events += self._assistant_text(text_out)
        if content.get("turnComplete"):
            if self.drop_output:
                self.drop_output = False
            else:
                events += self._finish_user_turn()
                if self.response is not None:
                    events += self._finish_response("completed")
        return events

    def _user_speech(self, text: str) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if self.user_item_id is None:
            self.user_item_id = _new_id("item")
            self.user_transcript = ""
            # While the agent talks, Gemini's own "interrupted" decides barge-in.
            if self.response is None:
                events.append(
                    {
                        "type": "input_audio_buffer.speech_started",
                        "event_id": _event_id(),
                        "audio_start_ms": 0,
                        "item_id": self.user_item_id,
                    }
                )
        self.user_transcript += text
        events.append(
            {
                "type": "conversation.item.input_audio_transcription.delta",
                "event_id": _event_id(),
                "item_id": self.user_item_id,
                "content_index": 0,
                "delta": text,
            }
        )
        return events

    def _finish_user_turn(self) -> list[dict[str, Any]]:
        if self.user_item_id is None:
            return []
        item_id, text = self.user_item_id, self.user_transcript.strip()
        self.user_item_id, self.user_transcript = None, ""
        self.items[item_id] = {
            "id": item_id,
            "object": "realtime.item",
            "type": "message",
            "role": "user",
            "status": "completed",
            "content": [{"type": "input_audio", "transcript": text}],
        }
        if text:
            self.history.append(("user", text))
        return [
            {
                "type": "input_audio_buffer.speech_stopped",
                "event_id": _event_id(),
                "audio_end_ms": 0,
                "item_id": item_id,
            },
            {
                "type": "input_audio_buffer.committed",
                "event_id": _event_id(),
                "previous_item_id": None,
                "item_id": item_id,
            },
            {
                "type": "conversation.item.input_audio_transcription.completed",
                "event_id": _event_id(),
                "item_id": item_id,
                "content_index": 0,
                "transcript": text,
                "usage": {"type": "duration", "seconds": 0},
            },
        ]

    def _interrupted(self) -> list[dict[str, Any]]:
        events: list[dict[str, Any]] = []
        if self.user_item_id is None:
            self.user_item_id = _new_id("item")
            self.user_transcript = ""
        events.append(
            {
                "type": "input_audio_buffer.speech_started",
                "event_id": _event_id(),
                "audio_start_ms": 0,
                "item_id": self.user_item_id,
            }
        )
        if self.response is not None:
            events += self._finish_response("cancelled", reason="turn_detected")
        return events

    def _start_response(self) -> list[dict[str, Any]]:
        self.response = _Response(id=_new_id("resp"))
        return [{"type": "response.created", "event_id": _event_id(), "response": self._response_body("in_progress")}]

    def _open_message(self) -> list[dict[str, Any]]:
        events = self._start_response() if self.response is None else []
        r = self.response
        assert r is not None
        if r.message_open:
            return events
        r.message_id = _new_id("item")
        r.message_open = True
        r.resampler = StreamingFIR(GEMINI_OUTPUT_RATE, self.cfg.out_rate)
        item: dict[str, Any] = {
            "id": r.message_id,
            "object": "realtime.item",
            "type": "message",
            "role": "assistant",
            "status": "in_progress",
            "content": [],
        }
        events += [
            {
                "type": "response.output_item.added",
                "event_id": _event_id(),
                "response_id": r.id,
                "output_index": r.output_index,
                "item": item,
            },
            {
                "type": "response.content_part.added",
                "event_id": _event_id(),
                "response_id": r.id,
                "item_id": r.message_id,
                "output_index": r.output_index,
                "content_index": 0,
                "part": {"type": "audio", "audio": "", "transcript": ""},
            },
        ]
        return events

    def _audio(self, data_b64: str) -> list[dict[str, Any]]:
        events = self._open_message()
        r = self.response
        assert r is not None and r.resampler is not None
        pcm = np.frombuffer(base64.b64decode(data_b64), dtype=np.int16)
        out = r.resampler._process(pcm)
        r.audio_started = True
        if out.size:
            events.append(self._audio_delta(out))
        return events

    def _audio_delta(self, samples: np.ndarray) -> dict[str, Any]:
        r = self.response
        assert r is not None
        return {
            "type": "response.output_audio.delta",
            "event_id": _event_id(),
            "response_id": r.id,
            "item_id": r.message_id,
            "output_index": r.output_index,
            "content_index": 0,
            "delta": base64.b64encode(samples.astype("<i2").tobytes()).decode(),
        }

    def _assistant_text(self, text: str) -> list[dict[str, Any]]:
        events = self._open_message()
        r = self.response
        assert r is not None
        r.transcript += text
        events.append(
            {
                "type": "response.output_audio_transcript.delta",
                "event_id": _event_id(),
                "response_id": r.id,
                "item_id": r.message_id,
                "output_index": r.output_index,
                "content_index": 0,
                "delta": text,
            }
        )
        return events

    def _close_message(self, status: str) -> list[dict[str, Any]]:
        r = self.response
        if r is None or not r.message_open:
            return []
        events: list[dict[str, Any]] = []
        base = {"response_id": r.id, "item_id": r.message_id, "output_index": r.output_index, "content_index": 0}
        if r.audio_started and r.resampler is not None:
            tail = r.resampler._process(np.empty(0, dtype=np.int16), final=True)
            if tail.size and status == "completed":
                events.append(self._audio_delta(tail))
            events.append({"type": "response.output_audio.done", "event_id": _event_id(), **base})
        text = r.transcript.strip()
        events.append(
            {"type": "response.output_audio_transcript.done", "event_id": _event_id(), **base, "transcript": text}
        )
        item_status = "completed" if status == "completed" else "incomplete"
        item: dict[str, Any] = {
            "id": r.message_id,
            "object": "realtime.item",
            "type": "message",
            "role": "assistant",
            "status": item_status,
            "content": [{"type": "output_audio", "transcript": text}],
        }
        events += [
            {
                "type": "response.content_part.done",
                "event_id": _event_id(),
                **base,
                "part": {"type": "audio", "audio": "", "transcript": text},
            },
            {
                "type": "response.output_item.done",
                "event_id": _event_id(),
                "response_id": r.id,
                "output_index": r.output_index,
                "item": item,
            },
        ]
        self.items[item["id"]] = item
        if text:
            self.history.append(("assistant", text))
        r.output.append(item)
        r.output_index += 1
        r.message_open = False
        r.transcript, r.audio_started, r.resampler = "", False, None
        return events

    def _g_tool_call(self, tool_call: dict[str, Any]) -> list[dict[str, Any]]:
        events = self._start_response() if self.response is None else []
        events += self._close_message("completed")
        r = self.response
        assert r is not None
        for call in tool_call.get("functionCalls") or []:
            call_id = call.get("id") or _new_id("call")
            name = call.get("name", "")
            arguments = json.dumps(call.get("args") or {}, ensure_ascii=False)
            self.tool_names[call_id] = name
            item_id = _new_id("item")
            item: dict[str, Any] = {
                "id": item_id,
                "object": "realtime.item",
                "type": "function_call",
                "status": "in_progress",
                "call_id": call_id,
                "name": name,
                "arguments": "",
            }
            done_item = {**item, "status": "completed", "arguments": arguments}
            events += [
                {
                    "type": "response.output_item.added",
                    "event_id": _event_id(),
                    "response_id": r.id,
                    "output_index": r.output_index,
                    "item": item,
                },
                {
                    "type": "response.function_call_arguments.done",
                    "event_id": _event_id(),
                    "response_id": r.id,
                    "item_id": item_id,
                    "output_index": r.output_index,
                    "call_id": call_id,
                    "name": name,
                    "arguments": arguments,
                },
                {
                    "type": "response.output_item.done",
                    "event_id": _event_id(),
                    "response_id": r.id,
                    "output_index": r.output_index,
                    "item": done_item,
                },
            ]
            self.items[item_id] = done_item
            r.output.append(done_item)
            r.output_index += 1
        # Gemini now waits for the tool result; this response is done.
        events += self._finish_user_turn()
        events += self._finish_response("completed")
        return events

    def _finish_response(self, status: str, reason: str | None = None) -> list[dict[str, Any]]:
        events = self._close_message(status)
        body = self._response_body(status, reason)
        self.response = None
        events.append({"type": "response.done", "event_id": _event_id(), "response": body})
        return events

    def _response_body(self, status: str, reason: str | None = None) -> dict[str, Any]:
        r = self.response
        assert r is not None
        details = None
        if status != "in_progress":
            details = {"type": status, "reason": reason, "error": None}
        body = {
            "id": r.id,
            "object": "realtime.response",
            "status": status,
            "status_details": details,
            "conversation_id": self.conversation_id,
            "output_modalities": ["audio"],
            "audio": {"output": {"voice": self.cfg.voice or None}},
            "metadata": None,
            "output": list(r.output),
            "usage": {
                "input_tokens": 0,
                "output_tokens": 0,
                "total_tokens": 0,
                "input_token_details": {
                    "audio_tokens": 0,
                    "cached_tokens": 0,
                    "image_tokens": 0,
                    "text_tokens": 0,
                    "cached_tokens_details": {"audio_tokens": 0, "image_tokens": 0, "text_tokens": 0},
                },
                "output_token_details": {"audio_tokens": 0, "text_tokens": 0},
            },
        }
        # Same shape as the local server's responses (validated by the OpenAI SDK model).
        return RealtimeResponse.model_validate(body).model_dump()

    @staticmethod
    def _error(kind: str, message: str, event_id: str | None = None) -> dict[str, Any]:
        return {
            "type": "error",
            "event_id": _event_id(),
            "error": {"type": kind, "code": None, "message": message, "param": None, "event_id": event_id},
        }


async def _default_connect(api_key: str):
    return await websockets.connect(
        GEMINI_WS_URL, additional_headers={"x-goog-api-key": api_key}, max_size=None, ping_interval=20
    )


def _default_data():
    """DeHaat Redshift tools, when the connection is configured and not switched off (DEHAAT_TOOLS=0)."""
    from speech_to_speech.dehaat_data import redshift

    if os.environ.get("DEHAAT_TOOLS", "1") == "0" or not redshift.is_configured():
        return None
    return redshift.DehaatData()


def create_app(connect=_default_connect, data: Any = "auto") -> FastAPI:
    app = FastAPI(title="Gemini Live realtime proxy")
    model = os.environ.get("GEMINI_LIVE_MODEL", DEFAULT_MODEL)
    max_sessions = int(os.environ.get("GEMINI_MAX_SESSIONS", "10"))
    active = {"count": 0}
    if data == "auto":
        data = _default_data()
    server_tools: list[dict[str, Any]] = []
    server_instructions = ""
    if data is not None:
        from speech_to_speech.dehaat_data.redshift import DATA_INSTRUCTIONS, GEMINI_DECLARATIONS

        server_tools, server_instructions = GEMINI_DECLARATIONS, DATA_INSTRUCTIONS
        logger.info("DeHaat data tools enabled: %s", ", ".join(d["name"] for d in server_tools))

    @app.get("/")
    @app.get("/health")
    async def health():
        return {"status": "ok", "engine": "gemini-live", "model": model, "active_sessions": active["count"]}

    @app.post("/v1/realtime/calls")
    async def no_webrtc():
        return JSONResponse({"error": "WebRTC is not supported by the Gemini Live proxy; use WebSocket."}, 501)

    @app.websocket("/v1/realtime")
    async def realtime(ws: WebSocket):
        await ws.accept()
        api_key = os.environ.get("GEMINI_API_KEY", "")
        if active["count"] >= max_sessions or not api_key:
            message = "GEMINI_API_KEY is not set" if not api_key else f"All {max_sessions} session slots are in use."
            await ws.send_json(LiveTranslator._error("session_limit_reached" if api_key else "server_error", message))
            await ws.close(1008, message[:120])
            return
        active["count"] += 1
        tr = LiveTranslator(model, server_tools, server_instructions)
        send_lock = asyncio.Lock()
        live: dict[str, Any] = {"conn": None, "reader": None}

        async def to_client(events: list[dict[str, Any]]) -> None:
            async with send_lock:
                for event in events:
                    await ws.send_json(event)

        async def run_server_tools(conn, calls: list[dict[str, Any]]) -> None:
            responses = []
            for call in calls:
                name, args = call.get("name", ""), call.get("args") or {}
                result = await asyncio.to_thread(data.run_tool, name, args)
                logger.info("DeHaat tool %s(%s) -> %s", name, ", ".join(args), "error" if "error" in result else "ok")
                responses.append({"id": call.get("id"), "name": name, "response": result})
            try:
                await conn.send(json.dumps({"toolResponse": {"functionResponses": responses}}))
            except websockets.ConnectionClosed:
                pass

        async def reader(conn) -> None:
            try:
                async for raw in conn:
                    msg, calls = tr.split_server_calls(json.loads(raw))
                    if calls:
                        asyncio.create_task(run_server_tools(conn, calls))
                    await to_client(tr.on_gemini(msg))
            except websockets.ConnectionClosed:
                pass
            if live["conn"] is conn:  # closed by Gemini, not by a reconnect
                reason = getattr(conn, "close_reason", None) or "Gemini Live session ended"
                logger.warning("Gemini Live closed: %s", reason)
                live["conn"] = None
                tr.live_session_closed()
                await to_client([LiveTranslator._error("server_error", f"Gemini Live: {reason}")])

        async def close_live() -> None:
            conn, task = live["conn"], live["reader"]
            live["conn"] = live["reader"] = None
            tr.live_session_closed()
            if conn is not None:
                await conn.close()
            if task is not None:
                task.cancel()

        async def open_live():
            conn = await connect(api_key)
            setup, *seed = tr.live_session_opened()
            await conn.send(json.dumps(setup))
            reply = json.loads(await asyncio.wait_for(conn.recv(), 15))
            if "setupComplete" not in reply:
                raise RuntimeError(f"unexpected Gemini setup reply: {str(reply)[:200]}")
            for message in seed:
                await conn.send(json.dumps(message))
            live["conn"] = conn
            live["reader"] = asyncio.create_task(reader(conn))
            logger.info("Gemini Live session open (%s, voice %s)", model, gemini_voice(tr.cfg.voice))
            return conn

        try:
            await to_client([tr.session_created()])
            while True:
                event = await ws.receive_json()
                gemini_msgs, events = tr.on_client(event)
                await to_client(events)
                if tr.needs_new_live_session():
                    await close_live()
                # Open on the first session.update so the greeting is not delayed by setup.
                if live["conn"] is None and (gemini_msgs or event.get("type") == "session.update"):
                    try:
                        await open_live()
                    except Exception as exc:  # noqa: BLE001
                        logger.error("Gemini Live connect failed: %s", exc)
                        await to_client([LiveTranslator._error("server_error", f"Gemini Live connect failed: {exc}")])
                        continue
                for gemini_msg in gemini_msgs:
                    await live["conn"].send(json.dumps(gemini_msg))
        except (WebSocketDisconnect, RuntimeError):
            pass
        except websockets.ConnectionClosed as exc:
            logger.warning("Gemini Live send failed: %s", exc)
        finally:
            active["count"] -= 1
            await close_live()

    return app


logging.basicConfig(level=os.environ.get("LOG_LEVEL", "INFO"))
app = create_app()
