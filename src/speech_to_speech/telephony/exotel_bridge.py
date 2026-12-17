"""Exotel <-> Realtime bridge for daily SE check-in calls.

Exotel dials the SE (``POST /calls`` -> Exotel ``Calls/connect``) and streams the
call audio to ``WS /exotel/stream``. Each call gets its own Realtime session on
the speech-to-speech server (Hindi STT -> LLM -> TTS). When the call ends the
transcript is summarised and saved under ``CALLS_DIR``.

Run with ``uvicorn speech_to_speech.telephony.exotel_bridge:app --port 8090``.
"""

from __future__ import annotations

import asyncio
import base64
import json
import logging
import os
import re
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional
from urllib.parse import quote

import numpy as np
from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from pydantic import BaseModel
from scipy.signal import resample_poly

from speech_to_speech.telephony.checkin_prompt import END_CALL_TOOL, checkin_instructions, opening_cue
from speech_to_speech.telephony.summarise import ChatFn, gemini_chat, save_call_record, summarise

logger = logging.getLogger(__name__)

PIPELINE_RATE = 16000  # the speech-to-speech server's native PCM16 rate
FRAME_BYTES = 320  # Exotel wants outbound payloads in multiples of 320 bytes
HANGUP_GRACE_S = 2.0


@dataclass
class BridgeSettings:
    s2s_url: str = "ws://127.0.0.1:8765/v1/realtime"
    calls_dir: Path = Path("calls")
    phone_rate: int = 16000
    public_base_url: str = ""
    account_sid: str = ""
    api_key: str = ""
    api_token: str = ""
    api_host: str = "api.in.exotel.com"
    caller_id: str = ""
    time_limit_s: int = 300

    @classmethod
    def from_env(cls) -> "BridgeSettings":
        env = os.environ.get
        return cls(
            s2s_url=env("S2S_URL", cls.s2s_url),
            calls_dir=Path(env("CALLS_DIR", "calls")),
            phone_rate=int(env("EXOTEL_SAMPLE_RATE", "16000")),
            public_base_url=env("PUBLIC_BASE_URL", "").rstrip("/"),
            account_sid=env("EXOTEL_ACCOUNT_SID", ""),
            api_key=env("EXOTEL_API_KEY", ""),
            api_token=env("EXOTEL_API_TOKEN", ""),
            api_host=env("EXOTEL_API_HOST", cls.api_host),
            caller_id=env("EXOTEL_CALLER_ID", ""),
            time_limit_s=int(env("CALL_TIME_LIMIT_S", "300")),
        )


# ── audio helpers ────────────────────────────────────────────────────────────


def _resample_pcm16(pcm: bytes, src: int, dst: int) -> bytes:
    if src == dst or not pcm:
        return pcm
    samples = np.frombuffer(pcm, dtype=np.int16).astype(np.float32)
    out = resample_poly(samples, dst, src)
    return np.clip(np.round(out), -32768, 32767).astype(np.int16).tobytes()


def phone_to_pipeline(pcm: bytes, phone_rate: int) -> bytes:
    return _resample_pcm16(pcm, phone_rate, PIPELINE_RATE)


def pipeline_to_phone(pcm: bytes, phone_rate: int) -> bytes:
    return _resample_pcm16(pcm, PIPELINE_RATE, phone_rate)


class OutboundChunker:
    """Groups assistant audio into ~100 ms payloads aligned to 320-byte frames."""

    def __init__(self, phone_rate: int) -> None:
        self.chunk_bytes = max(FRAME_BYTES, (phone_rate // 10 * 2) // FRAME_BYTES * FRAME_BYTES)
        self._buf = bytearray()

    def push(self, pcm: bytes) -> list[bytes]:
        self._buf.extend(pcm)
        out = []
        while len(self._buf) >= self.chunk_bytes:
            out.append(bytes(self._buf[: self.chunk_bytes]))
            del self._buf[: self.chunk_bytes]
        return out

    def flush(self) -> list[bytes]:
        if not self._buf:
            return []
        pad = (-len(self._buf)) % FRAME_BYTES
        data = bytes(self._buf) + b"\x00" * pad
        self._buf.clear()
        return [data]

    def clear(self) -> None:
        self._buf.clear()


# ── per-call state machine (no I/O, unit-tested) ─────────────────────────────


def _first(d: dict[str, Any], *keys: str) -> Any:
    for key in keys:
        if d.get(key) not in (None, ""):
            return d[key]
    return None


def _now_iso() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


@dataclass
class CallState:
    settings: BridgeSettings
    clock: Callable[[], float] = time.monotonic
    call_sid: str = ""
    stream_sid: str = ""
    se_name: str = ""
    se_email: str = ""
    se_context: str = ""
    phone: str = ""
    started_at: str = ""
    started_mono: float = 0.0
    transcript: list[dict[str, str]] = field(default_factory=list)
    end_requested: bool = False
    close_at: Optional[float] = None
    ended_reason: str = ""
    _seq: int = 0
    _chunk: int = 0
    _response_audio_bytes: int = 0
    _chunker: OutboundChunker = field(init=False)

    def __post_init__(self) -> None:
        self._chunker = OutboundChunker(self.settings.phone_rate)

    # Exotel -> Realtime
    def on_exotel(self, msg: dict[str, Any], known_calls: dict[str, dict[str, str]]) -> list[dict[str, Any]]:
        event = msg.get("event")
        if event == "start":
            start = msg.get("start") or {}
            self.stream_sid = _first(msg, "stream_sid", "streamSid") or _first(start, "stream_sid", "streamSid") or ""
            self.call_sid = _first(start, "call_sid", "callSid") or self.stream_sid or "unknown"
            params = _first(start, "custom_parameters", "customParameters") or {}
            known = known_calls.get(self.call_sid, {})
            self.se_name = known.get("name") or params.get("name") or ""
            self.se_email = known.get("email") or params.get("email") or ""
            self.se_context = known.get("context") or ""
            self.phone = known.get("phone") or _first(start, "to", "from") or ""
            self.started_at = _now_iso()
            self.started_mono = self.clock()
            return self.session_setup()
        if event == "media":
            payload = (msg.get("media") or {}).get("payload")
            if not payload:
                return []
            pcm = phone_to_pipeline(base64.b64decode(payload), self.settings.phone_rate)
            return [{"type": "input_audio_buffer.append", "audio": base64.b64encode(pcm).decode()}]
        if event == "stop":
            self.ended_reason = self.ended_reason or "caller_hangup"
        return []

    def session_setup(self) -> list[dict[str, Any]]:
        session = {
            "type": "realtime",
            "instructions": checkin_instructions(self.se_name, self.se_email, self.se_context),
            "tools": [END_CALL_TOOL],
            "tool_choice": "auto",
            "audio": {"input": {"turn_detection": {"type": "server_vad", "interrupt_response": True}}},
        }
        cue = {
            "type": "conversation.item.create",
            "item": {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": opening_cue(self.se_name)}],
            },
        }
        return [{"type": "session.update", "session": session}, cue, {"type": "response.create"}]

    # Realtime -> Exotel
    def on_realtime(self, event: dict[str, Any]) -> list[dict[str, Any]]:
        etype = event.get("type", "")
        out: list[dict[str, Any]] = []
        if etype == "response.output_audio.delta":
            pcm = pipeline_to_phone(base64.b64decode(event.get("delta", "")), self.settings.phone_rate)
            self._response_audio_bytes += len(pcm)
            out += [self._media(chunk) for chunk in self._chunker.push(pcm)]
        elif etype == "response.output_audio.done":
            out += [self._media(chunk) for chunk in self._chunker.flush()]
        elif etype == "input_audio_buffer.speech_started":
            self._chunker.clear()
            self._response_audio_bytes = 0
            if self.stream_sid:
                out.append({"event": "clear", "stream_sid": self.stream_sid})
        elif etype == "conversation.item.input_audio_transcription.completed":
            text = (event.get("transcript") or "").strip()
            if text:
                self.transcript.append({"role": "user", "text": text})
        elif etype == "response.output_audio_transcript.done":
            text = (event.get("transcript") or "").strip()
            if text:
                self.transcript.append({"role": "assistant", "text": text})
        elif etype == "response.function_call_arguments.done" and event.get("name") == "end_call":
            self.end_requested = True
        elif etype == "response.created":
            self._response_audio_bytes = 0
        elif etype == "response.done":
            out += [self._media(chunk) for chunk in self._chunker.flush()]
            if self.end_requested and self.close_at is None:
                speech_s = self._response_audio_bytes / (2 * self.settings.phone_rate)
                self.close_at = self.clock() + speech_s + HANGUP_GRACE_S
                self.ended_reason = "agent_hangup"
        elif etype == "error":
            logger.warning("Realtime error on call %s: %s", self.call_sid, event.get("error"))
        return out

    def _media(self, pcm: bytes) -> dict[str, Any]:
        self._seq += 1
        self._chunk += 1
        elapsed_ms = int((self.clock() - self.started_mono) * 1000)
        return {
            "event": "media",
            "stream_sid": self.stream_sid,
            "sequence_number": self._seq,
            "media": {"chunk": self._chunk, "timestamp": str(elapsed_ms), "payload": base64.b64encode(pcm).decode()},
        }

    def should_hang_up(self) -> bool:
        now = self.clock()
        if self.close_at is not None and now >= self.close_at:
            return True
        if self.started_mono and now - self.started_mono > self.settings.time_limit_s:
            self.ended_reason = self.ended_reason or "time_limit"
            return True
        return False

    def record(self, summary: dict[str, Any]) -> dict[str, Any]:
        return {
            "call_sid": self.call_sid,
            "stream_sid": self.stream_sid,
            "se_name": self.se_name,
            "se_email": self.se_email,
            "phone": self.phone,
            "started_at": self.started_at or _now_iso(),
            "ended_at": _now_iso(),
            "duration_seconds": round(self.clock() - self.started_mono) if self.started_mono else 0,
            "ended_reason": self.ended_reason or "unknown",
            "transcript": self.transcript,
            "summary": summary,
        }


# ── FastAPI app ──────────────────────────────────────────────────────────────


class CallRequest(BaseModel):
    phone: str
    name: str = ""
    # The SE's DeHaat email (sales_rep_email): their figures are loaded from Redshift for the call.
    email: str = ""


def _parse_call_sid(body: str) -> str:
    try:
        return json.loads(body)["Call"]["Sid"]
    except (ValueError, KeyError, TypeError):
        match = re.search(r"<Sid>([^<]+)</Sid>", body)
        return match.group(1) if match else ""


def _default_data():
    """DeHaat Redshift data for call context, when the connection is configured."""
    from speech_to_speech.dehaat_data import redshift

    return redshift.DehaatData() if redshift.is_configured() else None


def _default_connect(url: str):
    import websockets

    return websockets.connect(url, max_size=None)


def create_app(
    settings: Optional[BridgeSettings] = None,
    chat: Optional[ChatFn] = None,
    connect: Callable[[str], Any] = _default_connect,
    data: Any = "auto",
) -> FastAPI:
    settings = settings or BridgeSettings.from_env()
    if data == "auto":
        data = _default_data()
    app = FastAPI(title="DeHaat SE check-in calls")
    known_calls: dict[str, dict[str, str]] = {}
    streamed_calls: set[str] = set()
    seen_status: set[tuple[str, str]] = set()
    chat_holder: dict[str, Optional[ChatFn]] = {"chat": chat}

    def get_chat() -> ChatFn:
        chat_fn = chat_holder["chat"]
        if chat_fn is None:
            chat_fn = chat_holder["chat"] = gemini_chat()
        return chat_fn

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "public_base_url": settings.public_base_url, "phone_rate": settings.phone_rate}

    @app.post("/calls")
    async def place_call(req: CallRequest) -> dict[str, str]:
        required = {
            "EXOTEL_ACCOUNT_SID": settings.account_sid,
            "EXOTEL_API_KEY": settings.api_key,
            "EXOTEL_API_TOKEN": settings.api_token,
            "EXOTEL_CALLER_ID": settings.caller_id,
            "PUBLIC_BASE_URL": settings.public_base_url,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise HTTPException(500, f"Missing settings: {', '.join(missing)}")
        import httpx

        ws_base = re.sub(r"^http", "ws", settings.public_base_url)
        stream_url = f"{ws_base}/exotel/stream?sample-rate={settings.phone_rate}&name={quote(req.name[:40])}"
        email = req.email.strip().lower()
        if email:
            stream_url += f"&email={quote(email[:80])}"
        # Loaded before dialling, so the greeting is not delayed by the query.
        context = await asyncio.to_thread(data.checkin_context, email) if (email and data is not None) else ""
        form = {
            "From": req.phone,
            "CallerId": settings.caller_id,
            "StreamUrl": stream_url,
            "StreamType": "bidirectional",
            "TimeLimit": str(settings.time_limit_s + 30),
            "CustomField": req.name[:128],
            "StatusCallback": f"{settings.public_base_url}/exotel/status",
            "StatusCallbackContentType": "application/json",
            "StatusCallbackEvents[0]": "answered",
            "StatusCallbackEvents[1]": "terminal",
        }
        url = f"https://{settings.api_host}/v1/Accounts/{settings.account_sid}/Calls/connect"
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.post(
                url, data=form, auth=(settings.api_key, settings.api_token), headers={"Accept": "application/json"}
            )
        if resp.status_code >= 400:
            raise HTTPException(502, f"Exotel returned {resp.status_code}: {resp.text[:300]}")
        call_sid = _parse_call_sid(resp.text)
        if call_sid:
            known_calls[call_sid] = {"name": req.name, "phone": req.phone, "email": email, "context": context}
        logger.info(
            "Placed call %s to %s (%s)",
            call_sid or "?",
            req.name or "SE",
            "with DeHaat data" if context else "no DeHaat data",
        )
        return {"call_sid": call_sid}

    @app.post("/exotel/status")
    async def status(request: Request) -> dict[str, bool]:
        if "json" in request.headers.get("content-type", ""):
            body = await request.json()
        else:
            body = dict(await request.form())
        call_sid, event_type = str(body.get("CallSid", "")), str(body.get("EventType", "") or "final")
        if (call_sid, event_type) in seen_status:
            return {"ok": True}
        seen_status.add((call_sid, event_type))
        settings.calls_dir.mkdir(parents=True, exist_ok=True)
        entry = {"received_at": _now_iso(), **{k: v for k, v in body.items() if isinstance(v, (str, int, float, bool))}}
        with (settings.calls_dir / "status_events.jsonl").open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")
        status_value = str(body.get("Status", ""))
        if (
            event_type in ("terminal", "final")
            and call_sid
            and call_sid not in streamed_calls
            and status_value != "completed"
        ):
            # The SE never reached the agent (no-answer, busy, failed): still log a row.
            known = known_calls.get(call_sid, {})
            missed = CallState(settings)
            missed.call_sid, missed.se_name, missed.phone = call_sid, known.get("name", ""), known.get("phone", "")
            missed.ended_reason = status_value or "not_connected"
            save_call_record(missed.record({}), settings.calls_dir)
        return {"ok": True}

    @app.websocket("/exotel/stream")
    async def stream(phone_ws: WebSocket) -> None:
        await phone_ws.accept()
        call = CallState(settings)
        try:
            async with connect(settings.s2s_url) as agent_ws:
                await _bridge(phone_ws, agent_ws, call, known_calls, streamed_calls)
        except WebSocketDisconnect:
            call.ended_reason = call.ended_reason or "caller_hangup"
        except Exception:
            logger.exception("Call %s failed", call.call_sid or "?")
            call.ended_reason = call.ended_reason or "bridge_error"
        finally:
            try:
                await phone_ws.close()
            except Exception:
                pass
            if call.call_sid:
                summary = await asyncio.to_thread(summarise, call.transcript, get_chat())
                path = await asyncio.to_thread(save_call_record, call.record(summary), settings.calls_dir)
                logger.info("Saved call %s to %s", call.call_sid, path)

    return app


async def _bridge(phone_ws: WebSocket, agent_ws, call: CallState, known_calls, streamed_calls: set[str]) -> None:
    done = asyncio.Event()

    async def phone_to_agent() -> None:
        try:
            while not done.is_set():
                msg = json.loads(await phone_ws.receive_text())
                for event in call.on_exotel(msg, known_calls):
                    await agent_ws.send(json.dumps(event))
                if msg.get("event") == "start":
                    streamed_calls.add(call.call_sid)
                    logger.info("Call %s connected (%s)", call.call_sid, call.se_name or "SE")
                if msg.get("event") == "stop":
                    break
        except WebSocketDisconnect:
            call.ended_reason = call.ended_reason or "caller_hangup"
        finally:
            done.set()

    async def agent_to_phone() -> None:
        try:
            async for raw in agent_ws:
                event = json.loads(raw)
                if event.get("type") == "error" and "slot" in json.dumps(event.get("error", {})):
                    call.ended_reason = "agent_busy"
                    break
                for out in call.on_realtime(event):
                    await phone_ws.send_text(json.dumps(out))
        finally:
            done.set()

    async def watchdog() -> None:
        while not done.is_set():
            if call.should_hang_up():
                done.set()
                return
            await asyncio.sleep(0.25)

    tasks = [asyncio.create_task(t()) for t in (phone_to_agent, agent_to_phone, watchdog)]
    await done.wait()
    for task in tasks:
        task.cancel()
    await asyncio.gather(*tasks, return_exceptions=True)


app = create_app()
