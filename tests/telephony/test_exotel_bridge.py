import asyncio
import base64
import csv
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from speech_to_speech.telephony import exotel_bridge
from speech_to_speech.telephony.exotel_bridge import (
    FRAME_BYTES,
    BridgeSettings,
    CallState,
    OutboundChunker,
    create_app,
    phone_to_pipeline,
    pipeline_to_phone,
)
from speech_to_speech.telephony.summarise import parse_summary, summarise


def _tone(rate: int, seconds: float) -> bytes:
    t = np.arange(int(rate * seconds)) / rate
    return (np.sin(2 * np.pi * 300 * t) * 8000).astype(np.int16).tobytes()


def _start_msg(name="Ramesh"):
    return {
        "event": "start",
        "sequence_number": 1,
        "stream_sid": "ST1",
        "start": {"stream_sid": "ST1", "call_sid": "CA_TEST", "custom_parameters": {"name": name}},
    }


class FakeClock:
    def __init__(self):
        self.now = 100.0

    def __call__(self):
        return self.now


def test_resample_round_trip_keeps_length_and_level():
    pcm16k = _tone(16000, 0.5)
    pcm8k = pipeline_to_phone(pcm16k, 8000)
    assert len(pcm8k) == len(pcm16k) // 2
    back = np.frombuffer(phone_to_pipeline(pcm8k, 8000), dtype=np.int16)
    assert len(back) * 2 == len(pcm16k)
    orig = np.frombuffer(pcm16k, dtype=np.int16).astype(float)
    assert abs(np.sqrt(np.mean(back.astype(float) ** 2)) - np.sqrt(np.mean(orig**2))) < 500
    assert pipeline_to_phone(pcm16k, 16000) == pcm16k


def test_chunker_emits_frame_aligned_payloads():
    chunker = OutboundChunker(16000)
    assert chunker.chunk_bytes == 3200
    chunks = chunker.push(b"\x01" * 7000) + chunker.flush()
    assert [len(c) for c in chunks] == [3200, 3200, 640]
    assert all(len(c) % FRAME_BYTES == 0 for c in chunks)


def test_start_sets_up_personalised_session_and_greeting():
    call = CallState(BridgeSettings())
    events = call.on_exotel(_start_msg(), known_calls={"CA_TEST": {"name": "Suresh", "phone": "+910000000000"}})
    assert call.call_sid == "CA_TEST" and call.stream_sid == "ST1"
    assert call.se_name == "Suresh" and call.phone == "+910000000000"
    assert [e["type"] for e in events] == ["session.update", "conversation.item.create", "response.create"]
    session = events[0]["session"]
    assert "Suresh" in session["instructions"]
    assert session["tools"][0]["name"] == "end_call"


def test_media_becomes_input_audio_append_at_pipeline_rate():
    call = CallState(BridgeSettings(phone_rate=8000))
    call.on_exotel(_start_msg(), {})
    pcm8k = _tone(8000, 0.1)
    (event,) = call.on_exotel({"event": "media", "media": {"payload": base64.b64encode(pcm8k).decode()}}, {})
    assert event["type"] == "input_audio_buffer.append"
    assert len(base64.b64decode(event["audio"])) == len(pcm8k) * 2


def test_agent_audio_becomes_exotel_media_and_barge_in_clears():
    call = CallState(BridgeSettings())
    call.on_exotel(_start_msg(), {})
    delta = {"type": "response.output_audio.delta", "delta": base64.b64encode(_tone(16000, 0.25)).decode()}
    out = call.on_realtime(delta) + call.on_realtime({"type": "response.output_audio.done"})
    assert out and all(m["event"] == "media" and m["stream_sid"] == "ST1" for m in out)
    assert all(len(base64.b64decode(m["media"]["payload"])) % FRAME_BYTES == 0 for m in out)
    assert call.on_realtime({"type": "input_audio_buffer.speech_started"}) == [{"event": "clear", "stream_sid": "ST1"}]


def test_end_call_hangs_up_after_goodbye_audio_plays():
    clock = FakeClock()
    call = CallState(BridgeSettings(), clock=clock)
    call.on_exotel(_start_msg(), {})
    call.on_realtime({"type": "response.created"})
    call.on_realtime({"type": "response.output_audio.delta", "delta": base64.b64encode(_tone(16000, 1.0)).decode()})
    call.on_realtime({"type": "response.function_call_arguments.done", "name": "end_call", "arguments": "{}"})
    call.on_realtime({"type": "response.done"})
    assert not call.should_hang_up()
    clock.now += 1.0 + exotel_bridge.HANGUP_GRACE_S + 0.01
    assert call.should_hang_up() and call.ended_reason == "agent_hangup"


def test_time_limit_hangs_up():
    clock = FakeClock()
    call = CallState(BridgeSettings(time_limit_s=10), clock=clock)
    call.on_exotel(_start_msg(), {})
    clock.now += 11
    assert call.should_hang_up() and call.ended_reason == "time_limit"


def test_transcript_collects_both_sides():
    call = CallState(BridgeSettings())
    call.on_realtime({"type": "response.output_audio_transcript.done", "transcript": "आज का दिन कैसा रहा?"})
    call.on_realtime({"type": "conversation.item.input_audio_transcription.completed", "transcript": "अच्छा रहा"})
    assert call.transcript == [
        {"role": "assistant", "text": "आज का दिन कैसा रहा?"},
        {"role": "user", "text": "अच्छा रहा"},
    ]


def test_parse_summary_handles_fences_and_bad_output():
    raw = (
        '```json\n{"work_summary": "Met 5 retailers.", "blockers": "stock", "mood": "good", "follow_up_needed": 1}\n```'
    )
    summary = parse_summary(raw)
    assert summary["blockers"] == ["stock"] and summary["follow_up_needed"] is True
    assert parse_summary("not json")["mood"] == "unknown"
    assert summarise([], chat=lambda m: "{}")["work_summary"] == ""


class FakeAgent:
    """Stands in for the speech-to-speech Realtime server."""

    def __init__(self):
        self.sent = []
        self.queue: asyncio.Queue = asyncio.Queue()

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        return False

    async def send(self, data):
        event = json.loads(data)
        self.sent.append(event)
        if event["type"] == "response.create":
            for reply in (
                {"type": "response.created"},
                {"type": "response.output_audio.delta", "delta": base64.b64encode(_tone(16000, 0.3)).decode()},
                {"type": "response.output_audio.done"},
                {"type": "response.output_audio_transcript.done", "transcript": "राम राम रमेश जी, धन्यवाद।"},
                {"type": "response.function_call_arguments.done", "name": "end_call", "arguments": "{}"},
                {"type": "response.done"},
            ):
                await self.queue.put(reply)

    def __aiter__(self):
        return self

    async def __anext__(self):
        return json.dumps(await self.queue.get())


def test_stream_end_to_end_saves_record(tmp_path, monkeypatch):
    monkeypatch.setattr(exotel_bridge, "HANGUP_GRACE_S", 0.0)
    agent = FakeAgent()
    summary_json = json.dumps(
        {
            "work_summary": "Visited retailers.",
            "blockers": [],
            "help_needed": "",
            "mood": "good",
            "follow_up_needed": False,
        }
    )
    app = create_app(
        BridgeSettings(calls_dir=tmp_path), chat=lambda messages: summary_json, connect=lambda url: agent, data=None
    )
    client = TestClient(app)
    media = []
    with client.websocket_connect("/exotel/stream") as ws:
        ws.send_text(json.dumps({"event": "connected"}))
        ws.send_text(json.dumps(_start_msg()))
        try:
            while True:
                media.append(json.loads(ws.receive_text()))
        except Exception:
            pass  # the bridge hangs up after the goodbye
    assert media and media[0]["event"] == "media"
    assert agent.sent[0]["type"] == "session.update"
    records = list(tmp_path.glob("*/CA_TEST.json"))
    assert len(records) == 1
    record = json.loads(records[0].read_text(encoding="utf-8"))
    assert record["ended_reason"] == "agent_hangup"
    assert record["se_name"] == "Ramesh"
    assert record["summary"]["mood"] == "good"
    rows = list(csv.DictReader((tmp_path / "checkins.csv").open(encoding="utf-8")))
    assert rows[0]["call_sid"] == "CA_TEST" and rows[0]["work_summary"] == "Visited retailers."


def test_status_callback_logs_missed_call_once(tmp_path):
    client = TestClient(create_app(BridgeSettings(calls_dir=tmp_path), chat=lambda m: "{}", data=None))
    body = {"CallSid": "CA_MISS", "EventType": "terminal", "Status": "no-answer"}
    assert client.post("/exotel/status", json=body).status_code == 200
    assert client.post("/exotel/status", json=body).status_code == 200
    assert len((tmp_path / "status_events.jsonl").read_text().splitlines()) == 1
    rows = list(csv.DictReader((tmp_path / "checkins.csv").open(encoding="utf-8")))
    assert [r["ended_reason"] for r in rows] == ["no-answer"]


def test_place_call_reports_missing_settings(tmp_path):
    client = TestClient(create_app(BridgeSettings(calls_dir=tmp_path), chat=lambda m: "{}", data=None))
    resp = client.post("/calls", json={"phone": "+910000000000", "name": "Ramesh"})
    assert resp.status_code == 500 and "EXOTEL_ACCOUNT_SID" in resp.json()["detail"]


@pytest.mark.parametrize(
    "body,expected", [('{"Call": {"Sid": "abc"}}', "abc"), ("<Call><Sid>xyz</Sid></Call>", "xyz"), ("", "")]
)
def test_parse_call_sid(body, expected):
    assert exotel_bridge._parse_call_sid(body) == expected
