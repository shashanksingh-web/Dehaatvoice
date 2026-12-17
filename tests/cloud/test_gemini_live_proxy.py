import asyncio
import base64
import json

import numpy as np
from fastapi.testclient import TestClient

from speech_to_speech.cloud import gemini_live_proxy as glp
from speech_to_speech.cloud.gemini_live_proxy import LiveTranslator, gemini_tools, gemini_voice


def _types(events):
    return [e["type"] for e in events]


def _pcm24k_b64(seconds=0.1):
    return base64.b64encode(np.zeros(int(24000 * seconds), dtype=np.int16).tobytes()).decode()


def test_voice_mapping(monkeypatch):
    monkeypatch.delenv("GEMINI_VOICE", raising=False)
    assert gemini_voice("hf_alpha") == "Kore"
    assert gemini_voice("hm_omega") == "Charon"
    assert gemini_voice("Puck") == "Puck"
    monkeypatch.setenv("GEMINI_VOICE", "Aoede")
    assert gemini_voice("hf_alpha") == "Aoede"


def test_tools_drop_unsupported_schema_keys_and_empty_params():
    tools = gemini_tools(
        [
            {
                "type": "function",
                "name": "end_call",
                "description": "end",
                "parameters": {"type": "object", "properties": {}},
            },
            {
                "type": "function",
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "additionalProperties": False,
                    "properties": {"q": {"type": ["string", "null"], "description": "query"}},
                    "required": ["q"],
                },
            },
        ]
    )
    decls = tools[0]["functionDeclarations"]
    assert decls[0] == {"name": "end_call", "description": "end"}
    assert decls[1]["parameters"] == {
        "type": "object",
        "properties": {"q": {"type": "string", "nullable": True, "description": "query"}},
        "required": ["q"],
    }


def test_session_update_sets_rates_voice_and_setup():
    tr = LiveTranslator("m")
    gemini, events = tr.on_client(
        {
            "type": "session.update",
            "session": {
                "instructions": "हिंदी",
                "audio": {
                    "input": {"format": {"type": "audio/pcm", "rate": 24000}},
                    "output": {"format": {"type": "audio/pcm"}, "voice": "hm_omega"},
                },
                "tools": [{"type": "function", "name": "end_call", "parameters": {}}],
            },
        }
    )
    assert gemini == [] and _types(events) == ["session.updated"]
    assert (tr.cfg.in_rate, tr.cfg.out_rate) == (24000, 24000)
    setup = tr.live_session_opened()[0]["setup"]
    assert setup["systemInstruction"]["parts"][0]["text"] == "हिंदी"
    assert setup["generationConfig"]["speechConfig"]["voiceConfig"]["prebuiltVoiceConfig"]["voiceName"] == "Charon"
    assert setup["tools"][0]["functionDeclarations"][0]["name"] == "end_call"


def test_default_rate_is_16k_and_audio_append_forwards_rate():
    tr = LiveTranslator()
    gemini, _ = tr.on_client({"type": "input_audio_buffer.append", "audio": "AAAA"})
    assert gemini == [{"realtimeInput": {"audio": {"data": "AAAA", "mimeType": "audio/pcm;rate=16000"}}}]


def test_text_item_then_response_create_sends_complete_turn():
    tr = LiveTranslator()
    g1, e1 = tr.on_client(
        {
            "type": "conversation.item.create",
            "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "नमस्ते"}]},
        }
    )
    assert g1 == [] and _types(e1) == ["conversation.item.created"]
    g2, e2 = tr.on_client({"type": "response.create"})
    assert g2 == [{"clientContent": {"turns": [{"role": "user", "parts": [{"text": "नमस्ते"}]}], "turnComplete": True}}]
    assert _types(e2) == ["response.created"]


def test_response_create_with_nothing_pending_is_ignored():
    assert LiveTranslator().on_client({"type": "response.create"}) == ([], [])


def test_gemini_turn_becomes_realtime_response_with_resampled_audio():
    tr = LiveTranslator()  # 16 kHz output
    events = tr.on_gemini({"serverContent": {"inputTranscription": {"text": "आज ठीक रहा"}}})
    assert _types(events) == ["input_audio_buffer.speech_started", "conversation.item.input_audio_transcription.delta"]
    events = tr.on_gemini({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": _pcm24k_b64(0.5)}}]}}})
    events += tr.on_gemini({"serverContent": {"outputTranscription": {"text": "बहुत बढ़िया"}}})
    events += tr.on_gemini({"serverContent": {"turnComplete": True}})
    types = _types(events)
    assert types[:3] == ["response.created", "response.output_item.added", "response.content_part.added"]
    assert types.index("conversation.item.input_audio_transcription.completed") < types.index(
        "response.output_audio_transcript.done"
    )
    assert types[-1] == "response.done"
    audio = b"".join(base64.b64decode(e["delta"]) for e in events if e["type"] == "response.output_audio.delta")
    assert abs(len(audio) // 2 - 8000) <= 2  # 0.5 s at 16 kHz
    done = events[-1]["response"]
    assert done["status"] == "completed"
    assert done["output"][0]["content"][0]["transcript"] == "बहुत बढ़िया"
    user = next(e for e in events if e["type"] == "conversation.item.input_audio_transcription.completed")
    assert user["transcript"] == "आज ठीक रहा"


def test_tool_call_round_trip():
    tr = LiveTranslator()
    events = tr.on_gemini({"toolCall": {"functionCalls": [{"id": "c1", "name": "end_call", "args": {}}]}})
    args = next(e for e in events if e["type"] == "response.function_call_arguments.done")
    assert (args["call_id"], args["name"], args["arguments"]) == ("c1", "end_call", "{}")
    assert events[-1]["type"] == "response.done"
    assert events[-1]["response"]["output"][0]["type"] == "function_call"
    gemini, _ = tr.on_client(
        {
            "type": "conversation.item.create",
            "item": {"type": "function_call_output", "call_id": "c1", "output": '{"ok": true}'},
        }
    )
    assert gemini == [
        {"toolResponse": {"functionResponses": [{"id": "c1", "name": "end_call", "response": {"ok": True}}]}}
    ]
    gemini, events = tr.on_client({"type": "response.create"})
    assert gemini == [] and _types(events) == ["response.created"]


def test_interruption_cancels_response():
    tr = LiveTranslator()
    tr.on_gemini({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": _pcm24k_b64()}}]}}})
    events = tr.on_gemini({"serverContent": {"interrupted": True}})
    assert _types(events)[0] == "input_audio_buffer.speech_started"
    assert events[-1]["type"] == "response.done"
    assert events[-1]["response"]["status"] == "cancelled"
    assert events[-1]["response"]["output"][0]["status"] == "incomplete"


def test_client_cancel_drops_rest_of_turn():
    tr = LiveTranslator()
    tr.on_gemini({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": _pcm24k_b64()}}]}}})
    _, events = tr.on_client({"type": "response.cancel"})
    assert events[-1]["response"]["status"] == "cancelled"
    assert tr.on_gemini({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": _pcm24k_b64()}}]}}}) == []
    assert tr.on_gemini({"serverContent": {"turnComplete": True}}) == []
    assert tr.drop_output is False


def test_retrieve_unknown_item_reports_not_found_with_event_id():
    _, events = LiveTranslator().on_client(
        {"type": "conversation.item.retrieve", "item_id": "x", "event_id": "heard_x"}
    )
    assert events[0]["error"]["type"] == "conversation_item_not_found"
    assert events[0]["error"]["event_id"] == "heard_x"


def test_setup_change_needs_new_session_and_seeds_history():
    tr = LiveTranslator()
    tr.on_client({"type": "session.update", "session": {"instructions": "a"}})
    tr.live_session_opened()
    tr.history.append(("user", "पहला"))
    assert not tr.needs_new_live_session()
    tr.on_client({"type": "session.update", "session": {"instructions": "b"}})
    assert tr.needs_new_live_session()
    setup, seed = tr.live_session_opened()
    assert seed["clientContent"]["turns"] == [{"role": "user", "parts": [{"text": "पहला"}]}]
    assert seed["clientContent"]["turnComplete"] is False


class FakeGemini:
    """Stands in for the Gemini Live WebSocket: answers every complete turn with audio."""

    def __init__(self):
        self.sent = []
        self.queue: asyncio.Queue = asyncio.Queue()

    async def send(self, raw):
        msg = json.loads(raw)
        self.sent.append(msg)
        if "setup" in msg:
            await self.queue.put({"setupComplete": {}})
        elif msg.get("clientContent", {}).get("turnComplete"):
            await self.queue.put({"serverContent": {"modelTurn": {"parts": [{"inlineData": {"data": _pcm24k_b64()}}]}}})
            await self.queue.put({"serverContent": {"outputTranscription": {"text": "राम राम"}}})
            await self.queue.put({"serverContent": {"turnComplete": True}})

    async def recv(self):
        return json.dumps(await self.queue.get())

    def __aiter__(self):
        return self

    async def __anext__(self):
        msg = await self.queue.get()
        if msg is None:
            raise StopAsyncIteration
        return json.dumps(msg)

    async def close(self):
        await self.queue.put(None)


def test_websocket_end_to_end(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    fakes = []

    async def connect(api_key):
        assert api_key == "test-key"
        fakes.append(FakeGemini())
        return fakes[-1]

    client = TestClient(glp.create_app(connect=connect, data=None))
    with client.websocket_connect("/v1/realtime") as ws:
        assert ws.receive_json()["type"] == "session.created"
        ws.send_json({"type": "session.update", "session": {"instructions": "हिंदी"}})
        assert ws.receive_json()["type"] == "session.updated"
        ws.send_json(
            {
                "type": "conversation.item.create",
                "item": {"type": "message", "role": "user", "content": [{"type": "input_text", "text": "शुरू करें"}]},
            }
        )
        ws.send_json({"type": "response.create"})
        seen = []
        while not seen or seen[-1]["type"] != "response.done":
            seen.append(ws.receive_json())
    assert "response.output_audio.delta" in _types(seen)
    assert seen[-1]["response"]["output"][0]["content"][0]["transcript"] == "राम राम"
    assert len(fakes) == 1 and fakes[0].sent[0]["setup"]["systemInstruction"]["parts"][0]["text"] == "हिंदी"


def test_missing_key_is_reported(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    client = TestClient(glp.create_app(connect=None, data=None))
    with client.websocket_connect("/v1/realtime") as ws:
        assert "GEMINI_API_KEY" in ws.receive_json()["error"]["message"]
