import asyncio
import datetime as dt
import json

from fastapi.testclient import TestClient

from speech_to_speech.cloud import gemini_live_proxy as glp
from speech_to_speech.cloud.gemini_live_proxy import LiveTranslator
from speech_to_speech.dehaat_data.redshift import GEMINI_DECLARATIONS, DehaatData
from speech_to_speech.telephony.checkin_prompt import checkin_instructions

TODAY = dt.date.today()


class FakeData(DehaatData):
    """DehaatData with canned query results instead of Redshift (synthetic values)."""

    def __init__(self, rows_by_marker):
        super().__init__(connect=lambda: None)
        self.rows_by_marker = rows_by_marker
        self.queries = []

    def _rows(self, sql, params=()):
        self.queries.append((sql, params))
        for marker, rows in self.rows_by_marker.items():
            if marker in sql:
                return rows(params) if callable(rows) else rows
        return []


TOTALS = {
    "visits_today": 2,
    "dcs_visited_today": 2,
    "billed_today": 0,
    "collected_today": 15000,
    "visits_yesterday": 12,
    "dcs_visited_yesterday": 7,
    "billed_yesterday": 5000,
    "collected_yesterday": 310000,
    "billed_this_month": 103095,
    "collected_this_month": 140800,
    "visits_this_month": 68,
    "data_as_of": TODAY.isoformat(),
}
DCS = [
    {
        "partner_name": "Example Krishi Kendra",
        "overdue": 52000,
        "last_order_date": TODAY.isoformat(),
        "is_blocked": False,
    },
    {
        "partner_name": "Sample Agro Store",
        "overdue": 0,
        "last_order_date": (TODAY - dt.timedelta(days=45)).isoformat(),
        "is_blocked": False,
    },
    {"partner_name": "Test Beej Bhandar", "overdue": 9000, "last_order_date": None, "is_blocked": True},
]


def _se_data():
    return FakeData({"COUNT(DISTINCT CASE": [TOTALS], "ROW_NUMBER()": DCS})


def test_se_summary_aggregates_overdue_and_inactive_dcs():
    s = _se_data().se_summary("SE.One@agrevolution.in ")
    assert s["dcs_assigned"] == 3
    assert s["total_overdue"] == 61000 and s["dcs_with_overdue"] == 2
    assert s["top_overdue_dcs"][0] == {"dc": "Example Krishi Kendra", "overdue": 52000}
    assert s["dcs_no_order_30_days"] == 2  # one 45 days old, one never ordered
    assert s["collected_yesterday"] == 310000


def test_se_summary_lowercases_email_and_reports_unknown_se():
    data = FakeData({})
    assert "error" in data.se_summary("Nobody@agrevolution.in")
    assert data.queries[0][1] == ("nobody@agrevolution.in",)
    assert "error" in data.se_summary("")


def test_dc_info_matches_every_word_and_falls_back_to_all_dcs():
    def dc_rows(params):
        # Only the network-wide search (no SE email in params) finds the DC.
        return [] if params[-1] == "se@agrevolution.in" else [{"dc": "Example Krishi Kendra", "total_overdue": 52000}]

    data = FakeData({"FROM dc_datamart": dc_rows})
    result = data.run_tool("dehaat_dc_info", {"dc_name": "example krishi", "se_email": "SE@agrevolution.in"})
    assert result["matches"][0]["dc"] == "Example Krishi Kendra"
    first_sql, first_params = data.queries[0]
    assert first_sql.count("ILIKE %s") == 2 and first_params[:2] == ("%example%", "%krishi%")
    assert "LIMIT 3" in first_sql


def test_run_tool_turns_failures_into_a_short_error():
    class Broken(DehaatData):
        def _rows(self, sql, params=()):
            raise ConnectionError("network down")

    result = Broken(connect=lambda: None).run_tool("dehaat_se_summary", {"se_email": "a@b.in"})
    assert result == {"error": "DeHaat data is unavailable right now (ConnectionError)"}
    assert "error" in Broken(connect=lambda: None).run_tool("unknown_tool", {})


def test_checkin_context_and_instructions():
    context = _se_data().checkin_context("se@agrevolution.in")
    assert "Yesterday: 12 visits to 7 DCs" in context and "₹310,000" in context
    assert "Example Krishi Kendra (₹52,000)" in context
    text = checkin_instructions("रमेश", "se@agrevolution.in", context)
    assert context in text and "se@agrevolution.in" in text
    assert checkin_instructions("रमेश") == checkin_instructions("रमेश", "", "")  # unchanged without data
    assert FakeData({}).checkin_context("x@y.in") == ""


def test_server_tools_are_declared_and_split_from_client_tools():
    tr = LiveTranslator(server_tools=GEMINI_DECLARATIONS, server_instructions="\nDATA")
    tr.on_client(
        {
            "type": "session.update",
            "session": {
                "instructions": "हिंदी",
                "tool_choice": "auto",
                "tools": [{"type": "function", "name": "end_call", "parameters": {}}],
            },
        }
    )
    setup = tr.live_session_opened()[0]["setup"]
    names = [d["name"] for d in setup["tools"][0]["functionDeclarations"]]
    assert names == ["end_call", "dehaat_se_summary", "dehaat_dc_info", "dehaat_find_se"]
    assert setup["systemInstruction"]["parts"][0]["text"] == "हिंदी\nDATA"
    msg, mine = tr.split_server_calls(
        {
            "toolCall": {
                "functionCalls": [
                    {"id": "1", "name": "dehaat_dc_info", "args": {"dc_name": "x"}},
                    {"id": "2", "name": "end_call", "args": {}},
                ]
            }
        }
    )
    assert [c["id"] for c in mine] == ["1"]
    assert msg == {"toolCall": {"functionCalls": [{"id": "2", "name": "end_call", "args": {}}]}}
    msg, mine = tr.split_server_calls({"toolCall": {"functionCalls": [{"id": "1", "name": "dehaat_find_se"}]}})
    assert msg == {} and len(mine) == 1


class ToolCallingGemini:
    """Fake Gemini Live: asks for a DeHaat lookup, then speaks once it gets the result."""

    def __init__(self):
        self.sent = []
        self.queue: asyncio.Queue = asyncio.Queue()

    async def send(self, raw):
        msg = json.loads(raw)
        self.sent.append(msg)
        if "setup" in msg:
            await self.queue.put({"setupComplete": {}})
        elif msg.get("clientContent", {}).get("turnComplete"):
            await self.queue.put(
                {
                    "toolCall": {
                        "functionCalls": [
                            {"id": "t1", "name": "dehaat_se_summary", "args": {"se_email": "se@agrevolution.in"}}
                        ]
                    }
                }
            )
        elif "toolResponse" in msg:
            await self.queue.put({"serverContent": {"outputTranscription": {"text": "कल बारह विज़िट हुए"}}})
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


def test_proxy_runs_dehaat_tools_itself(monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    gemini = ToolCallingGemini()

    async def connect(api_key):
        return gemini

    client = TestClient(glp.create_app(connect=connect, data=_se_data()))
    with client.websocket_connect("/v1/realtime") as ws:
        ws.receive_json()
        ws.send_json({"type": "session.update", "session": {"instructions": "हिंदी"}})
        ws.receive_json()
        ws.send_json(
            {
                "type": "conversation.item.create",
                "item": {
                    "type": "message",
                    "role": "user",
                    "content": [{"type": "input_text", "text": "मेरा कल का काम?"}],
                },
            }
        )
        ws.send_json({"type": "response.create"})
        seen = []
        while not seen or seen[-1]["type"] != "response.done":
            seen.append(ws.receive_json())
    types = [e["type"] for e in seen]
    assert "response.function_call_arguments.done" not in types  # the client never sees DeHaat tool calls
    assert seen[-1]["response"]["output"][0]["content"][0]["transcript"] == "कल बारह विज़िट हुए"
    tool_response = next(m for m in gemini.sent if "toolResponse" in m)["toolResponse"]["functionResponses"][0]
    assert tool_response["id"] == "t1" and tool_response["response"]["visits_yesterday"] == 12


def test_place_call_loads_se_data_before_dialling(monkeypatch, tmp_path):
    import httpx

    from speech_to_speech.telephony.exotel_bridge import BridgeSettings, CallState, create_app

    posted = {}

    class FakeResponse:
        status_code = 200
        text = '{"Call": {"Sid": "CA123"}}'

    class FakeClient:
        def __init__(self, *a, **k):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *exc):
            return False

        async def post(self, url, data=None, auth=None, headers=None):
            posted.update(url=url, form=data)
            return FakeResponse()

    monkeypatch.setattr(httpx, "AsyncClient", FakeClient)
    settings = BridgeSettings(
        calls_dir=tmp_path,
        account_sid="sid",
        api_key="k",
        api_token="t",
        caller_id="0800",
        public_base_url="https://example.trycloudflare.com",
    )
    app = create_app(settings, chat=lambda m: "{}", data=_se_data())
    client = TestClient(app)
    resp = client.post("/calls", json={"phone": "+919800000000", "name": "Ramesh", "email": "SE@agrevolution.in"})
    assert resp.json() == {"call_sid": "CA123"}
    assert posted["form"]["From"] == "+919800000000"
    assert posted["form"]["StreamUrl"].endswith("&name=Ramesh&email=se%40agrevolution.in")

    # When the call connects, the instructions carry the SE's figures and email.
    known = {
        "CA123": {
            "name": "Ramesh",
            "phone": "+919800000000",
            "email": "se@agrevolution.in",
            "context": _se_data().checkin_context("se@agrevolution.in"),
        }
    }
    call = CallState(settings)
    setup = call.on_exotel({"event": "start", "start": {"call_sid": "CA123", "stream_sid": "S1"}}, known)
    instructions = setup[0]["session"]["instructions"]
    assert "Yesterday: 12 visits to 7 DCs" in instructions and "se@agrevolution.in" in instructions
    assert call.record({})["se_email"] == "se@agrevolution.in"
