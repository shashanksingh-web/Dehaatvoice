"""DeHaat Redshift data the voice agent can use in a conversation.

Read-only, parameterised SELECTs on the ``dev`` database (the same tables SE
Automation uses):

- ``pathik_report``: one row per DC per SE per day (billing, payments, visits,
  overdue, last order), keyed by the SE's ``sales_rep_email``.
- ``dc_datamart``: one row per DC (outstanding, overdue, credit limit, last invoice).
- ``input_se_node_mapping``: SE directory (name, email, employee id, node, ABM).

Connection settings come from the environment: ``REDSHIFT_HOST``, ``REDSHIFT_PORT``,
``REDSHIFT_USER``, ``REDSHIFT_PASSWORD``, ``REDSHIFT_DB`` (default ``dev``).
Only figures go to the model: no phone numbers or other contact details.
"""

from __future__ import annotations

import datetime as dt
import decimal
import logging
import os
import threading
from typing import Any, Callable

logger = logging.getLogger(__name__)

STATEMENT_TIMEOUT_MS = 20000
MAX_MATCHES = 3


def is_configured() -> bool:
    return bool(os.environ.get("REDSHIFT_HOST") and os.environ.get("REDSHIFT_USER"))


def _connect():
    import psycopg2  # imported lazily: only needed when Redshift is configured

    conn = psycopg2.connect(
        host=os.environ["REDSHIFT_HOST"],
        port=int(os.environ.get("REDSHIFT_PORT", "5439")),
        user=os.environ["REDSHIFT_USER"],
        password=os.environ.get("REDSHIFT_PASSWORD", ""),
        dbname=os.environ.get("REDSHIFT_DB", "dev"),
        connect_timeout=15,
    )
    conn.autocommit = True
    with conn.cursor() as cur:
        cur.execute(f"SET statement_timeout TO {STATEMENT_TIMEOUT_MS}")
    return conn


def _plain(value: Any) -> Any:
    """JSON-friendly values: rupees as whole numbers, dates as ISO strings."""
    if isinstance(value, decimal.Decimal):
        return int(round(value))
    if isinstance(value, float):
        return int(round(value))
    if isinstance(value, (dt.date, dt.datetime)):
        return value.isoformat()[:10]
    return value


class DehaatData:
    """Thread-safe query helper with one lazily (re)opened connection."""

    def __init__(self, connect: Callable[[], Any] = _connect) -> None:
        self._connect = connect
        self._conn = None
        self._lock = threading.Lock()

    def _rows(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            for attempt in (1, 2):
                try:
                    if self._conn is None or getattr(self._conn, "closed", 0):
                        self._conn = self._connect()
                    with self._conn.cursor() as cur:
                        cur.execute(sql, params)
                        cols = [c[0] for c in cur.description]
                        return [{k: _plain(v) for k, v in zip(cols, row)} for row in cur.fetchall()]
                except Exception:
                    # A dropped connection is retried once on a fresh one; anything else is raised.
                    self._conn = None
                    if attempt == 2:
                        raise
        return []

    # ---------- SE directory ----------
    def find_se(self, query: str) -> list[dict[str, Any]]:
        q = (query or "").strip()
        if not q:
            return []
        return self._rows(
            """
            SELECT "se name" AS name, sales_rep_email AS email, "emp id se" AS employee_id,
                   "p&l node" AS node, state, "abm name" AS abm_name, active
            FROM input_se_node_mapping
            WHERE (sales_rep_email ILIKE %s OR "se name" ILIKE %s OR "emp id se" ILIKE %s)
              AND COALESCE(active, '') <> 'Inactive'
            LIMIT 5
            """,
            (f"%{q}%", f"%{q}%", q),
        )

    # ---------- an SE's own figures ----------
    def se_summary(self, email: str) -> dict[str, Any]:
        """Today, yesterday and month-to-date figures for one SE, plus their DCs' overdue."""
        email = (email or "").strip().lower()
        if not email:
            return {"error": "SE email is required"}
        totals = self._rows(
            """
            SELECT
              SUM(CASE WHEN transaction_date = CURRENT_DATE THEN number_of_visits END) AS visits_today,
              COUNT(DISTINCT CASE WHEN transaction_date = CURRENT_DATE AND number_of_visits > 0
                    THEN sap_partner_id END) AS dcs_visited_today,
              SUM(CASE WHEN transaction_date = CURRENT_DATE THEN total_billed_amount END) AS billed_today,
              SUM(CASE WHEN transaction_date = CURRENT_DATE THEN total_payment_amount END) AS collected_today,
              SUM(CASE WHEN transaction_date = CURRENT_DATE - 1 THEN number_of_visits END) AS visits_yesterday,
              COUNT(DISTINCT CASE WHEN transaction_date = CURRENT_DATE - 1 AND number_of_visits > 0
                    THEN sap_partner_id END) AS dcs_visited_yesterday,
              SUM(CASE WHEN transaction_date = CURRENT_DATE - 1 THEN total_billed_amount END) AS billed_yesterday,
              SUM(CASE WHEN transaction_date = CURRENT_DATE - 1 THEN total_payment_amount END)
                AS collected_yesterday,
              SUM(CASE WHEN transaction_date >= DATE_TRUNC('month', CURRENT_DATE)
                  THEN total_billed_amount END) AS billed_this_month,
              SUM(CASE WHEN transaction_date >= DATE_TRUNC('month', CURRENT_DATE)
                  THEN total_payment_amount END) AS collected_this_month,
              SUM(CASE WHEN transaction_date >= DATE_TRUNC('month', CURRENT_DATE)
                  THEN number_of_visits END) AS visits_this_month,
              MAX(transaction_date) AS data_as_of
            FROM pathik_report
            WHERE LOWER(sales_rep_email) = %s
              AND transaction_date >= LEAST(DATE_TRUNC('month', CURRENT_DATE)::date, CURRENT_DATE - 1)
            """,
            (email,),
        )
        dcs = self._rows(
            """
            WITH ranked AS (
              SELECT partner_name, overdue, last_order_date, is_blocked,
                     ROW_NUMBER() OVER (PARTITION BY sap_partner_id ORDER BY transaction_date DESC) AS rn
              FROM pathik_report
              WHERE LOWER(sales_rep_email) = %s AND transaction_date >= CURRENT_DATE - 7
            )
            SELECT partner_name, overdue, last_order_date, is_blocked FROM ranked WHERE rn = 1
            """,
            (email,),
        )
        summary = {k: (v if v is not None else 0) for k, v in (totals[0] if totals else {}).items()}
        if not dcs and not summary.get("data_as_of"):
            return {"error": f"No DeHaat sales data found for {email}"}
        today = dt.date.today()
        overdue = sorted((d for d in dcs if (d.get("overdue") or 0) > 0), key=lambda d: -d["overdue"])
        inactive = [
            d
            for d in dcs
            if not d.get("last_order_date") or (today - dt.date.fromisoformat(d["last_order_date"])).days > 30
        ]
        summary.update(
            {
                "dcs_assigned": len(dcs),
                "total_overdue": sum(d["overdue"] for d in overdue),
                "dcs_with_overdue": len(overdue),
                "top_overdue_dcs": [{"dc": d["partner_name"], "overdue": d["overdue"]} for d in overdue[:3]],
                "dcs_no_order_30_days": len(inactive),
                "some_dcs_no_order_30_days": [d["partner_name"] for d in inactive[:3]],
                "currency": "INR",
            }
        )
        return summary

    # ---------- one DC ----------
    def dc_info(self, dc_name: str, se_email: str | None = None) -> list[dict[str, Any]]:
        words = [w for w in (dc_name or "").replace("%", " ").split() if len(w) > 1][:4]
        if not words:
            return []
        where = " AND ".join(["d.partner_name ILIKE %s"] * len(words))
        params: list[Any] = [f"%{w}%" for w in words]
        scope = ""
        if se_email:
            scope = (
                " AND d.sap_partner_id IN (SELECT DISTINCT sap_partner_id FROM pathik_report"
                " WHERE LOWER(sales_rep_email) = %s AND transaction_date >= CURRENT_DATE - 7)"
            )
            params.append(se_email.strip().lower())
        sql = f"""
            SELECT d.partner_name AS dc, d.district_name AS district, d.is_active, d.is_blocked,
                   d.total_outstanding, d.total_overdue, d.os_90_plus AS overdue_90_plus_days,
                   d.total_credit_limit AS credit_limit, d.last_invoice_date,
                   d.weighted_avg_repayment_days AS avg_repayment_days
            FROM dc_datamart d
            WHERE {where}{scope}
            ORDER BY d.is_active DESC, d.total_outstanding DESC NULLS LAST
            LIMIT {MAX_MATCHES}
        """
        rows = self._rows(sql, tuple(params))
        if not rows and se_email:
            return self.dc_info(dc_name, None)  # not one of this SE's DCs: search all
        return rows

    # ---------- conversation helpers ----------
    def run_tool(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        try:
            if name == "dehaat_se_summary":
                return self.se_summary(str(args.get("se_email", "")))
            if name == "dehaat_dc_info":
                matches = self.dc_info(str(args.get("dc_name", "")), args.get("se_email") or None)
                return {"matches": matches} if matches else {"error": "No DC found with that name"}
            if name == "dehaat_find_se":
                matches = self.find_se(str(args.get("query", "")))
                return {"matches": matches} if matches else {"error": "No SE found"}
        except Exception as exc:  # noqa: BLE001 - the model gets a short error instead of a dead call
            logger.warning("DeHaat tool %s failed: %s", name, exc)
            return {"error": f"DeHaat data is unavailable right now ({type(exc).__name__})"}
        return {"error": f"Unknown tool {name}"}

    def checkin_context(self, email: str) -> str:
        """Plain-text facts about one SE for the check-in call's instructions ('' when unknown)."""
        try:
            summary = self.se_summary(email)
        except Exception as exc:  # noqa: BLE001 - a call still works without data
            logger.warning("Could not load DeHaat data for the call: %s", exc)
            return ""
        if "error" in summary:
            return ""
        top = ", ".join(f"{d['dc']} (₹{d['overdue']:,})" for d in summary["top_overdue_dcs"]) or "none"
        return (
            f"DeHaat records for this SE (data as of {summary['data_as_of']}, amounts in rupees):\n"
            f"- Today so far: {summary['visits_today']} visits to {summary['dcs_visited_today']} DCs, "
            f"billed ₹{summary['billed_today']:,}, collected ₹{summary['collected_today']:,}.\n"
            f"- Yesterday: {summary['visits_yesterday']} visits to {summary['dcs_visited_yesterday']} DCs, "
            f"billed ₹{summary['billed_yesterday']:,}, collected ₹{summary['collected_yesterday']:,}.\n"
            f"- This month: billed ₹{summary['billed_this_month']:,}, collected ₹{summary['collected_this_month']:,}, "
            f"{summary['visits_this_month']} visits.\n"
            f"- {summary['dcs_assigned']} DCs assigned; {summary['dcs_with_overdue']} have overdue totalling "
            f"₹{summary['total_overdue']:,}. Highest overdue: {top}.\n"
            f"- {summary['dcs_no_order_30_days']} DCs have not ordered in 30 days."
        )


# Gemini function declarations for the tools above (run inside the Gemini Live proxy).
GEMINI_DECLARATIONS: list[dict[str, Any]] = [
    {
        "name": "dehaat_se_summary",
        "description": (
            "DeHaat records for one sales executive (SE): visits, billing and collection for today, yesterday "
            "and this month, overdue across their DCs (retailers) and DCs with no order in 30 days. "
            "Use whenever the SE's own performance, sales, collection or overdue is discussed."
        ),
        "parameters": {
            "type": "object",
            "properties": {"se_email": {"type": "string", "description": "The SE's DeHaat email id"}},
            "required": ["se_email"],
        },
    },
    {
        "name": "dehaat_dc_info",
        "description": (
            "Look up a DeHaat Centre (DC, a retailer) by name: outstanding, overdue, overdue older than "
            "90 days, credit limit, last invoice date, active/blocked status. Give the DC name in English "
            "letters as it is written in DeHaat records (e.g. 'Kisan Krishi Kendra')."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "dc_name": {"type": "string", "description": "DC name or part of it, in English letters"},
                "se_email": {"type": "string", "description": "Optional: the SE's email, to search their DCs first"},
            },
            "required": ["dc_name"],
        },
    },
    {
        "name": "dehaat_find_se",
        "description": "Find a DeHaat sales executive by name, email or employee id: email, node, state and ABM.",
        "parameters": {
            "type": "object",
            "properties": {"query": {"type": "string", "description": "SE name, email or employee id"}},
            "required": ["query"],
        },
    },
]
TOOL_NAMES = {d["name"] for d in GEMINI_DECLARATIONS}

DATA_INSTRUCTIONS = (
    "\n\nDeHaat data: you can look up live DeHaat records with the tools dehaat_se_summary, dehaat_dc_info "
    "and dehaat_find_se. When sales, collection, visits, overdue or a DC (retailer) comes up, look it up "
    "instead of guessing, and never invent numbers. When speaking, round rupee amounts to the nearest thousand and say them in simple spoken Hindi "
    "(for example 690805 -> 'लगभग छह लाख इक्यानवे हज़ार रुपये'). If a lookup fails, say the data is not available right now."
)
