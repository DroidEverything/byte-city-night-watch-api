"""Comprehensive test suite for Night Watch API."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from src.compiler import compile_ruleset
from src.engine import evaluate_ruleset
from src.features import MISSING, FactContext, parse_ts
from src.main import create_app


def _make_customer(cid: str = "C-1", home_geo: str = "Dhaka", avg: int = 20000) -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "SALARIED",
        "age_band": "26-35",
        "account_age_days": 500,
        "last_active_days": 2,
        "avg_monthly_out": avg,
        "home_geo": home_geo,
    }


def _session_start(
    sid: str = "S-1",
    accounts: list[dict[str, Any]] | None = None,
    rules: list[dict[str, Any]] | None = None,
    hold_cap: int = 2,
    gap_ms: int = 200,
) -> dict[str, Any]:
    if accounts is None:
        accounts = [{"account_id": "A-1", "customer_id": "C-1", "balance": 100000}]
    if rules is None:
        rules = []
    return {
        "session_id": sid,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": hold_cap,
            "gap_timeout_ms": gap_ms,
            "accounts": accounts,
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules,
            },
        },
    }


def test_health() -> None:
    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            assert resp.json() == {"status": "ok"}

    asyncio.run(_run())


def test_night_0_exact_replay_with_ooo_wave() -> None:
    night0_path = Path(__file__).resolve().parent.parent / "Night_Watch_Night_0.json"
    data = json.loads(night0_path.read_text(encoding="utf-8"))
    deliveries = data["deliveries"]

    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # seq 1 alone
            r1 = await client.post("/decide", json=deliveries[0]["event"])
            assert r1.status_code == deliveries[0]["status"]
            assert r1.json() == deliveries[0]["body"]

            # seq 2
            r2 = await client.post("/decide", json=deliveries[1]["event"])
            assert r2.status_code == deliveries[1]["status"]
            assert r2.json() == deliveries[1]["body"]

            # OOO wave: send seq 4 BEFORE seq 3 concurrently (stagger 40ms)
            async def send_delayed(idx: int, delay_s: float) -> tuple[int, dict[str, Any]]:
                if delay_s > 0:
                    await asyncio.sleep(delay_s)
                resp = await client.post("/decide", json=deliveries[idx]["event"])
                return resp.status_code, resp.json()

            # deliveries[2] is seq 3, deliveries[3] is seq 4; wave order is [4, 3]
            res_4, res_3 = await asyncio.gather(
                send_delayed(3, 0.0),
                send_delayed(2, 0.04),
            )
            assert res_4 == (deliveries[3]["status"], deliveries[3]["body"])
            assert res_3 == (deliveries[2]["status"], deliveries[2]["body"])

            # Remaining deliveries sequentially
            for d in deliveries[4:]:
                resp = await client.post("/decide", json=d["event"])
                assert resp.status_code == d["status"]
                got = resp.json()
                exp = d["body"]
                for k in ("decision", "reason_codes", "matched_rules", "actions"):
                    assert got[k] == exp[k]
                if "balance_after" in exp:
                    assert got["balance_after"] == exp["balance_after"]
                if "facts" in exp:
                    assert got["facts"] == exp["facts"]
                if "explanation" in exp:
                    assert isinstance(got["explanation"], str) and len(got["explanation"]) > 0

    asyncio.run(_run())


def test_validation_errors_and_turn_preservation() -> None:
    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # MALFORMED_JSON
            r = await client.post("/decide", content=b"{bad", headers={"content-type": "application/json"})
            assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

            r = await client.post("/decide", json=[1, 2, 3])
            assert r.status_code == 400 and r.json() == {"error": "MALFORMED_JSON"}

            # MISSING_FIELD
            r = await client.post("/decide", json={"session_id": "S-X"})
            assert r.status_code == 400 and r.json() == {"error": "MISSING_FIELD"}

            # UNKNOWN_TYPE
            bad_type = _session_start("S-X")
            bad_type["type"] = "NO_SUCH_TYPE"
            r = await client.post("/decide", json=bad_type)
            assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_TYPE"}

            # UNKNOWN_SESSION
            r = await client.post("/decide", json={
                "session_id": "NO-SUCH",
                "seq": 2,
                "type": "SIM_SWAP",
                "ts": "2026-12-10T22:01:00+06:00",
                "received_at": "2026-12-10T22:01:00+06:00",
                "customer": _make_customer(),
            })
            assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_SESSION"}

            # Start real session
            r = await client.post("/decide", json=_session_start("S-VAL"))
            assert r.status_code == 200

            # Invalid event at seq=2 (non-positive amount) must NOT take seq 2's turn
            r = await client.post("/decide", json={
                "session_id": "S-VAL",
                "seq": 2,
                "type": "BILL_PAY",
                "ts": "2026-12-10T22:01:00+06:00",
                "received_at": "2026-12-10T22:01:00+06:00",
                "customer": _make_customer(),
                "account_id": "A-1",
                "amount": 0,
                "biller_category": "ELECTRICITY",
            })
            assert r.status_code == 400 and r.json() == {"error": "INVALID_FIELD"}

            # Unknown account at seq=2 must NOT take seq 2's turn
            r = await client.post("/decide", json={
                "session_id": "S-VAL",
                "seq": 2,
                "type": "BILL_PAY",
                "ts": "2026-12-10T22:01:00+06:00",
                "received_at": "2026-12-10T22:01:00+06:00",
                "customer": _make_customer(),
                "account_id": "A-999",
                "amount": 500,
                "biller_category": "ELECTRICITY",
            })
            assert r.status_code == 400 and r.json() == {"error": "UNKNOWN_ACCOUNT"}

            # Valid seq=2 now succeeds
            valid_ev = {
                "session_id": "S-VAL",
                "seq": 2,
                "type": "BILL_PAY",
                "ts": "2026-12-10T22:01:00+06:00",
                "received_at": "2026-12-10T22:01:00+06:00",
                "customer": _make_customer(),
                "account_id": "A-1",
                "amount": 500,
                "biller_category": "ELECTRICITY",
            }
            r = await client.post("/decide", json=valid_ev)
            assert r.status_code == 200 and r.json()["balance_after"] == 99500

            # Duplicate seq=2 returns same answer
            r_dup = await client.post("/decide", json=valid_ev)
            assert r_dup.status_code == 200 and r_dup.json() == r.json()

            # Payload mismatch at seq=2
            diff_ev = dict(valid_ev)
            diff_ev["amount"] = 600
            r_mis = await client.post("/decide", json=diff_ev)
            assert r_mis.status_code == 409 and r_mis.json() == {"error": "PAYLOAD_MISMATCH"}

    asyncio.run(_run())


def test_dropped_seq_timeout_and_stale_seq() -> None:
    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            r = await client.post("/decide", json=_session_start("S-GAP", gap_ms=150))
            assert r.status_code == 200

            # Send seq=3 when seq=2 is dropped
            r3 = await client.post("/decide", json={
                "session_id": "S-GAP",
                "seq": 3,
                "type": "BILL_PAY",
                "ts": "2026-12-10T22:02:00+06:00",
                "received_at": "2026-12-10T22:02:00+06:00",
                "customer": _make_customer(),
                "account_id": "A-1",
                "amount": 1000,
                "biller_category": "GAS",
            })
            assert r3.status_code == 200
            assert r3.json()["balance_after"] == 99000

            # Late seq=2 arrives -> STALE_SEQ 409
            r2 = await client.post("/decide", json={
                "session_id": "S-GAP",
                "seq": 2,
                "type": "SIM_SWAP",
                "ts": "2026-12-10T22:01:00+06:00",
                "received_at": "2026-12-10T22:05:00+06:00",
                "customer": _make_customer(),
            })
            assert r2.status_code == 409
            assert r2.json() == {"error": "STALE_SEQ"}

    asyncio.run(_run())


def test_concurrency_rush_hour_30_requests() -> None:
    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # Balance 10000, 30 concurrent withdrawals of 1000 each -> first 10 APPROVE, next 20 INSUFFICIENT_FUNDS
            r = await client.post("/decide", json=_session_start(
                "S-RUSH",
                accounts=[{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
                gap_ms=500,
            ))
            assert r.status_code == 200

            async def send_seq(seq: int) -> tuple[int, dict[str, Any]]:
                resp = await client.post("/decide", json={
                    "session_id": "S-RUSH",
                    "seq": seq,
                    "type": "BILL_PAY",
                    "ts": f"2026-12-10T22:05:{seq:02d}+06:00",
                    "received_at": f"2026-12-10T22:05:{seq:02d}+06:00",
                    "customer": _make_customer(),
                    "account_id": "A-1",
                    "amount": 1000,
                    "biller_category": "NET",
                })
                return seq, resp.json()

            # Send out of order in reverse + shuffled burst
            seqs = list(range(31, 1, -1))
            results = dict(await asyncio.gather(*(send_seq(s) for s in seqs)))

            for s in range(2, 12):
                assert results[s]["decision"] == "APPROVE"
                assert results[s]["balance_after"] == 10000 - (s - 1) * 1000
            for s in range(12, 32):
                assert results[s]["decision"] == "DECLINE"
                assert results[s]["reason_codes"] == ["INSUFFICIENT_FUNDS"]
                assert results[s]["balance_after"] == 0

    asyncio.run(_run())


def test_hold_capacity_analyst_verdict_internal_transfer_freeze_and_salary() -> None:
    async def _run() -> None:
        app = create_app()
        rules = [
            {
                "id": "R-HOLD",
                "priority": 10,
                "enabled": True,
                "text": "If the payee's bank is \"Eastern Bank\", then hold it for the analysts as mule activity, and don't check any further rules.",
            },
            {
                "id": "R-FRZ",
                "priority": 20,
                "enabled": True,
                "text": "If the memo contains any of these, ignoring case: \"scam\", \"urgent\", then decline it as a social engineering scam, freeze the account, and don't check any further rules.",
            },
        ]
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            await client.post("/decide", json=_session_start(
                "S-BANK",
                accounts=[
                    {"account_id": "A-1", "customer_id": "C-1", "balance": 50000},
                    {"account_id": "A-2", "customer_id": "C-2", "balance": 10000},
                ],
                rules=rules,
                hold_cap=1,
            ))

            # seq 2: hold with Eastern Bank on seq 2 (NPSB)
            r2 = await client.post("/decide", json={
                "session_id": "S-BANK",
                "seq": 2,
                "type": "TRANSFER",
                "ts": "2026-12-10T22:10:00+06:00",
                "received_at": "2026-12-10T22:10:00+06:00",
                "customer": _make_customer(),
                "account_id": "A-1",
                "amount": 5000,
                "rail": "NPSB",
                "device_id": "D-1",
                "geo": "Dhaka",
                "counterparty": {"account_id": "X-1", "bank": "Eastern Bank", "name": "Mule", "first_seen": None},
                "memo": "ok",
            })
            assert r2.json()["decision"] == "HOLD"
            assert r2.json()["balance_after"] == 45000

            # seq 3: Same Dhaka hour (22) -> hold capacity exceeded -> APPROVE with HOLD_CAPACITY_EXCEEDED
            r3 = await client.post("/decide", json={
                "session_id": "S-BANK",
                "seq": 3,
                "type": "TRANSFER",
                "ts": "2026-12-10T22:15:00+06:00",
                "received_at": "2026-12-10T22:15:00+06:00",
                "customer": _make_customer(),
                "account_id": "A-1",
                "amount": 3000,
                "rail": "INTERNAL",
                "device_id": "D-1",
                "geo": "Dhaka",
                "counterparty": {"account_id": "A-2", "bank": "Eastern Bank", "name": "C2", "first_seen": None},
            })
            assert r3.json()["decision"] == "APPROVE"
            assert r3.json()["reason_codes"] == ["HOLD_CAPACITY_EXCEEDED"]
            assert r3.json()["matched_rules"] == ["R-HOLD"]
            assert r3.json()["balance_after"] == 42000

            # seq 4: ANALYST_VERDICT FRAUD on seq 2 -> releases 5000 back to A-1 (47000) & marks X-1 confirmed fraud
            r4 = await client.post("/decide", json={
                "session_id": "S-BANK",
                "seq": 4,
                "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:20:00+06:00",
                "received_at": "2026-12-10T22:20:00+06:00",
                "ref_seq": 2,
                "verdict": "FRAUD",
            })
            assert r4.json()["decision"] == "ACK"

            # seq 5: Next Dhaka hour (23) -> new rule checking confirmed_fraud and freeze via contains_any
            await client.post("/decide", json={
                "session_id": "S-BANK",
                "seq": 5,
                "type": "RULES_UPDATE",
                "ts": "2026-12-10T23:00:00+06:00",
                "received_at": "2026-12-10T23:00:00+06:00",
                "rules": {
                    "version": "R-2",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [
                        {
                            "id": "R-CF",
                            "priority": 5,
                            "enabled": True,
                            "text": "Decline it as mule activity and freeze the account when the payee is a confirmed fraudster. Once that matches, don't check any further rules.",
                        }
                    ],
                },
            })

            r6 = await client.post("/decide", json={
                "session_id": "S-BANK",
                "seq": 6,
                "type": "TRANSFER",
                "ts": "2026-12-10T23:05:00+06:00",
                "received_at": "2026-12-10T23:05:00+06:00",
                "customer": _make_customer(),
                "account_id": "A-1",
                "amount": 1000,
                "rail": "NPSB",
                "device_id": "D-1",
                "geo": "Dhaka",
                "counterparty": {"account_id": "X-1", "bank": "Other", "name": "Mule", "first_seen": "2026-12-09"},
            })
            assert r6.json()["decision"] == "DECLINE"
            assert r6.json()["actions"] == [{"type": "FREEZE", "account_id": "A-1"}]
            assert r6.json()["balance_after"] == 47000
            assert r6.json()["facts"] == {"counterparty.confirmed_fraud": True}

            # seq 7: Frozen account still receives SALARY_CREDIT
            r7 = await client.post("/decide", json={
                "session_id": "S-BANK",
                "seq": 7,
                "type": "SALARY_CREDIT",
                "ts": "2026-12-10T23:10:00+06:00",
                "received_at": "2026-12-10T23:10:00+06:00",
                "customer": _make_customer(),
                "account_id": "A-1",
                "amount": 3000,
                "source": "ACME",
            })
            assert r7.json()["decision"] == "APPROVE"
            assert r7.json()["balance_after"] == 50000

            # seq 8: Frozen account declines money-out at step 2
            r8 = await client.post("/decide", json={
                "session_id": "S-BANK",
                "seq": 8,
                "type": "BILL_PAY",
                "ts": "2026-12-10T23:15:00+06:00",
                "received_at": "2026-12-10T23:15:00+06:00",
                "customer": _make_customer(),
                "account_id": "A-1",
                "amount": 500,
                "biller_category": "WATER",
            })
            assert r8.json()["decision"] == "DECLINE"
            assert r8.json()["reason_codes"] == ["ACCOUNT_FROZEN"]
            assert r8.json()["balance_after"] == 50000

    asyncio.run(_run())


def test_compiler_and_strict_types_and_unknown_fact() -> None:
    ruleset = compile_ruleset({
        "version": "R-TEST",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-TYPE",
                "priority": 1,
                "enabled": True,
                "text": "If whether the payee is new equals the number 1, then decline it as mule activity, and don't check any further rules.",
            },
            {
                "id": "R-NOT-UNK",
                "priority": 2,
                "enabled": True,
                "text": "If it is not the case that the customer's secret risk score is more than 80, then hold it for the analysts as card testing, and keep checking the rest.",
            },
            {
                "id": "R-DIS",
                "priority": 3,
                "enabled": False,
                "text": "If the Dhaka hour is 23 or more, then decline it as dormant reactivation, and don't check any further rules.",
            },
        ],
    })

    ev = {
        "session_id": "S-T",
        "seq": 2,
        "type": "TRANSFER",
        "ts": "2026-12-10T23:00:00+06:00",
        "received_at": "2026-12-10T23:00:00+06:00",
        "customer": _make_customer(),
        "account_id": "A-1",
        "amount": 1000,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {"account_id": "X-1", "bank": "DBBL", "name": "Test", "first_seen": None},
    }
    ctx = FactContext(ev, parse_ts(ev["ts"]), 50000, [], set(), {})
    dec, reasons, matched, freeze, facts, _ = evaluate_ruleset(ruleset, ctx)
    # R-TYPE must NOT match because boolean True != int 1
    # R-NOT-UNK MUST match because unknown fact -> false -> not -> true
    assert dec == "HOLD"
    assert reasons == ["CARD_TESTING"]
    assert matched == ["R-NOT-UNK"]
    # Disabled rule's txn.hour must NOT be in facts; unknown fact must NOT be in facts
    assert facts == {"counterparty.is_new": True}


def test_all_features_and_inclusive_vs_exclusive() -> None:
    ruleset = compile_ruleset({
        "version": "R-FEAT",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-F1",
                "priority": 1,
                "enabled": True,
                "text": (
                    "If all of these: "
                    "the total amount of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from the same account in the 30 minutes before this one, including this event, is 25000 Taka or more, and "
                    "the sum of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from the same account in the 30 minutes before this one is 10000 Taka or more, and "
                    "the number of different senders among transfers to the same payee account in the 60 minutes before this event, including this event, is 2 or more, and "
                    "the number of different senders among earlier transfers to the same payee account in the 60 minutes before this event is 1 or more, "
                    "then hold it for the analysts as mule activity, and don't check any further rules."
                ),
            }
        ],
    })

    past_ts = parse_ts("2026-12-10T22:10:00+06:00")
    past_ev = {
        "session_id": "S-F",
        "seq": 2,
        "type": "TRANSFER",
        "ts": "2026-12-10T22:10:00+06:00",
        "received_at": "2026-12-10T22:10:00+06:00",
        "customer": _make_customer("C-1"),
        "account_id": "A-1",
        "amount": 12000,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {"account_id": "X-MULE", "bank": "B", "name": "N", "first_seen": None},
    }
    cur_ev = {
        "session_id": "S-F",
        "seq": 3,
        "type": "TRANSFER",
        "ts": "2026-12-10T22:25:00+06:00",
        "received_at": "2026-12-10T22:25:00+06:00",
        "customer": _make_customer("C-1"),
        "account_id": "A-1",
        "amount": 15000,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {"account_id": "X-MULE", "bank": "B", "name": "N", "first_seen": None},
    }
    ctx = FactContext(cur_ev, parse_ts(cur_ev["ts"]), 80000, [(past_ts, past_ev)], set(), {})
    dec, reasons, matched, _, facts, _ = evaluate_ruleset(ruleset, ctx)
    assert facts["f.out_sum_30m_inc"] == 27000
    assert facts["f.out_sum_30m"] == 12000
    assert facts["f.senders_to_cp_60m"] == 1  # same account A-1
    assert facts["f.payers_60m"] == 1
    assert dec == "APPROVE"  # senders_to_cp_60m is 1 (< 2)
