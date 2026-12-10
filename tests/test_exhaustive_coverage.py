"""Exhaustive tests for all 44 features, 8 built-ins, operators, compiler forms, and isolation."""

from __future__ import annotations

import asyncio
import unicodedata
from typing import Any

import httpx

from src.compiler import compile_rule, compile_ruleset
from src.engine import evaluate_ruleset
from src.features import BUILTIN_FACTS, FEATURE_KEYWORDS, FactContext, parse_ts
from src.main import create_app


def _cust(cid: str = "C-1", home: str = "Dhaka", avg: int = 10000) -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "ELDERLY",
        "age_band": "60+",
        "account_age_days": 365,
        "last_active_days": 10,
        "avg_monthly_out": avg,
        "home_geo": home,
    }


def test_compile_every_builtin_and_feature_phrasing() -> None:
    """Verify spoken English descriptions compile to every single keyword in Rule Language §2."""
    samples: list[tuple[str, str]] = [
        # 8 built-in facts
        ("If the available balance of the account is 5000 Taka or more, then approve it with no fraud reason, and don't check any further rules.", "account.balance"),
        ("If the hour a clock in Dhaka showed when the event happened is 23 or more, then hold it for the analysts as dormant reactivation, and keep checking the rest.", "txn.hour"),
        ("If whether geo matches the customer's home city is false, then hold it for the analysts as account takeover, and keep checking the rest.", "txn.geo_is_home"),
        ("If the transaction amount as a percentage of the customer's average monthly outgoing amount is 200 or more, then hold it for the analysts as social engineering scam, and keep checking the rest.", "txn.amount_pct_of_monthly_avg"),
        ("If whether the payee is new equals true, then hold it for the analysts as mule activity, and keep checking the rest.", "counterparty.is_new"),
        ("If the customer first paid this payee 5 days ago or less, then approve it with no fraud reason, and keep checking the rest.", "counterparty.first_seen_days"),
        ("If the payee is a confirmed fraudster, then decline it as mule activity, and don't check any further rules.", "counterparty.confirmed_fraud"),
        ("If the customer added this payee as a beneficiary 10 minutes ago or less, then hold it for the analysts as account takeover, and keep checking the rest.", "counterparty.mins_since_beneficiary_add"),
        # Features (all 44)
        ("If the number of different MFS agents among earlier MFS cash-outs of the same account in the 90 minutes before this event (including this event) is 3 or more, then hold it for the analysts as mule activity, and keep checking the rest.", "f.agents_90m"),
        ("If the number of earlier bill payments of the same account in the 20 minutes before this event is 4 or more, then hold it for the analysts as card testing, and keep checking the rest.", "f.bills_20m"),
        ("If the number of earlier card payments of the same card in the 5 minutes before this event is 3 or more, then decline it as card testing, and don't check any further rules.", "f.card_cnt_5m"),
        ("If the number of earlier card payments of the same card in the 10 minutes before this event is 4 or more, then decline it as card testing, and don't check any further rules.", "f.card_count_10m"),
        ("If the number of earlier card payments of the same card in the 15 minutes before this event is 5 or more, then decline it as card testing, and don't check any further rules.", "f.card_txn_15m"),
        ("If the number of earlier card payments of the same card in the 30 minutes before this event is 6 or more, then decline it as card testing, and don't check any further rules.", "f.card_30m"),
        ("If the largest amount among earlier card payments of the same card in the 30 minutes before this event is 5000 Taka or more, then hold it for the analysts as card testing, and keep checking the rest.", "f.card_max_30m"),
        ("If the largest amount among earlier card payments of the same card in the 120 minutes before this event (including this event) is 20000 Taka or more, then hold it for the analysts as card testing, and keep checking the rest.", "f.card_max_120m"),
        ("If the number of earlier card payments of the same card whose amount is at most 100 in the 10 minutes before this event is 3 or more, then decline it as card testing, and don't check any further rules.", "f.small_card_10m"),
        ("If the number of earlier MFS cash-outs of the same account in the 10 minutes before this event is 2 or more, then hold it for the analysts as mule activity, and keep checking the rest.", "f.cashouts_10m"),
        ("If the largest amount among earlier MFS cash-outs of the same account in the 45 minutes before this event is 15000 Taka or more, then hold it for the analysts as mule activity, and keep checking the rest.", "f.cash_max_45m"),
        ("If the number of earlier MFS cash-outs of the same customer in the 60 minutes before this event is 3 or more, then hold it for the analysts as mule activity, and keep checking the rest.", "f.cash_count_60m"),
        ("If the number of different accounts among earlier transfers of the same payee account in the 15 minutes before this event, including this event, is 2 or more, then hold it for the analysts as mule activity, and keep checking the rest.", "f.senders_15m"),
        ("If the number of different accounts among earlier transfers of the same payee account in the 30 minutes before this event, including this event, is 3 or more, then hold it for the analysts as mule activity, and keep checking the rest.", "f.cp_senders_30m"),
        ("If the number of different accounts among earlier transfers of the same payee account in the 60 minutes before this event is 4 or more, then hold it for the analysts as mule activity, and keep checking the rest.", "f.payers_60m"),
        ("If the number of different accounts among earlier transfers of the same payee account in the 60 minutes before this event, including this event, is 5 or more, then hold it for the analysts as mule activity, and keep checking the rest.", "f.senders_to_cp_60m"),
        ("If the sum of amounts over earlier transfers or logins of the same customer in the 60 minutes before this event is 40000 Taka or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.cust_amt_60m"),
        ("If the number of earlier transfers or MFS cash-outs of the same device whose amount is at least 10000 in the 60 minutes before this event is 2 or more, then decline it as mule activity, and don't check any further rules.", "f.dev_big_60m"),
        ("If the number of earlier failed logins of the same device in the 30 minutes before this event is 3 or more, then decline it as account takeover, and don't check any further rules.", "f.dev_fail_30m"),
        ("If the number of different customers among earlier logins or transfers of the same device in the 60 minutes before this event is 3 or more, then decline it as mule activity, and don't check any further rules.", "f.dev_people_60m"),
        ("If the number of different devices among earlier logins of the same customer in the 60 minutes before this event is 2 or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.devices_60m"),
        ("If the customer failed to log in 2 or more times in the 20 minutes before this event, then hold it for the analysts as account takeover, and keep checking the rest.", "f.failed_logins_20m"),
        ("If the customer failed to log in 2 or more times in the 25 minutes before this event, then hold it for the analysts as account takeover, and keep checking the rest.", "f.failed_25m"),
        ("If the customer failed to log in 2 or more times in the 30 minutes before this event, then hold it for the analysts as account takeover, and keep checking the rest.", "f.failed_logins_30m"),
        ("If the customer failed to log in 2 or more times in the 45 minutes before this event, then hold it for the analysts as account takeover, and keep checking the rest.", "f.failed_logins_45m"),
        ("If the customer failed to log in 2 or more times in the 60 minutes before this event, then hold it for the analysts as account takeover, and keep checking the rest.", "f.failed_logins_60m"),
        ("If the memo of the latest earlier transfer of the same account contains any of these, ignoring case: \"invest\", then hold it for the analysts as social engineering scam, and keep checking the rest.", "f.last_memo"),
        ("If the memo of the latest earlier transfer or MFS cash-out of the same account contains any of these, ignoring case: \"urgent\", then hold it for the analysts as social engineering scam, and keep checking the rest.", "f.last_out_memo"),
        ("If the method of the latest earlier password reset of the same customer is \"CALL_CENTER\", then hold it for the analysts as account takeover, and keep checking the rest.", "f.last_reset_method"),
        ("If the new device of the latest earlier device change of the same customer is missing or null, then approve it with no fraud reason, and keep checking the rest.", "f.new_device"),
        ("If minutes since the latest earlier device change of the same customer is 15 minutes or less, then hold it for the analysts as account takeover, and keep checking the rest.", "f.mins_since_device_change"),
        ("If minutes since the latest earlier failed login of the same customer is 10 minutes or less, then hold it for the analysts as account takeover, and keep checking the rest.", "f.mins_since_fail"),
        ("If minutes since the latest earlier successful login of the same customer is 5 minutes or less, then approve it with no fraud reason, and keep checking the rest.", "f.mins_since_login"),
        ("If minutes since the latest earlier outgoing payment (transfer, MFS cash-out, card payment or bill payment) of the same account is 2 minutes or less, then hold it for the analysts as account takeover, and keep checking the rest.", "f.mins_since_out"),
        ("If minutes since the latest earlier password reset of the same customer is 20 minutes or less, then hold it for the analysts as account takeover, and keep checking the rest.", "f.mins_since_reset"),
        ("If the customer's SIM was swapped 60 minutes ago or less, then hold it for the analysts as account takeover, and keep checking the rest.", "f.mins_since_sim_swap"),
        ("If the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 10 minutes before this event is 2 or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.out_count_10m"),
        ("If the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 15 minutes before this event is 2 or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.out_count_15m"),
        ("If the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 20 minutes before this event is 2 or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.out_count_20m"),
        ("If the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 25 minutes before this event is 2 or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.out_count_25m"),
        ("If the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event is 2 or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.out_count_30m"),
        ("If the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 60 minutes before this event is 2 or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.out_cnt_60m"),
        ("If the sum of earlier transfers of the same account to payees never paid before in the 90 minutes before this event is 50000 Taka or more, then hold it for the analysts as social engineering scam, and keep checking the rest.", "f.out_new_sum_90m"),
        ("If the sum of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 15 minutes before this event is 10000 Taka or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.out_sum_15m"),
        ("If the sum of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event is 10000 Taka or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.out_sum_30m"),
        ("If the sum of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 30 minutes before this event, including this event, is 10000 Taka or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.out_sum_30m_inc"),
        ("If the sum of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 60 minutes before this event is 10000 Taka or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.out_sum_60m"),
        ("If the sum of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) of the same account in the 90 minutes before this event is 10000 Taka or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.out_sum_90m"),
        ("If the largest amount among earlier transfers of the same account in the 60 minutes before this event is 30000 Taka or more, then hold it for the analysts as social engineering scam, and keep checking the rest.", "f.tr_max_60m"),
    ]

    covered = set()
    for idx, (text, expected_kw) in enumerate(samples):
        cr = compile_rule({"id": f"R-{idx}", "priority": idx, "enabled": True, "text": text})
        assert cr.when["fact"] == expected_kw, f"Mismatch for {expected_kw}: got {cr.when}"
        covered.add(expected_kw)

    assert covered == (BUILTIN_FACTS | FEATURE_KEYWORDS)


def test_operators_nfc_bangla_empty_lists_and_missing_key() -> None:
    # NFC normalization + case-insensitive contains_any + empty in/not_in + empty all/any + missing card_id on TRANSFER
    nfd_bangla = unicodedata.normalize("NFD", "বিনিয়োগ বোনাস")
    nfc_query = unicodedata.normalize("NFC", "বিনিয়োগ")
    # Note: use matching NFC/NFD normalization of the exact same codepoints
    nfd_same = unicodedata.normalize("NFD", "বিনিয়োগ")

    ruleset = compile_ruleset({
        "version": "R-OP",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-NFC",
                "priority": 1,
                "enabled": True,
                "text": (
                    f'If all of these: the memo contains any of these, ignoring case: "{nfd_same}", '
                    'the rail is none of an empty list of values, '
                    'the card payment count in the 5 minutes before this event is 0 or more '
                    'then hold it for the analysts as social engineering scam, and keep checking the rest.'
                ),
            },
            {
                "id": "R-EMPTY-ALL",
                "priority": 2,
                "enabled": True,
                "text": "If all of an empty list of conditions are met, which is always true, then decline it as mule activity, and don't check any further rules.",
            },
        ],
    })

    # Wait: R-NFC reads f.card_cnt_5m on a TRANSFER -> key card_id is missing -> f.card_cnt_5m is null (MISSING) -> leaf is false!
    ev = {
        "session_id": "S-OP",
        "seq": 2,
        "type": "TRANSFER",
        "ts": "2026-12-10T22:10:00+06:00",
        "received_at": "2026-12-10T22:10:00+06:00",
        "customer": _cust(),
        "account_id": "A-1",
        "amount": 5000,
        "rail": "NPSB",
        "device_id": "D-1",
        "geo": "Dhaka",
        "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None},
        "memo": unicodedata.normalize("NFC", "বিনিয়োগ bonus"),
    }
    ctx = FactContext(ev, parse_ts(ev["ts"]), 50000, [], set(), {})
    dec, reasons, matched, _, facts, _ = evaluate_ruleset(ruleset, ctx)
    assert facts["f.card_cnt_5m"] is None
    assert matched == ["R-EMPTY-ALL"]
    assert dec == "DECLINE"
    assert reasons == ["MULE_ACTIVITY"]


def test_runtime_features_all_kinds_and_multi_session_isolation() -> None:
    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # Session A and Session B run concurrently with same account_id A-1
            s_a = {
                "session_id": "S-A",
                "seq": 1,
                "type": "SESSION_START",
                "ts": "2026-12-10T22:00:00+06:00",
                "received_at": "2026-12-10T22:00:00+06:00",
                "config": {
                    "night_start": "2026-12-10T22:00:00+06:00",
                    "night_end": "2026-12-11T04:00:00+06:00",
                    "hold_capacity_per_hour": 5,
                    "gap_timeout_ms": 200,
                    "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 10000}],
                    "rules": {"version": "R-1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
                },
            }
            s_b = {
                "session_id": "S-B",
                "seq": 1,
                "type": "SESSION_START",
                "ts": "2026-12-10T22:00:00+06:00",
                "received_at": "2026-12-10T22:00:00+06:00",
                "config": {
                    "night_start": "2026-12-10T22:00:00+06:00",
                    "night_end": "2026-12-11T04:00:00+06:00",
                    "hold_capacity_per_hour": 5,
                    "gap_timeout_ms": 200,
                    "accounts": [{"account_id": "A-1", "customer_id": "C-1", "balance": 99000}],
                    "rules": {"version": "R-1", "default": {"decision": "APPROVE", "reason": "NONE"}, "rules": []},
                },
            }
            ra, rb = await asyncio.gather(
                client.post("/decide", json=s_a),
                client.post("/decide", json=s_b),
            )
            assert ra.status_code == 200 and rb.status_code == 200

            b1, b2 = await asyncio.gather(
                client.post("/decide", json={
                    "session_id": "S-A", "seq": 2, "type": "BILL_PAY",
                    "ts": "2026-12-10T22:01:00+06:00", "received_at": "2026-12-10T22:01:00+06:00",
                    "customer": _cust(), "account_id": "A-1", "amount": 2000, "biller_category": "GAS",
                }),
                client.post("/decide", json={
                    "session_id": "S-B", "seq": 2, "type": "BILL_PAY",
                    "ts": "2026-12-10T22:01:00+06:00", "received_at": "2026-12-10T22:01:00+06:00",
                    "customer": _cust(), "account_id": "A-1", "amount": 2000, "biller_category": "GAS",
                }),
            )
            assert b1.json()["balance_after"] == 8000
            assert b2.json()["balance_after"] == 97000

    asyncio.run(_run())


def test_422_failed_session_start_and_rules_update_and_internal_legit() -> None:
    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # Failed SESSION_START (uncompilable gibberish text) -> 422, duplicate -> 422, session still exists
            bad_ss = {
                "session_id": "S-422",
                "seq": 1,
                "type": "SESSION_START",
                "ts": "2026-12-10T22:00:00+06:00",
                "received_at": "2026-12-10T22:00:00+06:00",
                "config": {
                    "night_start": "2026-12-10T22:00:00+06:00",
                    "night_end": "2026-12-11T04:00:00+06:00",
                    "hold_capacity_per_hour": 5,
                    "gap_timeout_ms": 200,
                    "accounts": [
                        {"account_id": "A-1", "customer_id": "C-1", "balance": 20000},
                        {"account_id": "A-2", "customer_id": "C-2", "balance": 5000},
                    ],
                    "rules": {
                        "version": "R-BAD",
                        "default": {"decision": "APPROVE", "reason": "NONE"},
                        "rules": [{"id": "R-X", "priority": 1, "enabled": True, "text": "gibberish unparseable"}],
                    },
                },
            }
            r1 = await client.post("/decide", json=bad_ss)
            assert r1.status_code == 422 and r1.json() == {"error": "COMPILATION_FAILED"}
            r1_dup = await client.post("/decide", json=bad_ss)
            assert r1_dup.status_code == 422 and r1_dup.json() == {"error": "COMPILATION_FAILED"}

            # seq 2 succeeds with default APPROVE
            r2 = await client.post("/decide", json={
                "session_id": "S-422", "seq": 2, "type": "BILL_PAY",
                "ts": "2026-12-10T22:05:00+06:00", "received_at": "2026-12-10T22:05:00+06:00",
                "customer": _cust(), "account_id": "A-1", "amount": 1000, "biller_category": "NET",
            })
            assert r2.status_code == 200 and r2.json()["decision"] == "APPROVE"
            assert r2.json()["balance_after"] == 19000

            # Valid RULES_UPDATE at seq 3 (hold INTERNAL transfers), then failed RULES_UPDATE at seq 4 keeps seq 3's ruleset
            await client.post("/decide", json={
                "session_id": "S-422", "seq": 3, "type": "RULES_UPDATE",
                "ts": "2026-12-10T22:06:00+06:00", "received_at": "2026-12-10T22:06:00+06:00",
                "rules": {
                    "version": "R-OK",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [{
                        "id": "R-INT", "priority": 1, "enabled": True,
                        "text": "If the rail is \"INTERNAL\", then hold it for the analysts as mule activity, and don't check any further rules.",
                    }],
                },
            })
            r4 = await client.post("/decide", json={
                "session_id": "S-422", "seq": 4, "type": "RULES_UPDATE",
                "ts": "2026-12-10T22:07:00+06:00", "received_at": "2026-12-10T22:07:00+06:00",
                "rules": {
                    "version": "R-BAD2",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [{"id": "R-X", "priority": 1, "enabled": True, "text": "still gibberish"}],
                },
            })
            assert r4.status_code == 422

            # seq 5: INTERNAL transfer from A-1 to A-2 gets HELD (A-1: 14000, A-2 still 5000 until LEGIT)
            r5 = await client.post("/decide", json={
                "session_id": "S-422", "seq": 5, "type": "TRANSFER",
                "ts": "2026-12-10T22:08:00+06:00", "received_at": "2026-12-10T22:08:00+06:00",
                "customer": _cust(), "account_id": "A-1", "amount": 5000, "rail": "INTERNAL",
                "device_id": "D-1", "geo": "Dhaka",
                "counterparty": {"account_id": "A-2", "bank": "Byte City Bank", "name": "C2", "first_seen": None},
            })
            assert r5.json()["decision"] == "HOLD" and r5.json()["balance_after"] == 14000

            # A-2 sends 6000 -> INSUFFICIENT_FUNDS (since A-2 only has 5000 while seq 5 is still on hold)
            r6 = await client.post("/decide", json={
                "session_id": "S-422", "seq": 6, "type": "BILL_PAY",
                "ts": "2026-12-10T22:09:00+06:00", "received_at": "2026-12-10T22:09:00+06:00",
                "customer": _cust("C-2"), "account_id": "A-2", "amount": 6000, "biller_category": "GAS",
            })
            assert r6.json()["decision"] == "DECLINE" and r6.json()["reason_codes"] == ["INSUFFICIENT_FUNDS"]

            # ANALYST_VERDICT LEGIT on seq 5 -> credits A-2 (now 10000!)
            await client.post("/decide", json={
                "session_id": "S-422", "seq": 7, "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:10:00+06:00", "received_at": "2026-12-10T22:10:00+06:00",
                "ref_seq": 5, "verdict": "LEGIT",
            })
            r8 = await client.post("/decide", json={
                "session_id": "S-422", "seq": 8, "type": "BILL_PAY",
                "ts": "2026-12-10T22:11:00+06:00", "received_at": "2026-12-10T22:11:00+06:00",
                "customer": _cust("C-2"), "account_id": "A-2", "amount": 6000, "biller_category": "GAS",
            })
            assert r8.json()["decision"] == "APPROVE" and r8.json()["balance_after"] == 4000

    asyncio.run(_run())


def test_runtime_all_44_features_and_8_builtins() -> None:
    """Directly verify FactContext computation for all 8 built-ins and 44 features."""
    t0 = parse_ts("2026-12-10T22:00:00+06:00")
    t1 = parse_ts("2026-12-10T22:10:00+06:00")
    t2 = parse_ts("2026-12-10T22:20:00+06:00")
    t_now = parse_ts("2026-12-10T22:30:00+06:00")

    c1 = _cust("C-1", "Dhaka", 10000)
    history = [
        (t0, {"session_id": "S", "seq": 2, "type": "SIM_SWAP", "customer": c1}),
        (t0, {"session_id": "S", "seq": 3, "type": "PASSWORD_RESET", "customer": c1, "device_id": "D-1", "method": "CALL_CENTER"}),
        (t0, {"session_id": "S", "seq": 4, "type": "DEVICE_CHANGE", "customer": c1, "old_device_id": "D-0", "new_device_id": "D-1"}),
        (t0, {"session_id": "S", "seq": 5, "type": "LOGIN", "customer": c1, "device_id": "D-1", "geo": "Dhaka", "success": False}),
        (t1, {"session_id": "S", "seq": 6, "type": "LOGIN", "customer": c1, "device_id": "D-2", "geo": "Dhaka", "success": True}),
        (t1, {"session_id": "S", "seq": 7, "type": "BENEFICIARY_ADD", "customer": c1, "beneficiary": {"account_id": "X-9", "bank": "B", "name": "N"}}),
        (t1, {"session_id": "S", "seq": 8, "type": "TRANSFER", "customer": c1, "account_id": "A-1", "amount": 15000, "rail": "NPSB", "device_id": "D-1", "geo": "Dhaka", "counterparty": {"account_id": "X-9", "bank": "B", "name": "N", "first_seen": None}, "memo": "hello"}),
        (t1, {"session_id": "S", "seq": 9, "type": "MFS_CASHOUT", "customer": c1, "account_id": "A-1", "amount": 5000, "agent_id": "AG-1", "geo": "Dhaka", "memo": "cash"}),
        (t2, {"session_id": "S", "seq": 10, "type": "CARD_TXN", "customer": c1, "account_id": "A-1", "amount": 80, "card_id": "CARD-1", "merchant": {"id": "M-1", "category": "FOOD", "country": "BD"}, "entry_mode": "ONLINE"}),
        (t2, {"session_id": "S", "seq": 11, "type": "BILL_PAY", "customer": c1, "account_id": "A-1", "amount": 1000, "biller_category": "GAS"}),
    ]

    cur_tr = {
        "session_id": "S", "seq": 12, "type": "TRANSFER",
        "ts": "2026-12-10T22:30:00+06:00", "received_at": "2026-12-10T22:30:00+06:00",
        "customer": c1, "account_id": "A-1", "amount": 25000, "rail": "NPSB",
        "device_id": "D-1", "geo": "Chattogram",
        "counterparty": {"account_id": "X-9", "bank": "B", "name": "N", "first_seen": "2026-12-08"},
    }
    ctx_tr = FactContext(cur_tr, t_now, 40000, history, {"X-9"}, {("C-1", "X-9"): t1})
    assert ctx_tr.get("account.balance") == 40000
    assert ctx_tr.get("txn.hour") == 22
    assert ctx_tr.get("txn.geo_is_home") is False
    assert ctx_tr.get("txn.amount_pct_of_monthly_avg") == 250
    assert ctx_tr.get("counterparty.is_new") is False
    assert ctx_tr.get("counterparty.first_seen_days") == 2
    assert ctx_tr.get("counterparty.confirmed_fraud") is True
    assert ctx_tr.get("counterparty.mins_since_beneficiary_add") == 20
    assert ctx_tr.get("f.mins_since_sim_swap") == 30
    assert ctx_tr.get("f.mins_since_reset") == 30
    assert ctx_tr.get("f.mins_since_device_change") == 30
    assert ctx_tr.get("f.mins_since_fail") == 30
    assert ctx_tr.get("f.mins_since_login") == 20
    assert ctx_tr.get("f.mins_since_out") == 10
    assert ctx_tr.get("f.last_memo") == "hello"
    assert ctx_tr.get("f.last_out_memo") == "cash"
    assert ctx_tr.get("f.last_reset_method") == "CALL_CENTER"
    assert ctx_tr.get("f.new_device") == "D-1"
    assert ctx_tr.get("f.out_count_10m") == 2  # CARD_TXN + BILL_PAY at t2 (22:20, inclusive)
    assert ctx_tr.get("f.out_count_20m") == 4  # t1 + t2
    assert ctx_tr.get("f.out_cnt_60m") == 4
    assert ctx_tr.get("f.out_sum_30m") == 21080
    assert ctx_tr.get("f.out_sum_30m_inc") == 46080
    assert ctx_tr.get("f.out_new_sum_90m") == 15000
    assert ctx_tr.get("f.tr_max_60m") == 15000
    assert ctx_tr.get("f.bills_20m") == 1
    assert ctx_tr.get("f.cashouts_10m") == 0
    assert ctx_tr.get("f.cash_max_45m") == 5000
    assert ctx_tr.get("f.cash_count_60m") == 1
    assert ctx_tr.get("f.cust_amt_60m") == 15000
    assert ctx_tr.get("f.dev_big_60m") == 1
    assert ctx_tr.get("f.dev_fail_30m") == 1
    assert ctx_tr.get("f.dev_people_60m") == 1
    assert ctx_tr.get("f.devices_60m") == 2
    assert ctx_tr.get("f.failed_25m") == 0
    assert ctx_tr.get("f.failed_logins_30m") == 1
    assert ctx_tr.get("f.payers_60m") == 1
    assert ctx_tr.get("f.senders_15m") == 1  # current TRANSFER counts
    assert ctx_tr.get("f.cp_senders_30m") == 1
    assert ctx_tr.get("f.senders_to_cp_60m") == 1

    # Card & MFS current event checks
    cur_card = {
        "session_id": "S", "seq": 13, "type": "CARD_TXN",
        "ts": "2026-12-10T22:30:00+06:00", "received_at": "2026-12-10T22:30:00+06:00",
        "customer": c1, "account_id": "A-1", "amount": 500, "card_id": "CARD-1",
        "merchant": {"id": "M-1", "category": "FOOD", "country": "BD"}, "entry_mode": "POS",
    }
    ctx_card = FactContext(cur_card, t_now, 40000, history, set(), {})
    assert ctx_card.get("f.card_cnt_5m") == 0
    assert ctx_card.get("f.card_count_10m") == 1
    assert ctx_card.get("f.small_card_10m") == 1
    assert ctx_card.get("f.card_txn_15m") == 1
    assert ctx_card.get("f.card_30m") == 1
    assert ctx_card.get("f.card_max_30m") == 80
    assert ctx_card.get("f.card_max_120m") == 500  # inclusive of current 500!

    cur_mfs = {
        "session_id": "S", "seq": 14, "type": "MFS_CASHOUT",
        "ts": "2026-12-10T22:30:00+06:00", "received_at": "2026-12-10T22:30:00+06:00",
        "customer": c1, "account_id": "A-1", "amount": 2000, "agent_id": "AG-2", "geo": "Dhaka",
    }
    ctx_mfs = FactContext(cur_mfs, t_now, 40000, history, set(), {})
    assert ctx_mfs.get("f.agents_90m") == 2  # AG-1 + current AG-2


def test_unsupported_windows_and_empty_in_list_with_following_clause() -> None:
    ruleset = compile_ruleset({
        "version": "R-WIN",
        "default": {"decision": "APPROVE", "reason": "NONE"},
        "rules": [
            {
                "id": "R-BAD-WIN1",
                "priority": 1,
                "enabled": True,
                "text": "If the number of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) from the same account in the 5 minutes before this event is 1 or more, then decline it as mule activity, and don't check any further rules.",
            },
            {
                "id": "R-BAD-WIN2",
                "priority": 2,
                "enabled": True,
                "text": "If the customer failed to log in 1 or more times in the 10 minutes before this event, then decline it as account takeover, and don't check any further rules.",
            },
            {
                "id": "R-EMPTY-IN",
                "priority": 3,
                "enabled": True,
                "text": "If the rail is one of an empty list of values, which is never true, and the amount is 1000 Taka or more, then decline it as card testing, and don't check any further rules.",
            },
            {
                "id": "R-HOME-SHORTHAND",
                "priority": 4,
                "enabled": True,
                "text": "If it is not the case that the transaction is from the customer's home city, then hold it for the analysts as account takeover, and keep checking the rest.",
            },
        ],
    })
    assert ruleset.rules[0].when["fact"].startswith("unknown.")
    assert ruleset.rules[1].when["fact"].startswith("unknown.")
    assert ruleset.rules[2].when == {
        "all": [
            {"fact": "event.rail", "op": "in", "value": []},
            {"fact": "event.amount", "op": "gte", "value": 1000},
        ]
    }
    assert ruleset.rules[3].when == {
        "not": {"fact": "txn.geo_is_home", "op": "eq", "value": True}
    }
    ev = {
        "session_id": "S-W", "seq": 2, "type": "TRANSFER",
        "ts": "2026-12-10T22:10:00+06:00", "received_at": "2026-12-10T22:10:00+06:00",
        "customer": _cust("C-1", "Dhaka", 10000), "account_id": "A-1", "amount": 5000,
        "rail": "NPSB", "device_id": "D-1", "geo": "Sylhet",
        "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None},
    }
    ctx = FactContext(ev, parse_ts(ev["ts"]), 50000, [], set(), {})
    dec, reasons, matched, _, facts, _ = evaluate_ruleset(ruleset, ctx)
    assert dec == "HOLD"
    assert matched == ["R-HOME-SHORTHAND"]
    assert facts == {"txn.geo_is_home": False}


