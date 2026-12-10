"""Adversarial tests covering §1.7 grammar traps, unsupported windows, validation, and OOO/concurrency races."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from src.compiler import compile_rule
from src.main import create_app


def _cust(cid: str = "C-1") -> dict[str, Any]:
    return {
        "id": cid,
        "segment": "ELDERLY",
        "age_band": "60+",
        "account_age_days": 400,
        "last_active_days": 120,
        "avg_monthly_out": 20000,
        "home_geo": "Dhaka",
    }


def _ss(sid: str, gap_ms: int = 150, rules: list[dict[str, Any]] | None = None) -> dict[str, Any]:
    return {
        "session_id": sid,
        "seq": 1,
        "type": "SESSION_START",
        "ts": "2026-12-10T22:00:00+06:00",
        "received_at": "2026-12-10T22:00:00+06:00",
        "config": {
            "night_start": "2026-12-10T22:00:00+06:00",
            "night_end": "2026-12-11T04:00:00+06:00",
            "hold_capacity_per_hour": 5,
            "gap_timeout_ms": gap_ms,
            "accounts": [
                {"account_id": "A-1", "customer_id": "C-1", "balance": 100000},
                {"account_id": "A-2", "customer_id": "C-2", "balance": 10000},
            ],
            "rules": {
                "version": "R-1",
                "default": {"decision": "APPROVE", "reason": "NONE"},
                "rules": rules or [],
            },
        },
    }


def test_nested_both_either_and_not_precedence() -> None:
    r1 = compile_rule({
        "id": "R1", "priority": 1, "enabled": True,
        "text": (
            'If either the amount is 50000 Taka or more or the rail is "RTGS", '
            'and the customer\'s segment is "ELDERLY", '
            "then hold it for the analysts as social engineering scam, and keep checking the rest."
        ),
    })
    assert r1.when == {
        "all": [
            {"any": [
                {"fact": "event.amount", "op": "gte", "value": 50000},
                {"fact": "event.rail", "op": "eq", "value": "RTGS"},
            ]},
            {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"},
        ]
    }

    r2 = compile_rule({
        "id": "R2", "priority": 2, "enabled": True,
        "text": (
            'If both the amount is 50000 Taka or more and the rail is "RTGS", '
            "or the payee is a confirmed fraudster, "
            "then decline it as mule activity, and don't check any further rules."
        ),
    })
    assert r2.when == {
        "any": [
            {"all": [
                {"fact": "event.amount", "op": "gte", "value": 50000},
                {"fact": "event.rail", "op": "eq", "value": "RTGS"},
            ]},
            {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
        ]
    }

    r3 = compile_rule({
        "id": "R3", "priority": 3, "enabled": True,
        "text": (
            'If it is not the case that both the amount is 50000 Taka or more and the rail is "RTGS", '
            'and the customer\'s segment is "ELDERLY", '
            "then hold it for the analysts as social engineering scam, and keep checking the rest."
        ),
    })
    assert r3.when == {
        "all": [
            {"not": {"all": [
                {"fact": "event.amount", "op": "gte", "value": 50000},
                {"fact": "event.rail", "op": "eq", "value": "RTGS"},
            ]}},
            {"fact": "event.customer.segment", "op": "eq", "value": "ELDERLY"},
        ]
    }

    r4 = compile_rule({
        "id": "R4", "priority": 4, "enabled": True,
        "text": (
            'If all of these: either the rail is "RTGS" or the payee is new, '
            "the amount is 5000 Taka or more, and the customer is aged 60 or more, "
            "then hold it for the analysts as mule activity, and keep checking the rest."
        ),
    })
    assert r4.when == {
        "all": [
            {"any": [
                {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
            ]},
            {"fact": "event.amount", "op": "gte", "value": 5000},
            {"fact": "event.customer.age_band", "op": "eq", "value": "60+"},
        ]
    }


def test_list_these_two_sentence_and_stop_prefixes() -> None:
    r_bd = compile_rule({
        "id": "R-BD", "priority": 1, "enabled": True,
        "text": 'If the merchant\'s country is none of these: "BD", then hold it for the analysts as card testing, and keep checking the rest.',
    })
    assert r_bd.when == {"fact": "event.merchant.country", "op": "not_in", "value": ["BD"]}

    r_list_next = compile_rule({
        "id": "R-LN", "priority": 1, "enabled": True,
        "text": 'If the rail is one of "NPSB", "RTGS", and their SIM was swapped 60 minutes ago or less, then hold it for the analysts as account takeover, and keep checking the rest.',
    })
    assert r_list_next.when == {
        "all": [
            {"fact": "event.rail", "op": "in", "value": ["NPSB", "RTGS"]},
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
        ]
    }

    r_two = compile_rule({
        "id": "R-TWO", "priority": 2, "enabled": True,
        "text": "Decline it as mule activity and freeze the account when the payee is a confirmed fraudster. If that matches, don't check any further rules.",
    })
    assert r_two.when == {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}
    assert r_two.decision == "DECLINE" and r_two.freeze is True and r_two.stop is True

    r_two_cond = compile_rule({
        "id": "R-TWOC", "priority": 2, "enabled": True,
        "text": "If the payee is a confirmed fraudster. Decline it as mule activity and freeze the account. Don't check any further rules.",
    })
    assert r_two_cond.when == {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}
    assert r_two_cond.decision == "DECLINE" and r_two_cond.freeze is True and r_two_cond.stop is True

    r_dev_mins = compile_rule({
        "id": "R-DEV", "priority": 3, "enabled": True,
        "text": "If the customer's latest device change was 15 minutes ago or less, then hold it for the analysts as account takeover, and keep checking the rest.",
    })
    assert r_dev_mins.when == {"fact": "f.mins_since_device_change", "op": "lte", "value": 15}


def test_inclusive_exclusion_inline_filters_and_unsupported_windows() -> None:
    r_excl = compile_rule({
        "id": "R-EXCL", "priority": 1, "enabled": True,
        "text": (
            "If the sum of outgoing payments (transfers, MFS cash-outs, card payments or bill payments) "
            "of the same account in the 30 minutes before this event (the current event does not count) "
            "is 10000 Taka or more, then hold it for the analysts as account takeover, and keep checking the rest."
        ),
    })
    assert r_excl.when == {"fact": "f.out_sum_30m", "op": "gte", "value": 10000}

    r_big = compile_rule({
        "id": "R-BIG", "priority": 2, "enabled": True,
        "text": (
            "If the same device made 2 or more transfers or MFS cash-outs of at least 10000 Taka "
            "in the 60 minutes before this event, then decline it as mule activity, and don't check any further rules."
        ),
    })
    assert r_big.when == {"fact": "f.dev_big_60m", "op": "gte", "value": 2}

    r_small = compile_rule({
        "id": "R-SM", "priority": 3, "enabled": True,
        "text": (
            "If the same card made more than 2 card payments of 100 Taka or less "
            "in the 10 minutes before this event, then decline it as card testing, and don't check any further rules."
        ),
    })
    assert r_small.when == {"fact": "f.small_card_10m", "op": "gt", "value": 2}

    unsupported = [
        "If the largest amount among earlier transfers of the same account in the 30 minutes before this event is 5000 Taka or more, then decline it as mule activity, and don't check any further rules.",
        "If the number of earlier card payments of the same card in the 60 minutes before this event is 2 or more, then decline it as card testing, and don't check any further rules.",
        "If the number of earlier failed logins of the same device in the 60 minutes before this event is 2 or more, then decline it as account takeover, and don't check any further rules.",
        "If the number of different devices among earlier logins of the same customer in the 30 minutes before this event is 2 or more, then decline it as account takeover, and don't check any further rules.",
    ]
    for i, txt in enumerate(unsupported):
        cr = compile_rule({"id": f"U-{i}", "priority": i, "enabled": True, "text": txt})
        assert cr.when["fact"].startswith("unknown."), f"Mis-mapped unsupported window: {cr.when}"


def test_event_fields_shorthands_and_type_mismatches() -> None:
    cases = [
        ("If the days since the customer's last activity before tonight is 90 or more, then hold it for the analysts as dormant reactivation, and keep checking the rest.", "event.customer.last_active_days"),
        ('If the customer\'s own account is "A-1", then approve it with no fraud reason, and keep checking the rest.', "event.account_id"),
        ('If where this event was made is "Dhaka", then approve it with no fraud reason, and keep checking the rest.', "event.geo"),
        ("If the event's city is the customer's home city, then approve it with no fraud reason, and keep checking the rest.", "txn.geo_is_home"),
        ("If the customer has never paid this payee before, then hold it for the analysts as mule activity, and keep checking the rest.", "counterparty.is_new"),
        ("If the seq of the earlier event the verdict is about is 5, then approve it with no fraud reason, and keep checking the rest.", "event.ref_seq"),
        ('If the customer is "C-101", then approve it with no fraud reason, and keep checking the rest.', "event.customer.id"),
        ('If the sum of amounts over their earlier transfers or logins in the 60 minutes before this event is 50000 Taka or more, then hold it for the analysts as account takeover, and keep checking the rest.', "f.cust_amt_60m"),
    ]
    for i, (txt, expected_fact) in enumerate(cases):
        cr = compile_rule({"id": f"F-{i}", "priority": i, "enabled": True, "text": txt})
        assert cr.when["fact"] == expected_fact, f"Expected {expected_fact}, got {cr.when}"

    # Postfix and un-prefixed type mismatch comparisons
    tm1 = compile_rule({
        "id": "TM1", "priority": 1, "enabled": True,
        "text": 'If the amount is the string "7000" or more, then decline it as mule activity, and don\'t check any further rules.',
    })
    assert tm1.when == {"fact": "event.amount", "op": "gte", "value": "7000"}

    tm2 = compile_rule({
        "id": "TM2", "priority": 2, "enabled": True,
        "text": 'If the amount is more than "7000", then decline it as mule activity, and don\'t check any further rules.',
    })
    assert tm2.when == {"fact": "event.amount", "op": "gt", "value": "7000"}


def test_multi_rule_precedence_and_non_hold_fraud_verdict() -> None:
    async def _run() -> None:
        app = create_app()
        rules = [
            {
                "id": "R-1", "priority": 10, "enabled": True,
                "text": "If the amount is 1000 Taka or more, then approve it with no fraud reason, and keep checking the rest.",
            },
            {
                "id": "R-2", "priority": 20, "enabled": True,
                "text": "If the amount is 1000 Taka or more, then hold it for the analysts as mule activity, and keep checking the rest.",
            },
            {
                "id": "R-3", "priority": 30, "enabled": True,
                "text": "If the amount is 1000 Taka or more, then decline it as card testing, and keep checking the rest.",
            },
            {
                "id": "R-4", "priority": 40, "enabled": True,
                "text": "If the amount is 1000 Taka or more, then hold it for the analysts as mule activity, and don't check any further rules.",
            },
        ]
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            await client.post("/decide", json=_ss("S-MULTI", rules=rules))
            r2 = await client.post("/decide", json={
                "session_id": "S-MULTI", "seq": 2, "type": "TRANSFER",
                "ts": "2026-12-10T22:05:00+06:00", "received_at": "2026-12-10T22:05:00+06:00",
                "customer": _cust(), "account_id": "A-1", "amount": 5000, "rail": "NPSB",
                "device_id": "D-1", "geo": "Dhaka",
                "counterparty": {"account_id": "X-99", "bank": "B", "name": "N", "first_seen": None},
            })
            b = r2.json()
            assert b["decision"] == "DECLINE"
            assert b["matched_rules"] == ["R-1", "R-2", "R-3", "R-4"]
            assert b["reason_codes"] == ["MULE_ACTIVITY", "CARD_TESTING"]
            assert b["actions"] == []

            await client.post("/decide", json={
                "session_id": "S-MULTI", "seq": 3, "type": "ANALYST_VERDICT",
                "ts": "2026-12-10T22:06:00+06:00", "received_at": "2026-12-10T22:06:00+06:00",
                "ref_seq": 2, "verdict": "FRAUD",
            })
            await client.post("/decide", json={
                "session_id": "S-MULTI", "seq": 4, "type": "RULES_UPDATE",
                "ts": "2026-12-10T22:07:00+06:00", "received_at": "2026-12-10T22:07:00+06:00",
                "rules": {
                    "version": "R-2",
                    "default": {"decision": "APPROVE", "reason": "NONE"},
                    "rules": [{
                        "id": "R-CF", "priority": 1, "enabled": True,
                        "text": "If the payee is a confirmed fraudster, then decline it as mule activity, and don't check any further rules.",
                    }],
                },
            })
            r5 = await client.post("/decide", json={
                "session_id": "S-MULTI", "seq": 5, "type": "TRANSFER",
                "ts": "2026-12-10T22:08:00+06:00", "received_at": "2026-12-10T22:08:00+06:00",
                "customer": _cust(), "account_id": "A-1", "amount": 1000, "rail": "NPSB",
                "device_id": "D-1", "geo": "Dhaka",
                "counterparty": {"account_id": "X-99", "bank": "B", "name": "N", "first_seen": None},
            })
            assert r5.json()["facts"] == {"counterparty.confirmed_fraud": True}
            assert r5.json()["decision"] == "DECLINE"

    asyncio.run(_run())


def test_concurrent_duplicate_while_waiting_on_gap_and_validation_hardening() -> None:
    async def _run() -> None:
        app = create_app()
        async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
            # NaN must return 400 MALFORMED_JSON
            r_nan = await client.post("/decide", content=b'{"amount": NaN}', headers={"content-type": "application/json"})
            assert r_nan.status_code == 400 and r_nan.json() == {"error": "MALFORMED_JSON"}

            # Empty type "" must return 400 UNKNOWN_TYPE
            r_empty_type = await client.post("/decide", json={
                "session_id": "S-X", "seq": 1, "type": "",
                "ts": "2026-12-10T22:00:00+06:00", "received_at": "2026-12-10T22:00:00+06:00",
            })
            assert r_empty_type.status_code == 400 and r_empty_type.json() == {"error": "UNKNOWN_TYPE"}

            # Huge >64-bit priority allowed on rules
            ss = _ss("S-DUP-GAP", gap_ms=150, rules=[{
                "id": "R-BIG-PRIO", "priority": -10**25, "enabled": True,
                "text": "If the amount is 9999999 Taka or more, then decline it as mule activity, and don't check any further rules.",
            }])
            r_ss = await client.post("/decide", json=ss)
            assert r_ss.status_code == 200

            ev4 = {
                "session_id": "S-DUP-GAP", "seq": 4, "type": "BILL_PAY",
                "ts": "2026-12-10T22:05:00+06:00", "received_at": "2026-12-10T22:05:00+06:00",
                "customer": _cust(), "account_id": "A-1", "amount": 2500, "biller_category": "GAS",
            }
            ev4_diff = dict(ev4, amount=9999)

            r4a, r4b, r4c = await asyncio.gather(
                client.post("/decide", json=ev4),
                client.post("/decide", json=ev4),
                client.post("/decide", json=ev4_diff),
            )
            statuses = sorted([r4a.status_code, r4b.status_code, r4c.status_code])
            assert statuses in ([200, 200, 409], [200, 409, 409])
            if r4a.status_code == 200 and r4b.status_code == 200:
                assert r4a.json() == r4b.json()
                assert r4a.json()["balance_after"] == 97500

    asyncio.run(_run())


def test_round2_compiler_regressions_and_grammar_edge_cases() -> None:
    r_enum_list = compile_rule({
        "id": "R2-1", "priority": 1, "enabled": True,
        "text": (
            "If all of these: the event type is one of transfer, MFS cash-out, or bill payment, "
            "and the amount is 5000 Taka or more, "
            "then hold it for the analysts as mule activity, and keep checking the rest."
        ),
    })
    assert r_enum_list.when == {
        "all": [
            {"fact": "event.type", "op": "in", "value": ["TRANSFER", "MFS_CASHOUT", "BILL_PAY"]},
            {"fact": "event.amount", "op": "gte", "value": 5000},
        ]
    }

    r_ca_plain = compile_rule({
        "id": "R2-1b", "priority": 1, "enabled": True,
        "text": 'If the memo contains any of "scam", "urgent", and the amount is 5000 Taka or more, then hold it for the analysts as social engineering scam, and keep checking the rest.',
    })
    assert r_ca_plain.when == {
        "all": [
            {"fact": "event.memo", "op": "contains_any", "value": ["scam", "urgent"]},
            {"fact": "event.amount", "op": "gte", "value": 5000},
        ]
    }

    r_nested_all = compile_rule({
        "id": "R2-2a", "priority": 2, "enabled": True,
        "text": (
            'If either the payee is a confirmed fraudster or all of these: '
            'the amount is 50000 Taka or more, the rail is "RTGS", and the customer is aged 60 or more, '
            "then decline it as mule activity, and don't check any further rules."
        ),
    })
    assert r_nested_all.when == {
        "any": [
            {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
            {"all": [
                {"fact": "event.amount", "op": "gte", "value": 50000},
                {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                {"fact": "event.customer.age_band", "op": "eq", "value": "60+"},
            ]},
        ]
    }

    r_nested_any = compile_rule({
        "id": "R2-2b", "priority": 2, "enabled": True,
        "text": (
            "If both the customer's SIM was swapped 60 minutes ago or less and any one of these: "
            'the amount is 50000 Taka or more, the rail is "RTGS", or the payee is new, '
            "then decline it as account takeover, and don't check any further rules."
        ),
    })
    assert r_nested_any.when == {
        "all": [
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            {"any": [
                {"fact": "event.amount", "op": "gte", "value": 50000},
                {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
            ]},
        ]
    }

    r_commas = compile_rule({
        "id": "R2-3a", "priority": 3, "enabled": True,
        "text": (
            "If all of these: whole minutes, rounded down, from the latest earlier SIM swap of the same customer "
            "to this event is 60 or less, and how many days ago, counted on a calendar in Dhaka, "
            "the customer first paid this payee is 7 or less, "
            "then hold it for the analysts as account takeover, and keep checking the rest."
        ),
    })
    assert r_commas.when == {
        "all": [
            {"fact": "f.mins_since_sim_swap", "op": "lte", "value": 60},
            {"fact": "counterparty.first_seen_days", "op": "lte", "value": 7},
        ]
    }

    r_both_ends = compile_rule({
        "id": "R2-3b", "priority": 3, "enabled": True,
        "text": (
            "If the number of earlier outgoing payments (transfers, MFS cash-outs, card payments or bill payments) "
            "of the same account in the 10 minutes before this event, both ends of the window included, is 2 or more, "
            "and the customer's login worked, "
            "then hold it for the analysts as account takeover, and keep checking the rest."
        ),
    })
    assert r_both_ends.when == {
        "all": [
            {"fact": "f.out_count_10m", "op": "gte", "value": 2},
            {"fact": "event.success", "op": "eq", "value": True},
        ]
    }

    r_unit_eq = compile_rule({
        "id": "R2-4", "priority": 4, "enabled": True,
        "text": "If the amount equals 5000 Taka, then hold it for the analysts as card testing, and keep checking the rest.",
    })
    assert r_unit_eq.when == {"fact": "event.amount", "op": "eq", "value": 5000}

    kw_cases = [
        ('If the device before the change is "D-0", then hold it for the analysts as account takeover, and keep checking the rest.', "event.old_device_id"),
        ('If the account added as a beneficiary is "X-1", then hold it for the analysts as mule activity, and keep checking the rest.', "event.beneficiary.account_id"),
        ("If minutes since the latest earlier login of the same customer whose success equals true is 5 or less, then approve it with no fraud reason, and keep checking the rest.", "f.mins_since_login"),
        ("If the number of earlier logins of the same customer whose success equals false in the 30 minutes before this event is 3 or more, then hold it for the analysts as account takeover, and keep checking the rest.", "f.failed_logins_30m"),
        ("If the customer's balance is 5000 Taka or less, then hold it for the analysts as dormant reactivation, and keep checking the rest.", "account.balance"),
        ('If the memo of the latest earlier cash-out or transfer of the same account contains any of these, ignoring case: "urgent", then hold it for the analysts as social engineering scam, and keep checking the rest.', "f.last_out_memo"),
    ]
    for i, (txt, expected_kw) in enumerate(kw_cases):
        cr = compile_rule({"id": f"R2-5-{i}", "priority": i, "enabled": True, "text": txt})
        assert cr.when["fact"] == expected_kw, f"Expected {expected_kw}, got {cr.when}"


def test_wave3_compiler_regressions_and_deep_nesting() -> None:
    r_pr = compile_rule({
        "id": "W3-1a", "priority": 1, "enabled": True,
        "text": (
            "If all of these: the event type is one of login, password reset, or SIM swap, "
            "and the amount is 5000 Taka or more, "
            "then hold it for the analysts as account takeover, and keep checking the rest."
        ),
    })
    assert r_pr.when == {
        "all": [
            {"fact": "event.type", "op": "in", "value": ["LOGIN", "PASSWORD_RESET", "SIM_SWAP"]},
            {"fact": "event.amount", "op": "gte", "value": 5000},
        ]
    }

    r_list_or_subj = compile_rule({
        "id": "W3-1b", "priority": 1, "enabled": True,
        "text": (
            'If the memo contains any of these, ignoring case: "scam", "urgent", '
            'and the memo of the latest earlier transfer or MFS cash-out of the same account '
            'contains any of these, ignoring case: "bonus", '
            "then hold it for the analysts as social engineering scam, and keep checking the rest."
        ),
    })
    assert r_list_or_subj.when == {
        "all": [
            {"fact": "event.memo", "op": "contains_any", "value": ["scam", "urgent"]},
            {"fact": "f.last_out_memo", "op": "contains_any", "value": ["bonus"]},
        ]
    }

    r_semi_any = compile_rule({
        "id": "W3-2a", "priority": 2, "enabled": True,
        "text": (
            'If any one of these: the rail is "RTGS", the payee is new; '
            "and the amount is 50000 Taka or more, "
            "then decline it as mule activity, and don't check any further rules."
        ),
    })
    assert r_semi_any.when == {
        "all": [
            {"any": [
                {"fact": "event.rail", "op": "eq", "value": "RTGS"},
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
            ]},
            {"fact": "event.amount", "op": "gte", "value": 50000},
        ]
    }

    r_both_semi = compile_rule({
        "id": "W3-2b", "priority": 2, "enabled": True,
        "text": (
            'If both any one of these: the rail is "RTGS", the payee is new; '
            "and the amount is 50000 Taka or more, "
            "then decline it as mule activity, and don't check any further rules."
        ),
    })
    assert r_both_semi.when == r_semi_any.when

    r_either_colon_list_tail = compile_rule({
        "id": "W3-2c", "priority": 2, "enabled": True,
        "text": (
            'If either the payee is a confirmed fraudster or all of these: '
            'the rail is one of "RTGS", "NPSB"; and the amount is 50000 Taka or more, '
            "then decline it as mule activity, and don't check any further rules."
        ),
    })
    assert r_either_colon_list_tail.when == {
        "any": [
            {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True},
            {"all": [
                {"fact": "event.rail", "op": "in", "value": ["RTGS", "NPSB"]},
                {"fact": "event.amount", "op": "gte", "value": 50000},
            ]},
        ]
    }

    r_not_empty = compile_rule({
        "id": "W3-3a", "priority": 3, "enabled": True,
        "text": (
            "If it is not the case that any of an empty list of conditions is met, which is always false, "
            "then hold it for the analysts as mule activity, and keep checking the rest."
        ),
    })
    assert r_not_empty.when == {"not": {"any": []}}

    r_empty_and = compile_rule({
        "id": "W3-3b", "priority": 3, "enabled": True,
        "text": (
            "If all of an empty list of conditions are met, which is always true, "
            "and the amount is 5000 Taka or more, "
            "then hold it for the analysts as mule activity, and keep checking the rest."
        ),
    })
    assert r_empty_and.when == {
        "all": [
            {"all": []},
            {"fact": "event.amount", "op": "gte", "value": 5000},
        ]
    }

    r_num_pref = compile_rule({
        "id": "W3-4a", "priority": 4, "enabled": True,
        "text": "If whether the payee is new is more than the number 1, then decline it as mule activity, and don't check any further rules.",
    })
    assert r_num_pref.when == {"fact": "counterparty.is_new", "op": "gt", "value": 1}

    for i, bad_txt in enumerate([
        "If the number of earlier device changes of the same customer in the 60 minutes before this event is 2 or more, then decline it as account takeover, and don't check any further rules.",
        "If the sum of earlier card payments of the same card in the 10 minutes before this event is 5000 Taka or more, then decline it as card testing, and don't check any further rules.",
    ]):
        cr = compile_rule({"id": f"W3-4u-{i}", "priority": i, "enabled": True, "text": bad_txt})
        assert cr.when["fact"].startswith("unknown."), f"Should be unknown, got {cr.when}"

    assert compile_rule({
        "id": "W3-5a", "priority": 5, "enabled": True,
        "text": "If the city where this event was made is the customer's home city, then approve it with no fraud reason, and keep checking the rest.",
    }).when == {"fact": "txn.geo_is_home", "op": "eq", "value": True}

    assert compile_rule({
        "id": "W3-5b", "priority": 5, "enabled": True,
        "text": "If the transfer was sent by RTGS, then hold it for the analysts as mule activity, and keep checking the rest.",
    }).when == {"fact": "event.rail", "op": "eq", "value": "RTGS"}

    assert compile_rule({
        "id": "W3-5c", "priority": 5, "enabled": True,
        "text": 'If the account saved as a payee is "X-1", then hold it for the analysts as mule activity, and keep checking the rest.',
    }).when == {"fact": "event.beneficiary.account_id", "op": "eq", "value": "X-1"}

    assert compile_rule({
        "id": "W3-5d", "priority": 5, "enabled": True,
        "text": 'If the memo equals "", then approve it with no fraud reason, and keep checking the rest.',
    }).when == {"fact": "event.memo", "op": "eq", "value": ""}


def test_wave4_final_compiler_edge_cases() -> None:
    r_age = compile_rule({
        "id": "W4-1", "priority": 1, "enabled": True,
        "text": (
            "If the customer's age band is one of aged 18 to 25, or aged 60 or more, "
            "then hold it for the analysts as social engineering scam, and keep checking the rest."
        ),
    })
    assert r_age.when == {"fact": "event.customer.age_band", "op": "in", "value": ["18-25", "60+"]}

    r_ben_win = compile_rule({
        "id": "W4-2", "priority": 2, "enabled": True,
        "text": (
            "If the number of times this customer added a beneficiary in the 60 minutes before this event is 2 or more, "
            "then hold it for the analysts as account takeover, and keep checking the rest."
        ),
    })
    assert r_ben_win.when["fact"].startswith("unknown.")

    r_dev = compile_rule({
        "id": "W4-3a", "priority": 3, "enabled": True,
        "text": (
            "If on the same device, transfers or MFS cash-outs for at least 10000 Taka happened 2 or more times "
            "in the 60 minutes before this event, then decline it as mule activity, and don't check any further rules."
        ),
    })
    assert r_dev.when == {"fact": "f.dev_big_60m", "op": "gte", "value": 2}

    r_new90 = compile_rule({
        "id": "W4-3b", "priority": 4, "enabled": True,
        "text": (
            "If the sum of earlier transfers of the same account whose first-paid date is missing or null "
            "in the 90 minutes before this event is 50000 Taka or more, "
            "then hold it for the analysts as social engineering scam, and keep checking the rest."
        ),
    })
    assert r_new90.when == {"fact": "f.out_new_sum_90m", "op": "gte", "value": 50000}


def test_wave5_list_with_or_null() -> None:
    r = compile_rule({
        "id": "W5-1", "priority": 1, "enabled": True,
        "text": 'If the memo is one of "Bonus" or null, then hold it for the analysts as social engineering scam, and keep checking the rest.',
    })
    assert r.when == {"fact": "event.memo", "op": "in", "value": ["Bonus", None]}


def test_wave6_final_compiler_edge_cases() -> None:
    # Bug 1: comma-list ending in "or null" inside all of these:
    r1 = compile_rule({
        "id": "W6-1", "priority": 1, "enabled": True,
        "text": (
            'If all of these: the memo is one of "Cash", "Bonus" or null, '
            "and the amount is 5000 Taka or more, "
            "then hold it for the analysts as social engineering scam, and keep checking the rest."
        ),
    })
    assert r1.when == {
        "all": [
            {"fact": "event.memo", "op": "in", "value": ["Cash", "Bonus", None]},
            {"fact": "event.amount", "op": "gte", "value": 5000},
        ]
    }

    # Bug 2: inline "200 percent or more ..." and "more than 200 percent ..."
    r2 = compile_rule({
        "id": "W6-2", "priority": 2, "enabled": True,
        "text": (
            "If the amount is 200 percent or more of the customer's average monthly outgoing amount, "
            "then hold it for the analysts as social engineering scam, and keep checking the rest."
        ),
    })
    assert r2.when == {"fact": "txn.amount_pct_of_monthly_avg", "op": "gte", "value": 200}

    r2b = compile_rule({
        "id": "W6-2b", "priority": 2, "enabled": True,
        "text": (
            "If the amount is more than 200 percent of the customer's average monthly outgoing amount, "
            "then hold it for the analysts as social engineering scam, and keep checking the rest."
        ),
    })
    assert r2b.when == {"fact": "txn.amount_pct_of_monthly_avg", "op": "gt", "value": 200}

    # Bug 3: multi-word list headers ("these two words", "these two rails")
    r3a = compile_rule({
        "id": "W6-3a", "priority": 3, "enabled": True,
        "text": 'If the memo contains any of these two words, ignoring case: "scam", "urgent", then hold it for the analysts as social engineering scam, and keep checking the rest.',
    })
    assert r3a.when == {"fact": "event.memo", "op": "contains_any", "value": ["scam", "urgent"]}

    r3b = compile_rule({
        "id": "W6-3b", "priority": 3, "enabled": True,
        "text": 'If the rail is one of these two rails: "NPSB", "RTGS", then hold it for the analysts as mule activity, and keep checking the rest.',
    })
    assert r3b.when == {"fact": "event.rail", "op": "in", "value": ["NPSB", "RTGS"]}

    # Bug 4: "Once this rule matches," stop lead-in
    r4 = compile_rule({
        "id": "W6-4", "priority": 4, "enabled": True,
        "text": "Decline it as mule activity and freeze the account when the payee is a confirmed fraudster. Once this rule matches, don't check any further rules.",
    })
    assert r4.when == {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}
    assert r4.decision == "DECLINE" and r4.freeze is True and r4.stop is True

    # Bug 5a & 5b: segment enum list on "the customer" + "spent X Taka ... in outgoing payments"
    r5a = compile_rule({
        "id": "W6-5a", "priority": 5, "enabled": True,
        "text": "If the customer is one of elderly customers, or students, then hold it for the analysts as social engineering scam, and keep checking the rest.",
    })
    assert r5a.when == {"fact": "event.customer.segment", "op": "in", "value": ["ELDERLY", "STUDENT"]}

    r5b = compile_rule({
        "id": "W6-5b", "priority": 5, "enabled": True,
        "text": (
            "If this account spent 25000 Taka or more in outgoing payments "
            "(transfers, MFS cash-outs, card payments or bill payments) in the 30 minutes before this one, "
            "including this event, then hold it for the analysts as account takeover, and keep checking the rest."
        ),
    })
    assert r5b.when == {"fact": "f.out_sum_30m_inc", "op": "gte", "value": 25000}


def test_wave7_all_of_these_are_true_nested_and_dhaka_midnight() -> None:
    r = compile_rule({
        "id": "R-NESTED", "priority": 10, "enabled": True,
        "text": (
            "If it is not the case that both the customer's segment is salaried "
            "and the transfer is sent by BEFTN, and either the amount is more than 10000 Taka "
            "or all of these are true: the customer is aged 60 or more, "
            "it's a transfer to a payee they have never paid before, "
            "and it is not the case that the event's city is the customer's usual city, "
            "then hold it for the analysts as a social engineering scam, "
            "and keep checking the rest."
        ),
    })
    assert r.when == {
        "all": [
            {
                "not": {
                    "all": [
                        {"fact": "event.customer.segment", "op": "eq", "value": "SALARIED"},
                        {"fact": "event.rail", "op": "eq", "value": "BEFTN"},
                    ]
                }
            },
            {
                "any": [
                    {"fact": "event.amount", "op": "gt", "value": 10000},
                    {
                        "all": [
                            {"fact": "event.customer.age_band", "op": "eq", "value": "60+"},
                            {
                                "all": [
                                    {"fact": "event.type", "op": "eq", "value": "TRANSFER"},
                                    {"fact": "counterparty.is_new", "op": "eq", "value": True},
                                ]
                            },
                            {"not": {"fact": "txn.geo_is_home", "op": "eq", "value": True}},
                        ]
                    },
                ]
            },
        ]
    }


def test_wave8_astra_conditions_are_met_rails_and_received_before_ts() -> None:
    r = compile_rule({
        "id": "ASTRA-NESTED", "priority": 20, "enabled": True,
        "text": (
            "If all of these conditions are met: both the amount is at least 100 Taka "
            "and either the transfer was sent by one of these two rails: NPSB, BEFTN "
            "or it is not the case that the customer is a student, then hold it for the "
            "analysts as an account takeover, and keep checking the rest."
        ),
    })
    assert r.when == {
        "all": [
            {
                "all": [
                    {"fact": "event.amount", "op": "gte", "value": 100},
                    {
                        "any": [
                            {"fact": "event.rail", "op": "in", "value": ["NPSB", "BEFTN"]},
                            {"not": {"fact": "event.customer.segment", "op": "eq", "value": "STUDENT"}},
                        ]
                    },
                ]
            }
        ]
    }

    async def _run() -> None:
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=create_app()), base_url="http://test"
        ) as client:
            start = {
                "session_id": "S-W8",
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
                    "rules": {
                        "version": "1.0",
                        "default": {"decision": "APPROVE", "reason": "NONE"},
                        "rules": [
                            {
                                "id": "R-BANGLA",
                                "priority": 10,
                                "enabled": True,
                                "text": 'If the transfer memo contains any of these, ignoring case: "\u09dc", then hold it for the analysts as mule activity, and keep checking the rest.',
                            },
                            {
                                "id": "R-NESTED",
                                "priority": 20,
                                "enabled": True,
                                "text": (
                                    "If all of these conditions are met: both the amount is at least 100 Taka "
                                    "and either the transfer was sent by one of these two rails: NPSB, BEFTN "
                                    "or it is not the case that the customer is a student, then hold it for the "
                                    "analysts as an account takeover, and keep checking the rest."
                                ),
                            },
                        ],
                    },
                },
            }
            assert (await client.post("/decide", json=start)).status_code == 200

            bad_rec = {
                "session_id": "S-W8",
                "seq": 2,
                "type": "TRANSFER",
                "ts": "2026-12-10T22:05:00+06:00",
                "received_at": "2026-12-10T22:04:59+06:00",
                "customer": _cust("C-1"),
                "account_id": "A-1",
                "amount": 100,
                "rail": "NPSB",
                "device_id": "D-1",
                "geo": "Dhaka",
                "counterparty": {"account_id": "X-1", "bank": "B", "name": "N", "first_seen": None},
            }
            r_bad = await client.post("/decide", json=bad_rec)
            assert r_bad.status_code == 400
            assert r_bad.json() == {"error": "INVALID_FIELD"}

            good_ev = dict(bad_rec)
            good_ev["received_at"] = "2026-12-10T22:05:01+06:00"
            good_ev["memo"] = "payment \u09a1\u09bc notice"
            r_ok = await client.post("/decide", json=good_ev)
            assert r_ok.status_code == 200
            assert r_ok.json()["matched_rules"] == ["R-BANGLA", "R-NESTED"]
            assert r_ok.json()["decision"] == "HOLD"

    asyncio.run(_run())







