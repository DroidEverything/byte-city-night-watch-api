"""Per-session Night Watch state machine, OOO ordering, concurrency, and pipeline."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import date, datetime
from typing import Any

from src.compiler import CompilationError, compile_ruleset
from src.engine import CompiledRuleset, evaluate_ruleset
from src.features import FactContext, parse_ts
from src.validation import MONEY_IN_TYPES, MONEY_TYPES, json_equal

ACK_BODY: dict[str, Any] = {
    "decision": "ACK",
    "reason_codes": ["NONE"],
    "matched_rules": [],
    "actions": [],
}


@dataclass(frozen=True)
class OpenHold:
    account_id: str
    amount: int
    receiver_account_id: str | None


class NightSession:
    """Isolated state and async ordering coordinator for one banking night."""

    def __init__(self, session_id: str, config: dict[str, Any]) -> None:
        self.session_id = session_id
        self.cond = asyncio.Condition()
        self.next_seq = 1

        self.hold_capacity_per_hour: int = config["hold_capacity_per_hour"]
        self.gap_timeout_s: float = config["gap_timeout_ms"] / 1000.0

        self.balances: dict[str, int] = {}
        self.account_customers: dict[str, str] = {}
        for acc in config["accounts"]:
            aid = acc["account_id"]
            self.balances[aid] = acc["balance"]
            self.account_customers[aid] = acc["customer_id"]

        self.frozen_accounts: set[str] = set()
        self.open_holds: dict[int, OpenHold] = {}
        self.hour_holds: dict[tuple[date, int], int] = {}
        self.confirmed_fraud_payees: set[str] = set()
        self.last_beneficiary_add: dict[tuple[str, str], datetime] = {}

        self.history: list[tuple[datetime, dict[str, Any]]] = []
        self.stored_events: dict[int, dict[str, Any]] = {}
        self.stored_responses: dict[int, tuple[int, dict[str, Any]]] = {}
        self.given_up_seqs: set[int] = set()
        self.gap_deadlines: dict[int, float] = {}
        self.ended_at: float | None = None

        rules_obj = config["rules"]
        self.ruleset = CompiledRuleset(
            version=rules_obj["version"],
            default_decision=rules_obj["default"]["decision"],
            default_reason=rules_obj["default"]["reason"],
            rules=(),
        )

    def check_accounts(self, event: dict[str, Any]) -> str | None:
        """Return error code 'UNKNOWN_ACCOUNT' if a money event references an unknown account."""
        ev_type = event["type"]
        if ev_type not in MONEY_TYPES:
            return None
        if event["account_id"] not in self.balances:
            return "UNKNOWN_ACCOUNT"
        if ev_type == "TRANSFER" and event["rail"] == "INTERNAL":
            cp_acc = event["counterparty"]["account_id"]
            if cp_acc not in self.balances:
                return "UNKNOWN_ACCOUNT"
        return None

    async def handle(self, event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        """Process an event with OOO gap waiting, idempotency, and atomic execution."""
        seq = event["seq"]
        loop = asyncio.get_running_loop()

        async with self.cond:
            # 1. Duplicate / payload mismatch check
            if seq in self.stored_events:
                if json_equal(event, self.stored_events[seq]):
                    return self.stored_responses[seq]
                return 409, {"error": "PAYLOAD_MISMATCH"}

            # 2. Stale check
            if seq < self.next_seq or seq in self.given_up_seqs:
                return 409, {"error": "STALE_SEQ"}

            # 3. Wait for missing earlier seqs up to gap_timeout_ms per missing slot
            while seq > self.next_seq:
                if seq in self.stored_events:
                    if json_equal(event, self.stored_events[seq]):
                        return self.stored_responses[seq]
                    return 409, {"error": "PAYLOAD_MISMATCH"}
                if seq < self.next_seq or seq in self.given_up_seqs:
                    return 409, {"error": "STALE_SEQ"}

                missing_seq = self.next_seq
                deadline = self.gap_deadlines.get(missing_seq)
                if deadline is None:
                    deadline = loop.time() + self.gap_timeout_s
                    self.gap_deadlines[missing_seq] = deadline

                remaining = deadline - loop.time()
                if remaining <= 0:
                    # Gap timed out: give up missing_seq and advance
                    self.given_up_seqs.add(missing_seq)
                    self.gap_deadlines.pop(missing_seq, None)
                    self.next_seq += 1
                    self.cond.notify_all()
                    continue

                try:
                    await asyncio.wait_for(self.cond.wait(), timeout=remaining)
                except asyncio.TimeoutError:
                    # Check if missing_seq's deadline truly expired before giving it up
                    cur_dl = self.gap_deadlines.get(missing_seq)
                    if (
                        self.next_seq == missing_seq
                        and missing_seq not in self.stored_events
                        and cur_dl is not None
                        and loop.time() >= cur_dl - 0.001
                    ):
                        self.given_up_seqs.add(missing_seq)
                        self.gap_deadlines.pop(missing_seq, None)
                        self.next_seq += 1
                        self.cond.notify_all()

            # Re-check after waiting loop (handles concurrent duplicates of the same seq)
            if seq in self.stored_events:
                if json_equal(event, self.stored_events[seq]):
                    return self.stored_responses[seq]
                return 409, {"error": "PAYLOAD_MISMATCH"}
            if seq < self.next_seq or seq in self.given_up_seqs:
                return 409, {"error": "STALE_SEQ"}

            # 4. Execute atomically at seq == self.next_seq
            self.gap_deadlines.pop(seq, None)
            status, body = self._execute_in_order(event)
            self.stored_events[seq] = event
            self.stored_responses[seq] = (status, body)
            self.next_seq += 1
            self.cond.notify_all()
            return status, body

    def _execute_in_order(self, event: dict[str, Any]) -> tuple[int, dict[str, Any]]:
        ev_type = event["type"]
        ts_dt = parse_ts(event["ts"])

        if ev_type == "SESSION_START":
            try:
                self.ruleset = compile_ruleset(event["config"]["rules"])
            except CompilationError:
                # Session remains initialized with config/accounts and empty rules
                return 422, {"error": "COMPILATION_FAILED"}
            return 200, dict(ACK_BODY)

        if ev_type == "SESSION_END":
            self.ended_at = asyncio.get_running_loop().time()
            return 200, dict(ACK_BODY)

        if ev_type == "RULES_UPDATE":
            try:
                self.ruleset = compile_ruleset(event["rules"])
            except CompilationError:
                # Keep previous ruleset in force
                return 422, {"error": "COMPILATION_FAILED"}
            return 200, dict(ACK_BODY)

        if ev_type in {"LOGIN", "DEVICE_CHANGE", "SIM_SWAP", "PASSWORD_RESET"}:
            self.history.append((ts_dt, event))
            return 200, dict(ACK_BODY)

        if ev_type == "BENEFICIARY_ADD":
            self.history.append((ts_dt, event))
            cust_id = event["customer"]["id"]
            ben_acc = event["beneficiary"]["account_id"]
            self.last_beneficiary_add[(cust_id, ben_acc)] = ts_dt
            return 200, dict(ACK_BODY)

        if ev_type == "ANALYST_VERDICT":
            self.history.append((ts_dt, event))
            ref_seq = event["ref_seq"]
            verdict = event["verdict"]

            if ref_seq in self.open_holds:
                hold = self.open_holds.pop(ref_seq)
                if verdict == "FRAUD":
                    self.balances[hold.account_id] += hold.amount
                else:  # LEGIT
                    if hold.receiver_account_id is not None:
                        self.balances[hold.receiver_account_id] += hold.amount

            if verdict == "FRAUD":
                ref_event = self.stored_events.get(ref_seq)
                if ref_event is not None and ref_event.get("type") == "TRANSFER":
                    self.confirmed_fraud_payees.add(ref_event["counterparty"]["account_id"])

            return 200, dict(ACK_BODY)

        # Money events
        acc_id = event["account_id"]
        amt = event["amount"]

        # Step 1: Money coming in
        if ev_type in MONEY_IN_TYPES:
            self.balances[acc_id] += amt
            self.history.append((ts_dt, event))
            return 200, {
                "decision": "APPROVE",
                "reason_codes": ["NONE"],
                "matched_rules": [],
                "actions": [],
                "balance_after": self.balances[acc_id],
                "explanation": f"APPROVE incoming {ev_type} of {amt} Taka; credited to {acc_id}.",
            }

        # Step 2: Frozen account
        if acc_id in self.frozen_accounts:
            self.history.append((ts_dt, event))
            return 200, {
                "decision": "DECLINE",
                "reason_codes": ["ACCOUNT_FROZEN"],
                "matched_rules": [],
                "actions": [],
                "balance_after": self.balances[acc_id],
                "explanation": f"DECLINE because account {acc_id} is frozen.",
            }

        # Step 3: Funds check
        if self.balances[acc_id] < amt:
            self.history.append((ts_dt, event))
            return 200, {
                "decision": "DECLINE",
                "reason_codes": ["INSUFFICIENT_FUNDS"],
                "matched_rules": [],
                "actions": [],
                "balance_after": self.balances[acc_id],
                "explanation": (
                    f"DECLINE because available balance {self.balances[acc_id]} "
                    f"is lower than {amt}."
                ),
            }

        # Step 4: Rule engine
        ctx = FactContext(
            event=event,
            now_ts=ts_dt,
            available_balance=self.balances[acc_id],
            history=self.history,
            confirmed_fraud_payees=self.confirmed_fraud_payees,
            last_beneficiary_add=self.last_beneficiary_add,
        )
        decision, reason_codes, matched_rules, freeze, facts, explanation = evaluate_ruleset(
            self.ruleset, ctx
        )

        # Step 5: Hold capacity (Dhaka clock hour)
        hour_bucket = (ts_dt.date(), ts_dt.hour)
        if decision == "HOLD" and self.hour_holds.get(hour_bucket, 0) >= self.hold_capacity_per_hour:
            decision = "APPROVE"
            reason_codes = ["HOLD_CAPACITY_EXCEEDED"]
            explanation = (
                f"APPROVE (HOLD_CAPACITY_EXCEEDED) after {', '.join(matched_rules)}; "
                f"hour capacity {self.hold_capacity_per_hour} reached."
            )

        # Step 6: Freeze
        if decision == "DECLINE" and freeze:
            actions: list[dict[str, str]] = [{"type": "FREEZE", "account_id": acc_id}]
            self.frozen_accounts.add(acc_id)
        else:
            actions = []

        # Step 7: Apply and store
        if decision == "APPROVE":
            self.balances[acc_id] -= amt
            if ev_type == "TRANSFER" and event["rail"] == "INTERNAL":
                self.balances[event["counterparty"]["account_id"]] += amt
        elif decision == "HOLD":
            self.balances[acc_id] -= amt
            self.hour_holds[hour_bucket] = self.hour_holds.get(hour_bucket, 0) + 1
            recv_acc = (
                event["counterparty"]["account_id"]
                if (ev_type == "TRANSFER" and event["rail"] == "INTERNAL")
                else None
            )
            self.open_holds[event["seq"]] = OpenHold(
                account_id=acc_id,
                amount=amt,
                receiver_account_id=recv_acc,
            )

        self.history.append((ts_dt, event))
        return 200, {
            "decision": decision,
            "reason_codes": reason_codes,
            "matched_rules": matched_rules,
            "actions": actions,
            "balance_after": self.balances[acc_id],
            "facts": facts,
            "explanation": explanation,
        }


class SessionManager:
    """Thread/async-safe registry of isolated NightSession instances."""

    def __init__(self) -> None:
        self.sessions: dict[str, NightSession] = {}

    def get_or_create_session(self, event: dict[str, Any]) -> tuple[NightSession | None, str | None]:
        """Locate session or create on SESSION_START. Returns (session, error_code)."""
        sid = event["session_id"]
        ev_type = event["type"]

        if ev_type == "SESSION_START":
            if event["seq"] != 1:
                return None, "INVALID_FIELD"
            if sid not in self.sessions:
                # Prune heavy history buffers on old ended sessions to keep free-tier RAM flat
                now = asyncio.get_running_loop().time()
                for s in self.sessions.values():
                    if s.ended_at is not None and (now - s.ended_at) > 600.0 and s.history:
                        s.history.clear()
                        s.last_beneficiary_add.clear()
                self.sessions[sid] = NightSession(sid, event["config"])
            return self.sessions[sid], None

        session = self.sessions.get(sid)
        if session is None:
            return None, "UNKNOWN_SESSION"

        acc_err = session.check_accounts(event)
        if acc_err is not None:
            return None, acc_err

        return session, None
