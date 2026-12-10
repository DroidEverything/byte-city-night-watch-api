"""Built-in facts, history features, and event field extraction."""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

DHAKA_TZ = timezone(timedelta(hours=6))


class _MissingType:
    """Sentinel representing a missing or null fact value."""

    def __repr__(self) -> str:
        return "MISSING"


MISSING = _MissingType()

BUILTIN_FACTS = frozenset({
    "account.balance",
    "txn.hour",
    "txn.geo_is_home",
    "txn.amount_pct_of_monthly_avg",
    "counterparty.is_new",
    "counterparty.first_seen_days",
    "counterparty.confirmed_fraud",
    "counterparty.mins_since_beneficiary_add",
})

FEATURE_KEYWORDS = frozenset({
    "f.agents_90m",
    "f.bills_20m",
    "f.card_30m",
    "f.card_cnt_5m",
    "f.card_count_10m",
    "f.card_max_120m",
    "f.card_max_30m",
    "f.card_txn_15m",
    "f.cash_count_60m",
    "f.cash_max_45m",
    "f.cashouts_10m",
    "f.cp_senders_30m",
    "f.cust_amt_60m",
    "f.dev_big_60m",
    "f.dev_fail_30m",
    "f.dev_people_60m",
    "f.devices_60m",
    "f.failed_25m",
    "f.failed_logins_20m",
    "f.failed_logins_30m",
    "f.failed_logins_45m",
    "f.failed_logins_60m",
    "f.last_memo",
    "f.last_out_memo",
    "f.last_reset_method",
    "f.mins_since_device_change",
    "f.mins_since_fail",
    "f.mins_since_login",
    "f.mins_since_out",
    "f.mins_since_reset",
    "f.mins_since_sim_swap",
    "f.new_device",
    "f.out_cnt_60m",
    "f.out_count_10m",
    "f.out_count_15m",
    "f.out_count_20m",
    "f.out_count_25m",
    "f.out_count_30m",
    "f.out_new_sum_90m",
    "f.out_sum_30m_inc",
    "f.out_sum_15m",
    "f.out_sum_30m",
    "f.out_sum_60m",
    "f.out_sum_90m",
    "f.payers_60m",
    "f.senders_15m",
    "f.senders_to_cp_60m",
    "f.small_card_10m",
    "f.tr_max_60m",
})

EVENT_FIELDS = frozenset({
    "event.type",
    "event.amount",
    "event.account_id",
    "event.customer.id",
    "event.customer.segment",
    "event.customer.age_band",
    "event.customer.account_age_days",
    "event.customer.last_active_days",
    "event.customer.avg_monthly_out",
    "event.customer.home_geo",
    "event.geo",
    "event.device_id",
    "event.rail",
    "event.memo",
    "event.counterparty.account_id",
    "event.counterparty.bank",
    "event.counterparty.name",
    "event.counterparty.first_seen",
    "event.agent_id",
    "event.card_id",
    "event.merchant.id",
    "event.merchant.category",
    "event.merchant.country",
    "event.entry_mode",
    "event.biller_category",
    "event.source",
    "event.source_country",
    "event.success",
    "event.old_device_id",
    "event.new_device_id",
    "event.method",
    "event.beneficiary.account_id",
    "event.beneficiary.bank",
    "event.beneficiary.name",
    "event.ref_seq",
    "event.verdict",
})

OUTGOING_PAYMENT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})
MONEY_OUT_TYPES = OUTGOING_PAYMENT_TYPES


def parse_ts(ts_str: str) -> datetime:
    """Parse ISO timestamp string into Dhaka-offset datetime."""
    return datetime.fromisoformat(ts_str).astimezone(DHAKA_TZ)


def get_event_field(event: dict[str, Any], fact_name: str) -> Any:
    """Resolve event.<path> on the current event. Returns MISSING if absent or null."""
    if not fact_name.startswith("event."):
        return MISSING
    parts = fact_name.split(".")[1:]
    cur: Any = event
    for p in parts:
        if type(cur) is not dict or p not in cur:
            return MISSING
        cur = cur[p]
    if cur is None:
        return MISSING
    # Arrays cannot be addressed / returned as leaf values
    if type(cur) in (list, dict):
        return MISSING
    return cur


def _key_account(ev: dict[str, Any]) -> Any:
    val = ev.get("account_id")
    return val if val is not None else MISSING


def _key_customer(ev: dict[str, Any]) -> Any:
    cust = ev.get("customer")
    if type(cust) is not dict:
        return MISSING
    val = cust.get("id")
    return val if val is not None else MISSING


def _key_card(ev: dict[str, Any]) -> Any:
    val = ev.get("card_id")
    return val if val is not None else MISSING


def _key_device(ev: dict[str, Any]) -> Any:
    val = ev.get("device_id")
    return val if val is not None else MISSING


def _key_counterparty(ev: dict[str, Any]) -> Any:
    cp = ev.get("counterparty")
    if type(cp) is not dict:
        return MISSING
    val = cp.get("account_id")
    return val if val is not None else MISSING


def _same_key(a: Any, b: Any) -> bool:
    if a is MISSING or b is MISSING:
        return False
    return type(a) is type(b) and a == b


def _in_window(ev_ts: datetime, now_ts: datetime, minutes: int) -> bool:
    delta = int((now_ts - ev_ts).total_seconds())
    return 0 <= delta <= minutes * 60


def _whole_minutes_since(ev_ts: datetime, now_ts: datetime) -> int:
    return int((now_ts - ev_ts).total_seconds()) // 60


class FactContext:
    """Computes and caches built-in facts and history features for one event."""

    def __init__(
        self,
        event: dict[str, Any],
        now_ts: datetime,
        available_balance: int | None,
        history: list[tuple[datetime, dict[str, Any]]],
        confirmed_fraud_payees: set[str],
        last_beneficiary_add: dict[tuple[str, str], datetime],
    ) -> None:
        self.event = event
        self.now_ts = now_ts
        self.available_balance = available_balance
        self.history = history
        self.confirmed_fraud_payees = confirmed_fraud_payees
        self.last_beneficiary_add = last_beneficiary_add
        self._cache: dict[str, Any] = {}

    def get(self, name: str) -> Any:
        """Compute or return cached fact/feature value (MISSING if not applicable/unknown)."""
        if name in self._cache:
            return self._cache[name]
        val = self._compute(name)
        self._cache[name] = val
        return val

    def _compute(self, name: str) -> Any:
        if name.startswith("event."):
            return get_event_field(self.event, name)
        if name in BUILTIN_FACTS:
            return self._compute_builtin(name)
        if name in FEATURE_KEYWORDS:
            return self._compute_feature(name)
        return MISSING

    def _compute_builtin(self, name: str) -> Any:
        ev = self.event
        ev_type = ev.get("type")
        is_money_out = ev_type in MONEY_OUT_TYPES

        if name == "account.balance":
            if not is_money_out or self.available_balance is None:
                return MISSING
            return self.available_balance

        if name == "txn.hour":
            if not is_money_out:
                return MISSING
            return self.now_ts.hour

        if name == "txn.geo_is_home":
            if ev_type not in {"TRANSFER", "MFS_CASHOUT"}:
                return MISSING
            geo = ev.get("geo")
            cust = ev.get("customer")
            home_geo = cust.get("home_geo") if type(cust) is dict else None
            if geo is None or home_geo is None:
                return MISSING
            return geo == home_geo

        if name == "txn.amount_pct_of_monthly_avg":
            if not is_money_out:
                return MISSING
            amount = ev.get("amount")
            cust = ev.get("customer")
            avg = cust.get("avg_monthly_out") if type(cust) is dict else None
            if type(amount) is not int or type(avg) is not int:
                return MISSING
            return (amount * 100) // max(1, avg)

        if ev_type != "TRANSFER":
            return MISSING

        cp = ev.get("counterparty")
        if type(cp) is not dict:
            return MISSING

        if name == "counterparty.is_new":
            return cp.get("first_seen") is None

        if name == "counterparty.first_seen_days":
            fs = cp.get("first_seen")
            if fs is None:
                return MISSING
            fs_date = datetime.strptime(fs, "%Y-%m-%d").date()
            return (self.now_ts.date() - fs_date).days

        if name == "counterparty.confirmed_fraud":
            cp_acc = cp.get("account_id")
            return cp_acc in self.confirmed_fraud_payees

        if name == "counterparty.mins_since_beneficiary_add":
            cust_id = _key_customer(ev)
            cp_acc = cp.get("account_id")
            if cust_id is MISSING or cp_acc is None:
                return MISSING
            add_ts = self.last_beneficiary_add.get((cust_id, cp_acc))
            if add_ts is None:
                return MISSING
            return _whole_minutes_since(add_ts, self.now_ts)

        return MISSING

    def _compute_feature(self, name: str) -> Any:
        # Determine key extractor on current event
        if name in {
            "f.agents_90m", "f.bills_20m", "f.cash_max_45m", "f.cashouts_10m",
            "f.last_memo", "f.last_out_memo", "f.mins_since_out", "f.out_cnt_60m",
            "f.out_count_10m", "f.out_count_15m", "f.out_count_20m", "f.out_count_25m",
            "f.out_count_30m", "f.out_new_sum_90m", "f.out_sum_30m_inc",
            "f.out_sum_15m", "f.out_sum_30m", "f.out_sum_60m", "f.out_sum_90m",
            "f.tr_max_60m",
        }:
            key_fn = _key_account
        elif name in {
            "f.card_30m", "f.card_cnt_5m", "f.card_count_10m", "f.card_max_120m",
            "f.card_max_30m", "f.card_txn_15m", "f.small_card_10m",
        }:
            key_fn = _key_card
        elif name in {
            "f.cash_count_60m", "f.cust_amt_60m", "f.devices_60m", "f.failed_25m",
            "f.failed_logins_20m", "f.failed_logins_30m", "f.failed_logins_45m",
            "f.failed_logins_60m", "f.last_reset_method", "f.mins_since_device_change",
            "f.mins_since_fail", "f.mins_since_login", "f.mins_since_reset",
            "f.mins_since_sim_swap", "f.new_device",
        }:
            key_fn = _key_customer
        elif name in {"f.dev_big_60m", "f.dev_fail_30m", "f.dev_people_60m"}:
            key_fn = _key_device
        elif name in {
            "f.cp_senders_30m", "f.payers_60m", "f.senders_15m", "f.senders_to_cp_60m",
        }:
            key_fn = _key_counterparty
        else:
            return MISSING

        cur_key = key_fn(self.event)
        if cur_key is MISSING:
            return MISSING

        # Latest-event features (walk backwards)
        if name == "f.last_memo":
            return self._latest_field(key_fn, cur_key, {"TRANSFER"}, "memo")
        if name == "f.last_out_memo":
            return self._latest_field(key_fn, cur_key, {"TRANSFER", "MFS_CASHOUT"}, "memo")
        if name == "f.last_reset_method":
            return self._latest_field(key_fn, cur_key, {"PASSWORD_RESET"}, "method")
        if name == "f.new_device":
            return self._latest_field(key_fn, cur_key, {"DEVICE_CHANGE"}, "new_device_id")

        if name == "f.mins_since_device_change":
            return self._mins_since(key_fn, cur_key, {"DEVICE_CHANGE"})
        if name == "f.mins_since_fail":
            return self._mins_since(key_fn, cur_key, {"LOGIN"}, lambda e: e.get("success") is False)
        if name == "f.mins_since_login":
            return self._mins_since(key_fn, cur_key, {"LOGIN"}, lambda e: e.get("success") is True)
        if name == "f.mins_since_out":
            return self._mins_since(key_fn, cur_key, OUTGOING_PAYMENT_TYPES)
        if name == "f.mins_since_reset":
            return self._mins_since(key_fn, cur_key, {"PASSWORD_RESET"})
        if name == "f.mins_since_sim_swap":
            return self._mins_since(key_fn, cur_key, {"SIM_SWAP"})

        # Windowed count / sum / max / distinct features
        if name == "f.agents_90m":
            return self._distinct_in_window(
                key_fn, cur_key, {"MFS_CASHOUT"}, 90,
                lambda e: e.get("agent_id"), include_current=True,
            )
        if name == "f.bills_20m":
            return self._count_in_window(key_fn, cur_key, {"BILL_PAY"}, 20)
        if name == "f.card_cnt_5m":
            return self._count_in_window(key_fn, cur_key, {"CARD_TXN"}, 5)
        if name == "f.card_count_10m":
            return self._count_in_window(key_fn, cur_key, {"CARD_TXN"}, 10)
        if name == "f.card_txn_15m":
            return self._count_in_window(key_fn, cur_key, {"CARD_TXN"}, 15)
        if name == "f.card_30m":
            return self._count_in_window(key_fn, cur_key, {"CARD_TXN"}, 30)
        if name == "f.card_max_120m":
            return self._max_in_window(key_fn, cur_key, {"CARD_TXN"}, 120, include_current=True)
        if name == "f.card_max_30m":
            return self._max_in_window(key_fn, cur_key, {"CARD_TXN"}, 30, include_current=False)
        if name == "f.small_card_10m":
            return self._count_in_window(
                key_fn, cur_key, {"CARD_TXN"}, 10,
                pred=lambda e: type(e.get("amount")) is int and e["amount"] <= 100,
            )
        if name == "f.cashouts_10m":
            return self._count_in_window(key_fn, cur_key, {"MFS_CASHOUT"}, 10)
        if name == "f.cash_max_45m":
            return self._max_in_window(key_fn, cur_key, {"MFS_CASHOUT"}, 45, include_current=False)
        if name == "f.cash_count_60m":
            return self._count_in_window(key_fn, cur_key, {"MFS_CASHOUT"}, 60)
        if name == "f.cp_senders_30m":
            return self._distinct_in_window(
                key_fn, cur_key, {"TRANSFER"}, 30,
                lambda e: e.get("account_id"), include_current=True,
            )
        if name == "f.cust_amt_60m":
            return self._sum_in_window(key_fn, cur_key, {"TRANSFER", "LOGIN"}, 60, include_current=False)
        if name == "f.dev_big_60m":
            return self._count_in_window(
                key_fn, cur_key, {"TRANSFER", "MFS_CASHOUT"}, 60,
                pred=lambda e: type(e.get("amount")) is int and e["amount"] >= 10000,
            )
        if name == "f.dev_fail_30m":
            return self._count_in_window(
                key_fn, cur_key, {"LOGIN"}, 30,
                pred=lambda e: e.get("success") is False,
            )
        if name == "f.dev_people_60m":
            return self._distinct_in_window(
                key_fn, cur_key, {"LOGIN", "TRANSFER"}, 60,
                lambda e: (e.get("customer") or {}).get("id") if type(e.get("customer")) is dict else None,
                include_current=False,
            )
        if name == "f.devices_60m":
            return self._distinct_in_window(
                key_fn, cur_key, {"LOGIN"}, 60,
                lambda e: e.get("device_id"), include_current=False,
            )
        if name == "f.failed_25m":
            return self._count_in_window(
                key_fn, cur_key, {"LOGIN"}, 25,
                pred=lambda e: e.get("success") is False,
            )
        if name.startswith("f.failed_logins_") and name.endswith("m"):
            minutes = int(name[len("f.failed_logins_"):-1])
            return self._count_in_window(
                key_fn, cur_key, {"LOGIN"}, minutes,
                pred=lambda e: e.get("success") is False,
            )
        if name == "f.out_cnt_60m":
            return self._count_in_window(key_fn, cur_key, OUTGOING_PAYMENT_TYPES, 60)
        if name.startswith("f.out_count_") and name.endswith("m"):
            minutes = int(name[len("f.out_count_"):-1])
            return self._count_in_window(key_fn, cur_key, OUTGOING_PAYMENT_TYPES, minutes)
        if name == "f.out_new_sum_90m":
            return self._sum_in_window(
                key_fn, cur_key, {"TRANSFER"}, 90,
                pred=lambda e: type(e.get("counterparty")) is dict and e["counterparty"].get("first_seen") is None,
                include_current=False,
            )
        if name == "f.out_sum_30m_inc":
            return self._sum_in_window(key_fn, cur_key, OUTGOING_PAYMENT_TYPES, 30, include_current=True)
        if name.startswith("f.out_sum_") and name.endswith("m"):
            minutes = int(name[len("f.out_sum_"):-1])
            return self._sum_in_window(key_fn, cur_key, OUTGOING_PAYMENT_TYPES, minutes, include_current=False)
        if name == "f.payers_60m":
            return self._distinct_in_window(
                key_fn, cur_key, {"TRANSFER"}, 60,
                lambda e: e.get("account_id"), include_current=False,
            )
        if name == "f.senders_15m":
            return self._distinct_in_window(
                key_fn, cur_key, {"TRANSFER"}, 15,
                lambda e: e.get("account_id"), include_current=True,
            )
        if name == "f.senders_to_cp_60m":
            return self._distinct_in_window(
                key_fn, cur_key, {"TRANSFER"}, 60,
                lambda e: e.get("account_id"), include_current=True,
            )
        if name == "f.tr_max_60m":
            return self._max_in_window(key_fn, cur_key, {"TRANSFER"}, 60, include_current=False)

        return MISSING

    def _latest_field(
        self,
        key_fn: Any,
        cur_key: Any,
        types: set[str] | frozenset[str],
        field_name: str,
    ) -> Any:
        for _, ev in reversed(self.history):
            if ev.get("type") in types and _same_key(key_fn(ev), cur_key):
                val = ev.get(field_name)
                return val if val is not None else MISSING
        return MISSING

    def _mins_since(
        self,
        key_fn: Any,
        cur_key: Any,
        types: set[str] | frozenset[str],
        pred: Any = None,
    ) -> Any:
        for ev_ts, ev in reversed(self.history):
            if ev.get("type") in types and _same_key(key_fn(ev), cur_key):
                if pred is None or pred(ev):
                    return _whole_minutes_since(ev_ts, self.now_ts)
        return MISSING

    def _iter_window(
        self,
        key_fn: Any,
        cur_key: Any,
        types: set[str] | frozenset[str],
        minutes: int,
        pred: Any = None,
        include_current: bool = False,
    ):
        for ev_ts, ev in reversed(self.history):
            if not _in_window(ev_ts, self.now_ts, minutes):
                # history is strictly ordered by ts; earlier events are older
                if (self.now_ts - ev_ts).total_seconds() > minutes * 60:
                    break
                continue
            if ev.get("type") in types and _same_key(key_fn(ev), cur_key):
                if pred is None or pred(ev):
                    yield ev
        if include_current:
            ev = self.event
            if ev.get("type") in types and _same_key(key_fn(ev), cur_key):
                if pred is None or pred(ev):
                    yield ev

    def _count_in_window(
        self,
        key_fn: Any,
        cur_key: Any,
        types: set[str] | frozenset[str],
        minutes: int,
        pred: Any = None,
    ) -> int:
        return sum(1 for _ in self._iter_window(key_fn, cur_key, types, minutes, pred, False))

    def _sum_in_window(
        self,
        key_fn: Any,
        cur_key: Any,
        types: set[str] | frozenset[str],
        minutes: int,
        pred: Any = None,
        include_current: bool = False,
    ) -> int:
        total = 0
        for ev in self._iter_window(key_fn, cur_key, types, minutes, pred, include_current):
            amt = ev.get("amount")
            if type(amt) is int:
                total += amt
        return total

    def _max_in_window(
        self,
        key_fn: Any,
        cur_key: Any,
        types: set[str] | frozenset[str],
        minutes: int,
        include_current: bool = False,
    ) -> Any:
        best: int | None = None
        for ev in self._iter_window(key_fn, cur_key, types, minutes, None, include_current):
            amt = ev.get("amount")
            if type(amt) is int:
                if best is None or amt > best:
                    best = amt
        return best if best is not None else MISSING

    def _distinct_in_window(
        self,
        key_fn: Any,
        cur_key: Any,
        types: set[str] | frozenset[str],
        minutes: int,
        val_fn: Any,
        include_current: bool = False,
    ) -> int:
        seen: set[tuple[type, Any]] = set()
        for ev in self._iter_window(key_fn, cur_key, types, minutes, None, include_current):
            v = val_fn(ev)
            if v is not None:
                seen.add((type(v), v))
        return len(seen)
