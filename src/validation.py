"""Strict request parsing, schema validation, and type-safe JSON equality."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any

VALID_EVENT_TYPES = frozenset({
    "SESSION_START",
    "SESSION_END",
    "RULES_UPDATE",
    "LOGIN",
    "DEVICE_CHANGE",
    "SIM_SWAP",
    "PASSWORD_RESET",
    "BENEFICIARY_ADD",
    "TRANSFER",
    "MFS_CASHOUT",
    "CARD_TXN",
    "BILL_PAY",
    "SALARY_CREDIT",
    "REMITTANCE_IN",
    "ANALYST_VERDICT",
})

MONEY_IN_TYPES = frozenset({"SALARY_CREDIT", "REMITTANCE_IN"})
MONEY_OUT_TYPES = frozenset({"TRANSFER", "MFS_CASHOUT", "CARD_TXN", "BILL_PAY"})
MONEY_TYPES = MONEY_IN_TYPES | MONEY_OUT_TYPES

CUSTOMER_REQUIRED_TYPES = frozenset({
    "BENEFICIARY_ADD",
    "BILL_PAY",
    "CARD_TXN",
    "DEVICE_CHANGE",
    "LOGIN",
    "MFS_CASHOUT",
    "PASSWORD_RESET",
    "REMITTANCE_IN",
    "SALARY_CREDIT",
    "SIM_SWAP",
    "TRANSFER",
})

VALID_RAILS = frozenset({"NPSB", "BEFTN", "RTGS", "INTERNAL"})
VALID_ENTRY_MODES = frozenset({"ONLINE", "POS"})
VALID_VERDICTS = frozenset({"FRAUD", "LEGIT"})
VALID_SEGMENTS = frozenset({"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"})
VALID_AGE_BANDS = frozenset({"18-25", "26-35", "36-45", "46-59", "60+"})
VALID_DECISIONS = frozenset({"APPROVE", "HOLD", "DECLINE"})
VALID_REASONS = frozenset({
    "ACCOUNT_TAKEOVER",
    "MULE_ACTIVITY",
    "SOCIAL_ENGINEERING_SCAM",
    "CARD_TESTING",
    "DORMANT_REACTIVATION",
    "NONE",
})

_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\+06:00$")
_DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")


class ValidationError(Exception):
    """Raised when an incoming event fails HTTP 400 validation."""

    def __init__(self, code: str, detail: str = "") -> None:
        super().__init__(detail or code)
        self.code = code
        self.detail = detail


def is_exact_int(val: Any) -> bool:
    """Return True if val is an integer and not a boolean."""
    return type(val) is int


def is_non_empty_str(val: Any) -> bool:
    """Return True if val is a non-empty string."""
    return type(val) is str and len(val) > 0


def parse_dhaka_ts(val: Any) -> datetime:
    """Validate and parse YYYY-MM-DDTHH:MM:SS+06:00 timestamp."""
    if type(val) is not str or not _TS_RE.match(val):
        raise ValidationError("INVALID_FIELD", f"Invalid timestamp: {val!r}")
    try:
        return datetime.fromisoformat(val)
    except ValueError as exc:
        raise ValidationError("INVALID_FIELD", f"Invalid timestamp calendar value: {val!r}") from exc


def validate_date_str(val: Any, field_name: str) -> None:
    """Validate YYYY-MM-DD date string."""
    if type(val) is not str or not _DATE_RE.match(val):
        raise ValidationError("INVALID_FIELD", f"Invalid date for {field_name}: {val!r}")
    try:
        datetime.strptime(val, "%Y-%m-%d")
    except ValueError as exc:
        raise ValidationError("INVALID_FIELD", f"Invalid calendar date for {field_name}: {val!r}") from exc


def json_equal(a: Any, b: Any) -> bool:
    """Compare two JSON-decoded values with strict JSON type equality (bool != int)."""
    if type(a) is not type(b):
        return False
    if isinstance(a, dict):
        if a.keys() != b.keys():
            return False
        return all(json_equal(a[k], b[k]) for k in a)
    if isinstance(a, list):
        if len(a) != len(b):
            return False
        return all(json_equal(x, y) for x, y in zip(a, b))
    return a == b


def _require_field(obj: dict[str, Any], key: str, prefix: str = "") -> Any:
    """Ensure key is present in obj and its value is not None."""
    if key not in obj or obj[key] is None:
        name = f"{prefix}{key}" if prefix else key
        raise ValidationError("MISSING_FIELD", f"Missing required field: {name}")
    return obj[key]


def _require_str(obj: dict[str, Any], key: str, prefix: str = "", allow_empty: bool = False) -> str:
    val = _require_field(obj, key, prefix)
    if type(val) is not str:
        raise ValidationError("INVALID_FIELD", f"Field {prefix}{key} must be a string")
    if not allow_empty and len(val) == 0:
        raise ValidationError("INVALID_FIELD", f"Field {prefix}{key} must be non-empty")
    return val


def _require_int(obj: dict[str, Any], key: str, min_val: int | None = 0, prefix: str = "") -> int:
    val = _require_field(obj, key, prefix)
    if not is_exact_int(val):
        raise ValidationError("INVALID_FIELD", f"Field {prefix}{key} must be an integer")
    if min_val is not None and val < min_val:
        raise ValidationError("INVALID_FIELD", f"Field {prefix}{key} must be >= {min_val}")
    return val


def _require_dict(obj: dict[str, Any], key: str, prefix: str = "") -> dict[str, Any]:
    val = _require_field(obj, key, prefix)
    if type(val) is not dict:
        raise ValidationError("INVALID_FIELD", f"Field {prefix}{key} must be an object")
    return val


def _validate_customer(event: dict[str, Any]) -> None:
    cust = _require_dict(event, "customer")
    _require_str(cust, "id", "customer.")
    seg = _require_str(cust, "segment", "customer.")
    if seg not in VALID_SEGMENTS:
        raise ValidationError("INVALID_FIELD", f"Unknown customer.segment: {seg}")
    age = _require_str(cust, "age_band", "customer.")
    if age not in VALID_AGE_BANDS:
        raise ValidationError("INVALID_FIELD", f"Unknown customer.age_band: {age}")
    _require_int(cust, "account_age_days", min_val=0, prefix="customer.")
    _require_int(cust, "last_active_days", min_val=0, prefix="customer.")
    _require_int(cust, "avg_monthly_out", min_val=0, prefix="customer.")
    _require_str(cust, "home_geo", "customer.")


def _validate_rules_obj(rules: Any, prefix: str = "rules.") -> None:
    if type(rules) is not dict:
        raise ValidationError("INVALID_FIELD", f"Field {prefix[:-1]} must be an object")
    _require_str(rules, "version", prefix)
    default_obj = _require_dict(rules, "default", prefix)
    dec = _require_str(default_obj, "decision", f"{prefix}default.")
    if dec not in VALID_DECISIONS:
        raise ValidationError("INVALID_FIELD", f"Invalid default decision: {dec}")
    reason = _require_str(default_obj, "reason", f"{prefix}default.")
    if reason not in VALID_REASONS:
        raise ValidationError("INVALID_FIELD", f"Invalid default reason: {reason}")
    rule_list = _require_field(rules, "rules", prefix)
    if type(rule_list) is not list:
        raise ValidationError("INVALID_FIELD", f"Field {prefix}rules must be an array")
    for idx, rule in enumerate(rule_list):
        if type(rule) is not dict:
            raise ValidationError("INVALID_FIELD", f"Rule at index {idx} must be an object")
        _require_str(rule, "id", f"{prefix}rules[{idx}].")
        _require_int(rule, "priority", min_val=None, prefix=f"{prefix}rules[{idx}].")
        enabled = _require_field(rule, "enabled", f"{prefix}rules[{idx}].")
        if type(enabled) is not bool:
            raise ValidationError("INVALID_FIELD", f"Rule {idx} enabled must be boolean")
        _require_str(rule, "text", f"{prefix}rules[{idx}].", allow_empty=False)


def _validate_config(event: dict[str, Any]) -> None:
    cfg = _require_dict(event, "config")
    ns = _require_field(cfg, "night_start", "config.")
    parse_dhaka_ts(ns)
    ne = _require_field(cfg, "night_end", "config.")
    parse_dhaka_ts(ne)
    _require_int(cfg, "hold_capacity_per_hour", min_val=0, prefix="config.")
    _require_int(cfg, "gap_timeout_ms", min_val=0, prefix="config.")
    accounts = _require_field(cfg, "accounts", "config.")
    if type(accounts) is not list:
        raise ValidationError("INVALID_FIELD", "config.accounts must be an array")
    for idx, acc in enumerate(accounts):
        if type(acc) is not dict:
            raise ValidationError("INVALID_FIELD", f"config.accounts[{idx}] must be an object")
        _require_str(acc, "account_id", f"config.accounts[{idx}].")
        _require_str(acc, "customer_id", f"config.accounts[{idx}].")
        _require_int(acc, "balance", min_val=0, prefix=f"config.accounts[{idx}].")
    rules = _require_field(cfg, "rules", "config.")
    _validate_rules_obj(rules, "config.rules.")


def validate_event(event: Any) -> dict[str, Any]:
    """Validate event JSON structure and fields. Raises ValidationError on HTTP 400 issues."""
    if type(event) is not dict:
        raise ValidationError("MALFORMED_JSON", "Request body must be a JSON object")

    _require_str(event, "session_id")
    _require_int(event, "seq", min_val=1)
    ev_type = _require_str(event, "type", allow_empty=True)
    ts_raw = _require_field(event, "ts")
    ts_dt = parse_dhaka_ts(ts_raw)
    recv_raw = _require_field(event, "received_at")
    recv_dt = parse_dhaka_ts(recv_raw)
    if recv_dt < ts_dt:
        raise ValidationError("INVALID_FIELD", "received_at cannot be earlier than ts")

    if ev_type not in VALID_EVENT_TYPES:
        raise ValidationError("UNKNOWN_TYPE", f"Unknown event type: {ev_type}")

    if ev_type in CUSTOMER_REQUIRED_TYPES:
        _validate_customer(event)

    if ev_type in MONEY_TYPES:
        _require_str(event, "account_id")
        _require_int(event, "amount", min_val=1)

    if ev_type == "SESSION_START":
        _validate_config(event)
    elif ev_type == "SESSION_END":
        pass
    elif ev_type == "RULES_UPDATE":
        rules = _require_field(event, "rules")
        _validate_rules_obj(rules, "rules.")
    elif ev_type == "LOGIN":
        _require_str(event, "device_id")
        _require_str(event, "geo")
        succ = _require_field(event, "success")
        if type(succ) is not bool:
            raise ValidationError("INVALID_FIELD", "success must be boolean")
    elif ev_type == "DEVICE_CHANGE":
        _require_str(event, "old_device_id")
        _require_str(event, "new_device_id")
    elif ev_type == "SIM_SWAP":
        pass
    elif ev_type == "PASSWORD_RESET":
        _require_str(event, "device_id")
        _require_str(event, "method")
    elif ev_type == "BENEFICIARY_ADD":
        ben = _require_dict(event, "beneficiary")
        _require_str(ben, "account_id", "beneficiary.")
        _require_str(ben, "bank", "beneficiary.")
        _require_str(ben, "name", "beneficiary.", allow_empty=True)
    elif ev_type == "TRANSFER":
        rail = _require_str(event, "rail")
        if rail not in VALID_RAILS:
            raise ValidationError("INVALID_FIELD", f"Invalid rail: {rail}")
        _require_str(event, "device_id")
        _require_str(event, "geo")
        cp = _require_dict(event, "counterparty")
        _require_str(cp, "account_id", "counterparty.")
        _require_str(cp, "bank", "counterparty.")
        _require_str(cp, "name", "counterparty.", allow_empty=True)
        if "first_seen" not in cp:
            raise ValidationError("MISSING_FIELD", "Missing required key: counterparty.first_seen")
        if cp["first_seen"] is not None:
            validate_date_str(cp["first_seen"], "counterparty.first_seen")
        if "memo" in event and event["memo"] is not None and type(event["memo"]) is not str:
            raise ValidationError("INVALID_FIELD", "memo must be string or null")
    elif ev_type == "MFS_CASHOUT":
        _require_str(event, "agent_id")
        _require_str(event, "geo")
        if "memo" in event and event["memo"] is not None and type(event["memo"]) is not str:
            raise ValidationError("INVALID_FIELD", "memo must be string or null")
    elif ev_type == "CARD_TXN":
        _require_str(event, "card_id")
        merch = _require_dict(event, "merchant")
        _require_str(merch, "id", "merchant.")
        _require_str(merch, "category", "merchant.")
        _require_str(merch, "country", "merchant.")
        mode = _require_str(event, "entry_mode")
        if mode not in VALID_ENTRY_MODES:
            raise ValidationError("INVALID_FIELD", f"Invalid entry_mode: {mode}")
    elif ev_type == "BILL_PAY":
        _require_str(event, "biller_category")
    elif ev_type == "SALARY_CREDIT":
        _require_str(event, "source")
    elif ev_type == "REMITTANCE_IN":
        _require_str(event, "source_country")
    elif ev_type == "ANALYST_VERDICT":
        _require_int(event, "ref_seq", min_val=1)
        verdict = _require_str(event, "verdict")
        if verdict not in VALID_VERDICTS:
            raise ValidationError("INVALID_FIELD", f"Invalid verdict: {verdict}")

    return event
