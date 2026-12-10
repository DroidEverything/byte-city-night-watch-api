"""Deterministic English-to-AST rule compiler following Rule Language §1.7 and §2."""

from __future__ import annotations

import re
from typing import Any

from src.engine import CompiledRule, CompiledRuleset


class CompilationError(Exception):
    """Raised when a ruleset cannot be compiled (triggers HTTP 422)."""


_ENUM_PHRASES: dict[str, str] = {
    # Rails
    "npsb": "NPSB",
    "beftn": "BEFTN",
    "rtgs": "RTGS",
    "internal": "INTERNAL",
    # Segments
    "student": "STUDENT",
    "students": "STUDENT",
    "salaried": "SALARIED",
    "business": "BUSINESS",
    "elderly": "ELDERLY",
    "elderly customer": "ELDERLY",
    "elderly customers": "ELDERLY",
    "expat_family": "EXPAT_FAMILY",
    "expat family": "EXPAT_FAMILY",
    "expat families": "EXPAT_FAMILY",
    "general": "GENERAL",
    # Age bands
    "18-25": "18-25",
    "26-35": "26-35",
    "36-45": "36-45",
    "46-59": "46-59",
    "60+": "60+",
    "aged 60 or more": "60+",
    "60 or more": "60+",
    "aged 18 to 25": "18-25",
    "aged 26 to 35": "26-35",
    "aged 36 to 45": "36-45",
    "aged 46 to 59": "46-59",
    # Entry modes
    "online": "ONLINE",
    "pos": "POS",
    "point of sale": "POS",
    # Verdicts
    "fraud": "FRAUD",
    "legit": "LEGIT",
    "legitimate": "LEGIT",
    # Event types
    "login": "LOGIN",
    "device change": "DEVICE_CHANGE",
    "device_change": "DEVICE_CHANGE",
    "sim swap": "SIM_SWAP",
    "sim_swap": "SIM_SWAP",
    "password reset": "PASSWORD_RESET",
    "password_reset": "PASSWORD_RESET",
    "beneficiary add": "BENEFICIARY_ADD",
    "beneficiary_add": "BENEFICIARY_ADD",
    "transfer": "TRANSFER",
    "mfs cash-out": "MFS_CASHOUT",
    "mfs cashout": "MFS_CASHOUT",
    "mfs_cashout": "MFS_CASHOUT",
    "card payment": "CARD_TXN",
    "card_txn": "CARD_TXN",
    "bill payment": "BILL_PAY",
    "bill_pay": "BILL_PAY",
    "salary credit": "SALARY_CREDIT",
    "salary_credit": "SALARY_CREDIT",
    "incoming remittance": "REMITTANCE_IN",
    "remittance_in": "REMITTANCE_IN",
    "analyst verdict": "ANALYST_VERDICT",
    "analyst_verdict": "ANALYST_VERDICT",
}

_REASON_PHRASES: list[tuple[str, str]] = [
    ("account takeover", "ACCOUNT_TAKEOVER"),
    ("mule activity", "MULE_ACTIVITY"),
    ("social engineering scam", "SOCIAL_ENGINEERING_SCAM"),
    ("card testing", "CARD_TESTING"),
    ("dormant reactivation", "DORMANT_REACTIVATION"),
    ("no fraud reason", "NONE"),
]

_Q_TOKEN_RE = re.compile(r"__Q(\d+)__")


def _mask_quotes_and_parens(text: str) -> tuple[str, list[str]]:
    """Replace double-quoted strings with __Q{i}__ placeholders."""
    quotes: list[str] = []
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == '"':
            j = i + 1
            buf: list[str] = []
            while j < n:
                if text[j] == "\\" and j + 1 < n:
                    buf.append(text[j + 1])
                    j += 2
                elif text[j] == '"':
                    break
                else:
                    buf.append(text[j])
                    j += 1
            if j >= n:
                # Unclosed quote
                raise CompilationError(f"Unclosed quote in rule text: {text}")
            idx = len(quotes)
            quotes.append("".join(buf))
            out.append(f"__Q{idx}__")
            i = j + 1
        else:
            out.append(text[i])
            i += 1
    return "".join(out), quotes


def _strip_outer_parens(s: str) -> str:
    s = s.strip()
    while s.startswith("(") and s.endswith(")"):
        depth = 0
        matched = True
        for i, ch in enumerate(s):
            if ch == "(":
                depth += 1
            elif ch == ")":
                depth -= 1
                if depth == 0 and i < len(s) - 1:
                    matched = False
                    break
        if matched and depth == 0:
            s = s[1:-1].strip()
        else:
            break
    return s


def _find_top_level(text: str, pattern: str) -> int:
    """Find first occurrence of regex pattern at paren depth 0."""
    depth = 0
    i = 0
    n = len(text)
    regex = re.compile(pattern, re.IGNORECASE)
    while i < n:
        ch = text[i]
        if ch == "(":
            depth += 1
            i += 1
        elif ch == ")":
            depth = max(0, depth - 1)
            i += 1
        elif depth == 0:
            m = regex.match(text, i)
            if m:
                return i
            i += 1
        else:
            i += 1
    return -1


_LIST_NOUN_OPT = (
    r"(?:\s+(?:\d+|one|two|three|four|five|six|seven|eight|nine|ten))?"
    r"(?:\s+(?:words?|strings?|values?|items?|phrases?|terms?|rails?|segments?|"
    r"age\s+bands?|bands?|countries?|categories?|banks?|methods?|types?|modes?|verdicts?|options?|names?))?"
)
_STOP_PREFIX = (
    r"(?:[.,;]\s*)?"
    r"(?:(?:once|if|when|even\s+if|even\s+when|after)\s+(?:that|it|this(?:\s+rule)?)\s+matches[.,;]?\s*|"
    r"after\s+(?:that|this)[.,;]?\s*|then\s+)?(?:and\s+|still\s+)?"
)
_SEGMENTS = frozenset({"STUDENT", "SALARIED", "BUSINESS", "ELDERLY", "EXPAT_FAMILY", "GENERAL"})
_AGE_BANDS = frozenset({"18-25", "26-35", "36-45", "46-59", "60+"})


def _disambiguate_customer_fact(fact_kw: str, values: list[Any]) -> str:
    """Resolve bare 'the customer' to segment/age_band when values are known customer enums."""
    if fact_kw != "event.customer.id":
        return fact_kw
    non_null = [v for v in values if v is not None]
    if not non_null:
        return fact_kw
    if all(type(v) is str and v in _SEGMENTS for v in non_null):
        return "event.customer.segment"
    if all(type(v) is str and v in _AGE_BANDS for v in non_null):
        return "event.customer.age_band"
    return fact_kw


def _extract_outcome_and_condition(masked: str) -> tuple[str, dict[str, Any], bool]:
    """Split masked rule text into (condition_str, then_dict, stop_bool)."""
    s = masked.strip()
    if s.endswith("."):
        s = s[:-1].strip()

    # Extract stop flag (typically at the end of the text)
    stop: bool | None = None
    stop_patterns: list[tuple[str, bool]] = [
        (_STOP_PREFIX + r"don'?t check any further rules\.?$", True),
        (_STOP_PREFIX + r"do not check any further rules\.?$", True),
        (_STOP_PREFIX + r"keep checking the rest\.?$", False),
        (_STOP_PREFIX + r"keep checking any further rules\.?$", False),
    ]
    for pat, val in stop_patterns:
        m = re.search(pat, s, flags=re.IGNORECASE)
        if m:
            stop = val
            s = s[: m.start()].strip()
            if s.endswith(".") or s.endswith(","):
                s = s[:-1].strip()
            break

    if stop is None:
        raise CompilationError(f"Missing stop instruction in rule: {masked}")

    # Determine whether condition comes first or outcome comes first
    cond_str = ""
    outcome_str = ""

    low = s.lower()
    if low.startswith("if ") or low.startswith("when "):
        # Find ', then ' or ' then ' at depth 0
        idx = _find_top_level(s, r"(?:,\s*|\s+)then\b")
        if idx != -1:
            m = re.match(r"(?:,\s*|\s+)then\b", s[idx:], re.IGNORECASE)
            assert m is not None
            cond_str = s[len("if ") if low.startswith("if ") else len("when "): idx].strip()
            outcome_str = s[idx + m.end():].strip()
        else:
            # Fallback: ', approve [it]' / '. Decline [it]' / '; hold [it]'
            idx2 = _find_top_level(s, r"[.,;]\s*(?:approve|hold|decline)(?:\s+it)?\b")
            if idx2 == -1:
                raise CompilationError(f"Cannot separate condition and outcome: {masked}")
            cond_str = s[len("if ") if low.startswith("if ") else len("when "): idx2].strip()
            outcome_str = s[idx2 + 1:].strip()
    else:
        # Outcome first: "<outcome> when <cond>" or "<outcome> if <cond>"
        idx = _find_top_level(s, r"\b(?:when|if)\b")
        if idx == -1:
            raise CompilationError(f"Cannot find when/if in outcome-first rule: {masked}")
        m = re.match(r"(?:when|if)\b", s[idx:], re.IGNORECASE)
        assert m is not None
        outcome_str = s[:idx].strip()
        cond_str = s[idx + m.end():].strip()

    # Parse outcome
    out_low = outcome_str.lower()
    if re.search(r"\bapprove\b", out_low):
        decision = "APPROVE"
    elif re.search(r"\bhold\b", out_low):
        decision = "HOLD"
    elif re.search(r"\bdecline\b", out_low):
        decision = "DECLINE"
    else:
        raise CompilationError(f"Unknown decision in outcome: {outcome_str}")

    reason = None
    for phrase, code in _REASON_PHRASES:
        if phrase in out_low:
            reason = code
            break
    if reason is None:
        raise CompilationError(f"Unknown reason in outcome: {outcome_str}")

    freeze = decision == "DECLINE" and bool(re.search(r"\bfreeze\b", out_low))

    return cond_str, {"decision": decision, "reason": reason, "freeze": freeze}, stop


def _looks_like_clause(text: str) -> bool:
    """Heuristic: true if text appears to be a standalone condition clause rather than a bare noun."""
    low = f" {text.strip().lower()} "
    if any(
        kw in low
        for kw in (
            " is ", " was ", " are ", " were ", " equals ", " contains ",
            " has ", " have ", " had ", " made ", " sent ", " paid ", " spent ", " swapped ",
            " was reset ", " has reset ", " reset their ", " reset the ",
            " failed ", " logged ", " worked ", " succeeded ", " happened ",
            " matches ", " changed ", " added ", " saved ",
            " exceeds ", " it's ", " it is ", " there ", " both ", " either ",
            " all of ", " any ", " not the case ",
            " sent by ", " sent via ", " sent over ",
        )
    ):
        return True
    return False


_ALL_COLON_HDR = (
    r"(?:(?:all|both|every(?:\s+one)?)\s+of\s+(?:these|the\s+following)(?:\s+(?:conditions?|things?|checks?|rules?|items?))?"
    r"(?:\s+(?:(?:are|is)\s+(?:true|met)|apply|applies|hold|holds))?|"
    r"(?:these\s+)?(?:two|three|four|five|six|seven|eight|nine|ten|\d+)\s+things(?:\s+(?:come\s+together|are\s+true|are\s+met|hold))?)"
)
_ANY_COLON_HDR = (
    r"(?:(?:any(?:\s+one)?|either)\s+of\s+(?:these|the\s+following)(?:\s+(?:conditions?|things?|checks?|rules?|items?))?"
    r"(?:\s+(?:(?:are|is)\s+(?:true|met)|apply|applies|hold|holds))?|"
    r"at\s+least\s+one\s+of\s+these(?:\s+(?:conditions?|things?))?(?:\s+(?:(?:are|is)\s+(?:true|met)))?)"
)


def _is_list_value_token(tok: str) -> bool:
    s = tok.strip().rstrip(".;")
    if not s:
        return False
    low = s.lower()
    if re.match(
        r"^(?:ignoring\s+case\b|an?\s+empty\s+list\b|which\s+is\s+(?:never|always)\s+(?:true|false)\b)",
        low,
    ):
        return True
    if re.fullmatch(r"(?:(?:the\s+)?string\s+)?__Q\d+__", s, re.IGNORECASE):
        return True
    if re.fullmatch(
        r"(?:(?:the\s+)?number\s+)?-?\d+(?:\s*(?:taka|minutes?(?:\s+ago)?|days?(?:\s+ago)?|times?|percent|%))?",
        low,
    ):
        return True
    if re.fullmatch(r"(?:(?:the\s+)?boolean\s+)?(?:true|false)|null", low):
        return True
    cleaned = re.sub(r"^(?:a|an|the)\s+", "", low).strip()
    if cleaned in _ENUM_PHRASES or low in _ENUM_PHRASES:
        return True
    if re.fullmatch(r"[A-Z0-9_+-]+", s):
        return True
    return False


def _next_chunk_is_list_item(text: str) -> bool:
    """Check whether the immediately following element after a separator is a list value."""
    s = text.lstrip()
    low = s.lower()
    if re.match(
        r"^(?:ignoring\s+case\b|an?\s+empty\s+list\b|which\s+is\s+(?:never|always)\s+(?:true|false)\b)",
        low,
    ):
        return True
    depth = 0
    end = len(s)
    for idx, c in enumerate(s):
        if c == "(":
            depth += 1
        elif c == ")":
            depth = max(0, depth - 1)
        elif depth == 0:
            sub = s[idx:]
            if c in ",;":
                end = idx
                break
            if (
                idx > 0
                and c.isspace()
                and re.match(r"\s+(?:and|or)\s+", sub, re.IGNORECASE)
                and not re.match(r"\s+or\s+(?:more|less)\b", sub, re.IGNORECASE)
            ):
                end = idx
                break
    return _is_list_value_token(s[:end])


def _split_top_level_clauses(s: str, sep_kind: str) -> list[str]:
    """Split s on top-level 'and'/'or'/',' while respecting (), list tails, colon lists, and both/either."""
    parts: list[str] = []
    depth = 0
    group_stack: list[str] = []  # tracks 'both', 'either', and 'colon_list' scopes
    in_list_tail = False
    last = 0
    i = 0
    n = len(s)

    while i < n:
        ch = s[i]
        if ch == "(":
            depth += 1
            i += 1
            continue
        if ch == ")":
            depth = max(0, depth - 1)
            i += 1
            continue

        if depth == 0:
            sub = s[i:]
            sub_low = sub.lower()
            at_word_start = (i == 0 or not s[i - 1].isalnum())

            # Detect nested colon-introduced list header
            if at_word_start:
                m_colon_hdr = re.match(
                    rf"(?:{_ALL_COLON_HDR}|{_ANY_COLON_HDR})\s*:",
                    sub_low,
                )
                if m_colon_hdr:
                    group_stack.append("colon_list")
                    i += m_colon_hdr.end()
                    continue

            # Detect list tail operators so their comma/or/and lists aren't split as boolean groups
            if at_word_start and re.match(
                rf"(?:(?:is|was|are|were)(?:\s+(?:sent\s+(?:by|via|over)|made\s+(?:in|by|via)|from))?\s+(?:one|none)\s+of(?:\s+(?:these|the\s+following){_LIST_NOUN_OPT})?|contains any of(?:\s+(?:these|the\s+following){_LIST_NOUN_OPT})?(?:,\s*ignoring case)?)\b",
                sub_low,
            ):
                in_list_tail = True

            # Only push 'both' / 'either' when starting a grouping expression (not "both of/ends/sides")
            if at_word_start and re.match(r"both\b(?!\s+(?:of|ends|sides)\b)", sub_low):
                group_stack.append("both")
            elif at_word_start and re.match(r"either\b(?!\s+(?:of|end|side)\b)", sub_low):
                group_stack.append("either")

            if ch == ";" and not in_list_tail and "colon_list" in group_stack:
                idx_c = len(group_stack) - 1 - group_stack[::-1].index("colon_list")
                group_stack.pop(idx_c)

            if in_list_tail:
                m_semi = re.match(r";\s*(?:(?:and|or)\s+)?", sub, re.IGNORECASE)
                if m_semi:
                    in_list_tail = False
                    if sep_kind == "comma" and not group_stack:
                        parts.append(s[last:i].strip())
                        i += m_semi.end()
                        last = i
                        continue
                else:
                    m_sep_after = re.match(
                        r"(?:,\s*(?:(?:and\s+on top of (?:both|all) of those|and|or)\s+)?|\s+(?:and|or)\s+)",
                        sub,
                        re.IGNORECASE,
                    )
                    if m_sep_after and not _next_chunk_is_list_item(sub[m_sep_after.end():]):
                        in_list_tail = False

            if not in_list_tail:
                # Check 'and' separator (handles 'both' popping across all sep_kinds)
                m_and = None
                if s[i].isspace() or s[i] in ",;":
                    m_and = re.match(
                        r"(?:[;,]\s*(?:and\s+)?on top of (?:both|all) of those\s+|[;,]\s*and\s+|\s+and\s+)",
                        sub,
                        re.IGNORECASE,
                    )
                if m_and:
                    lhs = s[last:i].strip()
                    rhs = s[i + m_and.end():].strip()
                    if (
                        "both" in group_stack
                        and group_stack[-1] == "both"
                        and _looks_like_clause(lhs)
                        and _looks_like_clause(rhs)
                    ):
                        group_stack.pop()
                        i += m_and.end()
                        continue
                    if not group_stack and sep_kind == "and" and _looks_like_clause(lhs) and _looks_like_clause(rhs):
                        parts.append(lhs)
                        i += m_and.end()
                        last = i
                        continue

                # Check 'or' separator (handles 'either' popping across all sep_kinds)
                m_or = None
                if (s[i].isspace() or s[i] in ",;") and not re.match(r"^(?:[;,]\s*|\s+)or\s+(?:more|less|null)\b", sub_low):
                    m_or = re.match(r"(?:[;,]\s*or\s+|\s+or\s+)", sub, re.IGNORECASE)
                if m_or:
                    lhs = s[last:i].strip()
                    rhs = s[i + m_or.end():].strip()
                    if (
                        "either" in group_stack
                        and group_stack[-1] == "either"
                        and _looks_like_clause(lhs)
                        and _looks_like_clause(rhs)
                    ):
                        group_stack.pop()
                        i += m_or.end()
                        continue
                    if not group_stack and sep_kind == "or" and _looks_like_clause(lhs) and _looks_like_clause(rhs):
                        parts.append(lhs)
                        i += m_or.end()
                        last = i
                        continue

                if sep_kind == "comma" and not group_stack:
                    m_comma = re.match(
                        r"(?:;\s*(?:(?:and|or)\s+)?|\s*,\s*(?:and\s+on top of (?:both|all) of those\s+|(?:and|or)\s+)|\s*,\s+)",
                        sub,
                        re.IGNORECASE,
                    )
                    if m_comma and not re.match(
                        r",\s*(?:ignoring case|which is |including\b|also count|excluding\b|counting\b|not counting\b|"
                        r"both ends\b|rounded down\b|counted on\b|whose\b|when this event happened\b|the current event\b|"
                        r"is\b|was\b|equals\b|contains\b)",
                        sub_low,
                    ):
                        lhs = s[last:i].strip()
                        rhs = s[i + m_comma.end():].strip()
                        if _looks_like_clause(lhs) and _looks_like_clause(rhs):
                            parts.append(lhs)
                            i += m_comma.end()
                            last = i
                            continue

        i += 1

    tail = s[last:].strip()
    if tail:
        parts.append(tail)
    return [p for p in parts if p]


def _parse_condition(s: str, quotes: list[str]) -> dict[str, Any]:
    s = _strip_outer_parens(s.strip().rstrip(".;"))
    s_low = s.lower()

    # 1. Top-level AND / OR splitting
    and_parts = _split_top_level_clauses(s, "and")
    if len(and_parts) > 1:
        return {"all": [_parse_condition(p, quotes) for p in and_parts]}

    or_parts = _split_top_level_clauses(s, "or")
    if len(or_parts) > 1:
        return {"any": [_parse_condition(p, quotes) for p in or_parts]}

    # 2. Leading negation covering this whole group/clause
    m_not = re.match(r"^it is not the case that\s+(.+)$", s, re.IGNORECASE)
    if m_not:
        return {"not": _parse_condition(m_not.group(1).strip(), quotes)}

    # 3. Explicit colon-introduced group prefixes
    m_all_list = re.match(
        rf"^{_ALL_COLON_HDR}\s*:\s*(.+)$",
        s,
        re.IGNORECASE,
    )
    if m_all_list:
        body = m_all_list.group(1).strip()
        items = _split_top_level_clauses(body, "comma")
        if len(items) == 1:
            items = _split_top_level_clauses(body, "and")
        return {"all": [_parse_condition(it, quotes) for it in items]}

    m_any_list = re.match(
        rf"^{_ANY_COLON_HDR}\s*:\s*(.+)$",
        s,
        re.IGNORECASE,
    )
    if m_any_list:
        body = m_any_list.group(1).strip()
        items = _split_top_level_clauses(body, "comma")
        if len(items) == 1:
            items = _split_top_level_clauses(body, "or")
        return {"any": [_parse_condition(it, quotes) for it in items]}

    # 4. Unwrap whole-expression "both ... and ..." / "either ... or ..."
    if s_low.startswith("both ") and not re.match(r"^both\s+(?:of|ends|sides)\b", s_low):
        parts = _split_top_level_clauses(s[5:].strip(), "and")
        if len(parts) >= 2:
            return {"all": [_parse_condition(p, quotes) for p in parts]}

    if s_low.startswith("either ") and not re.match(r"^either\s+(?:of|end|side)\b", s_low):
        parts = _split_top_level_clauses(s[7:].strip(), "or")
        if len(parts) >= 2:
            return {"any": [_parse_condition(p, quotes) for p in parts]}

    # 5. Empty condition groups (after NOT/AND/OR so negated & sibling empty groups work)
    if "empty list of conditions" in s_low:
        if "all of" in s_low or "always true" in s_low:
            return {"all": []}
        return {"any": []}

    return _parse_leaf(s, quotes)


def _unquote(tok: str, quotes: list[str]) -> str | None:
    m = _Q_TOKEN_RE.fullmatch(tok.strip())
    if m:
        return quotes[int(m.group(1))]
    return None


def _parse_single_value(raw: str, quotes: list[str]) -> Any:
    s = raw.strip().rstrip(".")
    s_low = s.lower()

    # Explicit type prefixes (§1.7: "the number 1", "the string __Q0__")
    m_num = re.match(r"^(?:the\s+)?number\s+(-?\d+)(?:\s*(?:taka|minutes?|days?))?$", s_low)
    if m_num:
        return int(m_num.group(1))
    m_str = re.match(r"^(?:the\s+)?string\s+(__Q\d+__)$", s, re.IGNORECASE)
    if m_str:
        return _unquote(m_str.group(1), quotes)
    m_bool = re.match(r"^(?:the\s+)?boolean\s+(true|false)$", s_low)
    if m_bool:
        return m_bool.group(1) == "true"

    qval = _unquote(s, quotes)
    if qval is not None:
        return qval

    if s_low == "true":
        return True
    if s_low == "false":
        return False
    if s_low == "null":
        return None
    m_int_unit = re.fullmatch(
        r"(-?\d+)(?:\s*(?:taka|minutes?(?:\s+ago)?|days?(?:\s+ago)?|times?|percent|%))?",
        s_low,
    )
    if m_int_unit:
        return int(m_int_unit.group(1))

    # Try published enum phrases
    cleaned = re.sub(r"^(?:a|an|the)\s+", "", s_low).strip()
    if cleaned in _ENUM_PHRASES:
        return _ENUM_PHRASES[cleaned]
    if s_low in _ENUM_PHRASES:
        return _ENUM_PHRASES[s_low]

    # Fallback: uppercase token if looks like enum
    if re.fullmatch(r"[A-Z0-9_+-]+", s):
        return s

    return s


def _parse_value_list(raw: str, quotes: list[str]) -> list[Any]:
    s = raw.strip().rstrip(".")
    # Remove explanatory tail like ", which is never true"
    s = re.sub(r",?\s*which is (?:never|always) (?:true|false).*$", "", s, flags=re.IGNORECASE).strip()
    if "empty list" in s.lower():
        return []
    if s.startswith(":"):
        s = s[1:].strip()
    # Split by commas and 'or'/'and' outside quotes (do not split "or more/less" inside enum tokens like "aged 60 or more")
    tokens = re.split(
        r"\s*,\s*(?:or|and)?\s*|\s+(?:and|or(?!\s+(?:more|less)\b))\s+",
        s,
        flags=re.IGNORECASE,
    )
    out: list[Any] = []
    for tok in tokens:
        t = tok.strip()
        if not t:
            continue
        out.append(_parse_single_value(t, quotes))
    return out


def _is_inclusive_window(d_clean: str) -> bool:
    if re.search(
        r"\b(?:does\s+not|doesn'?t|do\s+not|not)\s+(?:count|includ)|\bexclud|\bwithout\s+this\b",
        d_clean,
    ):
        return False
    return bool(
        re.search(
            r"\binclud|\balso\s+count|\bcounting\s+(?:this|the\s+current)|\bcounts?\s+too|\bwith\s+this\b|\bcurrent\s+(?:event|transfer|payment)\s+(?:also\s+)?counts?",
            d_clean,
        )
    )


def _unknown_kw(d_clean: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "_", d_clean).strip("_")[:48] or "unknown"
    return f"unknown.{slug}"


def _resolve_keyword(desc: str, quotes: list[str], is_numeric_cmp: bool = False) -> str:
    """Map an English fact/feature description to its exact Keyword Table name."""
    d = desc.lower()
    d_clean = re.sub(r"\s+", " ", d).strip()
    has_any_min_win = bool(re.search(r"\b\d+\s+minutes?\b", d_clean))

    # --- 1. History features (check multi-kind outgoing payments BEFORE single payment types) ---
    # Outgoing payments (4 kinds)
    if "outgoing payment" in d_clean or (
        "transfer" in d_clean and "mfs cash" in d_clean and "card payment" in d_clean and "bill payment" in d_clean
    ):
        if (
            "sum" in d_clean
            or "spent" in d_clean
            or "combined amount" in d_clean
            or "total amount" in d_clean
            or "total taka" in d_clean
            or "total value" in d_clean
            or ("total" in d_clean and "number" not in d_clean and "count" not in d_clean)
        ):
            if re.search(r"\b30\s+minutes?\b", d_clean):
                if _is_inclusive_window(d_clean):
                    return "f.out_sum_30m_inc"
                return "f.out_sum_30m"
            for w, kw in [(15, "f.out_sum_15m"), (60, "f.out_sum_60m"), (90, "f.out_sum_90m")]:
                if re.search(rf"\b{w}\s+minutes?\b", d_clean):
                    return kw
            return _unknown_kw(d_clean)
        if has_any_min_win:
            for w, kw in [
                (10, "f.out_count_10m"),
                (15, "f.out_count_15m"),
                (20, "f.out_count_20m"),
                (25, "f.out_count_25m"),
                (30, "f.out_count_30m"),
                (60, "f.out_cnt_60m"),
            ]:
                if re.search(rf"\b{w}\s+minutes?\b", d_clean):
                    return kw
            return _unknown_kw(d_clean)
        return "f.mins_since_out"

    # MFS distinct agents 90m
    if ("agent" in d_clean or "mfs agent" in d_clean) and (
        "different" in d_clean or "distinct" in d_clean or "unique" in d_clean
    ):
        if re.search(r"\b90\s+minutes?\b", d_clean):
            return "f.agents_90m"
        if has_any_min_win:
            return _unknown_kw(d_clean)

    # Bill payments 20m
    if "bill payment" in d_clean and (
        "sum" in d_clean or "total amount" in d_clean or "total taka" in d_clean
    ):
        return _unknown_kw(d_clean)
    if "bill payment" in d_clean and (
        "number" in d_clean or "count" in d_clean or "made" in d_clean or "paid" in d_clean or "sent" in d_clean or "earlier" in d_clean
    ):
        if re.search(r"\b20\s+minutes?\b", d_clean):
            return "f.bills_20m"
        if has_any_min_win:
            return _unknown_kw(d_clean)

    # Card features
    if "card payment" in d_clean or "same card" in d_clean:
        if "sum" in d_clean or "total amount" in d_clean or "total taka" in d_clean:
            return _unknown_kw(d_clean)
        if "largest" in d_clean or "maximum" in d_clean or "max " in d_clean or "highest" in d_clean:
            if re.search(r"\b120\s+minutes?\b", d_clean):
                return "f.card_max_120m"
            if re.search(r"\b30\s+minutes?\b", d_clean):
                return "f.card_max_30m"
            return _unknown_kw(d_clean)
        if re.search(
            r"\b(?:100(?:\s+taka)?\s+or\s+less|(?:at\s+most|no\s+more\s+than)\s+100(?:\s+taka)?|small)\b",
            d_clean,
        ):
            if re.search(r"\b10\s+minutes?\b", d_clean):
                return "f.small_card_10m"
            return _unknown_kw(d_clean)
        if re.search(r"\b5\s+minutes?\b", d_clean):
            return "f.card_cnt_5m"
        if re.search(r"\b10\s+minutes?\b", d_clean):
            return "f.card_count_10m"
        if re.search(r"\b15\s+minutes?\b", d_clean):
            return "f.card_txn_15m"
        if re.search(r"\b30\s+minutes?\b", d_clean):
            return "f.card_30m"
        if has_any_min_win:
            return _unknown_kw(d_clean)

    # Device features (check BEFORE cashout/login features)
    if "device" in d_clean:
        if "10000" in d_clean or "at least 10000" in d_clean:
            if re.search(r"\b60\s+minutes?\b", d_clean):
                return "f.dev_big_60m"
            if has_any_min_win:
                return _unknown_kw(d_clean)
        if ("failed" in d_clean or "did not work" in d_clean or "didn't work" in d_clean or "equals false" in d_clean or "is false" in d_clean) and ("login" in d_clean or "log in" in d_clean):
            if re.search(r"\b30\s+minutes?\b", d_clean):
                return "f.dev_fail_30m"
            if has_any_min_win:
                return _unknown_kw(d_clean)
        if "different" in d_clean or "distinct" in d_clean or "unique" in d_clean:
            if re.search(r"\b60\s+minutes?\b", d_clean):
                if (
                    "different customer" in d_clean
                    or "distinct customer" in d_clean
                    or "unique customer" in d_clean
                    or "different people" in d_clean
                    or "same device" in d_clean
                ):
                    return "f.dev_people_60m"
                if (
                    "different device" in d_clean
                    or "distinct device" in d_clean
                    or "unique device" in d_clean
                    or "same customer" in d_clean
                ):
                    return "f.devices_60m"
            if has_any_min_win:
                return _unknown_kw(d_clean)
        if "change" in d_clean or "changed" in d_clean:
            if (
                ("old device" in d_clean or "device before" in d_clean)
                and not is_numeric_cmp
                and "minutes" not in d_clean
                and "since" not in d_clean
            ):
                return "event.old_device_id"
            if (
                ("new device" in d_clean or "device after" in d_clean)
                and not is_numeric_cmp
                and "minutes" not in d_clean
                and "since" not in d_clean
            ):
                return "f.new_device" if ("latest" in d_clean or "last" in d_clean or "earlier" in d_clean or "most recent" in d_clean or "previous" in d_clean) else "event.new_device_id"
            if has_any_min_win:
                return _unknown_kw(d_clean)
            return "f.mins_since_device_change"

    # Cashout features
    if ("mfs cash-out" in d_clean or "mfs cashout" in d_clean or "cash-out" in d_clean or "cash out" in d_clean) and "transfer" not in d_clean:
        if "sum" in d_clean or "total amount" in d_clean or "total taka" in d_clean:
            return _unknown_kw(d_clean)
        if "largest" in d_clean or "maximum" in d_clean or "max " in d_clean or "highest" in d_clean:
            if re.search(r"\b45\s+minutes?\b", d_clean):
                return "f.cash_max_45m"
            return _unknown_kw(d_clean)
        if re.search(r"\b10\s+minutes?\b", d_clean):
            return "f.cashouts_10m"
        if re.search(r"\b60\s+minutes?\b", d_clean):
            return "f.cash_count_60m"
        if has_any_min_win:
            return _unknown_kw(d_clean)

    # Counterparty / payee sender features
    if ("payee" in d_clean or "counterparty" in d_clean) and (
        "different" in d_clean or "distinct" in d_clean or "unique" in d_clean or "senders" in d_clean or "accounts" in d_clean or "payers" in d_clean
    ):
        if re.search(r"\b15\s+minutes?\b", d_clean):
            return "f.senders_15m"
        if re.search(r"\b30\s+minutes?\b", d_clean):
            return "f.cp_senders_30m"
        if re.search(r"\b60\s+minutes?\b", d_clean):
            if _is_inclusive_window(d_clean):
                return "f.senders_to_cp_60m"
            return "f.payers_60m"
        if has_any_min_win:
            return _unknown_kw(d_clean)

    # Customer combined login/transfer sum
    if ("sum" in d_clean or "total" in d_clean) and "login" in d_clean and "transfer" in d_clean:
        if re.search(r"\b60\s+minutes?\b", d_clean):
            return "f.cust_amt_60m"
        if has_any_min_win:
            return _unknown_kw(d_clean)

    # Failed logins (customer)
    if (
        "failed" in d_clean
        or "failed to log in" in d_clean
        or "unsuccessful login" in d_clean
        or "did not work" in d_clean
        or "didn't work" in d_clean
        or "equals false" in d_clean
        or "is false" in d_clean
    ) and ("login" in d_clean or "log in" in d_clean):
        if has_any_min_win:
            for w, kw in [(20, "f.failed_logins_20m"), (25, "f.failed_25m"), (30, "f.failed_logins_30m"), (45, "f.failed_logins_45m"), (60, "f.failed_logins_60m")]:
                if re.search(rf"\b{w}\s+minutes?\b", d_clean):
                    return kw
            return _unknown_kw(d_clean)
        return "f.mins_since_fail"

    # Successful login mins since
    if ("login" in d_clean or "logged in" in d_clean) and (
        "succeeded" in d_clean or "successful" in d_clean or "worked" in d_clean or "equals true" in d_clean or "is true" in d_clean
    ):
        if has_any_min_win:
            return _unknown_kw(d_clean)
        return "f.mins_since_login"

    # SIM swap mins since
    if "sim" in d_clean and "swap" in d_clean:
        if has_any_min_win:
            return _unknown_kw(d_clean)
        return "f.mins_since_sim_swap"

    # Password reset features vs event.method
    if "password reset" in d_clean or ("password" in d_clean and "reset" in d_clean):
        if "method" in d_clean and ("latest" in d_clean or "last" in d_clean or "earlier" in d_clean or "most recent" in d_clean or "previous" in d_clean):
            return "f.last_reset_method"
        if "method" in d_clean or "how the password was reset" in d_clean:
            return "event.method"
        if has_any_min_win:
            return _unknown_kw(d_clean)
        return "f.mins_since_reset"

    # Latest memo features vs event.memo
    if "memo" in d_clean and ("latest" in d_clean or "last" in d_clean or "earlier" in d_clean or "most recent" in d_clean or "previous" in d_clean):
        if "mfs cash" in d_clean or "cash-out" in d_clean or "cash out" in d_clean or "cashout" in d_clean or "outgoing" in d_clean:
            return "f.last_out_memo"
        if "transfer" in d_clean:
            return "f.last_memo"

    # Outgoing new payee sum 90m
    if (
        ("sum" in d_clean or "total" in d_clean)
        and "transfer" in d_clean
        and (
            "never paid" in d_clean
            or "new payee" in d_clean
            or "first_seen" in d_clean
            or "first seen" in d_clean
            or ("first" in d_clean and ("missing" in d_clean or "null" in d_clean))
        )
    ):
        if re.search(r"\b90\s+minutes?\b", d_clean):
            return "f.out_new_sum_90m"
        if has_any_min_win:
            return _unknown_kw(d_clean)

    # Transfer max 60m
    if ("largest" in d_clean or "maximum" in d_clean or "max " in d_clean or "highest" in d_clean) and "transfer" in d_clean:
        if re.search(r"\b60\s+minutes?\b", d_clean):
            return "f.tr_max_60m"
        return _unknown_kw(d_clean)

    # Check explicit event.ref_seq before aggregate/earlier hard guard
    if "ref_seq" in d_clean or "seq of the earlier event" in d_clean or "earlier event the verdict is about" in d_clean:
        return "event.ref_seq"

    # Hard guard: any remaining windowed/history-aggregate phrase is an unsupported feature -> missing
    if has_any_min_win or (
        "beneficiary" not in d_clean
        and (
            "earlier" in d_clean
            or "largest" in d_clean
            or "maximum" in d_clean
            or "sum of" in d_clean
            or "total amount" in d_clean
            or "distinct" in d_clean
            or "minutes since" in d_clean
            or bool(re.search(r"\bdifferent\s+\w+\s+among\b", d_clean))
        )
    ):
        return _unknown_kw(d_clean)

    # --- 2. Built-in facts (8) ---
    if "balance" in d_clean or "spend from" in d_clean:
        return "account.balance"
    if "hour" in d_clean and ("dhaka" in d_clean or "clock" in d_clean or "event happened" in d_clean or "transaction hour" in d_clean):
        return "txn.hour"
    if ("home city" in d_clean or "home district" in d_clean or "usual city" in d_clean or "geo matches home" in d_clean) and (
        "same as" in d_clean or "matches" in d_clean or "from" in d_clean or "is at" in d_clean or "whether" in d_clean
        or "where this event was made" in d_clean or "event's city" in d_clean or "happened in" in d_clean or "in the customer's" in d_clean
    ):
        return "txn.geo_is_home"
    if ("percent" in d_clean or "percentage" in d_clean or "% of" in d_clean) and "monthly" in d_clean:
        return "txn.amount_pct_of_monthly_avg"
    if "confirmed fraud" in d_clean or "confirmed as a fraudster" in d_clean or "confirmed fraudster" in d_clean:
        return "counterparty.confirmed_fraud"
    if (
        "beneficiary" in d_clean
        and ("added" in d_clean or "saved" in d_clean)
        and ("minutes" in d_clean or "since" in d_clean or is_numeric_cmp)
        and not ("bank" in d_clean or "name" in d_clean or "account added as" in d_clean or "account saved as" in d_clean)
    ):
        return "counterparty.mins_since_beneficiary_add"
    if ("days ago" in d_clean or "days since" in d_clean or (is_numeric_cmp and "date" not in d_clean)) and ("first paid" in d_clean or "first_seen" in d_clean):
        return "counterparty.first_seen_days"
    if "never paid before" in d_clean or "payee is new" in d_clean or "payee has never been paid" in d_clean or "whether the payee is new" in d_clean:
        return "counterparty.is_new"

    # --- 3. Event fields (event.<path>) ---
    if "ref_seq" in d_clean or "seq of the earlier event" in d_clean or "earlier event the verdict is about" in d_clean:
        return "event.ref_seq"
    if "event type" in d_clean or "kind of event" in d_clean or "type of event" in d_clean or "type of this event" in d_clean:
        return "event.type"
    if "average monthly" in d_clean or "monthly outgoing" in d_clean:
        return "event.customer.avg_monthly_out"
    if "account age" in d_clean or "days since the customer's account was opened" in d_clean or "account was opened" in d_clean:
        return "event.customer.account_age_days"
    if "last active" in d_clean or "last activity" in d_clean or "days since the customer was last active" in d_clean or "inactive" in d_clean:
        return "event.customer.last_active_days"
    if "segment" in d_clean:
        return "event.customer.segment"
    if "age band" in d_clean or "customer's age" in d_clean:
        return "event.customer.age_band"
    if "home city" in d_clean or "home district" in d_clean or "usual city" in d_clean:
        return "event.customer.home_geo"
    if "customer id" in d_clean or "customer's id" in d_clean:
        return "event.customer.id"
    if "amount" in d_clean:
        return "event.amount"
    if "rail" in d_clean:
        return "event.rail"
    if "memo" in d_clean:
        return "event.memo"
    if "payee's bank" in d_clean or "counterparty's bank" in d_clean or "payee bank" in d_clean:
        return "event.counterparty.bank"
    if "payee's name" in d_clean or "counterparty's name" in d_clean or "payee name" in d_clean:
        return "event.counterparty.name"
    if "payee's account" in d_clean or "counterparty's account" in d_clean or "payee account" in d_clean:
        return "event.counterparty.account_id"
    if "first paid" in d_clean or "first seen" in d_clean:
        return "event.counterparty.first_seen"
    if "beneficiary's bank" in d_clean or "saved payee's bank" in d_clean:
        return "event.beneficiary.bank"
    if "beneficiary's name" in d_clean or "saved payee's name" in d_clean:
        return "event.beneficiary.name"
    if "beneficiary's account" in d_clean or "saved payee's account" in d_clean or "account added as a beneficiary" in d_clean or "account saved as a beneficiary" in d_clean or "account saved as a payee" in d_clean or "account added as a payee" in d_clean:
        return "event.beneficiary.account_id"
    if "merchant's category" in d_clean or "merchant category" in d_clean or "what the merchant sells" in d_clean:
        return "event.merchant.category"
    if "merchant's country" in d_clean or "merchant country" in d_clean:
        return "event.merchant.country"
    if "merchant id" in d_clean or "merchant's id" in d_clean or "the merchant" in d_clean:
        return "event.merchant.id"
    if "entry mode" in d_clean or "how the card was used" in d_clean:
        return "event.entry_mode"
    if "card id" in d_clean or "the card used" in d_clean:
        return "event.card_id"
    if "biller category" in d_clean or "kind of bill" in d_clean:
        return "event.biller_category"
    if "agent id" in d_clean or "mfs agent" in d_clean:
        return "event.agent_id"
    if "source country" in d_clean or "where the remittance came from" in d_clean:
        return "event.source_country"
    if "salary source" in d_clean or "who paid the salary" in d_clean:
        return "event.source"
    if "old device" in d_clean:
        return "event.old_device_id"
    if "new device" in d_clean:
        return "event.new_device_id"
    if "device" in d_clean:
        return "event.device_id"
    if "city or district" in d_clean or "where this event was made" in d_clean or ("where" in d_clean and "was made" in d_clean and re.search(r"\b(?:city|district)\b", d_clean)) or "location" in d_clean or "place" in d_clean or "geo" in d_clean or re.fullmatch(r"(?:the\s+)?(?:city|district)", d_clean):
        return "event.geo"
    if "reset method" in d_clean or "how the password was reset" in d_clean:
        return "event.method"
    if "login succeeded" in d_clean or "whether the login worked" in d_clean:
        return "event.success"
    if "verdict" in d_clean:
        return "event.verdict"
    if "account id" in d_clean or "customer's account" in d_clean or "own account" in d_clean or "source account" in d_clean or "sender's account" in d_clean or "sending account" in d_clean or re.fullmatch(r"(?:the|this)\s+account", d_clean):
        return "event.account_id"
    if re.fullmatch(r"(?:the|this)\s+customer", d_clean):
        return "event.customer.id"

    return _unknown_kw(d_clean)


def _parse_leaf(clause: str, quotes: list[str]) -> dict[str, Any]:
    s = _strip_outer_parens(clause.strip().rstrip(".;"))
    s_low = s.lower()

    # 1. Special shorthand event / boolean clauses with no explicit operator
    # e.g., "it's a transfer to a payee they have never paid before" -> AND of event.type=TRANSFER and counterparty.is_new=true
    m_tr_new = re.match(
        r"^(?:it'?s|it is)\s+a\s+transfer\s+to\s+a\s+payee\s+(?:they|this customer|the customer)\s+(?:have|has)\s+never\s+paid\s+before$",
        s_low,
    )
    if m_tr_new:
        return {
            "all": [
                {"fact": "event.type", "op": "eq", "value": "TRANSFER"},
                {"fact": "counterparty.is_new", "op": "eq", "value": True},
            ]
        }

    m_ev_type = re.match(
        r"^(?:it'?s|it is|this is|this event is|the event is|the transaction is)\s+(?:a|an)\s+"
        r"(transfer|login|sim swap|device change|password reset|beneficiary add|mfs cash-?out|card payment|bill payment|salary credit|incoming remittance|analyst verdict)$",
        s_low,
    )
    if m_ev_type:
        ev_enum = _ENUM_PHRASES[m_ev_type.group(1)]
        return {"fact": "event.type", "op": "eq", "value": ev_enum}

    if re.fullmatch(
        r"(?:(?:it'?s|it is|it was|this|the\s+(?:transfer|payment|transaction|event))(?:\s+(?:is|was))?\s+)?(?:sent\s+)?(?:by|via|over)\s+(npsb|beftn|rtgs|internal)",
        s_low,
    ):
        rail_val = re.search(r"(npsb|beftn|rtgs|internal)", s_low).group(1).upper()
        return {"fact": "event.rail", "op": "eq", "value": rail_val}

    if re.fullmatch(
        r"(?:(?:the\s+)?payee\s+is\s+(?:a\s+)?confirmed\s+fraudster|(?:the\s+)?(?:bank'?s\s+)?analysts?\s+have\s+confirmed\s+(?:this|the)\s+payee\s+(?:as\s+)?(?:a\s+)?fraudster)",
        s_low,
    ):
        return {"fact": "counterparty.confirmed_fraud", "op": "eq", "value": True}

    if re.fullmatch(
        r"(?:(?:the\s+)?payee\s+is\s+new|(?:the\s+)?customer\s+has\s+never\s+paid\s+(?:this|the)\s+payee\s+before|(?:the\s+)?payee\s+has\s+never\s+been\s+paid\s+before)",
        s_low,
    ):
        return {"fact": "counterparty.is_new", "op": "eq", "value": True}

    if re.fullmatch(r"(?:the\s+)?customer\s+is\s+(?:an?\s+)?(student|salaried|business|elderly|expat\s*family|general)(?:\s+customer)?", s_low):
        seg = re.search(r"(student|salaried|business|elderly|expat\s*family|general)", s_low).group(1)
        return {"fact": "event.customer.segment", "op": "eq", "value": _ENUM_PHRASES[seg]}

    if re.fullmatch(r"(?:the\s+)?customer\s+is\s+aged\s+(18-25|26-35|36-45|46-59|60\+|60 or more|18 to 25|26 to 35|36 to 45|46 to 59)", s_low):
        band = re.search(r"(18-25|26-35|36-45|46-59|60\+|60 or more|18 to 25|26 to 35|36 to 45|46 to 59)", s_low).group(1)
        key = f"aged {band}" if " to " in band or band == "60 or more" else band
        return {"fact": "event.customer.age_band", "op": "eq", "value": _ENUM_PHRASES[key]}

    if re.fullmatch(r"(?:the\s+)?card\s+(?:payment\s+)?was\s+made\s+(online|at a point of sale|pos)", s_low):
        mode = re.search(r"(online|at a point of sale|pos)", s_low).group(1)
        return {"fact": "event.entry_mode", "op": "eq", "value": "ONLINE" if mode == "online" else "POS"}

    if re.fullmatch(
        r"(?:the\s+)?(?:(?:transaction|event|transfer|payment)(?:'s\s+\w+)?|(?:(?:city|district|location|place|geo)\s+)?where\s+(?:this|the)\s+(?:event|transaction|transfer|payment|cash-?out)\s+was\s+made|geo|location|city)\s+"
        r"(?:is(?:\s+(?:exactly|from|in|at|the\s+same\s+as))?|happened\s+(?:from|in|at)|matches)\s+"
        r"(?:the\s+)?customer'?s\s+(?:home|usual)\s+(?:city|district|geo|location)(?:\s+or\s+(?:district|city))?",
        s_low,
    ):
        return {"fact": "txn.geo_is_home", "op": "eq", "value": True}

    if re.fullmatch(r"(?:the\s+)?(?:customer'?s\s+)?login\s+(?:succeeded|worked)", s_low):
        return {"fact": "event.success", "op": "eq", "value": True}

    if re.fullmatch(r"(?:the\s+)?(?:customer'?s\s+)?login\s+failed", s_low):
        return {"fact": "event.success", "op": "eq", "value": False}

    # 2. is_missing
    m_miss = re.match(r"^(.+?)\s+is\s+missing(?:\s+or\s+null)?$", s, re.IGNORECASE)
    if m_miss:
        return {"fact": _resolve_keyword(m_miss.group(1), quotes), "op": "is_missing", "value": None}

    # 3. contains_any
    m_ca = re.match(
        rf"^(.+?)\s+contains\s+any\s+of(?:\s+(?:(?:these|the\s+following){_LIST_NOUN_OPT}(?:,\s*ignoring\s+case)?|an\s+empty\s+list[^:]*))?\s*:?\s*(.*)$",
        s,
        re.IGNORECASE,
    )
    if m_ca:
        fact_kw = _resolve_keyword(m_ca.group(1), quotes)
        vals = _parse_value_list(m_ca.group(2), quotes)
        return {"fact": fact_kw, "op": "contains_any", "value": [str(v) for v in vals if v is not None]}

    # 4. in / not_in
    m_in = re.match(
        rf"^(.+?)\s+(?:is|was)(?:\s+(sent\s+(?:by|via|over)|made\s+(?:in|by|via)|from))?\s+(one|none)\s+of(?:\s+(?:these|the\s+following){_LIST_NOUN_OPT})?\s*:?\s*(.+)$",
        s,
        re.IGNORECASE,
    )
    if m_in:
        via_prep = m_in.group(2)
        if via_prep and "sent" in via_prep.lower():
            fact_kw = "event.rail"
        else:
            fact_kw = _resolve_keyword(m_in.group(1), quotes)
        op = "in" if m_in.group(3).lower() == "one" else "not_in"
        vals = _parse_value_list(m_in.group(4), quotes)
        fact_kw = _disambiguate_customer_fact(fact_kw, vals)
        return {"fact": fact_kw, "op": op, "value": vals}

    # 5. neq
    m_neq = re.match(r"^(.+?)\s+(?:is not equal to|is something other than)\s+(.+)$", s, re.IGNORECASE)
    if m_neq:
        fact_kw = _resolve_keyword(m_neq.group(1), quotes)
        val = _parse_single_value(m_neq.group(2), quotes)
        fact_kw = _disambiguate_customer_fact(fact_kw, [val])
        return {"fact": fact_kw, "op": "neq", "value": val}

    # Mask embedded feature-filter phrases (10000, 100, aged 60 or more) before numeric threshold scan
    embedded: list[str] = []

    def _mask_emb(match: re.Match[str]) -> str:
        idx = len(embedded)
        embedded.append(match.group(0))
        return f"__EMB{idx}__"

    def _unmask_emb(text: str) -> str:
        return re.sub(r"__EMB(\d+)__", lambda m: embedded[int(m.group(1))], text)

    s_masked = re.sub(
        r"(?:(?:whose\s+amount\s+(?:is|was)|of(?:\s+amount)?|for(?:\s+amount)?|with\s+(?:an?\s+)?amount(?:\s+of)?)\s+"
        r"(?:at\s+least\s+10000(?:\s+taka)?|10000\s+(?:taka\s+)?or\s+more|at\s+most\s+100(?:\s+taka)?|no\s+more\s+than\s+100(?:\s+taka)?|100\s+(?:taka\s+)?or\s+less)|aged\s+60\s+or\s+more)",
        _mask_emb,
        s,
        flags=re.IGNORECASE,
    )

    # Deliberate type-mismatch numeric comparisons (both prefix and postfix bounds)
    m_num_mismatch = re.match(
        r"^(.+?)\s+(?:is|was)?\s*(at\s+least|no\s+more\s+than|at\s+most|more\s+than|greater\s+than|less\s+than)\s+"
        r"((?:(?:the\s+)?(?:string|boolean|number)\s+)?(?:__Q\d+__|true|false|null))$",
        s_masked,
        re.IGNORECASE,
    )
    if m_num_mismatch:
        op_map = {
            "at least": "gte",
            "no more than": "lte",
            "at most": "lte",
            "more than": "gt",
            "greater than": "gt",
            "less than": "lt",
        }
        op_key = re.sub(r"\s+", " ", m_num_mismatch.group(2).lower())
        return {
            "fact": _resolve_keyword(_unmask_emb(m_num_mismatch.group(1)), quotes, is_numeric_cmp=True),
            "op": op_map[op_key],
            "value": _parse_single_value(m_num_mismatch.group(3), quotes),
        }

    m_post_mismatch = re.match(
        r"^(.+?)\s+(?:is|was)?\s*((?:(?:the\s+)?(?:string|boolean)\s+)?(?:__Q\d+__|true|false))\s+or\s+(more|less)$",
        s_masked,
        re.IGNORECASE,
    )
    if m_post_mismatch:
        op_p = "gte" if m_post_mismatch.group(3).lower() == "more" else "lte"
        return {
            "fact": _resolve_keyword(_unmask_emb(m_post_mismatch.group(1)), quotes, is_numeric_cmp=True),
            "op": op_p,
            "value": _parse_single_value(m_post_mismatch.group(2), quotes),
        }

    # 6. Numeric comparisons (trailing first, then earliest inline comparison)
    trailing_num_patterns: list[tuple[str, str]] = [
        (r"^(.+?)\s+(?:is|was|are|were)?\s*(?:at\s+least)\s+(?:the\s+number\s+)?(-?\d+)\s*(?:taka|minutes?(?:\s+ago)?|days?(?:\s+ago)?|times?|percent|%)?$", "gte"),
        (r"^(.+?)\s+(?:is|was|are|were)?\s*(?:the\s+number\s+)?(-?\d+)\s*(?:taka|minutes?(?:\s+ago)?|days?(?:\s+ago)?|times?|percent|%)?\s+or\s+more$", "gte"),
        (r"^(.+?)\s+(?:is|was|are|were)?\s*(?:no\s+more\s+than|at\s+most)\s+(?:the\s+number\s+)?(-?\d+)\s*(?:taka|minutes?(?:\s+ago)?|days?(?:\s+ago)?|times?|percent|%)?$", "lte"),
        (r"^(.+?)\s+(?:is|was|are|were)?\s*(?:the\s+number\s+)?(-?\d+)\s*(?:taka|minutes?(?:\s+ago)?|days?(?:\s+ago)?|times?|percent|%)?\s+or\s+less$", "lte"),
        (r"^(.+?)\s+(?:is|was|are|were)?\s*(?:more\s+than|greater\s+than)\s+(?:the\s+number\s+)?(-?\d+)\s*(?:taka|minutes?(?:\s+ago)?|days?(?:\s+ago)?|times?|percent|%)?$", "gt"),
        (r"^(.+?)\s+(?:is|was|are|were)?\s*(?:less\s+than)\s+(?:the\s+number\s+)?(-?\d+)\s*(?:taka|minutes?(?:\s+ago)?|days?(?:\s+ago)?|times?|percent|%)?$", "lt"),
    ]
    for pat, op in trailing_num_patterns:
        m = re.match(pat, s_masked, re.IGNORECASE)
        if m:
            fact_part = _unmask_emb(m.group(1).strip())
            num_val = int(m.group(2))
            return {"fact": _resolve_keyword(fact_part, quotes, is_numeric_cmp=True), "op": op, "value": num_val}

    # Also check unmasked "aged 60 or more" (without swallowing compound clauses)
    if re.fullmatch(r"(?:the\s+|this\s+)?(?:customer(?:'s\s+age(?:\s+band)?)?\s+(?:is|was)\s+)?aged\s+60\s+or\s+more", s_low):
        return {"fact": "event.customer.age_band", "op": "eq", "value": "60+"}

    inline_num_patterns: list[tuple[str, str]] = [
        (r"\b(?:at\s+least)\s+(?:the\s+number\s+)?(-?\d+)\s*(?:percent|%)?(?=\s|$)", "gte"),
        (r"(?<!\w)(?:the\s+number\s+)?(-?\d+)\s*(?:taka|minutes?(?:\s+ago)?|days?(?:\s+ago)?|times?|percent|%)?\s+or\s+more\b", "gte"),
        (r"\b(?:no\s+more\s+than|at\s+most)\s+(?:the\s+number\s+)?(-?\d+)\s*(?:percent|%)?(?=\s|$)", "lte"),
        (r"(?<!\w)(?:the\s+number\s+)?(-?\d+)\s*(?:taka|minutes?(?:\s+ago)?|days?(?:\s+ago)?|times?|percent|%)?\s+or\s+less\b", "lte"),
        (r"\b(?:more\s+than|greater\s+than)\s+(?:the\s+number\s+)?(-?\d+)\s*(?:percent|%)?(?=\s|$)", "gt"),
        (r"\b(?:less\s+than)\s+(?:the\s+number\s+)?(-?\d+)\s*(?:percent|%)?(?=\s|$)", "lt"),
    ]
    all_inline: list[tuple[re.Match[str], str]] = []
    for pat, op in inline_num_patterns:
        for m in re.finditer(pat, s_masked, re.IGNORECASE):
            all_inline.append((m, op))
    if all_inline:
        m, op = min(all_inline, key=lambda pair: pair[0].start())
        num_val = int(m.group(1))
        stripped = _unmask_emb((s_masked[: m.start()] + " " + s_masked[m.end():]).strip())
        if re.search(r"percent|%", m.group(0), re.IGNORECASE):
            stripped = f"{stripped} percent"
        return {"fact": _resolve_keyword(stripped, quotes, is_numeric_cmp=True), "op": op, "value": num_val}

    # 7. eq ("equals", "is equal to", then greedy "is"/"was")
    m_eq = re.match(r"^(.+?)\s+(?:is\s+equal\s+to|equals)\s+(.+)$", s, re.IGNORECASE)
    if not m_eq:
        m_eq = re.match(r"^(.+)\s+(?:is|was)\s+(.+)$", s, re.IGNORECASE)
    if m_eq:
        fact_part = m_eq.group(1).strip()
        val_part = m_eq.group(2).strip()
        fact_kw = _resolve_keyword(fact_part, quotes)
        val = _parse_single_value(val_part, quotes)
        fact_kw = _disambiguate_customer_fact(fact_kw, [val])
        return {"fact": fact_kw, "op": "eq", "value": val}

    raise CompilationError(f"Could not parse leaf condition: {s}")


def compile_rule(rule_obj: dict[str, Any]) -> CompiledRule:
    """Compile one JSON rule object into a CompiledRule deterministically."""
    text = rule_obj["text"]
    masked, quotes = _mask_quotes_and_parens(text)
    cond_str, then_obj, stop = _extract_outcome_and_condition(masked)
    when_ast = _parse_condition(cond_str, quotes)
    return CompiledRule(
        id=rule_obj["id"],
        priority=rule_obj["priority"],
        enabled=rule_obj["enabled"],
        when=when_ast,
        decision=then_obj["decision"],
        reason=then_obj["reason"],
        freeze=bool(then_obj.get("freeze", False)),
        stop=stop,
    )


def compile_ruleset(rules_obj: dict[str, Any]) -> CompiledRuleset:
    """Compile an entire ruleset object, skipping disabled rules and sorting by (priority, id)."""
    compiled_list: list[CompiledRule] = []
    for r in rules_obj["rules"]:
        if not r["enabled"]:
            compiled_list.append(
                CompiledRule(
                    id=r["id"],
                    priority=r["priority"],
                    enabled=False,
                    when={"any": []},
                    decision="APPROVE",
                    reason="NONE",
                    freeze=False,
                    stop=False,
                )
            )
        else:
            compiled_list.append(compile_rule(r))
    compiled_list.sort(key=lambda r: (r.priority, r.id))
    return CompiledRuleset(
        version=rules_obj["version"],
        default_decision=rules_obj["default"]["decision"],
        default_reason=rules_obj["default"]["reason"],
        rules=tuple(compiled_list),
    )
