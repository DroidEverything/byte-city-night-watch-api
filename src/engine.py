"""Compiled rule AST types and exact evaluation engine."""

from __future__ import annotations

import unicodedata
from dataclasses import dataclass
from typing import Any

from src.features import BUILTIN_FACTS, FEATURE_KEYWORDS, MISSING, FactContext

DECISION_RANK = {
    "APPROVE": 1,
    "HOLD": 2,
    "DECLINE": 3,
}


@dataclass(frozen=True)
class CompiledRule:
    id: str
    priority: int
    enabled: bool
    when: dict[str, Any]
    decision: str
    reason: str
    freeze: bool
    stop: bool


@dataclass(frozen=True)
class CompiledRuleset:
    version: str
    default_decision: str
    default_reason: str
    rules: tuple[CompiledRule, ...]  # already sorted by (priority, id)


def collect_condition_facts(cond: dict[str, Any], out: list[str]) -> None:
    """Collect fact names referenced in a condition tree in traversal order."""
    if "fact" in cond:
        fact = cond["fact"]
        if fact not in out:
            out.append(fact)
    elif "all" in cond:
        for child in cond["all"]:
            collect_condition_facts(child, out)
    elif "any" in cond:
        for child in cond["any"]:
            collect_condition_facts(child, out)
    elif "not" in cond:
        collect_condition_facts(cond["not"], out)


def collect_ruleset_tracked_facts(ruleset: CompiledRuleset) -> list[str]:
    """Collect built-in facts and features referenced by enabled rules."""
    raw: list[str] = []
    for rule in ruleset.rules:
        if rule.enabled:
            collect_condition_facts(rule.when, raw)
    return [f for f in raw if f in BUILTIN_FACTS or f in FEATURE_KEYWORDS]


def eval_condition(cond: dict[str, Any], ctx: FactContext) -> bool:
    """Evaluate a compiled condition AST against FactContext."""
    if "all" in cond:
        return all(eval_condition(c, ctx) for c in cond["all"])
    if "any" in cond:
        return any(eval_condition(c, ctx) for c in cond["any"])
    if "not" in cond:
        return not eval_condition(cond["not"], ctx)

    fact_name = cond["fact"]
    op = cond["op"]
    target = cond["value"]
    fval = ctx.get(fact_name)

    if op == "is_missing":
        return fval is MISSING

    if fval is MISSING:
        return False

    if op == "eq":
        return type(fval) is type(target) and fval == target

    if op == "neq":
        return type(fval) is type(target) and fval != target

    if op in ("gt", "gte", "lt", "lte"):
        if type(fval) is not int or type(target) is not int:
            return False
        if op == "gt":
            return fval > target
        if op == "gte":
            return fval >= target
        if op == "lt":
            return fval < target
        return fval <= target

    if op == "in":
        if type(target) is not list:
            return False
        return any(type(fval) is type(el) and fval == el for el in target)

    if op == "not_in":
        if type(target) is not list:
            return False
        return not any(type(fval) is type(el) and fval == el for el in target)

    if op == "contains_any":
        if type(fval) is not str or type(target) is not list:
            return False
        norm_fact = unicodedata.normalize("NFC", fval).lower()
        for el in target:
            if type(el) is str:
                norm_el = unicodedata.normalize("NFC", el).lower()
                if norm_el in norm_fact:
                    return True
        return False

    return False


def evaluate_ruleset(
    ruleset: CompiledRuleset,
    ctx: FactContext,
) -> tuple[str, list[str], list[str], bool, dict[str, Any], str]:
    """Evaluate enabled rules on a money-out event.

    Returns (decision, reason_codes, matched_rules, freeze, facts, explanation).
    """
    tracked_names = collect_ruleset_tracked_facts(ruleset)
    facts: dict[str, Any] = {}
    for name in tracked_names:
        val = ctx.get(name)
        facts[name] = None if val is MISSING else val

    matched_rules: list[str] = []
    matched_outcomes: list[tuple[str, str, bool]] = []

    for rule in ruleset.rules:
        if not rule.enabled:
            continue
        if eval_condition(rule.when, ctx):
            matched_rules.append(rule.id)
            matched_outcomes.append((rule.decision, rule.reason, rule.freeze))
            if rule.stop:
                break

    if not matched_outcomes:
        decision = ruleset.default_decision
        reason_codes = [ruleset.default_reason]
        freeze = False
        explanation = (
            f"{decision} by default ({ruleset.default_reason}); "
            f"no rules matched; facts: {_format_facts(facts)}."
        )
        return decision, reason_codes, matched_rules, freeze, facts, explanation

    # Highest-severity decision among matched rules: DECLINE > HOLD > APPROVE
    decision = max((d for d, _, _ in matched_outcomes), key=lambda d: DECISION_RANK[d])

    # Collect reason codes in evaluation order; omit NONE if real fraud reasons matched
    non_none: list[str] = []
    for _, rsn, _ in matched_outcomes:
        if rsn != "NONE" and rsn not in non_none:
            non_none.append(rsn)
    reason_codes = non_none if non_none else ["NONE"]

    freeze = decision == "DECLINE" and any(
        d == "DECLINE" and frz for d, _, frz in matched_outcomes
    )

    rules_str = ", ".join(matched_rules)
    reasons_str = ", ".join(reason_codes)
    explanation = (
        f"{decision} by {rules_str} ({reasons_str}); "
        f"facts: {_format_facts(facts)}."
    )
    return decision, reason_codes, matched_rules, freeze, facts, explanation


def _format_facts(facts: dict[str, Any]) -> str:
    if not facts:
        return "none"
    parts = []
    for k, v in facts.items():
        if v is None:
            parts.append(f"{k}=null")
        elif type(v) is bool:
            parts.append(f"{k}={'true' if v else 'false'}")
        elif type(v) is str:
            parts.append(f'{k}="{v}"')
        else:
            parts.append(f"{k}={v}")
    return ", ".join(parts)
