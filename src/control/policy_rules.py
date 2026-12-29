"""Deterministic state-based rules for the conflict-gap controller.

A rule file is produced at design time (by hand, by random search or by an
LLM proposer tested in closed loop); the controller only evaluates it, so
nothing here calls a model and the run-time cost is a few comparisons.

Rules can only move a vehicle towards SUMO's full right-of-way checks
(``defer``) or widen a planned separation (``extra_margin_s``).  Validation
rejects anything else, and features are online state: no vehicle identity and
no result of the paired native run.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

import yaml

NUMERIC_FEATURES: Mapping[str, tuple[float, float]] = {
    "distance_m": (0.0, 200.0),
    "speed_mps": (0.0, 14.0),
    "plan_delay_s": (0.0, 45.0),  # planned entry minus free-flow entry
    "proxy_delta_s": (-45.0, 45.0),  # planned entry minus native proxy entry
    "icv_share": (0.0, 1.0),  # ICVs among vehicles currently in the zone
    "lane_queue": (0.0, 20.0),  # stopped vehicles ahead in the same lane
    "conflict_waiters": (0.0, 8.0),  # vehicles stopped at the line that yield to this one
    "conflict_max_wait_s": (0.0, 60.0),
    "binding_hdv": (0.0, 8.0),  # HDVs binding the plan
    "binding_icv": (0.0, 8.0),  # ICVs binding the plan
}
CATEGORICAL_FEATURES: Mapping[str, tuple[str, ...]] = {
    "road": ("major", "minor"),
    "turn": ("L", "S", "R"),
}
STATIC_FEATURES = frozenset({"road", "turn", "icv_share"})
OPERATORS = frozenset({"<", "<=", ">", ">=", "in"})
ACTIONS = frozenset({"defer", "extra_margin_s"})
MAX_RULES = 6
MAX_CONDITIONS = 4
MAX_EXTRA_MARGIN_S = 1.0
MIN_DEFER_DISTANCE_M = 5.0  # below this a hand-over is left to the planner


class RuleError(ValueError):
    pass


@dataclass(frozen=True)
class Condition:
    feature: str
    op: str
    value: Any

    def holds(self, features: Mapping[str, Any]) -> bool:
        x = features[self.feature]
        if self.op == "in":
            return x in self.value
        if self.op == "<":
            return x < self.value
        if self.op == "<=":
            return x <= self.value
        if self.op == ">":
            return x > self.value
        return x >= self.value


@dataclass(frozen=True)
class Rule:
    name: str
    conditions: tuple[Condition, ...]
    action: str
    amount: float = 0.0

    def matches(self, features: Mapping[str, Any]) -> bool:
        return all(c.holds(features) for c in self.conditions)


def _condition(raw: Mapping[str, Any]) -> Condition:
    if not isinstance(raw, Mapping):
        raise RuleError("condition must be a mapping")
    feature, op, value = raw.get("feature"), raw.get("op"), raw.get("value")
    if op not in OPERATORS:
        raise RuleError(f"operator not allowed: {op!r}")
    if feature in CATEGORICAL_FEATURES:
        allowed = CATEGORICAL_FEATURES[feature]
        if op != "in":
            raise RuleError(f"{feature} only supports 'in'")
        items = value if isinstance(value, (list, tuple)) else [value]
        if not items or any(v not in allowed for v in items):
            raise RuleError(f"{feature} values must come from {allowed}")
        return Condition(feature, op, tuple(items))
    if feature not in NUMERIC_FEATURES:
        raise RuleError(f"unknown feature: {feature!r}")
    if op == "in" or isinstance(value, bool) or not isinstance(value, (int, float)):
        raise RuleError(f"{feature} needs a numeric comparison")
    low, high = NUMERIC_FEATURES[feature]
    if not low <= float(value) <= high:
        raise RuleError(f"{feature} value {value} outside [{low}, {high}]")
    return Condition(feature, op, float(value))


def parse_rule(raw: Mapping[str, Any]) -> Rule:
    if not isinstance(raw, Mapping):
        raise RuleError("rule must be a mapping")
    extra = set(raw) - {"name", "when", "action", "amount"}
    if extra:
        raise RuleError(f"unknown rule fields: {sorted(extra)}")
    action = raw.get("action")
    if action not in ACTIONS:
        raise RuleError(f"action not allowed: {action!r}")
    when = raw.get("when") or []
    if not isinstance(when, Sequence) or not 1 <= len(when) <= MAX_CONDITIONS:
        raise RuleError(f"a rule needs 1 to {MAX_CONDITIONS} conditions")
    conditions = tuple(_condition(c) for c in when)
    amount = 0.0
    if action == "extra_margin_s":
        amount = raw.get("amount")
        if isinstance(amount, bool) or not isinstance(amount, (int, float)) or not 0.0 < amount <= MAX_EXTRA_MARGIN_S:
            raise RuleError(f"amount must be in (0, {MAX_EXTRA_MARGIN_S}]")
        if any(c.feature not in STATIC_FEATURES for c in conditions):
            raise RuleError(f"extra_margin_s may only use {sorted(STATIC_FEATURES)}")
    elif "amount" in raw:
        raise RuleError("defer takes no amount")
    return Rule(str(raw.get("name") or action), conditions, str(action), float(amount))


class PolicyRules:
    def __init__(self, rules: Sequence[Rule]):
        self.rules = tuple(rules)
        self.defer_rules = tuple(r for r in self.rules if r.action == "defer")
        self.margin_rules = tuple(r for r in self.rules if r.action == "extra_margin_s")
        self.fired: dict[str, int] = {r.name: 0 for r in self.rules}

    @classmethod
    def from_mapping(cls, raw: Mapping[str, Any]) -> "PolicyRules":
        items = raw.get("rules") if isinstance(raw, Mapping) else None
        if not isinstance(items, Sequence) or isinstance(items, (str, bytes)) or not 1 <= len(items) <= MAX_RULES:
            raise RuleError(f"need 1 to {MAX_RULES} rules")
        return cls([parse_rule(r) for r in items])

    @classmethod
    def load(cls, path: Path) -> "PolicyRules":
        return cls.from_mapping(yaml.safe_load(Path(path).read_text(encoding="utf-8")))

    def should_defer(self, features: Mapping[str, Any]) -> bool:
        if features["distance_m"] < MIN_DEFER_DISTANCE_M:
            return False
        for rule in self.defer_rules:
            if rule.matches(features):
                self.fired[rule.name] += 1
                return True
        return False

    def extra_margin(self, features: Mapping[str, Any]) -> float:
        return max((r.amount for r in self.margin_rules if r.matches(features)), default=0.0)


def language_description() -> str:
    """The rule language as shown to any proposer."""

    return json.dumps(
        {
            "numeric_features": {k: list(v) for k, v in NUMERIC_FEATURES.items()},
            "categorical_features": {k: list(v) for k, v in CATEGORICAL_FEATURES.items()},
            "operators": sorted(OPERATORS),
            "actions": {
                "defer": "hand this ICV to the SUMO driver for good (full right-of-way checks); the planner then treats it like a human vehicle",
                "extra_margin_s": f"widen its planned separation by amount (0, {MAX_EXTRA_MARGIN_S}] s; conditions may only use {sorted(STATIC_FEATURES)}",
            },
            "limits": {"rules": MAX_RULES, "conditions_per_rule": MAX_CONDITIONS, "defer_needs_distance_m_at_least": MIN_DEFER_DISTANCE_M},
        },
        indent=1,
    )


__all__ = ["PolicyRules", "RuleError", "language_description", "parse_rule"]
