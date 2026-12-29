"""Pluggable control operators for the conflict-gap controller (CT-NSOE slots).

Three operator slots decide *ordering preferences and hand-back*, never
safety: whatever they return, a vehicle is released from SUMO's right-of-way
checks only by the PET + conformal certificate in the controller.

* ``synthesize_interaction_features(veh, ego_chain, hdv_wm_quantiles)``
  returns extra numeric features (dict of floats) for one ICV.
* ``compute_dynamic_row_priority(icv_a, icv_b, features)`` returns
  ``(w_a, w_b, order_bias)`` for an ICV-ICV conflict pair: weights of each
  vehicle's squared delay and a bias (seconds^2) added to the cost of letting
  ``icv_a`` go first (negative favours ``icv_a`` first).
* ``modulate_pet_and_handback(veh, features, shadow_regret)`` returns
  ``(defer, readmit, pet_extra_s)``: request a hand-back (still subject to
  the controller's latch and dependency lock), allow a re-admission, and an
  extra PET margin in [0, 1] s (margins can only grow).

The defaults below are the hand-written operators (phase 2 baseline).  A
candidate operator file (written at design time, e.g. by an LLM) is loaded
through a sandbox: AST whitelist, restricted builtins, output clamping and a
fallback to the defaults on any exception.  No model is called at run time.
"""
from __future__ import annotations

import ast
import math
from pathlib import Path
import time
from typing import Any, Callable, Mapping

SLOTS = ("synthesize_interaction_features", "compute_dynamic_row_priority", "modulate_pet_and_handback")
MAX_PET_EXTRA_S = 1.0
MAX_WEIGHT = 100.0
MAX_BIAS = 100.0
MAX_FEATURES = 12


# ------------------------------------------------------------ default operators
def synthesize_interaction_features(veh, ego_chain, hdv_wm_quantiles):
    """Hand-written: no extra features."""

    return {}


def compute_dynamic_row_priority(icv_a, icv_b, features):
    """Hand-written kinetic weights.

    A vehicle that would have to stop (entry speed below 2 m/s) when it goes
    second costs a start-up loss, and every follower queued behind it shares
    its delay; so its squared delay weighs more.
    """

    def weight(v):
        return 1.0 + 2.0 * v.get("stops_if_second", 0.0) + 0.5 * v.get("followers", 0.0)

    return weight(icv_a), weight(icv_b), 0.0


def modulate_pet_and_handback(veh, features, shadow_regret):
    """Hand-written: no extra hand-back, re-admission allowed, no extra PET."""

    return False, True, 0.0


DEFAULTS: dict[str, Callable] = {
    "synthesize_interaction_features": synthesize_interaction_features,
    "compute_dynamic_row_priority": compute_dynamic_row_priority,
    "modulate_pet_and_handback": modulate_pet_and_handback,
}


# ------------------------------------------------------------------- sandbox
class OperatorError(ValueError):
    pass


_ALLOWED_NODES = (
    ast.Module, ast.FunctionDef, ast.arguments, ast.arg, ast.Return, ast.Assign, ast.AugAssign,
    ast.If, ast.IfExp, ast.For, ast.Compare, ast.BoolOp, ast.BinOp, ast.UnaryOp, ast.Call, ast.Name,
    ast.Load, ast.Store, ast.Constant, ast.Dict, ast.List, ast.Tuple, ast.Subscript, ast.Attribute,
    ast.Expr, ast.Pass, ast.keyword, ast.And, ast.Or, ast.Not, ast.USub, ast.UAdd, ast.Add, ast.Sub,
    ast.Mult, ast.Div, ast.FloorDiv, ast.Mod, ast.Pow, ast.Eq, ast.NotEq, ast.Lt, ast.LtE, ast.Gt,
    ast.GtE, ast.In, ast.NotIn, ast.Is, ast.IsNot, ast.Break, ast.Continue,
    ast.ListComp, ast.GeneratorExp, ast.DictComp, ast.comprehension, ast.Slice,
)
_SAFE_BUILTINS = {
    "min": min, "max": max, "abs": abs, "float": float, "int": int, "bool": bool, "len": len,
    "round": round, "sum": sum, "any": any, "all": all, "range": range, "True": True, "False": False, "None": None,
}
_ALLOWED_ATTRS = {"get", "items", "keys", "values"}
_MATH_NAMES = {
    "sqrt", "exp", "log", "log1p", "tanh", "atan", "floor", "ceil", "fabs", "hypot", "copysign", "isfinite",
    "inf", "pi", "e",
}


def validate_source(source: str) -> ast.Module:
    """Static checks: whitelisted syntax only, the three slot names only."""

    if len(source) > 12000:
        raise OperatorError("operator file longer than 12000 characters")
    try:
        tree = ast.parse(source)
    except SyntaxError as exc:
        raise OperatorError(f"syntax error: {exc}") from exc
    names = []
    for node in tree.body:
        if isinstance(node, ast.Expr) and isinstance(getattr(node, "value", None), ast.Constant):
            continue  # module docstring
        if not isinstance(node, ast.FunctionDef):
            raise OperatorError(f"only function definitions are allowed at top level, got {type(node).__name__}")
        if node.name not in SLOTS:
            raise OperatorError(f"unknown function {node.name!r}; allowed: {', '.join(SLOTS)}")
        if node.decorator_list:
            raise OperatorError("decorators are not allowed")
        names.append(node.name)
    if not names:
        raise OperatorError("no operator function defined")
    if len(set(names)) != len(names):
        raise OperatorError("a slot is defined twice")
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node not in tree.body:
            raise OperatorError("nested functions are not allowed")
        if not isinstance(node, _ALLOWED_NODES):
            raise OperatorError(f"syntax not allowed: {type(node).__name__}")
        if isinstance(node, ast.Name) and node.id.startswith("_"):
            raise OperatorError(f"names starting with '_' are not allowed: {node.id}")
        if isinstance(node, ast.Attribute):
            base = node.value
            if isinstance(base, ast.Name) and base.id == "math":
                if node.attr not in _MATH_NAMES:
                    raise OperatorError(f"math.{node.attr} is not allowed")
            elif node.attr not in _ALLOWED_ATTRS:
                raise OperatorError(f"attribute .{node.attr} is not allowed")
        if isinstance(node, (ast.For, ast.comprehension)):
            it = node.iter
            ok = isinstance(it, ast.Call) and (
                (isinstance(it.func, ast.Name) and it.func.id == "range")
                or (isinstance(it.func, ast.Attribute) and it.func.attr in {"items", "keys", "values", "get"})
            ) or isinstance(it, (ast.Name, ast.Subscript))  # finite input data only
            if not ok:
                raise OperatorError("loops and comprehensions may only iterate over range(), a name, a subscript, .get() or dict views")
            if isinstance(it, ast.Call) and isinstance(it.func, ast.Name) and it.func.id == "range":
                bound = it.args[-1] if it.args else None
                if not (isinstance(bound, ast.Constant) and isinstance(bound.value, int) and bound.value <= 64):
                    raise OperatorError("range() bound must be an integer constant <= 64")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            if node.func.id not in _SAFE_BUILTINS:
                raise OperatorError(f"call to {node.func.id}() is not allowed")
    return tree


def _finite(x: Any, low: float, high: float, default: float) -> float:
    try:
        value = float(x)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(value):
        return default
    return min(high, max(low, value))


class OperatorSet:
    """Runtime wrapper: clamped outputs, exception fallback, call counters."""

    def __init__(self, functions: Mapping[str, Callable] | None = None, *, source_name: str = "default"):
        self.functions = dict(DEFAULTS)
        if functions:
            self.functions.update(functions)
        self.custom = set(functions or ())
        self.source_name = source_name
        self.calls = {slot: 0 for slot in SLOTS}
        self.fallbacks = {slot: 0 for slot in SLOTS}

    @classmethod
    def from_source(cls, source: str, *, source_name: str = "candidate") -> "OperatorSet":
        tree = validate_source(source)
        namespace: dict[str, Any] = {"__builtins__": dict(_SAFE_BUILTINS), "math": math}
        exec(compile(tree, source_name, "exec"), namespace)  # noqa: S102 - validated AST, no builtins
        functions = {name: namespace[name] for name in SLOTS if name in namespace}
        return cls(functions, source_name=source_name)

    @classmethod
    def load(cls, path: Path) -> "OperatorSet":
        return cls.from_source(Path(path).read_text(encoding="utf-8"), source_name=str(path))

    def _call(self, slot: str, *args: Any) -> Any:
        self.calls[slot] += 1
        try:
            return self.functions[slot](*args)
        except Exception:  # candidate code must never break control
            self.fallbacks[slot] += 1
            return DEFAULTS[slot](*args)

    def features(self, veh: Mapping[str, float], ego_chain: list, hdv_wm_quantiles: list) -> dict[str, float]:
        out = self._call("synthesize_interaction_features", dict(veh), list(ego_chain), list(hdv_wm_quantiles))
        if not isinstance(out, dict):
            self.fallbacks["synthesize_interaction_features"] += 1
            return {}
        clean = {}
        for key, value in list(out.items())[:MAX_FEATURES]:
            if isinstance(key, str) and not key.startswith("_"):
                clean[key] = _finite(value, -1.0e6, 1.0e6, 0.0)
        return clean

    def priority(self, icv_a: Mapping[str, float], icv_b: Mapping[str, float],
                 features: Mapping[str, float]) -> tuple[float, float, float]:
        out = self._call("compute_dynamic_row_priority", dict(icv_a), dict(icv_b), dict(features))
        try:
            w_a, w_b, bias = out
        except (TypeError, ValueError):
            self.fallbacks["compute_dynamic_row_priority"] += 1
            w_a, w_b, bias = DEFAULTS["compute_dynamic_row_priority"](icv_a, icv_b, features)
        return (_finite(w_a, 0.0, MAX_WEIGHT, 1.0), _finite(w_b, 0.0, MAX_WEIGHT, 1.0),
                _finite(bias, -MAX_BIAS, MAX_BIAS, 0.0))

    def modulate(self, veh: Mapping[str, float], features: Mapping[str, float],
                 shadow_regret: float) -> tuple[bool, bool, float]:
        out = self._call("modulate_pet_and_handback", dict(veh), dict(features), float(shadow_regret))
        try:
            defer, readmit, pet = out
        except (TypeError, ValueError):
            self.fallbacks["modulate_pet_and_handback"] += 1
            defer, readmit, pet = False, True, 0.0
        return bool(defer), bool(readmit), _finite(pet, 0.0, MAX_PET_EXTRA_S, 0.0)

    def audit(self) -> dict[str, Any]:
        return {"source": self.source_name, "custom_slots": sorted(self.custom), "calls": dict(self.calls),
                "fallbacks": dict(self.fallbacks)}


def preflight(operators: OperatorSet, bank: list[dict[str, Any]], *, max_ms: float = 0.2) -> dict[str, Any]:
    """Run every slot on logged feature samples; report errors and timing."""

    if not bank:
        raise OperatorError("empty feature bank")
    errors: dict[str, int] = {slot: 0 for slot in SLOTS}
    first: dict[str, str] = {}
    t0 = time.perf_counter()
    calls = 0
    for row in bank:
        veh = row.get("veh", {})
        other = row.get("other", veh)
        for slot, args in (
            ("synthesize_interaction_features", (veh, row.get("chain", []), row.get("wm", []))),
            ("compute_dynamic_row_priority", (veh, other, row.get("features", {}))),
            ("modulate_pet_and_handback", (veh, row.get("features", {}), float(row.get("regret", 0.0)))),
        ):
            if slot not in operators.custom:
                continue
            calls += 1
            try:
                operators.functions[slot](*args)
            except Exception as exc:
                errors[slot] += 1
                first.setdefault(slot, f"{type(exc).__name__}: {exc}"[:160])
    per_call_ms = 1000.0 * (time.perf_counter() - t0) / max(1, calls)
    report = {"calls": calls, "errors": errors, "per_call_ms": round(per_call_ms, 4)}
    if any(errors.values()):
        raise OperatorError(f"operator raised on feature samples: {errors}; first error per slot: {first}")
    if per_call_ms > max_ms:
        raise OperatorError(f"operator too slow: {per_call_ms:.3f} ms per call (limit {max_ms} ms)")
    return report
