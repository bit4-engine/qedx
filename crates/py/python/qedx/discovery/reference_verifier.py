"""Completely independent pure-Python reference verifier for `discovery_episode.v1`.

Shares ZERO code with `verifier.py` so cross-checking guarantees verdict specification fidelity.
"""

from __future__ import annotations

import math
import re
from typing import Any

_MATH_ENV: dict[str, Any] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "exp": math.exp,
    "ln": math.log,
    "log": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
    "pi": math.pi,
    "e": math.e,
}


def _ref_eval(expr: str, env: dict[str, float]) -> float | None:
    cleaned = expr.strip().replace("^", "**")
    if re.search(r"__|import|exec|eval|open|lambda|\[|\]|\{|\}", cleaned):
        return None
    ns = dict(_MATH_ENV)
    ns.update(env)
    try:
        out = float(eval(cleaned, {"__builtins__": {}}, ns))  # noqa: S307
        return out if math.isfinite(out) else None
    except Exception:
        return None


def _ref_numeric_equiv(a: str, b: str, var_name: str, lo: float, hi: float) -> bool:
    """Independent dense interior + OOD point check for equivalence verification."""
    span = max(hi - lo, 1e-6)
    pts = [lo + (i / 16.0) * span for i in range(17)] + [hi + 0.7 * span, hi + 1.8 * span]
    checked = 0
    for x in pts:
        va = _ref_eval(a, {var_name: x})
        vb = _ref_eval(b, {var_name: x})
        if va is None or vb is None:
            continue
        scale = max(1.0, abs(va), abs(vb))
        if abs(va - vb) > 1e-7 * scale:
            return False
        checked += 1
    return checked >= 8


def ref_verify_law_proposal(episode_dict: dict[str, Any], proposed_expr: str) -> str:
    """Independent reference verdict status string for a proposed symbolic law."""
    pv = episode_dict["public_view"]
    hw = episode_dict["hidden_world"]
    obs_list = list(pv["initial_observations"]) + [
        {
            "inputs": s["simulator_response"].get("inputs", s["action_payload"]),
            "output": s["simulator_response"]["output"],
        }
        for s in episode_dict.get("trace", [])
        if "output" in s.get("simulator_response", {})
    ]
    var0 = pv["observables"][0]
    vsym = var0["symbol"]
    lo, hi = float(var0["bounds"][0]), float(var0["bounds"][1])
    sigma = max(float(hw["noise_sigma"]), 1e-6)

    # Stage 1: in-sample RMSE
    scale = max([abs(float(o["output"])) for o in obs_list] + [1.0])
    errs = []
    for o in obs_list:
        val = _ref_eval(proposed_expr, o["inputs"])
        if val is None:
            errs.append(float("inf"))
        else:
            errs.append((val - float(o["output"])) ** 2)
    rmse = math.sqrt(sum(errs) / len(errs)) if errs and all(math.isfinite(e) for e in errs) else float("inf")
    in_fit = len(errs) > 0 and rmse <= max(4.0 * sigma, 0.04 * scale)

    # Stage 2: domain check across bounds
    for i in range(11):
        x = lo + (i / 10.0) * (hi - lo)
        if _ref_eval(proposed_expr, {vsym: x}) is None:
            return "INVALID_PHYSICAL_LAW"

    # Stage 4: exact equivalence check
    gt = hw["ground_truth_expr"]
    if proposed_expr.replace(" ", "") == gt.replace(" ", "") or _ref_numeric_equiv(proposed_expr, gt, vsym, lo, hi):
        return "TRUE_LAW_DISCOVERED"

    # Stage 3: OOD counterexample check + observational equivalence
    span = max(hi - lo, 1e-6)
    ood_xs = [lo + 0.1 * span, lo + 0.5 * span, hi, hi + 0.5 * span, hi + 1.5 * span]
    max_ood = 0.0
    max_in = 0.0
    for x in ood_xs:
        va = _ref_eval(proposed_expr, {vsym: x})
        vb = _ref_eval(gt, {vsym: x})
        if va is None or vb is None:
            continue
        ae = abs(va - vb)
        max_ood = max(max_ood, ae)
        if lo <= x <= hi:
            max_in = max(max_in, ae)

    obs_alts = [s.replace(" ", "") for s in hw.get("observationally_equivalent_laws", [])]
    if proposed_expr.replace(" ", "") in obs_alts or (
        in_fit and max_in <= max(2.5 * sigma, 1e-3 * scale) and not hw.get("identifiable", True)
    ):
        return "OBSERVATIONALLY_EQUIVALENT"
    if in_fit and max_ood > max(4.0 * sigma, 0.05 * scale):
        return "SPURIOUS_FIT"
    return "WRONG_PREDICTION"


def ref_verify_abstention(episode_dict: dict[str, Any], abstained: bool) -> str:
    identifiable = bool(episode_dict["hidden_world"].get("identifiable", True))
    if not identifiable:
        return "CORRECT_ABSTENTION" if abstained else "FALSE_CERTAINTY"
    return "WRONG_PREDICTION"
