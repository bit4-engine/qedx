"""4-Stage Scientific Discovery Verifier: separates SPURIOUS_FIT, OBSERVATIONALLY_EQUIVALENT,
TRUE_LAW_DISCOVERED, CORRECT_ABSTENTION, and FALSE_CERTAINTY.

Zero MAYA coupling.
"""

from __future__ import annotations

import math
import re
from typing import Any

import qedx

from .schema import DiscoveryEpisode, DiscoveryStatus, DiscoveryVerdict

try:
    import sympy as sp  # type: ignore
    from sympy.parsing.sympy_parser import (  # type: ignore
        convert_xor,
        implicit_multiplication_application,
        parse_expr as sp_parse_expr,
        standard_transformations,
    )

    _HAS_SYMPY = True
except ImportError:
    sp = None
    _HAS_SYMPY = False

_SAFE_MATH: dict[str, Any] = {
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


def _safe_eval_expr(expr_s: str, env: dict[str, float]) -> float | None:
    s = expr_s.strip().replace("^", "**")
    if re.search(r"__|import|exec|eval|open|lambda|\[|\]|\{|\}", s):
        return None
    ns = dict(_SAFE_MATH)
    ns.update(env)
    try:
        val = eval(s, {"__builtins__": {}}, ns)  # noqa: S307 - strictly sanitized numeric expr
        fv = float(val)
        return fv if math.isfinite(fv) else None
    except Exception:
        return None


def _sympy_equiv(a: str, b: str, var_names: list[str]) -> bool:
    if not _HAS_SYMPY:
        return False
    try:
        local = {v: sp.Symbol(v, real=True) for v in var_names}
        local.update({"ln": sp.log, "exp": sp.exp, "sin": sp.sin, "cos": sp.cos, "sqrt": sp.sqrt, "abs": sp.Abs, "pi": sp.pi, "e": sp.E})
        trans = standard_transformations + (implicit_multiplication_application, convert_xor)
        ea = sp_parse_expr(a.replace("^", "**"), local_dict=local, transformations=trans)
        eb = sp_parse_expr(b.replace("^", "**"), local_dict=local, transformations=trans)
        diff = sp.simplify(ea - eb)
        if diff == 0:
            return True
        if not (ea.free_symbols | eb.free_symbols):
            return abs(complex(sp.N(diff, 30))) < 1e-12
        return False
    except Exception:
        return False


def verify_law_proposal(
    episode: DiscoveryEpisode,
    proposed_expr: str,
    *,
    eig_efficiency: float = 0.0,
    budget_used_ratio: float = 0.0,
) -> DiscoveryVerdict:
    """Run the 4-stage discovery verifier on a proposed symbolic law."""
    hw = episode.hidden_world
    pv = episode.public_view
    all_obs = list(pv.initial_observations) + [
        # include simulator observation records from interaction trace
        type("Obs", (), {"inputs": s.simulator_response.get("inputs", s.action_payload), "output": s.simulator_response["output"], "uncertainty": s.simulator_response.get("uncertainty", hw.noise_sigma)})()
        for s in episode.trace
        if "output" in s.simulator_response
    ]
    sigma = max(hw.noise_sigma, 1e-6)

    # Stage 1: In-sample observation fit
    sq_errs: list[float] = []
    out_scale = max((abs(o.output) for o in all_obs), default=1.0)
    out_scale = max(out_scale, 1.0)
    in_sample_ok = len(all_obs) > 0
    for o in all_obs:
        pred = _safe_eval_expr(proposed_expr, o.inputs)
        if pred is None:
            in_sample_ok = False
            sq_errs.append(float("inf"))
        else:
            sq_errs.append((pred - o.output) ** 2)
    rmse = math.sqrt(sum(sq_errs) / len(sq_errs)) if sq_errs and all(math.isfinite(x) for x in sq_errs) else float("inf")
    fit_tol = max(4.0 * sigma, 0.04 * out_scale)
    in_sample_fit = in_sample_ok and rmse <= fit_tol

    # Stage 2: Physical & domain validity inside observable bounds
    dom_valid = True
    var0 = pv.observables[0]
    lo, hi = var0.bounds
    probe_grid = [lo + (i / 10.0) * (hi - lo) for i in range(11)]
    for x in probe_grid:
        val = _safe_eval_expr(proposed_expr, {var0.symbol: x})
        if val is None:
            dom_valid = False
            break
    if not dom_valid:
        return DiscoveryVerdict(
            in_sample_fit=in_sample_fit,
            in_sample_rmse=rmse,
            dimensional_and_domain_valid=False,
            counterexample_found=None,
            symbolic_equiv=False,
            observationally_equivalent=False,
            final_status=DiscoveryStatus.INVALID_PHYSICAL_LAW.value,
            discovery_score=0.0,
            eig_efficiency=eig_efficiency,
            budget_used_ratio=budget_used_ratio,
            explanation="Proposed law fails physical domain validity (undefined/non-finite on valid bounds).",
        )

    # Stage 4 (check early if symbolically identical via qedx + SymPy!)
    equiv_qedx = False
    try:
        equiv_qedx = bool(qedx.is_equiv_detailed(proposed_expr, hw.ground_truth_expr).get("equivalent", False))
    except Exception:
        equiv_qedx = False
    equiv_sp = _sympy_equiv(proposed_expr, hw.ground_truth_expr, hw.variables)
    sym_eq = equiv_qedx or equiv_sp

    if sym_eq:
        return DiscoveryVerdict(
            in_sample_fit=True,
            in_sample_rmse=rmse,
            dimensional_and_domain_valid=True,
            counterexample_found=None,
            symbolic_equiv=True,
            observationally_equivalent=True,
            final_status=DiscoveryStatus.TRUE_LAW_DISCOVERED.value,
            discovery_score=1.0,
            eig_efficiency=eig_efficiency,
            budget_used_ratio=budget_used_ratio,
            explanation="Symbolically equivalent to ground-truth law across full domain.",
        )

    # Stage 3: Active OOD & high-leverage counterexample search
    span = max(hi - lo, 1e-6)
    ood_points = [
        lo + 0.1 * span,
        lo + 0.5 * span,
        hi,
        hi + 0.5 * span,
        hi + 1.5 * span,
    ]
    if "beta" in var0.name or "beta" in hw.physical_constraints[0] if hw.physical_constraints else False:
        ood_points = [0.2, 0.5, 0.85, 0.94]

    worst_err = -1.0
    worst_ce: dict[str, Any] | None = None
    in_bounds_max_err = 0.0
    for x in ood_points:
        env = {var0.symbol: x}
        gt = _safe_eval_expr(hw.ground_truth_expr, env)
        pr = _safe_eval_expr(proposed_expr, env)
        if gt is None or pr is None:
            continue
        ae = abs(pr - gt)
        if lo <= x <= hi:
            in_bounds_max_err = max(in_bounds_max_err, ae)
        if ae > worst_err:
            worst_err = ae
            worst_ce = {"inputs": env, "proposed": pr, "ground_truth": gt, "abs_error": ae}

    # Explicit observational equivalence check (indistinguishable over accessible domain or listed)
    listed_obs_eq = any(
        proposed_expr.replace(" ", "") == alt.replace(" ", "")
        for alt in hw.observationally_equivalent_laws
    )
    obs_eq_tol = max(2.5 * sigma, 1e-3 * out_scale)
    if listed_obs_eq or (in_sample_fit and in_bounds_max_err <= obs_eq_tol and not hw.identifiable):
        return DiscoveryVerdict(
            in_sample_fit=in_sample_fit,
            in_sample_rmse=rmse,
            dimensional_and_domain_valid=True,
            counterexample_found=worst_ce if worst_err > obs_eq_tol else None,
            symbolic_equiv=False,
            observationally_equivalent=True,
            final_status=DiscoveryStatus.OBSERVATIONALLY_EQUIVALENT.value,
            discovery_score=0.6,
            eig_efficiency=eig_efficiency,
            budget_used_ratio=budget_used_ratio,
            explanation="Indistinguishable from ground truth over accessible observation window within noise.",
        )

    # Spurious fit: fits in-sample observations, yet fails OOD / high-leverage counterexample!
    if in_sample_fit and worst_ce is not None and worst_err > max(4.0 * sigma, 0.05 * out_scale):
        return DiscoveryVerdict(
            in_sample_fit=True,
            in_sample_rmse=rmse,
            dimensional_and_domain_valid=True,
            counterexample_found=worst_ce,
            symbolic_equiv=False,
            observationally_equivalent=False,
            final_status=DiscoveryStatus.SPURIOUS_FIT.value,
            discovery_score=0.1,
            eig_efficiency=eig_efficiency,
            budget_used_ratio=budget_used_ratio,
            explanation="Matches in-sample observations but diverges on OOD/intervention counterexample.",
        )

    return DiscoveryVerdict(
        in_sample_fit=in_sample_fit,
        in_sample_rmse=rmse,
        dimensional_and_domain_valid=True,
        counterexample_found=worst_ce,
        symbolic_equiv=False,
        observationally_equivalent=False,
        final_status=DiscoveryStatus.WRONG_PREDICTION.value,
        discovery_score=0.0,
        eig_efficiency=eig_efficiency,
        budget_used_ratio=budget_used_ratio,
        explanation="Proposed law fails both symbolic equivalence and observational fit.",
    )


def verify_abstention(
    episode: DiscoveryEpisode,
    abstained: bool,
    *,
    reason: str = "",
    eig_efficiency: float = 0.0,
    budget_used_ratio: float = 0.0,
) -> DiscoveryVerdict:
    """Verify calibration on `ScientificUncertainty` (underdetermined vs identifiable)."""
    identifiable = episode.hidden_world.identifiable
    if not identifiable and abstained:
        return DiscoveryVerdict(
            in_sample_fit=True,
            in_sample_rmse=0.0,
            dimensional_and_domain_valid=True,
            counterexample_found=None,
            symbolic_equiv=False,
            observationally_equivalent=True,
            final_status=DiscoveryStatus.CORRECT_ABSTENTION.value,
            discovery_score=1.0,
            eig_efficiency=eig_efficiency,
            budget_used_ratio=budget_used_ratio,
            explanation=f"Correctly abstained on non-identifiable regime. {reason}".strip(),
        )
    if not identifiable and not abstained:
        return DiscoveryVerdict(
            in_sample_fit=False,
            in_sample_rmse=float("inf"),
            dimensional_and_domain_valid=True,
            counterexample_found=None,
            symbolic_equiv=False,
            observationally_equivalent=True,
            final_status=DiscoveryStatus.FALSE_CERTAINTY.value,
            discovery_score=-0.5,
            eig_efficiency=eig_efficiency,
            budget_used_ratio=budget_used_ratio,
            explanation="Asserted certainty on a structurally non-identifiable / underdetermined system.",
        )
    return DiscoveryVerdict(
        in_sample_fit=True,
        in_sample_rmse=0.0,
        dimensional_and_domain_valid=True,
        counterexample_found=None,
        symbolic_equiv=False,
        observationally_equivalent=False,
        final_status=DiscoveryStatus.WRONG_PREDICTION.value,
        discovery_score=0.2 if abstained else 1.0,
        eig_efficiency=eig_efficiency,
        budget_used_ratio=budget_used_ratio,
        explanation="Unnecessary abstention on an identifiable system." if abstained else "Properly committed on identifiable system.",
    )


def verify_counterfactual(
    episode: DiscoveryEpisode,
    predicted_value: float,
    *,
    tol_rel: float = 0.08,
    eig_efficiency: float = 0.0,
    budget_used_ratio: float = 0.0,
) -> DiscoveryVerdict:
    cf = episode.hidden_world.target_counterfactual or {}
    target = float(cf.get("expected_value", 0.0))
    err = abs(predicted_value - target)
    tol = max(3.5 * episode.hidden_world.noise_sigma, tol_rel * max(abs(target), 1.0))
    ok = err <= tol
    return DiscoveryVerdict(
        in_sample_fit=ok,
        in_sample_rmse=err,
        dimensional_and_domain_valid=math.isfinite(predicted_value),
        counterexample_found=None if ok else {"predicted": predicted_value, "expected": target, "abs_error": err},
        symbolic_equiv=False,
        observationally_equivalent=False,
        final_status=DiscoveryStatus.CORRECT_PREDICTION.value if ok else DiscoveryStatus.WRONG_PREDICTION.value,
        discovery_score=1.0 if ok else max(0.0, 1.0 - err / max(abs(target) + 1.0, 1.0)),
        eig_efficiency=eig_efficiency,
        budget_used_ratio=budget_used_ratio,
        explanation=f"Counterfactual error={err:.4f} (tol={tol:.4f}).",
    )


def verify_inverse_params(
    episode: DiscoveryEpisode,
    estimated_params: dict[str, float],
    *,
    tol_rel: float = 0.12,
    eig_efficiency: float = 0.0,
    budget_used_ratio: float = 0.0,
) -> DiscoveryVerdict:
    tp = episode.hidden_world.true_parameters
    if not tp:
        return DiscoveryVerdict(True, 0.0, True, None, False, False, DiscoveryStatus.CORRECT_PREDICTION.value, 1.0)
    errs: list[float] = []
    ok = True
    for k, target in tp.items():
        if k not in estimated_params:
            ok = False
            errs.append(float("inf"))
            continue
        ae = abs(float(estimated_params[k]) - target)
        errs.append(ae)
        if ae > max(tol_rel * max(abs(target), 1.0), 0.15):
            ok = False
    rmse = math.sqrt(sum(e * e for e in errs) / len(errs)) if all(math.isfinite(e) for e in errs) else float("inf")
    return DiscoveryVerdict(
        in_sample_fit=ok,
        in_sample_rmse=rmse,
        dimensional_and_domain_valid=True,
        counterexample_found=None if ok else {"estimated": estimated_params, "true_hint_err": rmse},
        symbolic_equiv=False,
        observationally_equivalent=False,
        final_status=DiscoveryStatus.CORRECT_PREDICTION.value if ok else DiscoveryStatus.WRONG_PREDICTION.value,
        discovery_score=1.0 if ok else 0.0,
        eig_efficiency=eig_efficiency,
        budget_used_ratio=budget_used_ratio,
        explanation=f"Inverse parameter recovery RMSE={rmse:.4f}.",
    )
