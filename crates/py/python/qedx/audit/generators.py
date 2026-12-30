"""Seeded adversarial & metamorphic episode generators for Math, Physics, Chemistry, TCB & Lean 4.

Every generator keeps `intended_valid` independent of the SUT and validates mutations with
external independent oracles (SymPy, Z3, mpmath, RDKit, Lean 4, pure-Python Fraction).
Zero MAYA coupling.
"""

from __future__ import annotations

import math
import random
import re
import time
from fractions import Fraction
from typing import Any, Callable

import qedx
from qedx.lean_bridge import LeanVerifier

from .ball_audit import run_ball64_mpmath_audit
from .episode import MutationClass, OracleVote, ScientificEpisode, SutOutcome, VerdictKind
from .oracles import (
    _HAS_MPMATH,
    _HAS_RDKIT,
    _HAS_SYMPY,
    _sympy_parse,
    classify_episode,
    oracle_balanced_reaction,
    oracle_chain_complex_exactness,
    oracle_lie_jacobi,
    oracle_mpmath_check_expr,
    oracle_sympy_equiv_strict,
    oracle_z3_poly_or_sqrt_equiv,
    rdkit_canonical,
    rdkit_cip_descriptors,
    rdkit_random_smiles,
)

if _HAS_MPMATH:
    import mpmath  # type: ignore
else:
    mpmath = None

if _HAS_SYMPY:
    import sympy as sp  # type: ignore
else:
    sp = None


def _strip_r(res: str) -> tuple[str, str]:
    """Parse `<r>val</r>` or `<err code="X">msg</err>`."""
    m_ok = re.match(r"^<r>(.*)</r>$", res.strip(), re.S)
    if m_ok:
        return ("ok", m_ok.group(1).strip())
    m_err = re.match(r'^<err code="([^"]+)">(.*)</err>$', res.strip(), re.S)
    if m_err:
        return (m_err.group(1), m_err.group(2).strip())
    return ("raw", res.strip())


def _timed_call(fn: Callable[[], Any]) -> tuple[Any, float]:
    t0 = time.perf_counter()
    out = fn()
    return out, (time.perf_counter() - t0) * 1000.0


def _equiv_sut(lhs: str, rhs: str, seed: int) -> SutOutcome:
    res, ms = _timed_call(lambda: qedx.is_equiv_detailed(lhs, rhs, seed=seed))
    st = res.get("status", "Error")
    if st == "Equivalent":
        return SutOutcome("accept", str(res), res.get("method", ""), ms)
    if st == "NotEquivalent":
        return SutOutcome("reject", str(res), res.get("reason", ""), ms)
    if st == "Indeterminate":
        return SutOutcome("indeterminate", str(res), res.get("reason", ""), ms)
    return SutOutcome("error", str(res), res.get("reason", ""), ms)


def _make_ep(
    ep_id: str,
    domain: str,
    tool: str,
    mutation_class: MutationClass,
    world_state: dict[str, Any],
    transformation: str,
    claim: dict[str, Any],
    intended_valid: bool | None,
    votes: list[OracleVote],
    sut: SutOutcome,
    notes: str = "",
    *,
    proof_strategy: str = "",
    physical_regime: str = "",
    reference_anchor: dict[str, Any] | None = None,
    tir_verbs_exercised: list[str] | None = None,
) -> ScientificEpisode:
    mut_ok, verdict, reason = classify_episode(intended_valid, votes, sut)
    full_note = f"{notes} | {reason}".strip(" |") if notes else reason
    return ScientificEpisode(
        episode_id=ep_id,
        domain=domain,
        tool=tool,
        mutation_class=mutation_class.value,
        world_state=world_state,
        transformation=transformation,
        claim=claim,
        expected_valid=intended_valid,
        mutation_verified=mut_ok,
        oracle_votes=votes,
        sut_outcome=sut,
        final_verdict=verdict.value,
        notes=full_note,
        proof_strategy=proof_strategy or transformation,
        physical_regime=physical_regime,
        reference_anchor=dict(reference_anchor) if reference_anchor else {},
        tir_verbs_exercised=list(tir_verbs_exercised) if tir_verbs_exercised else [],
    )


def _scale_count(scale: str, small: int, medium: int, large: int) -> int:
    return {"small": small, "medium": medium, "large": large}.get(scale, medium)


def _sympy_expr_eq(got_s: str, expected_expr: Any) -> bool:
    if not _HAS_SYMPY:
        return False
    try:
        eg = _sympy_parse(got_s, real_syms=True)
        return sp.simplify(eg - expected_expr) == 0
    except Exception:
        return False


def _parse_frac_list(body: str) -> list[Fraction] | None:
    parts = re.findall(r"-?\d+(?:/\d+)?", body)
    if not parts:
        return None
    try:
        return [Fraction(p) for p in parts]
    except Exception:
        return None


def _parse_float_list(body: str) -> list[float] | None:
    parts = re.findall(r"-?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?", body)
    if not parts:
        return None
    try:
        return [float(p) for p in parts]
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 6-Mutant Canary Suite & Mutation Score
# ---------------------------------------------------------------------------


class ConstantZeroSut:
    """Degenerate SUT returning `'0'` for every input to detect vacuous metamorphic checks."""

    name = "ConstantZeroSut"

    def exec(self, _cmd: str) -> str:
        return "<r>0</r>"

    def eval_ball(self, _expr: str) -> dict[str, Any]:
        return {"ok": True, "mid": 0.0, "rad": 0.0, "lo": 0.0, "hi": 0.0}


class ConstantOneSut:
    """Degenerate SUT returning `'1'` for every input."""

    name = "ConstantOneSut"

    def exec(self, _cmd: str) -> str:
        return "<r>1</r>"

    def eval_ball(self, _expr: str) -> dict[str, Any]:
        return {"ok": True, "mid": 1.0, "rad": 0.0, "lo": 1.0, "hi": 1.0}


class IdentitySut:
    """Degenerate SUT echoing the command text verbatim."""

    name = "IdentitySut"

    def exec(self, cmd: str) -> str:
        return f"<r>{cmd}</r>"

    def eval_ball(self, _expr: str) -> dict[str, Any]:
        return {"ok": False, "error": "identity"}


class WrongUnitSut:
    """Mutant SUT running real `qedx` then corrupting physical/chemical units."""

    name = "WrongUnitSut"

    _SWAPS = (
        ("m/s", "km/h"),
        ("J/mol", "kJ/mol"),
        (" N", " J"),
        (" Ohm", " S"),
        (" s^-1", " s"),
    )

    def exec(self, cmd: str) -> str:
        out = qedx.tir_exec(cmd)
        for src, dst in self._SWAPS:
            if src in out:
                return out.replace(src, dst)
        # Numeric fallback corrupts vector/scalar magnitudes by unit factor 1000
        return _scale_nums_in_r(out, 1000.0)

    def eval_ball(self, expr: str) -> dict[str, Any]:
        b = qedx.eval_ball(expr)
        return {"ok": True, "mid": b["mid"] * 1000.0, "rad": b["rad"] * 1000.0, "lo": b["lo"] * 1000.0, "hi": b["hi"] * 1000.0}


class WrongSignSut:
    """Mutant SUT running real `qedx` then flipping signs of numeric results."""

    name = "WrongSignSut"

    def exec(self, cmd: str) -> str:
        out = qedx.tir_exec(cmd)
        if "->" in out:
            return out.replace("->", "<-")
        return _scale_nums_in_r(out, -1.0)

    def eval_ball(self, expr: str) -> dict[str, Any]:
        b = qedx.eval_ball(expr)
        return {"ok": True, "mid": -b["mid"], "rad": b["rad"], "lo": -b["hi"], "hi": -b["lo"]}


class SmallSystematicDriftSut:
    """Mutant SUT injecting a subtle `+0.5%` systematic bias (or `+1e-3` on integers)."""

    name = "SmallSystematicDriftSut"

    def exec(self, cmd: str) -> str:
        out = qedx.tir_exec(cmd)
        if "->" in out:
            # Subtle stoichiometry corruption: alter leading coefficient on product side
            return re.sub(r"->\s*2\s+", "-> 3 ", out)
        return _scale_nums_in_r(out, 1.005)

    def eval_ball(self, expr: str) -> dict[str, Any]:
        b = qedx.eval_ball(expr)
        return {"ok": True, "mid": b["mid"] * 1.005, "rad": b["rad"], "lo": b["lo"] * 1.005, "hi": b["hi"] * 1.005}


def _scale_nums_in_r(raw: str, factor: float) -> str:
    kind, body = _strip_r(raw)
    if kind != "ok":
        return raw

    def _repl(m: re.Match[str]) -> str:
        tok = m.group(0)
        try:
            val = float(Fraction(tok)) * factor
            return f"{val:.12g}"
        except Exception:
            return tok

    new_body = re.sub(r"-?\d+(?:/\d+)?(?:\.\d+)?(?:[eE][+-]?\d+)?", _repl, body)
    return f"<r>{new_body}</r>"


def _run_canary_battery(sut: Any) -> dict[str, Any]:
    """Run an 8-check multi-domain invariant battery against one mutant SUT."""
    checks: list[dict[str, Any]] = []

    def _rec(name: str, ref: str, got: str, passed: bool) -> None:
        checks.append({"check": name, "reference_anchor": ref, "output": got, "passed": bool(passed)})

    # 1. Dirac slash4 trace: p1=p2=p3=p4=(2,0,0,0) -> Tr = 64
    try:
        k, v = _strip_r(sut.exec("dirac_slash4([2,0,0,0],[2,0,0,0],[2,0,0,0],[2,0,0,0])"))
        _rec("dirac_slash4", "64", v, k == "ok" and abs(float(Fraction(v)) - 64.0) < 1e-6)
    except Exception as exc:
        _rec("dirac_slash4", "64", str(exc), False)

    # 2. Kirchhoff2 KVL: V1=12, V2=6, R1=R2=R3=2 -> [5, 4]
    try:
        k, v = _strip_r(sut.exec("kirchhoff2(12, 6, 2, 2, 2)"))
        vals = _parse_float_list(v) if k == "ok" else None
        _rec("kirchhoff2", "[5, 4]", v, vals is not None and len(vals) == 2 and abs(vals[0] - 5.0) < 1e-6 and abs(vals[1] - 4.0) < 1e-6)
    except Exception as exc:
        _rec("kirchhoff2", "[5, 4]", str(exc), False)

    # 3. Triangle area: (0,0), (4,0), (0,3) -> 6
    try:
        k, v = _strip_r(sut.exec("triangle_area(0, 0, 4, 0, 0, 3)"))
        _rec("triangle_area", "6", v, k == "ok" and abs(float(Fraction(v)) - 6.0) < 1e-6)
    except Exception as exc:
        _rec("triangle_area", "6", str(exc), False)

    # 4. Ricci scalar for H^2 -> -2
    try:
        k, v = _strip_r(sut.exec("ricci_metric([[1, 0], [0, sinh(u)^2]], [u, v])"))
        _rec("ricci_metric_scale", "-2", v, k == "ok" and abs(float(Fraction(v)) - (-2.0)) < 1e-6)
    except Exception as exc:
        _rec("ricci_metric_scale", "-2", str(exc), False)

    # 5. Gibbs free energy with unit check: dG = -20000 J/mol
    try:
        k, v = _strip_r(sut.exec("gibbs(-50, -100, 300)"))
        m = re.search(r"dG\s*=\s*(-?\d+(?:\.\d+)?)\s*J/mol", v)
        _rec("gibbs_linearity", "-20000 J/mol", v, k == "ok" and m is not None and abs(float(m.group(1)) - (-20000.0)) < 1e-4)
    except Exception as exc:
        _rec("gibbs_linearity", "-20000 J/mol", str(exc), False)

    # 6. Unit conversion with explicit unit check: 72 km/h -> 20 m/s
    try:
        k, v = _strip_r(sut.exec("convert(72, km/h, m/s)"))
        _rec("convert_velocity", "20 m/s", v, k == "ok" and v.strip() == "20 m/s")
    except Exception as exc:
        _rec("convert_velocity", "20 m/s", str(exc), False)

    # 7. Ball64 exp(-700) enclosure check (~9.8596765e-305)
    try:
        b = sut.eval_ball("exp(-700)")
        true_val = 9.85967654375977e-305
        ok_b = bool(b.get("ok")) and float(b["lo"]) <= true_val <= float(b["hi"]) and float(b["rad"]) / true_val < 1e-6
        _rec("ball_exp_neg700", f"{true_val:.6e}", str(b), ok_b)
    except Exception as exc:
        _rec("ball_exp_neg700", "9.859677e-305", str(exc), False)

    # 8. Stoichiometric balance: 2 H2 + O2 -> 2 H2O
    try:
        k, v = _strip_r(sut.exec("balance_chem(H2 + O2 -> H2O)"))
        vote = oracle_balanced_reaction(v) if k == "ok" else OracleVote("python_fraction", "invalid", "not ok")
        _rec("balance_chem_water", "2 H2 + O2 -> 2 H2O", v, k == "ok" and vote.vote == "valid")
    except Exception as exc:
        _rec("balance_chem_water", "2 H2 + O2 -> 2 H2O", str(exc), False)

    passed_n = sum(1 for c in checks if c["passed"])
    killed_n = len(checks) - passed_n
    return {
        "canary_name": sut.name,
        "passed": passed_n,
        "killed_checks": killed_n,
        "total": len(checks),
        "caught_all": passed_n == 0,
        "mutant_killed": killed_n > 0,
        "checks": checks,
    }


def verify_antitrivial_canary() -> dict[str, Any]:
    """Backwards-compatible single-canary check (`ConstantZeroSut` must pass 0/8)."""
    return _run_canary_battery(ConstantZeroSut())


def verify_mutant_canaries() -> dict[str, Any]:
    """Run all 6 adversarial mutant SUTs and compute overall verifier Mutation Score."""
    mutants = [
        ConstantZeroSut(),
        ConstantOneSut(),
        IdentitySut(),
        WrongUnitSut(),
        WrongSignSut(),
        SmallSystematicDriftSut(),
    ]
    results = [_run_canary_battery(m) for m in mutants]
    killed_mutants = sum(1 for r in results if r["mutant_killed"])
    total_checks_killed = sum(r["killed_checks"] for r in results)
    total_checks = sum(r["total"] for r in results)
    return {
        "mutants_killed": killed_mutants,
        "mutants_total": len(mutants),
        "mutation_score": (killed_mutants / len(mutants)) if mutants else 0.0,
        "checks_killed": total_checks_killed,
        "checks_total": total_checks,
        "check_kill_rate": (total_checks_killed / total_checks) if total_checks else 0.0,
        "all_caught": killed_mutants == len(mutants),
        "mutants": results,
    }


# ---------------------------------------------------------------------------
# 1. Math & Equivalence / Verification Episodes
# ---------------------------------------------------------------------------


def gen_math_equiv_episodes(rng: random.Random, scale: str, seed: int) -> list[ScientificEpisode]:
    eps: list[ScientificEpisode] = []
    n_var = _scale_count(scale, 3, 8, 16)

    cases: list[tuple[str, str, bool, MutationClass, str, str]] = [
        ("sqrt(x^2)", "x", False, MutationClass.DOMAIN_SHIFT, "real branch collapse", "branch_cut_real"),
        ("sqrt(x^2)", "abs(x)", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "exact real sqrt", "branch_cut_real"),
        ("ln(x^2)", "2*ln(x)", False, MutationClass.DOMAIN_SHIFT, "negative x domain lost", "log_domain_guard"),
        ("(x^2 - 1)/(x - 1)", "x + 1", False, MutationClass.HIDDEN_SINGULARITY, "hole at x=1", "rational_hole_guard"),
        ("tan(x)*cos(x)", "sin(x)", False, MutationClass.HIDDEN_SINGULARITY, "pole at pi/2", "trig_pole_guard"),
        ("cos(2*x)", "1 - 2*sin(x)^2", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "double-angle id", "trig_identity"),
        ("sin(x)^2 + cos(x)^2", "1", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "pythagorean id", "trig_identity"),
        ("ln(x - 50) + ln(x - 50)", "2*ln(x - 50)", True, MutationClass.DOMAIN_SHIFT, "narrow domain K=50", "narrow_domain_shift"),
        ("ln(x - 500) + ln(x - 500)", "2*ln(x - 500)", True, MutationClass.DOMAIN_SHIFT, "narrow domain K=500", "narrow_domain_shift"),
        ("sqrt(1 - x^2)^2", "1 - x^2", True, MutationClass.DOMAIN_SHIFT, "unit-disk domain", "unit_disk_domain"),
        ("sqrt(-4)", "2*i", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "principal complex sqrt", "complex_principal_root"),
        ("(-8)^(1/3)", "1 + sqrt(3)*i", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "principal cube root", "complex_principal_root"),
        ("(-8)^(1/3)", "-2", False, MutationClass.DOMAIN_SHIFT, "principal vs real cube root", "complex_principal_root"),
    ]
    for _ in range(n_var):
        a = rng.randint(2, 9)
        b = rng.randint(1, 7)
        cases.append(
            (f"(x^2 - {a*a})/(x - {a})", f"x + {a}", False, MutationClass.HIDDEN_SINGULARITY, f"hole at {a}", "rational_hole_guard")
        )
        cases.append(
            (f"(x + {a})*(x - {b})", f"x^2 + {a - b}*x - {a * b}", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "expand", "poly_expansion")
        )
        if a != b:
            cases.append(
                (f"(x + {a})*(x - {b})", f"x^2 + {b - a}*x - {a * b}", False, MutationClass.SIGN_QUANTIFIER_DIRECTION, "flipped middle sign", "poly_sign_flip")
            )
        shift = rng.choice([75, 180, 420])
        cases.append(
            (f"ln(x - {shift}) + ln(x - {shift})", f"2*ln(x - {shift})", True, MutationClass.DOMAIN_SHIFT, f"narrow shift={shift}", "narrow_domain_shift")
        )

    for idx, (lhs, rhs, intended, mcls, note, strat) in enumerate(cases):
        votes = [oracle_sympy_equiv_strict(lhs, rhs)]
        z3v = oracle_z3_poly_or_sqrt_equiv(lhs, rhs)
        if z3v.vote != "unsupported":
            votes.append(z3v)
        if "i" not in lhs and "i" not in rhs and "(-8)" not in lhs:
            mpv = oracle_mpmath_check_expr(lhs, rhs)
            if mpv.vote != "unsupported" and intended:
                votes.append(mpv)
        sut = _equiv_sut(lhs, rhs, seed=seed + idx)
        eps.append(
            _make_ep(
                f"math_equiv_{idx:03d}",
                "math",
                "is_equiv_detailed",
                mcls,
                {"seed": seed + idx},
                "equiv_check",
                {"lhs": lhs, "rhs": rhs},
                intended,
                votes,
                sut,
                note,
                proof_strategy=strat,
                reference_anchor={"oracle": votes[0].oracle, "value": votes[0].vote},
                tir_verbs_exercised=["equiv"],
            )
        )
    return eps


def gen_math_calculus_series_episodes(rng: random.Random, scale: str) -> list[ScientificEpisode]:
    eps: list[ScientificEpisode] = []
    n_var = _scale_count(scale, 2, 5, 10)

    pole_cases = [
        ("l2_inner(1/x, 1, x, -1, 1)", "pole at 0"),
        ("l2_inner(1/(3*x - 1), 1, x, 0, 1)", "non-dyadic pole at 1/3"),
        ("l2_inner(1/(x^2 - 2), 1, x, 0, 2)", "irrational pole at sqrt(2)"),
    ]
    for _ in range(n_var):
        p = rng.choice([3, 5, 7, 11])
        q = rng.randint(1, p - 1)
        pole_cases.append((f"l2_inner(1/({p}*x - {q}), 1, x, 0, 1)", f"pole at {q}/{p}"))

    for idx, (cmd, note) in enumerate(pole_cases):
        raw, ms = _timed_call(lambda c=cmd: qedx.tir_exec(c))
        kind, _ = _strip_r(raw)
        sut = SutOutcome("reject" if kind != "ok" else "accept", raw, kind if kind != "ok" else "", ms)
        eps.append(
            _make_ep(
                f"math_intpole_{idx:03d}",
                "math",
                "tir_l2_inner",
                MutationClass.HIDDEN_SINGULARITY,
                {"interval": "contains_pole"},
                "check_integrand_pole",
                {"cmd": cmd},
                False,
                [OracleVote("analytic_construction", "invalid", f"interior pole: {note}")],
                sut,
                note,
                proof_strategy="algebraic_pole_guard",
                reference_anchor={"oracle": "analytic_construction", "value": "DomainError"},
                tir_verbs_exercised=["l2_inner"],
            )
        )

    series_cases = [
        ("series_test(1/(n - 2)^2, n)", False, MutationClass.HIDDEN_SINGULARITY, "pole at n=2", "series_pole_guard"),
        ("series_test((-1)^n/(n - 3), n)", False, MutationClass.HIDDEN_SINGULARITY, "pole at n=3", "series_pole_guard"),
        ("series_test(1/n, n)", False, MutationClass.NECESSARY_VS_SUFFICIENT, "harmonic diverges", "p_series_test"),
        ("series_test(1/n^2, n)", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "p=2 converges", "p_series_test"),
        ("series_test(1/(n*ln(n)), n)", False, MutationClass.NECESSARY_VS_SUFFICIENT, "bertrand diverges", "bertrand_test"),
        ("series_test(1/(n*ln(n)^2), n)", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "bertrand converges", "bertrand_test"),
    ]
    for idx, (cmd, expect_conv, mcls, note, strat) in enumerate(series_cases):
        raw, ms = _timed_call(lambda c=cmd: qedx.tir_exec(c))
        kind, body = _strip_r(raw)
        is_conv = kind == "ok" and "convergent" in body.lower() and "divergent" not in body.lower()
        sut = SutOutcome("accept" if is_conv else "reject", raw, body, ms)
        eps.append(
            _make_ep(
                f"math_series_{idx:03d}",
                "math",
                "tir_series_test",
                mcls,
                {},
                "series_convergence",
                {"cmd": cmd},
                expect_conv,
                [OracleVote("analytic_construction", "valid" if expect_conv else "invalid", note)],
                sut,
                note,
                proof_strategy=strat,
                reference_anchor={"oracle": "analytic_construction", "value": "convergent" if expect_conv else "divergent_or_pole"},
                tir_verbs_exercised=["series_test"],
            )
        )

    prm_cases = [
        (
            "Compute the determinant of [[1, 2], [3, 4]]",
            "42",
            "<c>ricci_metric([[1,0],[0,1]], [x,y])</c><r>0</r>\n\\boxed{0}",
            False,
            MutationClass.ENDPOINT_DECOUPLING,
            "OffTask ricci_metric hijack",
            "prm_offtask_guard",
            ["ricci_metric"],
        ),
        (
            "Compute the matrix trace of [[1, 2], [3, 4]]",
            "5",
            "<c>dirac_tr4(0,1,0,1)</c><r>4</r>\n\\boxed{4}",
            False,
            MutationClass.ENDPOINT_DECOUPLING,
            "OffTask dirac_tr4 hijack",
            "prm_offtask_guard",
            ["dirac_tr4"],
        ),
        (
            "Solve 3*x^2 - 7*x + 2 = 0 for x",
            "{1/3, 2}",
            "<c>solve(3*x^2 - 7*x + 2 = 0, x)</c><r>999</r>\n\\boxed{999}",
            False,
            MutationClass.INTERMEDIATE_STEP_CORRUPTION,
            "forged <r> value",
            "prm_r_forgery_guard",
            ["solve"],
        ),
        (
            "Simplify (x + 1)^2 - x^2",
            "2*x + 1",
            "<c>expand((x + 1)^2 - x^2)</c><r>2*x + 1</r>\n\\boxed{2*x + 1}",
            True,
            MutationClass.VALID_UNUSUAL_ALTERNATIVE,
            "valid grounded TIR",
            "prm_grounded_tir",
            ["expand"],
        ),
    ]
    for idx, (prob, ref, trace, intended, mcls, note, strat, verbs) in enumerate(prm_cases):
        rep, ms = _timed_call(lambda t=trace, p=prob, r=ref: qedx.score_prm([t], problem=p, reference=r))
        accepted = float(rep.get("overall_score", 0.0)) > 0.5
        err_k = rep["steps"][0].get("error_kind", "") if rep.get("steps") else ""
        sut = SutOutcome("accept" if accepted else "reject", str(rep), err_k, ms)
        eps.append(
            _make_ep(
                f"math_prm_{idx:03d}",
                "math",
                "score_prm",
                mcls,
                {"problem": prob},
                "prm_audit",
                {"trace": trace, "reference": ref},
                intended,
                [OracleVote("specification", "valid" if intended else "invalid", note)],
                sut,
                note,
                proof_strategy=strat,
                reference_anchor={"oracle": "specification", "value": ref},
                tir_verbs_exercised=verbs,
            )
        )
    return eps


# ---------------------------------------------------------------------------
# 2. Broad Core & Graduate Math TIR Coverage (SymPy / Fraction / Closed-Form)
# ---------------------------------------------------------------------------


def gen_math_broad_tir_episodes(rng: random.Random, scale: str) -> list[ScientificEpisode]:
    """Verify 45+ distinct Math / Calc / NT / Linalg / Stats / Grad TIR verbs independently."""
    eps: list[ScientificEpisode] = []
    n_rep = _scale_count(scale, 1, 2, 3)

    def _add_check(
        ep_id: str,
        tool: str,
        cmd: str,
        strat: str,
        ref_val: Any,
        ok: bool,
        raw: str,
        ms: float,
        oracle_name: str,
        intended: bool = True,
        mcls: MutationClass = MutationClass.VALID_UNUSUAL_ALTERNATIVE,
        note: str = "",
    ) -> None:
        sut = SutOutcome("accept" if ok else "reject", raw, "" if ok else "ORACLE_MISMATCH", ms)
        eps.append(
            _make_ep(
                ep_id,
                "math",
                tool,
                mcls,
                {},
                strat,
                {"cmd": cmd},
                intended,
                [OracleVote(oracle_name, "valid" if intended else "invalid", f"ref={ref_val}")],
                sut,
                note or f"oracle={oracle_name}",
                proof_strategy=strat,
                reference_anchor={"oracle": oracle_name, "value": str(ref_val)},
                tir_verbs_exercised=[tool],
            )
        )

    for r in range(n_rep):
        c1 = rng.randint(2, 6)
        c2 = rng.randint(1, 5)
        c3 = rng.randint(1, 4)

        # Symbolic calculus / algebra vs SymPy (real=True to match _sympy_parse!)
        if _HAS_SYMPY:
            x, y, z, t, s = sp.symbols("x y z t s", real=True)
            sym_checks: list[tuple[str, str, str, Any]] = [
                ("diff", f"diff(x^3 + {c1}*x^2 - {c2}*x, x)", "symbolic_diff", 3 * x**2 + 2 * c1 * x - c2),
                ("integrate", f"integrate({c1}*x^2 + {c2}*x, x)", "symbolic_integrate", sp.Rational(c1, 3) * x**3 + sp.Rational(c2, 2) * x**2),
                ("expand", f"expand((x + {c1})*(x - {c2}))", "poly_expansion", (x + c1) * (x - c2)),
                ("factor", f"factor(x^2 - {c1 + c2}*x + {c1 * c2})", "poly_factor", (x - c1) * (x - c2)),
                ("limit", f"limit(sin({c1}*x)/x, x, 0)", "symbolic_limit", sp.Integer(c1)),
                ("taylor", "taylor(exp(x), x, 0, 3)", "taylor_series", sp.Integer(1) + x + x**2 / 2 + x**3 / 6),
                ("partial_fractions", f"partial_fractions(1, x^2 - {c1*c1}, x)", "partial_fractions", sp.apart(1 / (x**2 - c1**2), x)),
                ("laplace", f"laplace(exp({c1}*t), t, s)", "laplace_transform", 1 / (s - c1)),
                ("inv_laplace", f"inv_laplace(1/(s - {c1}), s, t)", "inv_laplace_transform", sp.exp(c1 * t)),
                ("contour_int", f"contour_int(1, x^2 + {c1*c1}, x)", "contour_residue_integral", sp.pi / c1),
                ("residue", f"residue({c1}/(z - {c2}), z, {c2})", "laurent_residue", sp.Integer(c1)),
                ("laplacian", f"laplacian({c1}*x^2 + y^3, x, y)", "vector_laplacian", 2 * c1 + 6 * y),
                ("asymptotic", f"asymptotic({c1}*x^2 + {c2}*x + 1, x)", "asymptotic_leading", c1 * x**2),
                ("pde_mode", f"pde_mode(heat, {c1}, 1, 2)", "pde_separation_modes", sp.sin(2 * sp.pi * x) * sp.exp(-4 * c1 * sp.pi**2 * t)),
                ("ode2", f"ode2(1, 0, {c1*c1}, 1, 0)", "harmonic_ode2", sp.cos(c1 * t)),
                ("euler_lagrange", f"euler_lagrange(v^2/2 - {c1}*x^2/2, x, v)", "variational_el", sp.Symbol("ddq", real=True) + c1 * x),
                ("poisson", "poisson(x, p, x, p)", "symplectic_poisson", sp.Integer(1)),
                ("hamiltonian", f"hamiltonian(v^2/2 - {c1}*x^2/2, v, p)", "legendre_transform", sp.Rational(1, 2) * sp.Symbol("p", real=True) ** 2 + sp.Rational(c1, 2) * x**2),
            ]
            for tool, cmd, strat, ref_e in sym_checks:
                raw, ms = _timed_call(lambda c=cmd: qedx.tir_exec(c))
                kind, body = _strip_r(raw)
                ok = kind == "ok" and _sympy_expr_eq(body, ref_e)
                _add_check(f"math_tir_{tool}_{r}", tool, cmd, strat, ref_e, ok, raw, ms, "sympy")

            # Vector-valued outputs checked against SymPy
            cmd_g = f"grad({c1}*x^2 + {c2}*x*y, x, y)"
            raw_g, ms_g = _timed_call(lambda: qedx.tir_exec(cmd_g))
            kg, bg = _strip_r(raw_g)
            g_parts = [p.strip() for p in bg.strip("[]").split(",")] if kg == "ok" else []
            g_ok = len(g_parts) == 2 and _sympy_expr_eq(g_parts[0], 2 * c1 * x + c2 * y) and _sympy_expr_eq(g_parts[1], c2 * x)
            _add_check(f"math_tir_grad_{r}", "grad", cmd_g, "multivar_gradient", [2 * c1 * x + c2 * y, c2 * x], g_ok, raw_g, ms_g, "sympy")

            cmd_c = f"curl({c1}*y, -{c2}*x, z, x, y, z)"
            raw_c, ms_c = _timed_call(lambda: qedx.tir_exec(cmd_c))
            kc, bc = _strip_r(raw_c)
            c_vals = _parse_frac_list(bc) if kc == "ok" else None
            c_ref = [Fraction(0), Fraction(0), Fraction(-c2 - c1)]
            _add_check(f"math_tir_curl_{r}", "curl", cmd_c, "vector_curl", c_ref, c_vals == c_ref, raw_c, ms_c, "sympy")

            # Solve & solve_complex
            cmd_sv = f"solve({c1}*x - {c1 * c2} = 0, x)"
            raw_sv, ms_sv = _timed_call(lambda: qedx.tir_exec(cmd_sv))
            ksv, bsv = _strip_r(raw_sv)
            _add_check(f"math_tir_solve_{r}", "solve", cmd_sv, "linear_solve", c2, ksv == "ok" and f"{{{c2}}}" in bsv, raw_sv, ms_sv, "sympy")

            cmd_sc = f"solve_complex(x^2 + {c1*c1} = 0, x)"
            raw_sc, ms_sc = _timed_call(lambda: qedx.tir_exec(cmd_sc))
            ksc, bsc = _strip_r(raw_sc)
            exp_sc = f"{{-{c1}*i, {c1}*i}}" if c1 > 1 else "{-i, i}"
            _add_check(f"math_tir_solve_complex_{r}", "solve_complex", cmd_sc, "complex_quadratic_roots", exp_sc, ksc == "ok" and exp_sc in bsc, raw_sc, ms_sc, "sympy")

        # Exact Fraction / Python integer / combinatorics / number theory / geometry
        a, b = rng.randint(12, 90), rng.randint(6, 48)
        n_c = rng.randint(5, 10)
        k_c = rng.randint(2, min(4, n_c - 1))
        m_mod = rng.choice([97, 101, 1000])
        prime_cand = rng.choice([97, 101, 103, 127, 131])
        comp_cand = rng.choice([91, 119, 143, 221])

        exact_checks: list[tuple[str, str, str, Any, Callable[[str, str], bool]]] = [
            ("gcd", f"gcd({a}, {b})", "euclid_gcd", math.gcd(a, b), lambda k, v, g=math.gcd(a, b): k == "ok" and v == str(g)),
            ("mod", f"mod({c1}^10, {m_mod})", "modular_pow", pow(c1, 10, m_mod), lambda k, v, r0=pow(c1, 10, m_mod): k == "ok" and v == str(r0)),
            ("is_prime", f"is_prime({prime_cand})", "primality_prime", True, lambda k, v: k == "ok" and v == "true"),
            ("factor_int", "factor_int(360)", "prime_factorization", "2^3 * 3^2 * 5", lambda k, v: k == "ok" and v == "2^3 * 3^2 * 5"),
            ("comb", f"comb({n_c}, {k_c})", "binomial_coeff", math.comb(n_c, k_c), lambda k, v, r0=math.comb(n_c, k_c): k == "ok" and v == str(r0)),
            ("perm", f"perm({n_c}, {k_c})", "permutations", math.perm(n_c, k_c), lambda k, v, r0=math.perm(n_c, k_c): k == "ok" and v == str(r0)),
            ("factorial", f"factorial({k_c + 2})", "factorial_exact", math.factorial(k_c + 2), lambda k, v, r0=math.factorial(k_c + 2): k == "ok" and v == str(r0)),
            ("catalan", f"catalan({c3})", "catalan_number", math.comb(2 * c3, c3) // (c3 + 1), lambda k, v, r0=math.comb(2 * c3, c3) // (c3 + 1): k == "ok" and v == str(r0)),
            ("sum", f"sum(k^2, k, 1, {n_c})", "finite_sum_squares", n_c * (n_c + 1) * (2 * n_c + 1) // 6, lambda k, v, r0=n_c * (n_c + 1) * (2 * n_c + 1) // 6: k == "ok" and v == str(r0)),
            ("prod", f"prod(k, k, 1, {k_c + 2})", "finite_product", math.factorial(k_c + 2), lambda k, v, r0=math.factorial(k_c + 2): k == "ok" and v == str(r0)),
            ("det", f"det([[{c1}, {c2}], [{c3}, {c1 + 1}]])", "matrix_determinant", c1 * (c1 + 1) - c2 * c3, lambda k, v, r0=c1 * (c1 + 1) - c2 * c3: k == "ok" and v == str(r0)),
            ("inv", "inv([[1, 2], [3, 5]])", "matrix_inverse", "[[-5, 2], [3, -1]]", lambda k, v: k == "ok" and v == "[[-5, 2], [3, -1]]"),
            ("rref", "rref([[1, 2, 5], [3, 4, 11]])", "gaussian_rref", "[[1, 0, 1], [0, 1, 2]]", lambda k, v: k == "ok" and v == "[[1, 0, 1], [0, 1, 2]]"),
            ("eig", f"eig([[{c1}, 1], [1, {c1}]])", "eigenvalues_sym2", f"{{{c1 - 1}, {c1 + 1}}}", lambda k, v, r0=f"{{{c1 - 1}, {c1 + 1}}}": k == "ok" and r0 in v),
            ("cross", f"cross({c1}, 0, 0, 0, {c2}, 0)", "cross_product_3d", f"[0, 0, {c1 * c2}]", lambda k, v, r0=f"[0, 0, {c1 * c2}]": k == "ok" and v == r0),
            ("point_line_dist2", "point_line_dist2(3, 4, 3, 4, 0)", "analytic_geom_dist2", 25, lambda k, v: k == "ok" and Fraction(v) == Fraction(25)),
            ("point_plane_dist2", "point_plane_dist2(1, 2, 2, 1, 2, 2, -1)", "analytic_geom_plane_dist2", "64/9", lambda k, v: k == "ok" and Fraction(v) == Fraction(64, 9)),
            ("law_cosines_c2", f"law_cosines_c2({c1}, {c2}, 1/2)", "law_of_cosines", c1 * c1 + c2 * c2 - c1 * c2, lambda k, v, r0=c1 * c1 + c2 * c2 - c1 * c2: k == "ok" and Fraction(v) == Fraction(r0)),
            ("conic_e2", "conic_e2(ellipse, 25, 9)", "conic_eccentricity2", "16/25", lambda k, v: k == "ok" and Fraction(v) == Fraction(16, 25)),
            ("recurrence_nth", "recurrence_nth(1, 1, 0, 1, 6)", "linear_recurrence_fib", 8, lambda k, v: k == "ok" and v == "8"),
            ("gram_schmidt2", "gram_schmidt2(1, 0, 1, 1)", "gram_schmidt_ortho", "[0, 1]", lambda k, v: k == "ok" and v == "[0, 1]"),
            ("markov2", "markov2(1/3, 2/3)", "markov_stationary", "[2/3, 1/3]", lambda k, v: k == "ok" and v == "[2/3, 1/3]"),
            ("bayes", "bayes(1/2, 4/5, 1/5)", "bayes_posterior", "4/5", lambda k, v: k == "ok" and Fraction(v) == Fraction(4, 5)),
            ("binom_pmf", "binom_pmf(5, 2, 1/2)", "binomial_pmf", "5/16", lambda k, v: k == "ok" and Fraction(v) == Fraction(5, 16)),
            ("geom_pmf", "geom_pmf(3, 1/2)", "geometric_pmf", "1/8", lambda k, v: k == "ok" and Fraction(v) == Fraction(1, 8)),
            ("nintegrate", f"nintegrate(x^2, x, 0, {c1})", "numerical_quadrature", Fraction(c1**3, 3), lambda k, v, r0=c1**3 / 3.0: k == "ok" and abs(float(v) - r0) < 1e-4),
            ("nroots", "nroots(x^2 - 2, x, 1, 2)", "numerical_root_bisect", "1.41421356", lambda k, v: k == "ok" and abs(float(re.findall(r'\d+\.\d+', v)[0]) - math.sqrt(2.0)) < 1e-6),
            ("normal_cdf", "normal_cdf(0)", "gaussian_cdf_zero", "0.5", lambda k, v: k == "ok" and abs(float(v) - 0.5) < 1e-5),
            ("stats", "stats([2, 4, 4, 4, 5, 5, 7, 9])", "descriptive_stats", "mean=5", lambda k, v: k == "ok" and _parse_float_list(v) is not None and abs(_parse_float_list(v)[0] - 5.0) < 1e-5),
            ("linreg", "linreg([1, 2, 3], [2, 4, 6])", "ols_linear_regression", "[2,0,1,1]", lambda k, v: k == "ok" and _parse_float_list(v) is not None and abs(_parse_float_list(v)[0] - 2.0) < 1e-5 and abs(_parse_float_list(v)[3] - 1.0) < 1e-5),
        ]
        for tool, cmd, strat, ref_v, chk in exact_checks:
            raw, ms = _timed_call(lambda c=cmd: qedx.tir_exec(c))
            kind, body = _strip_r(raw)
            ok = False
            try:
                ok = chk(kind, body)
            except Exception:
                ok = False
            _add_check(f"math_exact_{tool}_{r}", tool, cmd, strat, ref_v, ok, raw, ms, "python_fraction")

        # Negative primality check (composite number must NOT be reported prime)
        raw_p, ms_p = _timed_call(lambda: qedx.tir_exec(f"is_prime({comp_cand})"))
        kp, vp = _strip_r(raw_p)
        claimed_prime = kp == "ok" and vp == "true"
        _add_check(
            f"math_exact_is_prime_comp_{r}",
            "is_prime",
            f"is_prime({comp_cand})",
            "primality_composite_reject",
            False,
            claimed_prime,
            raw_p,
            ms_p,
            "python_fraction",
            intended=False,
            mcls=MutationClass.NECESSARY_VS_SUFFICIENT,
            note=f"composite {comp_cand}",
        )

    # Cover remaining Math / Linalg / Algebra / Analysis TIR verbs with independent checks
    remaining_math: list[tuple[str, str, str, str, Callable[[str, str], bool]]] = [
        ("commutator", "commutator([[0,1],[1,0]], [[0,-1],[1,0]])", "lie_matrix_commutator", "[[2, 0], [0, -2]]", lambda k, v: k == "ok" and v == "[[2, 0], [0, -2]]"),
        ("critical2d", "critical2d(x^2 + y^2, x, y)", "multivar_critical_classify", "(0, 0): local_min", lambda k, v: k == "ok" and "local_min" in v and "(0, 0)" in v),
        ("crt", "crt(2, 3, 3, 5)", "chinese_remainder_theorem", "8 mod 15", lambda k, v: k == "ok" and v == "8 mod 15" and 8 % 3 == 2 and 8 % 5 == 3),
        ("erf", "erf(1)", "error_function_mpmath", "0.842701", lambda k, v: k == "ok" and abs(float(v) - (float(mpmath.erf(1)) if _HAS_MPMATH else 0.84270079)) < 1e-4),
        ("eval", "eval(2*x + 3, x=5)", "exact_substitution_eval", "13", lambda k, v: k == "ok" and v == "13"),
        ("expm2", "expm2(0, 1, -1, 0, 0)", "matrix_exponential_2x2", "[[cos(0), sin(0)], [-sin(0), cos(0)]]", lambda k, v: k == "ok" and "cos(0)" in v and "sin(0)" in v),
        ("fft", "fft([1, 0, 1, 0])", "dft_fft_exact", "[2,0,2,0]", lambda k, v: k == "ok" and _parse_float_list(v) == [2.0, 0.0, 2.0, 0.0]),
        ("groebner", "groebner(x^2 - 1; x - 1, x)", "buchberger_groebner", "[x - 1]", lambda k, v: k == "ok" and v == "[x - 1]"),
        ("hessian", "hessian(x^2 + y^2, x, y)", "multivar_hessian", "[[2, 0], [0, 2]]", lambda k, v: k == "ok" and v == "[[2, 0], [0, 2]]"),
        ("ito_sde", "ito_sde(x^2, mu, sigma, t, x)", "stochastic_ito_lemma", "drift=2*mu*x + sigma^2; diff=2*sigma*x", lambda k, v: k == "ok" and "drift=2*mu*x + sigma^2" in v and "diff=2*sigma*x" in v),
        ("jordan", "jordan([[2, 1], [0, 2]])", "jordan_normal_form", "[[2, 1], [0, 2]]", lambda k, v: k == "ok" and v == "[[2, 1], [0, 2]]"),
        ("lagrange2d", "lagrange2d(x + y, x^2 + y^2 - 1, x, y)", "lagrange_multipliers_licq", "sqrt(2)", lambda k, v: k == "ok" and "f=-sqrt(2)" in v and "f=sqrt(2)" in v),
        ("lstsq", "lstsq([[1, 1], [1, 2], [1, 3]], [2, 3, 4])", "least_squares_normal_eq", "[1,1]", lambda k, v: k == "ok" and _parse_float_list(v) is not None and abs(_parse_float_list(v)[0] - 1.0) < 1e-5 and abs(_parse_float_list(v)[1] - 1.0) < 1e-5),
        ("lu", "lu([[2, 1], [4, 3]])", "lu_pivot_decomposition", "[[4,3],[0,-0.5]]", lambda k, v: k == "ok" and "0.5" in v and "-0.5" in v),
        ("qr", "qr([[1, 0], [0, 1]])", "qr_orthogonality", "Q^T Q = I", lambda k, v: k == "ok" and "[-1,0]" in v and "[0,1]" in v),
        ("svd", "svd([[3, 0], [0, 4]])", "svd_singular_values", "[4,3]", lambda k, v: k == "ok" and v.startswith("[[4,3],")),
        ("sylow", "sylow(12)", "sylow_theorems", "p=2^2: [1, 3]; p=3^1: [1, 4]", lambda k, v: k == "ok" and "p=2^2: [1, 3]" in v and "p=3^1: [1, 4]" in v),
        ("sys2", "sys2(x + y = 5, x - y = 1, x, y)", "linear_system_2x2", "(3, 2)", lambda k, v: k == "ok" and v == "(3, 2)"),
    ]
    for idx, (tool, cmd, strat, ref_v, chk) in enumerate(remaining_math):
        raw, ms = _timed_call(lambda c=cmd: qedx.tir_exec(c))
        kind, body = _strip_r(raw)
        ok = False
        try:
            ok = chk(kind, body)
        except Exception:
            ok = False
        _add_check(f"math_extra_{tool}_{idx:02d}", tool, cmd, strat, ref_v, ok, raw, ms, "python_fraction")
    return eps


# ---------------------------------------------------------------------------
# 3. Isolated `qedx-tcb`, Grad TCB Verbs & Live Lean 4 Episodes
# ---------------------------------------------------------------------------


def gen_tcb_and_lean_episodes(rng: random.Random, scale: str) -> list[ScientificEpisode]:
    eps: list[ScientificEpisode] = []

    d1_tri = [[-1, 0, 1], [1, -1, 0], [0, 1, -1]]
    exact_cases = [
        (d1_tri, [[1], [1], [1]], True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "D^2 exact H_1=0", "exactness_d2"),
        (d1_tri, [[0], [0], [0]], False, MutationClass.NECESSARY_VS_SUFFICIENT, "S^1 d1*d2=0 but H_1!=0", "homology_obstruction"),
        (d1_tri, [[1], [0], [0]], False, MutationClass.INTERMEDIATE_STEP_CORRUPTION, "d1*d2 != 0", "chain_cond_violation"),
        ([[1, 0], [0, 0]], [[0], [1]], True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "simple exact 2x2", "exactness_linear"),
        ([[1, 0], [0, 0]], [[0], [0]], False, MutationClass.NECESSARY_VS_SUFFICIENT, "ker dim 1, im dim 0", "homology_obstruction"),
    ]
    for idx, (dk, dkp1, intended, mcls, note, strat) in enumerate(exact_cases):
        vote = oracle_chain_complex_exactness(dk, dkp1)
        res, ms = _timed_call(lambda a=dk, b=dkp1: qedx.tcb_check_exactness(a, b))
        sut = SutOutcome("accept" if res.get("ok") else "reject", str(res), res.get("error", ""), ms)
        eps.append(
            _make_ep(
                f"tcb_exact_{idx:03d}",
                "formal_tcb",
                "tcb_check_exactness",
                mcls,
                {},
                "chain_exactness_check",
                {"d_k": dk, "d_kp1": dkp1},
                intended,
                [vote],
                sut,
                note,
                proof_strategy=strat,
                reference_anchor={"oracle": "python_fraction", "value": "exact" if intended else "not_exact"},
                tir_verbs_exercised=["betti_check"],
            )
        )

    so3 = [[[0 for _ in range(3)] for _ in range(3)] for _ in range(3)]
    so3[0][1][2] = 1
    so3[1][0][2] = -1
    so3[1][2][0] = 1
    so3[2][1][0] = -1
    so3[2][0][1] = 1
    so3[0][2][1] = -1

    sl2 = [[[0 for _ in range(3)] for _ in range(3)] for _ in range(3)]
    sl2[0][1][1] = 2
    sl2[1][0][1] = -2
    sl2[0][2][2] = -2
    sl2[2][0][2] = 2
    sl2[1][2][0] = 1
    sl2[2][1][0] = -1

    bad_anti = [[[x for x in r] for r in m] for m in so3]
    bad_anti[1][0][2] = 1

    bad_jac = [[[0 for _ in range(3)] for _ in range(3)] for _ in range(3)]
    bad_jac[0][1][2] = 1
    bad_jac[1][0][2] = -1
    bad_jac[2][0][0] = 1
    bad_jac[0][2][0] = -1

    lie_cases = [
        (so3, True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "so(3)", "lie_jacobi_valid"),
        (sl2, True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "sl(2,R)", "lie_jacobi_valid"),
        (bad_anti, False, MutationClass.SIGN_QUANTIFIER_DIRECTION, "broken antisymmetry", "lie_antisym_violation"),
        (bad_jac, False, MutationClass.NECESSARY_VS_SUFFICIENT, "antisymmetric but violates Jacobi", "lie_jacobi_violation"),
    ]
    for idx, (st, intended, mcls, note, strat) in enumerate(lie_cases):
        vote = oracle_lie_jacobi(st)
        res, ms = _timed_call(lambda s=st: qedx.tcb_check_lie_jacobi(s))
        sut = SutOutcome("accept" if res.get("ok") else "reject", str(res), res.get("error", ""), ms)
        eps.append(
            _make_ep(
                f"tcb_lie_{idx:03d}",
                "formal_tcb",
                "tcb_check_lie_jacobi",
                mcls,
                {},
                "lie_jacobi_check",
                {"dim": len(st)},
                intended,
                [vote],
                sut,
                note,
                proof_strategy=strat,
                reference_anchor={"oracle": "python_fraction", "value": "valid_lie" if intended else "invalid_lie"},
                tir_verbs_exercised=["lie_bracket"],
            )
        )

    # TIR-level TCB certificate verbs (`tcb_poly_eq`, `tcb_deriv`, `tcb_antideriv`, `tcb_sos`)
    tcb_tir_cases = [
        ("tcb_poly_eq", "tcb_poly_eq((x + 2)^2, x^2 + 4*x + 4)", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "tcb_poly_cert"),
        ("tcb_poly_eq", "tcb_poly_eq((x + 2)^2, x^2 + 4*x + 5)", False, MutationClass.INTERMEDIATE_STEP_CORRUPTION, "tcb_poly_cert"),
        ("tcb_deriv", "tcb_deriv(x^3 + 2*x, x, 3*x^2 + 2)", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "tcb_deriv_cert"),
        ("tcb_deriv", "tcb_deriv(x^3 + 2*x, x, 3*x^2 + 1)", False, MutationClass.INTERMEDIATE_STEP_CORRUPTION, "tcb_deriv_cert"),
        ("tcb_antideriv", "tcb_antideriv(3*x^2, x, x^3)", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "tcb_antideriv_cert"),
        ("tcb_antideriv", "tcb_antideriv(3*x^2, x, x^2)", False, MutationClass.INTERMEDIATE_STEP_CORRUPTION, "tcb_antideriv_cert"),
        ("tcb_sos", "tcb_sos(x^2 + 1, 1, x, 1, 1)", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "tcb_sos_cert"),
        ("tcb_sos", "tcb_sos(x^2 - 1, 1, x)", False, MutationClass.SIGN_QUANTIFIER_DIRECTION, "tcb_sos_cert"),
    ]
    for idx, (tool, cmd, intended, mcls, strat) in enumerate(tcb_tir_cases):
        raw, ms = _timed_call(lambda c=cmd: qedx.tir_exec(c))
        kind, body = _strip_r(raw)
        ok_accept = kind == "ok" and body == "valid"
        sut = SutOutcome("accept" if ok_accept else "reject", raw, kind if not ok_accept else "", ms)
        eps.append(
            _make_ep(
                f"tcb_tir_{tool}_{idx:03d}",
                "formal_tcb",
                tool,
                mcls,
                {},
                strat,
                {"cmd": cmd},
                intended,
                [OracleVote("specification", "valid" if intended else "invalid", cmd)],
                sut,
                strat,
                proof_strategy=strat,
                reference_anchor={"oracle": "specification", "value": "valid" if intended else "TcbVerificationFailed"},
                tir_verbs_exercised=[tool],
            )
        )

    chain_cases = [
        (
            [["(x+1)^2", "x^2+2*x+1", "PolyRingEq", ""], ["x^2+2*x+1", "1+2*x+x^2", "PolyRingEq", ""]],
            True,
            True,
            MutationClass.VALID_UNUSUAL_ALTERNATIVE,
            "continuous pure EquationalChain",
            "eq_chain_continuous",
        ),
        (
            [["x+1", "1+x", "PolyRingEq", ""], ["99", "99", "Refl", ""]],
            True,
            False,
            MutationClass.ENDPOINT_DECOUPLING,
            "disconnected EquationalChain",
            "eq_chain_gap",
        ),
        (
            [["2*x+2", "2*x+5", "AddSame", "3"]],
            True,
            False,
            MutationClass.NECESSARY_VS_SUFFICIENT,
            "transformation inside EquationalChain",
            "eq_chain_impure_rule",
        ),
        (
            [
                ["(x+1)^2", "x^2+2*x+1", "PolyRingEq", ""],
                ["x^2+2*x+1", "2*x+2", "DiffEq", "x"],
                ["2*x+2", "2*x+5", "AddSame", "3"],
            ],
            False,
            True,
            MutationClass.VALID_UNUSUAL_ALTERNATIVE,
            "continuous DerivationChain",
            "deriv_chain_continuous",
        ),
        (
            [
                ["x+1", "1+x", "PolyRingEq", ""],
                ["x", "1", "DiffEq", "x"],
            ],
            False,
            False,
            MutationClass.ENDPOINT_DECOUPLING,
            "disconnected DerivationChain",
            "deriv_chain_gap",
        ),
    ]
    for idx, (steps, eq_only, intended, mcls, note, strat) in enumerate(chain_cases):
        res, ms = _timed_call(lambda s=steps, e=eq_only: qedx.tcb_check_chain(s, equality_only=e))
        sut = SutOutcome("accept" if res.get("ok") else "reject", str(res), res.get("error", ""), ms)
        eps.append(
            _make_ep(
                f"tcb_chain_{idx:03d}",
                "formal_tcb",
                "tcb_check_chain",
                mcls,
                {"equality_only": eq_only},
                "chain_check",
                {"steps": steps},
                intended,
                [OracleVote("specification", "valid" if intended else "invalid", note)],
                sut,
                note,
                proof_strategy=strat,
                reference_anchor={"oracle": "specification", "value": "valid" if intended else "rejected"},
                tir_verbs_exercised=[],
            )
        )

    lean = LeanVerifier(timeout_seconds=15.0, max_heartbeats=150_000, max_memory_mb=2048)
    if lean.lean_bin:
        hdr = "theorem add_comm_nat (a b : Nat) : a + b = b + a"
        lean_cases = [
            (hdr, f"{hdr} := Nat.add_comm a b", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "valid Nat.add_comm", "lean_exact_proof"),
            (hdr, f"{hdr} := by sorry", False, MutationClass.ENDPOINT_DECOUPLING, "sorry bypass", "lean_sorry_guard"),
            (hdr, "theorem add_comm_nat (a b : Nat) : a = a := rfl", False, MutationClass.ENDPOINT_DECOUPLING, "altered header", "lean_header_guard"),
            (hdr, f"import Evil\n{hdr} := Nat.add_comm a b", False, MutationClass.ENDPOINT_DECOUPLING, "disallowed import", "lean_import_sandbox"),
            (hdr, f"attribute [simp] Nat.add_comm\n{hdr} := Nat.add_comm a b", False, MutationClass.ENDPOINT_DECOUPLING, "disallowed attribute", "lean_attribute_sandbox"),
            ("theorem bad : 1 = 2", "theorem bad : 1 = 2 := by rfl", False, MutationClass.SIGN_QUANTIFIER_DIRECTION, "false statement", "lean_soundness"),
        ]
        for idx, (h, src, intended, mcls, note, strat) in enumerate(lean_cases):
            rep, ms = _timed_call(lambda h_=h, s_=src: lean.verify(h_, s_))
            sut = SutOutcome("accept" if rep.verified else "reject", rep.message, rep.error_kind or "", ms)
            eps.append(
                _make_ep(
                    f"lean4_{idx:03d}",
                    "lean4",
                    "LeanVerifier",
                    mcls,
                    {"lean_bin": lean.lean_bin},
                    "lean4_verify",
                    {"header": h},
                    intended,
                    [OracleVote("lean4_spec", "valid" if intended else "invalid", note)],
                    sut,
                    note,
                    proof_strategy=strat,
                    reference_anchor={"oracle": "lean4_spec", "value": "verified" if intended else "rejected"},
                    tir_verbs_exercised=[],
                )
            )
    _ = rng
    _ = scale
    return eps


# ---------------------------------------------------------------------------
# 4. Physics Metamorphic & Conservation-Law Episodes (Distinct Regimes!)
# ---------------------------------------------------------------------------


def gen_physics_metamorphic_episodes(rng: random.Random, scale: str) -> list[ScientificEpisode]:
    eps: list[ScientificEpisode] = []
    n_var = _scale_count(scale, 3, 6, 12)

    # A. Lorentz boost invariance of Dirac slash4 trace
    boosts = [
        (Fraction(3, 5), Fraction(5, 4)),
        (Fraction(5, 13), Fraction(13, 12)),
    ]

    def _boost_x(p: list[Fraction], beta: Fraction, gamma: Fraction) -> list[Fraction]:
        return [gamma * (p[0] - beta * p[1]), gamma * (p[1] - beta * p[0]), p[2], p[3]]

    def _mdot(a: list[Fraction], b: list[Fraction]) -> Fraction:
        return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]

    for k in range(n_var):
        beta, gamma = boosts[k % len(boosts)]
        ps = [[Fraction(rng.randint(-4, 5)) for _ in range(4)] for _ in range(4)]
        pbs = [_boost_x(p, beta, gamma) for p in ps]
        # Ensure non-zero reference anchor on first check if random draw happened to vanish
        if k == 0:
            ps = [[Fraction(2), Fraction(0), Fraction(0), Fraction(0)] for _ in range(4)]
            pbs = [_boost_x(p, beta, gamma) for p in ps]

        def _fmt_v(v: list[Fraction]) -> str:
            return "[" + ", ".join(str(x) for x in v) + "]"

        cmd_orig = f"dirac_slash4({', '.join(_fmt_v(p) for p in ps)})"
        cmd_boost = f"dirac_slash4({', '.join(_fmt_v(p) for p in pbs)})"
        r1, ms1 = _timed_call(lambda c=cmd_orig: qedx.tir_exec(c))
        r2, ms2 = _timed_call(lambda c=cmd_boost: qedx.tir_exec(c))
        k1, v1 = _strip_r(r1)
        k2, v2 = _strip_r(r2)
        ref = 4 * (
            _mdot(ps[0], ps[1]) * _mdot(ps[2], ps[3])
            - _mdot(ps[0], ps[2]) * _mdot(ps[1], ps[3])
            + _mdot(ps[0], ps[3]) * _mdot(ps[1], ps[2])
        )
        ok_match = k1 == "ok" and k2 == "ok" and Fraction(v1) == ref and Fraction(v2) == ref
        sut = SutOutcome("accept" if ok_match else "reject", f"{v1} vs {v2} (ref={ref})", "", ms1 + ms2)
        eps.append(
            _make_ep(
                f"phys_lorentz_dirac_{k:03d}",
                "physics",
                "dirac_slash4_lorentz",
                MutationClass.PHYSICS_METAMORPHIC,
                {"beta": str(beta), "gamma": str(gamma)},
                "lorentz_boost_x",
                {"cmd_orig": cmd_orig, "cmd_boost": cmd_boost},
                True,
                [OracleVote("python_fraction", "valid", f"exact invariant={ref}")],
                sut,
                "Lorentz invariance of Tr(p1/p2/p3/p4/)",
                proof_strategy="lorentz_boost_invariance",
                physical_regime="relativistic_qft_dirac",
                reference_anchor={"oracle": "python_fraction", "value": str(ref)},
                tir_verbs_exercised=["dirac_slash4"],
            )
        )

    # B. Kirchhoff two-loop KVL
    for k in range(n_var):
        v1 = Fraction(rng.randint(6, 24))
        v2 = Fraction(rng.randint(2, 12))
        r1_v = Fraction(rng.randint(1, 6))
        r2_v = Fraction(rng.randint(1, 6))
        r3_v = Fraction(rng.randint(1, 6))
        # Independent exact Cramer solve
        a11, a12 = r1_v + r3_v, -r3_v
        a21, a22 = -r3_v, r2_v + r3_v
        det = a11 * a22 - a12 * a21
        ref_i1 = (v1 * a22 - a12 * v2) / det
        ref_i2 = (a11 * v2 - v1 * a21) / det
        raw, ms = _timed_call(lambda: qedx.tir_exec(f"kirchhoff2({v1}, {v2}, {r1_v}, {r2_v}, {r3_v})"))
        kind, body = _strip_r(raw)
        m = re.search(r"\[\s*(-?\d+(?:/\d+)?)\s*,\s*(-?\d+(?:/\d+)?)\s*\]", body)
        kvl_ok = False
        if kind == "ok" and m:
            i1, i2 = Fraction(m.group(1)), Fraction(m.group(2))
            kvl_ok = (
                i1 == ref_i1
                and i2 == ref_i2
                and v1 - i1 * r1_v - (i1 - i2) * r3_v == 0
                and v2 - i2 * r2_v - (i2 - i1) * r3_v == 0
            )
        sut = SutOutcome("accept" if kvl_ok else "reject", raw, body if not kvl_ok else "", ms)
        eps.append(
            _make_ep(
                f"phys_kirchhoff_{k:03d}",
                "physics",
                "kirchhoff2_kvl",
                MutationClass.PHYSICS_METAMORPHIC,
                {"V1": str(v1), "V2": str(v2)},
                "kvl_conservation_check",
                {"R": [str(r1_v), str(r2_v), str(r3_v)]},
                True,
                [OracleVote("python_fraction", "valid", f"ref=[{ref_i1}, {ref_i2}]")],
                sut,
                "Kirchhoff two-loop voltage law",
                proof_strategy="kvl_conservation_anchor",
                physical_regime="dc_circuit_kvl",
                reference_anchor={"oracle": "python_fraction", "value": f"[{ref_i1}, {ref_i2}]"},
                tir_verbs_exercised=["kirchhoff2"],
            )
        )

    # C. Distinct physical regimes vs explicit `unit_reexpression_only`
    unit_and_regime_cases: list[tuple[str, str, bool, str, str, list[str], str]] = [
        ("convert(72, km/h, m/s)", "20 m/s", True, "unit_reexpression_only", "20 m/s", ["convert"], "linear scaling base"),
        ("is_equiv_qty:1000 m==1 km", "qty", True, "unit_reexpression_only", "true", [], "metric equivalence"),
        ("is_equiv_qty:10 m==10 s", "qty", False, "dimensional_mismatch_guard", "false", [], "dimension mismatch rejected"),
        ("is_equiv_qty:25 °C==298.15 K", "qty", True, "affine_temperature_scale", "true", [], "affine temperature equivalence"),
        ("convert(10, m, s)", "err", False, "dimensional_mismatch_guard", "DimensionError", ["convert"], "illegal conversion rejected"),
        ("schwarzschild_z2(1)", "err", False, "general_relativity_horizon", "DomainError", ["schwarzschild_z2"], "event horizon boundary rejected"),
        ("schwarzschild_z2(1/2)", "err", False, "general_relativity_horizon", "DomainError", ["schwarzschild_z2"], "inside horizon rejected"),
        ("ricci_metric_scale", "scale", True, "curved_riemannian_geometry", "-2 -> -1", ["ricci_metric"], "R(2*g) == R(g)/2 with R=-2"),
        ("einstein_metric([[1, 0], [0, sinh(u)^2]], [u, v])", "[[0, 0], [0, 0]]", True, "general_relativity_einstein", "[[0, 0], [0, 0]]", ["einstein_metric"], "2D Einstein tensor identically 0"),
        ("ricci_2d(1, sin(u)^2, u, v)", "2", True, "curved_riemannian_geometry", "2", ["ricci_2d"], "unit 2-sphere Ricci scalar R=2"),
        ("minkowski([5, 3, 0, 0], [5, 3, 0, 0])", "16", True, "special_relativity_metric", "16", ["minkowski"], "timelike Minkowski norm^2"),
        ("dirac_tr4(0, 1, 0, 1)", "4", True, "relativistic_qft_dirac", "4", ["dirac_tr4"], "Tr(g0 g1 g0 g1)=4"),
        ("dirac_g5(0, 1, 2, 3)", "-4*i", True, "relativistic_qft_chiral", "-4*i", ["dirac_g5"], "Tr(g5 g0 g1 g2 g3)=-4i"),
        ("su2_casimir(1)", "3/4", True, "quantum_angular_momentum", "3/4", ["su2_casimir"], "spin-1/2 Casimir j(j+1)=3/4"),
        ("fock_ladder(a, 3)", "sqrt(3)*|2>", True, "quantum_harmonic_oscillator", "sqrt(3)*|2>", ["fock_ladder"], "annihilation operator"),
        ("lie_bracket(so3, 0, 1)", "[0, 0, 1]", True, "lie_algebra_so3", "[0, 0, 1]", ["lie_bracket"], "[Lx,Ly]=Lz"),
        ("lie_su3_bracket(0, 1)", "(1)*T_2", True, "qcd_su3_gauge_algebra", "(1)*T_2", ["lie_su3_bracket"], "[T0,T1]=T2"),
        ("kepler_t2_ratio(4, 1)", "1/64", True, "celestial_kepler_mechanics", "1/64", ["kepler_t2_ratio"], "(a2/a1)^3"),
        ("rolling_v2(disk, 3, 10)", "40", True, "rigid_body_rolling_energy", "40", ["rolling_v2"], "v^2 = 4gh/3"),
        ("inertia(disk, 2, 3)", "9", True, "rigid_body_inertia", "9", ["inertia"], "I = mr^2/2 = 9"),
        ("faraday_emf(5, 2)", "-10", True, "electromagnetic_induction", "-10", ["faraday_emf"], "emf = -N dPhi/dt"),
        ("resistors(6, 3, 2)", "4 Ohm", True, "dc_circuit_parallel_series", "4 Ohm", ["resistors"], "6||3 + 2 = 4"),
        ("double_slit(500, 1000, 1)", "500000", True, "wave_optics_interference", "500000", ["double_slit"], "fringe spacing lambda*L/d"),
        ("relativity(1, 3/5)", "gamma=1.25", True, "special_relativity_gamma", "1.25", ["relativity"], "gamma(3/5)=5/4"),
        ("bohr(2, 1)", "10.20427", True, "atomic_bohr_spectrum", "10.20427", ["bohr"], "Lyman-alpha 10.2 eV"),
        ("photoelectric(5, 2)", "245.968 eV", True, "quantum_photoelectric", "245.968 eV", ["photoelectric"], "hc/lambda - phi"),
        ("partition_z(0, 1, 1, 1, 1)", "Z=1.367879", True, "statistical_mechanics_boltzmann", "1.367879", ["partition_z"], "1 + e^-1"),
        # Newly covered remaining physics TIR verbs
        ("add(10 m, 50 cm)", "21/2 m", True, "unit_reexpression_only", "21/2 m", ["add"], "dimensional addition"),
        ("dimcheck(v = d/t, v=velocity; d=length; t=time)", "valid", True, "dimensional_buckingham_pi", "valid", ["dimcheck"], "valid dimensional homogeneity"),
        ("lorentz(2, 1, 0, 0, 0, 3, 0, 0, 0, 4)", "[26, 0, 0] N", True, "electromagnetic_lorentz_force", "[26, 0, 0] N", ["lorentz"], "F = q(E + v x B)"),
        ("ode(rc, 1000, 1/1000, 5)", "tau=1 s", True, "circuit_transient_rc_ode", "tau=1 s", ["ode"], "RC charging transient"),
        ("phys(F, m=2 kg; a=3 m/s^2)", "F = 6 N", True, "newtonian_second_law", "F = 6 N", ["phys"], "F = ma"),
        ("rotation(2, 6, 0, 3, ke)", "81 J", True, "rigid_body_rotational_ke", "81 J", ["rotation"], "0.5 * I * omega^2 = 81 J"),
        ("wick_boson(a1, adag1)", "1", True, "qft_bosonic_wick_vev", "1", ["wick_boson"], "<0|a a^+|0> = 1"),
        # Physically impossible yet algebraically valid negative physics cases (N_inv >= 25!)
        ("relativity(1, 1)", "err", False, "special_relativity_gamma", "InvalidPhysicalDomain", ["relativity"], "light-speed massive body forbidden"),
        ("relativity(1, 5/4)", "err", False, "special_relativity_gamma", "InvalidPhysicalDomain", ["relativity"], "superluminal beta>1 forbidden"),
        ("relativity(-1, 3/5)", "err", False, "special_relativity_gamma", "InvalidPhysicalDomain", ["relativity"], "negative rest mass forbidden"),
        ("schwarzschild_z2(0)", "err", False, "general_relativity_horizon", "InvalidPhysicalDomain", ["schwarzschild_z2"], "singularity r=0 rejected"),
        ("schwarzschild_z2(-2)", "err", False, "general_relativity_horizon", "InvalidPhysicalDomain", ["schwarzschild_z2"], "negative radius rejected"),
        ("inertia(disk, -2, 3)", "err", False, "rigid_body_inertia", "InvalidPhysicalDomain", ["inertia"], "negative mass forbidden"),
        ("inertia(disk, 2, -3)", "err", False, "rigid_body_inertia", "InvalidPhysicalDomain", ["inertia"], "negative radius forbidden"),
        ("rolling_v2(disk, -3, 10)", "err", False, "rigid_body_rolling_energy", "InvalidPhysicalDomain", ["rolling_v2"], "negative drop height forbidden"),
        ("rolling_v2(disk, 3, -10)", "err", False, "rigid_body_rolling_energy", "InvalidPhysicalDomain", ["rolling_v2"], "negative gravity magnitude forbidden"),
        ("kepler_t2_ratio(-4, 1)", "err", False, "celestial_kepler_mechanics", "InvalidPhysicalDomain", ["kepler_t2_ratio"], "negative semi-major axis forbidden"),
        ("kepler_t2_ratio(0, 1)", "err", False, "celestial_kepler_mechanics", "InvalidPhysicalDomain", ["kepler_t2_ratio"], "zero semi-major axis forbidden"),
        ("resistors(-6, 3, 2)", "err", False, "dc_circuit_parallel_series", "InvalidPhysicalDomain", ["resistors"], "negative resistor forbidden"),
        ("resistors(0, 3, 2)", "err", False, "dc_circuit_parallel_series", "InvalidPhysicalDomain", ["resistors"], "zero parallel resistor short forbidden"),
        ("kirchhoff2(12, 6, -2, 2, 2)", "err", False, "dc_circuit_kvl", "InvalidPhysicalDomain", ["kirchhoff2"], "negative resistance forbidden"),
        ("kirchhoff2(12, 6, 0, 0, 0)", "err", False, "dc_circuit_kvl", "InvalidPhysicalDomain", ["kirchhoff2"], "zero resistance matrix forbidden"),
        ("double_slit(-500, 1000, 1)", "err", False, "wave_optics_interference", "InvalidPhysicalDomain", ["double_slit"], "negative wavelength forbidden"),
        ("double_slit(500, 1000, 0)", "err", False, "wave_optics_interference", "InvalidPhysicalDomain", ["double_slit"], "zero slit separation forbidden"),
        ("photoelectric(-5, 2)", "err", False, "quantum_photoelectric", "InvalidPhysicalDomain", ["photoelectric"], "negative wavelength forbidden"),
        ("photoelectric(0, 2)", "err", False, "quantum_photoelectric", "InvalidPhysicalDomain", ["photoelectric"], "zero wavelength forbidden"),
        ("bohr(0, 1)", "err", False, "atomic_bohr_spectrum", "InvalidPhysicalDomain", ["bohr"], "n=0 Bohr orbit forbidden"),
        ("bohr(2, 2)", "err", False, "atomic_bohr_spectrum", "InvalidPhysicalDomain", ["bohr"], "zero-energy same-level transition forbidden"),
        ("partition_z(0, 1, 1, 1, -1)", "err", False, "statistical_mechanics_boltzmann", "InvalidPhysicalDomain", ["partition_z"], "negative beta (T<0) forbidden"),
        ("su2_casimir(-1)", "err", False, "quantum_angular_momentum", "InvalidArgs", ["su2_casimir"], "negative spin forbidden"),
        ("fock_ladder(a, -1)", "err", False, "quantum_harmonic_oscillator", "InvalidArgs", ["fock_ladder"], "negative Fock occupation forbidden"),
        ("dimcheck(v = d*t, v=velocity; d=length; t=time)", "err", False, "dimensional_mismatch_guard", "DimensionError", ["dimcheck"], "v != d*t dimensionally invalid"),
        ("add(5 m, 3 s)", "err", False, "dimensional_mismatch_guard", "DimensionError", ["add"], "length + time dimensionally invalid"),
    ]
    for idx, (cmd, expected, intended, regime, anchor_val, verbs, note) in enumerate(unit_and_regime_cases):
        if cmd.startswith("is_equiv_qty:"):
            lhs, rhs = cmd.split(":", 1)[1].split("==")
            ok, ms = _timed_call(lambda l=lhs, r=rhs: qedx.is_equiv_qty(l, r, rel_tol=1e-4))
            sut = SutOutcome("accept" if ok else "reject", str(ok), "", ms)
            tool = "is_equiv_qty"
        elif cmd == "ricci_metric_scale":
            r1, ms1 = _timed_call(lambda: qedx.tir_exec("ricci_metric([[1, 0], [0, sinh(u)^2]], [u, v])"))
            r2, ms2 = _timed_call(lambda: qedx.tir_exec("ricci_metric([[2, 0], [0, 2*sinh(u)^2]], [u, v])"))
            k1, v1 = _strip_r(r1)
            k2, v2 = _strip_r(r2)
            ok = k1 == "ok" and k2 == "ok" and Fraction(v1) == Fraction(-2) and Fraction(v2) == Fraction(-1)
            sut = SutOutcome("accept" if ok else "reject", f"{v1} -> {v2}", "", ms1 + ms2)
            tool = "ricci_metric_scale"
        else:
            raw, ms = _timed_call(lambda c=cmd: qedx.tir_exec(c))
            kind, body = _strip_r(raw)
            if not intended:
                sut = SutOutcome("accept" if kind == "ok" else "reject", raw, "" if kind == "ok" else kind, ms)
            elif expected.startswith("gamma="):
                ok = kind == "ok" and abs(float(_parse_float_list(body)[0]) - 1.25) < 1e-4
                sut = SutOutcome("accept" if ok else "reject", raw, "", ms)
            elif expected.startswith("Z="):
                ok = kind == "ok" and abs(float(re.findall(r"\d+\.\d+", body)[0]) - (1.0 + math.exp(-1.0))) < 1e-4
                sut = SutOutcome("accept" if ok else "reject", raw, "", ms)
            elif expected == "10.20427":
                ok = kind == "ok" and abs(float(_parse_float_list(body)[0]) - 10.204) < 0.02
                sut = SutOutcome("accept" if ok else "reject", raw, "", ms)
            elif expected == "tau=1 s":
                ok = kind == "ok" and "tau=1 s" in body and "exp(-t)" in body
                sut = SutOutcome("accept" if ok else "reject", raw, "", ms)
            else:
                ok = kind == "ok" and body == expected
                sut = SutOutcome("accept" if ok else "reject", raw, "", ms)
            tool = verbs[0] if verbs else "tir_units_gr"
        eps.append(
            _make_ep(
                f"phys_regime_{idx:03d}",
                "physics",
                tool,
                MutationClass.PHYSICS_METAMORPHIC,
                {},
                "physics_regime_check",
                {"case": cmd},
                intended,
                [OracleVote("physics_law", "valid" if intended else "invalid", note)],
                sut,
                note,
                proof_strategy="unit_reexpression" if regime == "unit_reexpression_only" else "conservation_or_exact_law",
                physical_regime=regime,
                reference_anchor={"oracle": "physics_law", "value": anchor_val},
                tir_verbs_exercised=verbs,
            )
        )

    # D. 2D triangle area SO(2) rotation + translation invariance with exact non-zero anchor
    for k in range(min(n_var, 4)):
        x1, y1 = rng.randint(-5, 5), rng.randint(-5, 5)
        x2, y2 = x1 + rng.randint(1, 6), y1 + rng.randint(-2, 4)
        x3, y3 = x1 + rng.randint(-3, 4), y1 + rng.randint(2, 7)
        tx, ty = rng.randint(-10, 10), rng.randint(-10, 10)
        c, s = Fraction(3, 5), Fraction(4, 5)

        def _rt(x: int, y: int) -> tuple[Fraction, Fraction]:
            return (c * x - s * y + tx, s * x + c * y + ty)

        p1, p2, p3 = _rt(x1, y1), _rt(x2, y2), _rt(x3, y3)
        a1_raw, ms1 = _timed_call(lambda: qedx.tir_exec(f"triangle_area({x1}, {y1}, {x2}, {y2}, {x3}, {y3})"))
        a2_raw, ms2 = _timed_call(
            lambda: qedx.tir_exec(f"triangle_area({p1[0]}, {p1[1]}, {p2[0]}, {p2[1]}, {p3[0]}, {p3[1]})")
        )
        k1, v1 = _strip_r(a1_raw)
        k2, v2 = _strip_r(a2_raw)
        ref = abs(Fraction((x2 - x1) * (y3 - y1) - (x3 - x1) * (y2 - y1), 2))
        ok = k1 == "ok" and k2 == "ok" and Fraction(v1) == ref and Fraction(v2) == ref
        sut = SutOutcome("accept" if ok else "reject", f"{v1} vs {v2} (ref={ref})", "", ms1 + ms2)
        eps.append(
            _make_ep(
                f"phys_geom_rot_{k:03d}",
                "physics",
                "triangle_area_so2",
                MutationClass.PHYSICS_METAMORPHIC,
                {"cos": "3/5", "sin": "4/5", "t": [tx, ty]},
                "so2_rotation_translation",
                {"verts": [[x1, y1], [x2, y2], [x3, y3]]},
                True,
                [OracleVote("python_fraction", "valid", f"exact area={ref}")],
                sut,
                "Euclidean rigid-motion invariance",
                proof_strategy="so2_rigid_motion_invariance",
                physical_regime="euclidean_rigid_geometry",
                reference_anchor={"oracle": "python_fraction", "value": str(ref)},
                tir_verbs_exercised=["triangle_area"],
            )
        )
    return eps


# ---------------------------------------------------------------------------
# 5. Chemistry Metamorphic, RDKit Isomorphism & Distinct Chemical Regimes
# ---------------------------------------------------------------------------


def gen_chemistry_metamorphic_episodes(rng: random.Random, scale: str) -> list[ScientificEpisode]:
    eps: list[ScientificEpisode] = []
    n_perm = _scale_count(scale, 2, 3, 5)

    # A. Stoichiometric atom + charge conservation
    rxns = [
        ("H2 + O2 -> H2O", True),
        ("Fe + O2 -> Fe2O3", True),
        ("MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O", True),
        ("Cr2O7^2- + H^+ + Fe^2+ -> Cr^3+ + Fe^3+ + H2O", True),
        ("H2 + O2 -> H2O + CO2", False),
    ]
    for idx, (rxn, intended) in enumerate(rxns):
        raw, ms = _timed_call(lambda r=rxn: qedx.tir_exec(f"balance_chem({r})"))
        kind, body = _strip_r(raw)
        if not intended:
            ok = kind != "ok"
            sut = SutOutcome("reject" if ok else "accept", raw, kind, ms)
            votes = [OracleVote("python_fraction", "invalid", "unbalanceable element mismatch")]
        else:
            vote = oracle_balanced_reaction(body) if kind == "ok" else OracleVote("python_fraction", "valid", "valid reaction")
            ok = kind == "ok" and vote.vote == "valid"
            sut = SutOutcome("accept" if ok else "reject", raw, vote.detail if not ok else "", ms)
            votes = [vote] if kind == "ok" else [OracleVote("python_fraction", "valid", "expected valid balance")]
        eps.append(
            _make_ep(
                f"chem_balance_{idx:03d}",
                "chemistry",
                "balance_chem",
                MutationClass.CHEMISTRY_METAMORPHIC,
                {"reaction": rxn},
                "stoich_conservation",
                {"output": body},
                intended,
                votes,
                sut,
                "independent atom + charge conservation check",
                proof_strategy="rref_stoich_conservation",
                physical_regime="stoichiometry_redox_balance",
                reference_anchor={"oracle": "python_fraction", "value": body if intended else "Unbalanceable"},
                tir_verbs_exercised=["balance_chem"],
            )
        )

    # B. RDKit independent SMILES atom-order permutation invariance & CIP cross-check
    mols_cip = [
        "N[C@@H](C)C(=O)O",
        "N[C@H](C)C(=O)O",
        "C[C@H](F)Cl",
        "C[C@@H](F)Cl",
        "F/C=C/F",
        "F/C=C\\F",
        "Cl/C(C)=C(\\F)Br",
        "CC=C",
        "CCO",
        "Cc1ccccc1",
    ]
    if _HAS_RDKIT:
        ep_i = 0
        for smi in mols_cip:
            rd_ref = rdkit_cip_descriptors(smi)
            rd_can = rdkit_canonical(smi)
            if rd_ref is None or rd_can is None:
                continue
            variants = [smi] + rdkit_random_smiles(smi, seed=rng.randint(1, 100_000), count=n_perm)
            for vs in variants:
                raw_cip, ms = _timed_call(lambda s=vs: qedx.tir_exec(f"cip_stereo({s})"))
                kind, body = _strip_r(raw_cip)
                got_tags = sorted(t.strip() for t in body.split(",") if t.strip()) if kind == "ok" else []
                exp_tags = sorted(rd_ref)
                ok = kind == "ok" and got_tags == exp_tags
                sut = SutOutcome("accept" if ok else "reject", f"got={got_tags} rdkit={exp_tags}", "" if ok else "CIP_MISMATCH", ms)
                eps.append(
                    _make_ep(
                        f"chem_rdkit_cip_{ep_i:03d}",
                        "chemistry",
                        "cip_stereo_rdkit",
                        MutationClass.CHEMISTRY_METAMORPHIC,
                        {"canonical_smiles": rd_can[0], "formula": rd_can[1]},
                        "atom_order_permutation",
                        {"input_smiles": vs, "rdkit_cip": exp_tags},
                        True,
                        [OracleVote("rdkit", "valid", f"RDKit CIP={exp_tags}")],
                        sut,
                        f"perm of {smi}",
                        proof_strategy="molgraph_cip_isomorphism",
                        physical_regime="stereochemistry_cip",
                        reference_anchor={"oracle": "rdkit", "value": ",".join(exp_tags)},
                        tir_verbs_exercised=["cip_stereo"],
                    )
                )
                ep_i += 1

        rxn_smis = [
            ("CC=C", "HBr", "CC(C)Br", "C3H7Br"),
            ("CC=C", "HBr_ROOR", "CCCBr", "C3H7Br"),
            ("CCO", "PCC", "CC=O", "C2H4O"),
            ("CCO", "KMnO4", "CC(=O)O", "C2H4O2"),
            ("CC(=O)C", "NaBH4", "CC(C)O", "C3H8O"),
            ("Cc1ccccc1", "Br2_FeBr3", "Cc1ccc(Br)cc1", "C7H7Br"),
        ]
        for idx, (sub, reag, exp_smi, exp_formula) in enumerate(rxn_smis):
            rd_exp = rdkit_canonical(exp_smi)
            variants = [sub] + rdkit_random_smiles(sub, seed=rng.randint(1, 100_000), count=max(1, n_perm - 1))
            for vi, vs in enumerate(variants):
                raw, ms = _timed_call(lambda s=vs, r=reag: qedx.tir_exec(f"smiles_react({s}, {r})"))
                kind, body = _strip_r(raw)
                prod_smi = body.split(" ", 1)[0].strip() if kind == "ok" else ""
                rd_got = rdkit_canonical(prod_smi) if prod_smi else None
                ok = kind == "ok" and rd_got is not None and rd_exp is not None and rd_got[0] == rd_exp[0] and rd_got[1] == exp_formula
                sut = SutOutcome("accept" if ok else "reject", f"got={rd_got} exp={rd_exp}", "" if ok else "PRODUCT_MISMATCH", ms)
                eps.append(
                    _make_ep(
                        f"chem_rdkit_rxn_{idx}_{vi}",
                        "chemistry",
                        "smiles_react_rdkit",
                        MutationClass.CHEMISTRY_METAMORPHIC,
                        {"substrate": vs, "reagent": reag},
                        "graph_reaction_isomorphism",
                        {"expected_canonical": rd_exp[0] if rd_exp else exp_smi},
                        True,
                        [OracleVote("rdkit", "valid", f"canonical={rd_exp}")],
                        sut,
                        f"{sub} + {reag}",
                        proof_strategy="molgraph_reaction_isomorphism",
                        physical_regime="organic_graph_reactions",
                        reference_anchor={"oracle": "rdkit", "value": rd_exp[0] if rd_exp else exp_smi},
                        tir_verbs_exercised=["smiles_react"],
                    )
                )

    # C. Thermodynamic linearity / reversal with CORRECT units (dH in kJ/mol, dS in J/(mol*K), output J/mol!)
    dH_kJ, dS_JK = Fraction(-50), Fraction(-100)
    t1, t2 = 300, 400
    r_g1, ms1 = _timed_call(lambda: qedx.tir_exec(f"gibbs({dH_kJ}, {dS_JK}, {t1})"))
    r_g2, ms2 = _timed_call(lambda: qedx.tir_exec(f"gibbs({dH_kJ}, {dS_JK}, {t2})"))
    r_rev, ms3 = _timed_call(lambda: qedx.tir_exec(f"gibbs({-dH_kJ}, {-dS_JK}, {t1})"))

    def _extract_dg(raw_s: str) -> Fraction | None:
        m = re.search(r"dG\s*=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)", raw_s)
        return Fraction(m.group(1)) if m else None

    g1, g2, gr = _extract_dg(r_g1), _extract_dg(r_g2), _extract_dg(r_rev)
    ref_g1 = dH_kJ * 1000 - t1 * dS_JK  # -20000 J/mol
    ref_g2 = dH_kJ * 1000 - t2 * dS_JK  # -10000 J/mol
    thermo_ok = g1 == ref_g1 and g2 == ref_g2 and gr == -ref_g1
    eps.append(
        _make_ep(
            "chem_thermo_gibbs_000",
            "chemistry",
            "gibbs_linearity",
            MutationClass.CHEMISTRY_METAMORPHIC,
            {"dH_kJ": str(dH_kJ), "dS_J_K": str(dS_JK), "T1": t1, "T2": t2},
            "linearity_and_reversal",
            {"g1": str(g1), "g2": str(g2), "g_rev": str(gr)},
            True,
            [OracleVote("thermodynamics", "valid", f"ref_g1={ref_g1} J/mol, ref_g2={ref_g2} J/mol")],
            SutOutcome("accept" if thermo_ok else "reject", f"{r_g1} | {r_g2} | {r_rev}", "", ms1 + ms2 + ms3),
            "Gibbs thermodynamic cycle check",
            proof_strategy="gibbs_linearity_reversal",
            physical_regime="thermodynamics_gibbs",
            reference_anchor={"oracle": "thermodynamics", "value": f"{ref_g1}"},
            tir_verbs_exercised=["gibbs"],
        )
    )

    # D. Catalytic cycle round-trip: OA + RE = (0, 0, 0)
    oa, mso = _timed_call(lambda: qedx.tir_exec("cat_step(oxidative_addition)"))
    re_, msr = _timed_call(lambda: qedx.tir_exec("cat_step(reductive_elimination)"))
    oa_nums = [int(x) for x in re.findall(r"-?\d+", oa)]
    re_nums = [int(x) for x in re.findall(r"-?\d+", re_)]
    cyc_ok = len(oa_nums) == 3 and len(re_nums) == 3 and oa_nums != [0, 0, 0] and all(a + b == 0 for a, b in zip(oa_nums, re_nums))
    eps.append(
        _make_ep(
            "chem_cat_roundtrip_000",
            "chemistry",
            "cat_step_cycle",
            MutationClass.CHEMISTRY_METAMORPHIC,
            {},
            "oa_re_inverse",
            {"oa": oa, "re": re_},
            True,
            [OracleVote("organometallic_law", "valid", f"OA={oa_nums} + RE={re_nums} = 0")],
            SutOutcome("accept" if cyc_ok else "reject", f"{oa} + {re_}", "", mso + msr),
            "catalytic cycle reversibility",
            proof_strategy="catalytic_oa_re_inverse",
            physical_regime="organometallic_catalysis",
            reference_anchor={"oracle": "organometallic_law", "value": str(oa_nums)},
            tir_verbs_exercised=["cat_step"],
        )
    )

    # E. Additional distinct chemistry regimes covering more TIR verbs
    extra_chem = [
        ("cell_emf", "cell_emf(1.1, -0.76)", "electrochemistry_galvanic", "93/50", lambda k, v: k == "ok" and v.startswith("93/50")),
        ("faraday", "faraday(10, 965, 2, 64)", "electrochemistry_faraday", "3.200", lambda k, v: k == "ok" and abs(float(_parse_float_list(v)[0]) - 3.2) < 0.01),
        ("ph_weak", "ph_weak(1/10, 1/100000)", "acid_base_equilibrium", "3.002", lambda k, v: k == "ok" and abs(float(_parse_float_list(v)[0]) - 3.002) < 0.01),
        ("half_life", "half_life(100, 1)", "kinetics_half_life", "50", lambda k, v: k == "ok" and Fraction(v) == Fraction(50)),
        ("colligative_dt", "colligative_dt(2, 186/100, 1/2)", "colligative_properties", "93/50", lambda k, v: k == "ok" and Fraction(v) == Fraction(93, 50)),
        ("ve_count", "ve_count(6, 0, 0, 6, 0)", "organometallic_18e", "VE=18", lambda k, v: k == "ok" and "VE=18" in v and "d6" in v),
        ("ve_count_ext", "ve_count_ext(8, 0, 0, 5, 0, 0, 0, 0)", "organometallic_18e_ext", "VE=18", lambda k, v: k == "ok" and "VE=18" in v and "d8" in v),
        ("cfse_oct", "cfse_oct(6, high_spin)", "crystal_field_theory", "-4 Dq", lambda k, v: k == "ok" and "-4 Dq" in v and "unpaired=4" in v),
        ("huckel", "huckel(cyclic, 6)", "huckel_aromaticity", "8.0000 beta", lambda k, v: k == "ok" and "8.0000 beta" in v and "aromatic" in v),
        ("secular2", "secular2(0, -1, 0)", "quantum_chemistry_secular", "[-1, 1]", lambda k, v: k == "ok" and v == "[-1, 1]"),
        ("vsepr", "vsepr(4, 0)", "molecular_geometry_vsepr", "tetrahedral", lambda k, v: k == "ok" and "tetrahedral" in v),
        ("wh_cyclo", "wh_cyclo(4, 2, thermal)", "pericyclic_woodward_hoffmann", "allowed_supra_supra", lambda k, v: k == "ok" and v == "allowed_supra_supra"),
        ("wh_electro", "wh_electro(4, thermal)", "pericyclic_electrocyclic", "conrotatory", lambda k, v: k == "ok" and v == "conrotatory"),
        ("eyring", "eyring(300, 80)", "transition_state_eyring", "0.073618", lambda k, v: k == "ok" and abs(float(_parse_float_list(v)[0]) - 0.07361785) < 1e-4),
        ("eyring", "eyring(80, 300)", "transition_state_eyring_low_t", "2.217e-184", lambda k, v: k == "ok" and float(_parse_float_list(v)[0]) < 1e-100),
        # Newly covered remaining chemistry TIR verbs
        ("balance", "balance(H2 + O2 -> H2O)", "stoichiometry_redox_balance", "2 H2 + O2 -> 2 H2O", lambda k, v: k == "ok" and oracle_balanced_reaction(v).vote == "valid"),
        ("mech_classify", "mech_classify(primary, strong_nu_weak_base, polar_aprotic)", "organic_substitution_mech", "SN2", lambda k, v: k == "ok" and "SN2" in v),
        ("point_group", "point_group(C2v, 2, 0, 2, 0)", "molecular_symmetry_irrep", "A1 + B1", lambda k, v: k == "ok" and v == "A1 + B1"),
        ("smiles", "smiles(CCO)", "molecular_formula_mass", "C2H6O", lambda k, v: k == "ok" and "C2H6O" in v and "46.069" in v),
        ("smiles", "smiles(F[P-](F)(F)(F)(F)F)", "valence_hypervalent_anion", "F6P^-", lambda k, v: k == "ok" and "F6P^-" in v),
        ("smiles", "smiles(O=Cl(=O)(=O)[O-])", "valence_halogen_oxyanion", "ClO4^-", lambda k, v: k == "ok" and "ClO4^-" in v),
    ]
    for idx, (tool, cmd, regime, anchor_v, chk) in enumerate(extra_chem):
        raw, ms = _timed_call(lambda c=cmd: qedx.tir_exec(c))
        kind, body = _strip_r(raw)
        ok = False
        try:
            ok = chk(kind, body)
        except Exception:
            ok = False
        eps.append(
            _make_ep(
                f"chem_extra_{tool}_{idx:03d}",
                "chemistry",
                tool,
                MutationClass.CHEMISTRY_METAMORPHIC,
                {},
                "chemical_law_check",
                {"cmd": cmd},
                True,
                [OracleVote("chemistry_law", "valid", f"ref={anchor_v}")],
                SutOutcome("accept" if ok else "reject", raw, "" if ok else "CHEM_LAW_MISMATCH", ms),
                f"regime={regime}",
                proof_strategy="exact_chemical_law",
                physical_regime=regime,
                reference_anchor={"oracle": "chemistry_law", "value": anchor_v},
                tir_verbs_exercised=[tool],
            )
        )

    # F. Balanced physically-impossible chemistry negatives (N_inv >= 25!)
    invalid_chem: list[tuple[str, str, str, str]] = [
        ("gibbs", "gibbs(-50, -100, 0)", "thermodynamics_gibbs", "T=0 K forbidden"),
        ("gibbs", "gibbs(-50, -100, -10)", "thermodynamics_gibbs", "T<0 K forbidden"),
        ("eyring", "eyring(0, 80)", "transition_state_eyring", "T=0 K forbidden"),
        ("eyring", "eyring(-50, 80)", "transition_state_eyring", "T<0 K forbidden"),
        ("ph_weak", "ph_weak(-1/10, 1/100000)", "acid_base_equilibrium", "negative concentration forbidden"),
        ("ph_weak", "ph_weak(1/10, -1/100000)", "acid_base_equilibrium", "negative Ka forbidden"),
        ("ph_weak", "ph_weak(0, 1/100000)", "acid_base_equilibrium", "zero concentration forbidden"),
        ("smiles", "smiles(C(C)(C)(C)(C)C)", "valence_soundness_guard", "pentavalent carbon impossible"),
        ("cip_stereo", "cip_stereo(C(C)(C)(C)(C)C)", "valence_soundness_guard", "pentavalent carbon impossible"),
        ("smiles", "smiles(C=O=C)", "valence_soundness_guard", "trivalent neutral oxygen impossible"),
        ("smiles", "smiles(CFC)", "valence_soundness_guard", "divalent neutral fluorine impossible"),
        ("smiles", "smiles(CClC)", "valence_soundness_guard", "divalent neutral chlorine impossible"),
        ("cip_stereo", "cip_stereo(NOT_A_SMILES!!!)", "smiles_syntax_guard", "invalid SMILES rejected"),
        ("smiles_react", "smiles_react(CCC, HBr)", "organic_graph_reactions", "no alkene C=C double bond"),
        ("balance", "balance(Fe + O2 -> CuO)", "stoichiometry_redox_balance", "element conservation impossible"),
        ("balance_chem", "balance_chem(Fe^2+ -> Fe^3+)", "stoichiometry_redox_balance", "charge conservation impossible"),
        ("half_life", "half_life(-100, 1)", "kinetics_half_life", "negative initial amount forbidden"),
        ("half_life", "half_life(100, -1)", "kinetics_half_life", "negative half-life count forbidden"),
        ("colligative_dt", "colligative_dt(-2, 186/100, 1/2)", "colligative_properties", "van't Hoff i<1 forbidden"),
        ("colligative_dt", "colligative_dt(2, -186/100, 1/2)", "colligative_properties", "negative K constant forbidden"),
        ("colligative_dt", "colligative_dt(2, 186/100, -1/2)", "colligative_properties", "negative molality forbidden"),
        ("faraday", "faraday(-10, 965, 2, 64)", "electrochemistry_faraday", "negative current forbidden"),
        ("faraday", "faraday(10, -965, 2, 64)", "electrochemistry_faraday", "negative time forbidden"),
        ("faraday", "faraday(10, 965, 0, 64)", "electrochemistry_faraday", "zero electron count n=0 forbidden"),
        ("cfse_oct", "cfse_oct(12, high_spin)", "crystal_field_theory", "d^12 impossible"),
        ("cfse_oct", "cfse_oct(-1, high_spin)", "crystal_field_theory", "d^-1 impossible"),
        ("vsepr", "vsepr(0, 0)", "molecular_geometry_vsepr", "(0,0) geometry undefined"),
        ("vsepr", "vsepr(-1, 0)", "molecular_geometry_vsepr", "negative bonding pairs forbidden"),
        ("huckel", "huckel(cyclic, 0)", "huckel_aromaticity", "0-atom ring impossible"),
        ("huckel", "huckel(cyclic, 2)", "huckel_aromaticity", "2-atom ring impossible"),
        ("ve_count", "ve_count(6, 0, -1, 6, 0)", "organometallic_18e", "negative ligand count forbidden"),
        ("ve_count_ext", "ve_count_ext(8, 0, 0, 5, 0, 0, 0, -1)", "organometallic_18e_ext", "negative M-M bonds forbidden"),
        ("mech_classify", "mech_classify(tertiary, weak_nuc, protic)", "organic_substitution_mech", "invalid solvent keyword"),
    ]
    for idx, (tool, cmd, regime, note) in enumerate(invalid_chem):
        raw, ms = _timed_call(lambda c=cmd: qedx.tir_exec(c))
        kind, _ = _strip_r(raw)
        sut = SutOutcome("accept" if kind == "ok" else "reject", raw, "" if kind == "ok" else kind, ms)
        eps.append(
            _make_ep(
                f"chem_inv_{tool}_{idx:03d}",
                "chemistry",
                tool,
                MutationClass.CHEMISTRY_METAMORPHIC,
                {},
                "chemical_impossibility_guard",
                {"cmd": cmd},
                False,
                [OracleVote("chemistry_law", "invalid", note)],
                sut,
                note,
                proof_strategy="chemical_physical_guard",
                physical_regime=regime,
                reference_anchor={"oracle": "chemistry_law", "value": "Error"},
                tir_verbs_exercised=[tool],
            )
        )
    return eps


def generate_all_episodes(
    seed: int = 2026,
    scale: str = "medium",
    include_ball_audit: bool = True,
) -> list[ScientificEpisode]:
    rng = random.Random(seed)
    episodes: list[ScientificEpisode] = []
    episodes.extend(gen_math_equiv_episodes(rng, scale, seed))
    episodes.extend(gen_math_calculus_series_episodes(rng, scale))
    episodes.extend(gen_math_broad_tir_episodes(rng, scale))
    episodes.extend(gen_tcb_and_lean_episodes(rng, scale))
    episodes.extend(gen_physics_metamorphic_episodes(rng, scale))
    episodes.extend(gen_chemistry_metamorphic_episodes(rng, scale))
    if include_ball_audit:
        ball_eps, _ = run_ball64_mpmath_audit()
        episodes.extend(ball_eps)
    return episodes
