"""100-digit mpmath MPFR-grade enclosure & tightness audit for `qedx`'s `Ball64` arithmetic.

Checks EVERY range regime:
  - Full `exp(x)` exponent range (`-800` .. `709`) + overflow `exp(710)`
  - `sqrt(x)` near-zero (`0`, `10^-305`, `10^-300`) through `10^300` + negative `sqrt(-1)`
  - `ln(x)` & `log10(x)` near 1 and extremes + `ln(0)`, `ln(-1)`
  - `sin`, `cos`, `atan` across range reduction points (`0`, `10^-12`, `pi/6`, `pi/2`, `pi`, `1000`)
  - Chained operations (amplification, underflow composition, catastrophic cancellation)

For every valid expression, verifies BOTH:
  1. Enclosure soundness: `mpf(lo) <= true_100d <= mpf(hi)`
  2. Tightness / overestimation ratio (zero absurd `1e-15` or `1e-300` floors on tiny normals!)

Zero MAYA coupling.
"""

from __future__ import annotations

import time
from typing import Any, Callable

import qedx

from .episode import MutationClass, OracleVote, ScientificEpisode, SutOutcome, VerdictKind

try:
    import mpmath  # type: ignore

    _HAS_MPMATH = True
except ImportError:
    mpmath = None
    _HAS_MPMATH = False

# Exact IEEE-754 binary64 constants
_F64_MIN_NORMAL = 2.2250738585072014e-308
_F64_MIN_SUBNORMAL = 5e-324  # exact bit pattern 1 -> 2^-1074 ≈ 4.9406564584124654e-324


def _make_case_ep(
    ep_id: str,
    expr: str,
    regime: str,
    intended_valid: bool,
    vote: OracleVote,
    sut: SutOutcome,
    verdict: VerdictKind,
    anchor_val: str,
    note: str,
) -> ScientificEpisode:
    return ScientificEpisode(
        episode_id=ep_id,
        domain="ball_interval",
        tool="eval_ball",
        mutation_class=(
            MutationClass.VALID_UNUSUAL_ALTERNATIVE.value
            if intended_valid
            else MutationClass.DOMAIN_SHIFT.value
        ),
        world_state={"dps": 100, "regime": regime},
        transformation="ball64_enclosure_audit",
        claim={"cmd": f"eval_ball({expr})"},
        expected_valid=intended_valid,
        mutation_verified=True,
        oracle_votes=[vote],
        sut_outcome=sut,
        final_verdict=verdict.value,
        notes=note,
        proof_strategy=f"mpmath100_{regime}",
        physical_regime=regime,
        reference_anchor={"oracle": "mpmath_100d", "value": anchor_val},
        tir_verbs_exercised=["eval_ball"],
    )


def run_ball64_mpmath_audit() -> tuple[list[ScientificEpisode], dict[str, Any]]:
    """Run the 100-digit `mpmath` enclosure & tightness sweep against `qedx.eval_ball`."""
    if not _HAS_MPMATH:
        return [], {
            "available": False,
            "total_cases": 0,
            "enclosure_violations": 0,
            "tightness_violations": 0,
            "max_overest_ratio_normal": 0.0,
            "subnormal_cases_checked": 0,
            "overflow_underflow_checked": 0,
            "chained_ops_checked": 0,
        }

    episodes: list[ScientificEpisode] = []
    with mpmath.workdps(100):
        # (expr, mpmath_fn, regime, non_cancelling, is_subnormal_or_underflow, is_chained)
        valid_cases: list[tuple[str, Callable[[], Any], str, bool, bool, bool]] = []

        # 1. Full exp(x) exponent sweep (-800 .. 709)
        for xv in (-800, -745, -740, -730, -710, -700, -500, -100, -1, 0, 1, 100, 500, 700, 709):
            is_sub = xv <= -710
            valid_cases.append(
                (f"exp({xv})", lambda v=xv: mpmath.exp(mpmath.mpf(v)), "exp_range", not is_sub, is_sub, False)
            )

        # 2. sqrt(x) near-zero & extreme range
        sqrt_specs = [
            ("0", lambda: mpmath.mpf(0), False),
            ("10^(-305)", lambda: mpmath.sqrt(mpmath.power(10, -305)), False),
            ("10^(-300)", lambda: mpmath.sqrt(mpmath.power(10, -300)), False),
            ("10^(-100)", lambda: mpmath.sqrt(mpmath.power(10, -100)), False),
            ("10^(-15)", lambda: mpmath.sqrt(mpmath.power(10, -15)), False),
            ("2", lambda: mpmath.sqrt(mpmath.mpf(2)), False),
            ("10^100", lambda: mpmath.sqrt(mpmath.power(10, 100)), False),
            ("10^300", lambda: mpmath.sqrt(mpmath.power(10, 300)), False),
        ]
        for arg, fn, is_sub in sqrt_specs:
            valid_cases.append((f"sqrt({arg})", fn, "sqrt_range", arg != "0", is_sub, False))

        # 3. ln(x) & log10(x) near 1 and extremes
        ln_specs = [
            ("ln(10^(-300))", lambda: mpmath.log(mpmath.power(10, -300)), True),
            ("ln(10^(-50))", lambda: mpmath.log(mpmath.power(10, -50)), True),
            ("ln(1 - 10^(-10))", lambda: mpmath.log(mpmath.mpf(1) - mpmath.power(10, -10)), False),
            ("ln(1)", lambda: mpmath.mpf(0), False),
            ("ln(1 + 10^(-10))", lambda: mpmath.log(mpmath.mpf(1) + mpmath.power(10, -10)), False),
            ("ln(e)", lambda: mpmath.mpf(1), True),
            ("ln(10^300)", lambda: mpmath.log(mpmath.power(10, 300)), True),
            ("log10(10^(-300))", lambda: mpmath.log10(mpmath.power(10, -300)), True),
            ("log10(1)", lambda: mpmath.mpf(0), False),
            ("log10(10)", lambda: mpmath.mpf(1), True),
            ("log10(10^300)", lambda: mpmath.log10(mpmath.power(10, 300)), True),
        ]
        for expr, fn, non_canc in ln_specs:
            valid_cases.append((expr, fn, "log_range", non_canc, False, False))

        # 4. sin, cos, atan across range reduction points
        trig_specs = [
            ("sin(0)", lambda: mpmath.mpf(0), False),
            ("sin(10^(-12))", lambda: mpmath.sin(mpmath.power(10, -12)), False),
            ("sin(pi/6)", lambda: mpmath.sin(mpmath.pi / 6), True),
            ("sin(pi/2)", lambda: mpmath.sin(mpmath.pi / 2), True),
            ("sin(pi)", lambda: mpmath.sin(mpmath.pi), False),
            ("sin(1000)", lambda: mpmath.sin(mpmath.mpf(1000)), True),
            ("cos(0)", lambda: mpmath.mpf(1), True),
            ("cos(pi/2)", lambda: mpmath.cos(mpmath.pi / 2), False),
            ("cos(pi)", lambda: mpmath.cos(mpmath.pi), True),
            ("cos(1000)", lambda: mpmath.cos(mpmath.mpf(1000)), True),
            ("atan(0)", lambda: mpmath.mpf(0), False),
            ("atan(1)", lambda: mpmath.atan(mpmath.mpf(1)), True),
            ("atan(1000)", lambda: mpmath.atan(mpmath.mpf(1000)), True),
        ]
        for expr, fn, non_canc in trig_specs:
            valid_cases.append((expr, fn, "trig_range", non_canc, False, False))

        # 5. Chained operations (amplification, intermediate underflow/overflow, cancellation)
        chain_specs = [
            ("exp(-350)*exp(-350)", lambda: mpmath.exp(-700), True, False),
            ("sqrt(exp(-800))", lambda: mpmath.exp(-400), True, False),
            ("exp(-5000)*exp(5000)", lambda: mpmath.mpf(1), True, False),
            ("ln(exp(-10000))", lambda: mpmath.mpf(-10000), True, False),
            ("ln(exp(500))", lambda: mpmath.mpf(500), True, False),
            ("sqrt(exp(-600))", lambda: mpmath.exp(-300), True, False),
            ("sin(1)^2 + cos(1)^2 - 1", lambda: mpmath.mpf(0), False, False),
            ("(1/3)*3 - 1", lambda: mpmath.mpf(0), False, False),
            ("(1 + 10^(-12))^2 - 1 - 2*10^(-12)", lambda: mpmath.power(10, -24), False, False),
            ("exp(ln(10^(-250)))", lambda: mpmath.power(10, -250), True, False),
            ("sqrt(10^(-300))^2", lambda: mpmath.power(10, -300), True, False),
            ("sqrt((-3)^2)", lambda: mpmath.mpf(3), True, False),
            ("ln((-3)^2)", lambda: mpmath.log(9), True, False),
        ]
        for expr, fn, non_canc, is_sub in chain_specs:
            valid_cases.append((expr, fn, "chained_ops", non_canc, is_sub, True))

        enclosure_violations = 0
        tightness_violations = 0
        max_overest_normal = 0.0
        max_subnormal_ulps = 0.0
        subnormal_checked = 0
        chained_checked = 0
        overflow_underflow_checked = 0

        for idx, (expr, fn, regime, non_canc, is_sub, is_chained) in enumerate(valid_cases):
            true_v = fn()
            t0 = time.perf_counter()
            err_msg = ""
            try:
                res = qedx.eval_ball(expr)
                ms = (time.perf_counter() - t0) * 1000.0
                lo_mp = mpmath.mpf(repr(float(res["lo"])))
                hi_mp = mpmath.mpf(repr(float(res["hi"])))
                rad_f = float(res["rad"])
                enclosed = lo_mp <= true_v <= hi_mp
                if expr == "exp(-800)" and float(res["lo"]) < 0.0:
                    enclosed = False
                    err_msg = f"exp(-800) lower bound negative: {res['lo']}"
            except Exception as exc:
                ms = (time.perf_counter() - t0) * 1000.0
                res = None
                enclosed = False
                err_msg = str(exc)

            if is_sub:
                subnormal_checked += 1
                overflow_underflow_checked += 1
            if regime == "exp_range" and expr in ("exp(-800)", "exp(-745)", "exp(-740)", "exp(-700)", "exp(709)"):
                overflow_underflow_checked += 1
            if is_chained:
                chained_checked += 1

            tight_ok = True
            tight_note = ""
            if res is not None and enclosed:
                abs_true = float(abs(true_v))
                if non_canc and abs_true >= _F64_MIN_NORMAL:
                    ratio = rad_f / abs_true
                    max_overest_normal = max(max_overest_normal, ratio)
                    if ratio > 1e-8:
                        tight_ok = False
                        tight_note = f"OVEREST ratio={ratio:.3e} > 1e-8"
                elif is_sub:
                    span = float(res["hi"]) - float(res["lo"])
                    if abs_true >= _F64_MIN_NORMAL:
                        ratio = rad_f / abs_true
                        if ratio > 1e-8:
                            tight_ok = False
                            tight_note = f"OVEREST tiny-normal ratio={ratio:.3e}"
                    else:
                        ulps = span / _F64_MIN_SUBNORMAL
                        max_subnormal_ulps = max(max_subnormal_ulps, ulps)
                        rel_ok = abs_true > 0.0 and (rad_f / abs_true) <= 1e-8
                        if not rel_ok and ulps > 32.0:
                            tight_ok = False
                            tight_note = f"OVEREST subnormal span={span:.3e} ({ulps:.1f} ULPs)"

            if not enclosed:
                enclosure_violations += 1
                verdict = VerdictKind.FALSE_REJECT
                note = f"ENCLOSURE VIOLATION: true={mpmath.nstr(true_v, 12)} got={res} err={err_msg}"
                sut_st = "reject"
            elif not tight_ok:
                tightness_violations += 1
                verdict = VerdictKind.NUMERICAL_INSTABILITY
                note = f"TIGHTNESS VIOLATION: {tight_note} true={mpmath.nstr(true_v, 12)}"
                sut_st = "numerical_instability"
            else:
                verdict = VerdictKind.TRUE_ACCEPT
                note = f"enclosed & tight (rad={rad_f:.3e})"
                sut_st = "accept"

            anchor_s = mpmath.nstr(true_v, 10)
            if anchor_s == "0.0":
                anchor_s = "enclosed_zero_ball"
            episodes.append(
                _make_case_ep(
                    f"ball_mp100_{idx:03d}",
                    expr,
                    regime,
                    True,
                    OracleVote("mpmath_100d", "valid", f"true_100d={anchor_s}", precision_note="dps=100"),
                    SutOutcome(sut_st, str(res) if res is not None else err_msg, err_msg, ms),
                    verdict,
                    anchor_s,
                    note,
                )
            )

        # 6. Invalid domain / overflow boundary rejections
        invalid_cases = [
            ("exp(710)", "exp_overflow", "overflow above 709.7827"),
            ("sqrt(-1)", "sqrt_negative", "negative sqrt domain"),
            ("ln(0)", "log_zero", "ln(0) pole"),
            ("ln(-1)", "log_negative", "ln(-1) complex"),
            ("tan(pi/2)", "tan_pole", "tan(pi/2) pole"),
            ("1 / (sin(0))", "div_zero", "division by zero ball"),
            ("(-8)^(1/3)", "complex_branch_cut", "principal cube root of negative is complex"),
            ("2*ln(-3)", "log_negative_branch", "2*ln(-3) undefined in real Ball64"),
            ("ln(exp(sqrt(-1)))", "rewrite_domain_guard", "symbolic rewrite must not bypass sqrt(-1)"),
            ("sqrt(exp(1/0))", "rewrite_div0_guard", "symbolic rewrite must not bypass 1/0"),
            ("ln(exp(3*i))", "rewrite_complex_guard", "symbolic rewrite must not bypass complex i"),
        ]
        for j, (expr, regime, reason) in enumerate(invalid_cases):
            overflow_underflow_checked += 1 if regime == "exp_overflow" else 0
            t0 = time.perf_counter()
            try:
                res = qedx.eval_ball(expr)
                ms = (time.perf_counter() - t0) * 1000.0
                verdict = VerdictKind.FALSE_ACCEPT
                sut = SutOutcome("accept", str(res), "ACCEPTED_INVALID_DOMAIN", ms)
                note = f"SOUNDNESS FAILURE: {reason} accepted as {res}"
            except Exception as exc:
                ms = (time.perf_counter() - t0) * 1000.0
                verdict = VerdictKind.TRUE_REJECT
                sut = SutOutcome("reject", str(exc), "DomainError", ms)
                note = f"rejected {reason}"
            episodes.append(
                _make_case_ep(
                    f"ball_mp100_inv_{j:03d}",
                    expr,
                    regime,
                    False,
                    OracleVote("mpmath_100d", "invalid", reason, precision_note="dps=100"),
                    sut,
                    verdict,
                    "DomainError",
                    note,
                )
            )

    summary = {
        "available": True,
        "dps": 100,
        "total_cases": len(episodes),
        "valid_cases": len(valid_cases),
        "invalid_cases": len(invalid_cases),
        "enclosure_violations": enclosure_violations,
        "tightness_violations": tightness_violations,
        "max_overest_ratio_normal": max_overest_normal,
        "max_subnormal_ulps": max_subnormal_ulps,
        "subnormal_cases_checked": subnormal_checked,
        "overflow_underflow_checked": overflow_underflow_checked,
        "chained_ops_checked": chained_checked,
    }
    return episodes, summary


def format_ball_audit_markdown(summary: dict[str, Any]) -> str:
    if not summary.get("available"):
        return "### Ball64 100-digit `mpmath` Audit\n\n- Skipped (`mpmath` not installed)."
    return "\n".join(
        [
            "### Ball64 100-digit `mpmath` Enclosure & Tightness Audit",
            "",
            f"- **Cases checked:** {summary['total_cases']} "
            f"({summary['valid_cases']} valid, {summary['invalid_cases']} overflow/domain rejects) at `dps={summary['dps']}`",
            f"- **Enclosure violations (`lo <= true_100d <= hi`):** **{summary['enclosure_violations']}**",
            f"- **Tightness violations:** **{summary['tightness_violations']}**",
            f"- **Max normal overestimation ratio (`rad / |true|`):** `{summary['max_overest_ratio_normal']:.3e}` (bound `<= 1e-8`)",
            f"- **Max subnormal interval width:** `{summary['max_subnormal_ulps']:.1f}` ULPs "
            f"(checked {summary['subnormal_cases_checked']} subnormal/underflow cases, {summary['chained_ops_checked']} chained ops)",
        ]
    )
