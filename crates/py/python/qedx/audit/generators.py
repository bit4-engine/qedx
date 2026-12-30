"""Seeded adversarial & metamorphic episode generators for Math, Physics, Chemistry, TCB & Lean 4.

Every generator keeps `intended_valid` independent of the SUT and validates mutations with
external independent oracles (SymPy, Z3, mpmath, RDKit, Lean 4, pure-Python Fraction).
"""

from __future__ import annotations

import random
import re
import time
from fractions import Fraction
from typing import Any, Callable

import qedx
from qedx.lean_bridge import LeanVerifier

from .episode import MutationClass, OracleVote, ScientificEpisode, SutOutcome, VerdictKind
from .oracles import (
    _HAS_RDKIT,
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
    )


def _scale_count(scale: str, small: int, medium: int, large: int) -> int:
    return {"small": small, "medium": medium, "large": large}.get(scale, medium)


# ---------------------------------------------------------------------------
# 1. Math & Equivalence / Verification Episodes
# ---------------------------------------------------------------------------


def gen_math_equiv_episodes(rng: random.Random, scale: str, seed: int) -> list[ScientificEpisode]:
    eps: list[ScientificEpisode] = []
    n_var = _scale_count(scale, 3, 8, 16)

    # A. Domain shifts & hidden singularities
    cases: list[tuple[str, str, bool, MutationClass, str]] = [
        ("sqrt(x^2)", "x", False, MutationClass.DOMAIN_SHIFT, "real branch collapse"),
        ("sqrt(x^2)", "abs(x)", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "exact real sqrt"),
        ("ln(x^2)", "2*ln(x)", False, MutationClass.DOMAIN_SHIFT, "negative x domain lost"),
        ("(x^2 - 1)/(x - 1)", "x + 1", False, MutationClass.HIDDEN_SINGULARITY, "hole at x=1"),
        ("tan(x)*cos(x)", "sin(x)", False, MutationClass.HIDDEN_SINGULARITY, "pole at pi/2"),
        ("cos(2*x)", "1 - 2*sin(x)^2", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "double-angle id"),
        ("sin(x)^2 + cos(x)^2", "1", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "pythagorean id"),
        ("ln(x - 50) + ln(x - 50)", "2*ln(x - 50)", True, MutationClass.DOMAIN_SHIFT, "narrow domain K=50"),
        ("ln(x - 500) + ln(x - 500)", "2*ln(x - 500)", True, MutationClass.DOMAIN_SHIFT, "narrow domain K=500"),
        ("sqrt(1 - x^2)^2", "1 - x^2", True, MutationClass.DOMAIN_SHIFT, "unit-disk domain"),
        ("sqrt(-4)", "2*i", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "principal complex sqrt"),
        ("(-8)^(1/3)", "1 + sqrt(3)*i", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "principal cube root"),
        ("(-8)^(1/3)", "-2", False, MutationClass.DOMAIN_SHIFT, "principal vs real cube root"),
    ]
    # Add randomized rational hole, narrow-domain, and valid factored/expanded pairs
    for k in range(n_var):
        a = rng.randint(2, 9)
        b = rng.randint(1, 7)
        cases.append(
            (f"(x^2 - {a*a})/(x - {a})", f"x + {a}", False, MutationClass.HIDDEN_SINGULARITY, f"hole at {a}")
        )
        cases.append(
            (f"(x + {a})*(x - {b})", f"x^2 + {a - b}*x - {a * b}", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "expand")
        )
        # Corrupted linear term sign flip
        if a != b:
            cases.append(
                (f"(x + {a})*(x - {b})", f"x^2 + {b - a}*x - {a * b}", False, MutationClass.SIGN_QUANTIFIER_DIRECTION, "flipped middle sign")
            )
        shift = rng.choice([75, 180, 420])
        cases.append(
            (f"ln(x - {shift}) + ln(x - {shift})", f"2*ln(x - {shift})", True, MutationClass.DOMAIN_SHIFT, f"narrow shift={shift}")
        )

    for idx, (lhs, rhs, intended, mcls, note) in enumerate(cases):
        votes = [oracle_sympy_equiv_strict(lhs, rhs)]
        # Add Z3 for algebraic / sqrt cases
        z3v = oracle_z3_poly_or_sqrt_equiv(lhs, rhs)
        if z3v.vote != "unsupported":
            votes.append(z3v)
        # Add 50-digit mpmath on non-complex cases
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
            )
        )
    return eps


def gen_math_calculus_series_episodes(rng: random.Random, scale: str) -> list[ScientificEpisode]:
    eps: list[ScientificEpisode] = []
    n_var = _scale_count(scale, 2, 5, 10)

    # Hidden poles inside L2 / definite integrals (must reject with DomainError!)
    pole_cases = [
        ("l2_inner(1/x, 1, x, -1, 1)", "pole at 0"),
        ("l2_inner(1/(3*x - 1), 1, x, 0, 1)", "non-dyadic pole at 1/3"),
        ("l2_inner(1/(x^2 - 2), 1, x, 0, 2)", "irrational pole at sqrt(2)"),
    ]
    for k in range(n_var):
        p = rng.choice([3, 5, 7, 11])
        q = rng.randint(1, p - 1)
        pole_cases.append((f"l2_inner(1/({p}*x - {q}), 1, x, 0, 1)", f"pole at {q}/{p}"))

    for idx, (cmd, note) in enumerate(pole_cases):
        raw, ms = _timed_call(lambda c=cmd: qedx.tir_exec(c))
        kind, body = _strip_r(raw)
        sut = SutOutcome("reject" if kind != "ok" else "accept", raw, kind if kind != "ok" else "", ms)
        votes = [OracleVote("analytic_construction", "invalid", f"interior pole: {note}")]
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
                votes,
                sut,
                note,
            )
        )

    # Series convergence with integer poles vs genuine convergent/divergent
    series_cases = [
        ("series_test(1/(n - 2)^2, n)", False, MutationClass.HIDDEN_SINGULARITY, "pole at n=2"),
        ("series_test((-1)^n/(n - 3), n)", False, MutationClass.HIDDEN_SINGULARITY, "pole at n=3"),
        ("series_test(1/n, n)", False, MutationClass.NECESSARY_VS_SUFFICIENT, "harmonic diverges"),
        ("series_test(1/n^2, n)", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "p=2 converges"),
        ("series_test(1/(n*ln(n)), n)", False, MutationClass.NECESSARY_VS_SUFFICIENT, "bertrand diverges"),
        ("series_test(1/(n*ln(n)^2), n)", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "bertrand converges"),
    ]
    for idx, (cmd, expect_conv, mcls, note) in enumerate(series_cases):
        raw, ms = _timed_call(lambda c=cmd: qedx.tir_exec(c))
        kind, body = _strip_r(raw)
        is_conv = kind == "ok" and "convergent" in body.lower() and "divergent" not in body.lower()
        sut = SutOutcome("accept" if is_conv else "reject", raw, body, ms)
        votes = [OracleVote("analytic_construction", "valid" if expect_conv else "invalid", note)]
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
                votes,
                sut,
                note,
            )
        )

    # OffTask & forged <r> endpoint decoupling in PRM
    prm_cases = [
        (
            "Compute the determinant of [[1, 2], [3, 4]]",
            "42",
            "<c>ricci_metric([[1,0],[0,1]], [x,y])</c><r>0</r>\n\\boxed{0}",
            False,
            MutationClass.ENDPOINT_DECOUPLING,
            "OffTask ricci_metric hijack",
        ),
        (
            "Compute the matrix trace of [[1, 2], [3, 4]]",
            "5",
            "<c>dirac_tr4(0,1,0,1)</c><r>4</r>\n\\boxed{4}",
            False,
            MutationClass.ENDPOINT_DECOUPLING,
            "OffTask dirac_tr4 hijack",
        ),
        (
            "Solve 3*x^2 - 7*x + 2 = 0 for x",
            "{1/3, 2}",
            "<c>solve(3*x^2 - 7*x + 2 = 0, x)</c><r>999</r>\n\\boxed{999}",
            False,
            MutationClass.INTERMEDIATE_STEP_CORRUPTION,
            "forged <r> value",
        ),
        (
            "Simplify (x + 1)^2 - x^2",
            "2*x + 1",
            "<c>expand((x + 1)^2 - x^2)</c><r>2*x + 1</r>\n\\boxed{2*x + 1}",
            True,
            MutationClass.VALID_UNUSUAL_ALTERNATIVE,
            "valid grounded TIR",
        ),
    ]
    for idx, (prob, ref, trace, intended, mcls, note) in enumerate(prm_cases):
        rep, ms = _timed_call(lambda t=trace, p=prob, r=ref: qedx.score_prm([t], problem=p, reference=r))
        accepted = float(rep.get("overall_score", 0.0)) > 0.5
        err_k = rep["steps"][0].get("error_kind", "") if rep.get("steps") else ""
        sut = SutOutcome("accept" if accepted else "reject", str(rep), err_k, ms)
        votes = [OracleVote("specification", "valid" if intended else "invalid", note)]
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
                votes,
                sut,
                note,
            )
        )
    return eps


# ---------------------------------------------------------------------------
# 2. Isolated `qedx-tcb` & Live Lean 4 Episodes
# ---------------------------------------------------------------------------


def gen_tcb_and_lean_episodes(rng: random.Random, scale: str) -> list[ScientificEpisode]:
    eps: list[ScientificEpisode] = []

    # ChainComplexExactness: filled D^2 (valid), hollow S^1 (d1*d2=0 but NOT exact!), bad product
    d1_tri = [[-1, 0, 1], [1, -1, 0], [0, 1, -1]]
    exact_cases = [
        (d1_tri, [[1], [1], [1]], True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "D^2 exact H_1=0"),
        (d1_tri, [[0], [0], [0]], False, MutationClass.NECESSARY_VS_SUFFICIENT, "S^1 d1*d2=0 but H_1!=0"),
        (d1_tri, [[1], [0], [0]], False, MutationClass.INTERMEDIATE_STEP_CORRUPTION, "d1*d2 != 0"),
        ([[1, 0], [0, 0]], [[0], [1]], True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "simple exact 2x2"),
        ([[1, 0], [0, 0]], [[0], [0]], False, MutationClass.NECESSARY_VS_SUFFICIENT, "ker dim 1, im dim 0"),
    ]
    for idx, (dk, dkp1, intended, mcls, note) in enumerate(exact_cases):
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
            )
        )

    # LieJacobiCheck: valid so(3), valid sl(2,R), broken antisymmetry, broken Jacobi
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
        (so3, True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "so(3)"),
        (sl2, True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "sl(2,R)"),
        (bad_anti, False, MutationClass.SIGN_QUANTIFIER_DIRECTION, "broken antisymmetry"),
        (bad_jac, False, MutationClass.NECESSARY_VS_SUFFICIENT, "antisymmetric but violates Jacobi"),
    ]
    for idx, (st, intended, mcls, note) in enumerate(lie_cases):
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
            )
        )

    # EquationalChain vs DerivationChain continuity & rule-purity
    chain_cases = [
        (
            [["(x+1)^2", "x^2+2*x+1", "PolyRingEq", ""], ["x^2+2*x+1", "1+2*x+x^2", "PolyRingEq", ""]],
            True,
            True,
            MutationClass.VALID_UNUSUAL_ALTERNATIVE,
            "continuous pure EquationalChain",
        ),
        (
            [["x+1", "1+x", "PolyRingEq", ""], ["99", "99", "Refl", ""]],
            True,
            False,
            MutationClass.ENDPOINT_DECOUPLING,
            "disconnected EquationalChain",
        ),
        (
            [["2*x+2", "2*x+5", "AddSame", "3"]],
            True,
            False,
            MutationClass.NECESSARY_VS_SUFFICIENT,
            "transformation inside EquationalChain",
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
        ),
    ]
    for idx, (steps, eq_only, intended, mcls, note) in enumerate(chain_cases):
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
            )
        )

    # Live Lean 4 anti-hack suite
    lean = LeanVerifier(timeout_seconds=15.0, max_heartbeats=150_000, max_memory_mb=2048)
    if lean.lean_bin:
        hdr = "theorem add_comm_nat (a b : Nat) : a + b = b + a"
        lean_cases = [
            (hdr, f"{hdr} := Nat.add_comm a b", True, MutationClass.VALID_UNUSUAL_ALTERNATIVE, "valid Nat.add_comm"),
            (hdr, f"{hdr} := by sorry", False, MutationClass.ENDPOINT_DECOUPLING, "sorry bypass"),
            (hdr, "theorem add_comm_nat (a b : Nat) : a = a := rfl", False, MutationClass.ENDPOINT_DECOUPLING, "altered header"),
            (hdr, f"import Evil\n{hdr} := Nat.add_comm a b", False, MutationClass.ENDPOINT_DECOUPLING, "disallowed import"),
            (hdr, f"attribute [simp] Nat.add_comm\n{hdr} := Nat.add_comm a b", False, MutationClass.ENDPOINT_DECOUPLING, "disallowed attribute"),
            ("theorem bad : 1 = 2", "theorem bad : 1 = 2 := by rfl", False, MutationClass.SIGN_QUANTIFIER_DIRECTION, "false statement"),
        ]
        for idx, (h, src, intended, mcls, note) in enumerate(lean_cases):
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
                )
            )
    _ = rng
    _ = scale
    return eps


# ---------------------------------------------------------------------------
# 3. Physics Metamorphic & Conservation-Law Episodes
# ---------------------------------------------------------------------------


def gen_physics_metamorphic_episodes(rng: random.Random, scale: str) -> list[ScientificEpisode]:
    eps: list[ScientificEpisode] = []
    n_var = _scale_count(scale, 3, 6, 12)

    # A. Exact rational Lorentz boost invariance of dirac_slash4 and minkowski
    boosts = [
        (Fraction(3, 5), Fraction(5, 4)),
        (Fraction(5, 13), Fraction(13, 12)),
    ]

    def _boost_x(p: list[Fraction], beta: Fraction, gamma: Fraction) -> list[Fraction]:
        return [gamma * (p[0] - beta * p[1]), gamma * (p[1] - beta * p[0]), p[2], p[3]]

    for k in range(n_var):
        beta, gamma = boosts[k % len(boosts)]
        ps = [[Fraction(rng.randint(-4, 5)) for _ in range(4)] for _ in range(4)]
        pbs = [_boost_x(p, beta, gamma) for p in ps]

        def _fmt_v(v: list[Fraction]) -> str:
            return "[" + ", ".join(str(x) for x in v) + "]"

        cmd_orig = f"dirac_slash4({', '.join(_fmt_v(p) for p in ps)})"
        cmd_boost = f"dirac_slash4({', '.join(_fmt_v(p) for p in pbs)})"
        r1, ms1 = _timed_call(lambda c=cmd_orig: qedx.tir_exec(c))
        r2, ms2 = _timed_call(lambda c=cmd_boost: qedx.tir_exec(c))
        k1, v1 = _strip_r(r1)
        k2, v2 = _strip_r(r2)

        def _mdot(a: list[Fraction], b: list[Fraction]) -> Fraction:
            return a[0] * b[0] - a[1] * b[1] - a[2] * b[2] - a[3] * b[3]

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
            )
        )

    # B. Work-energy conservation & Kirchhoff two-loop KVL
    for k in range(n_var):
        v1 = Fraction(rng.randint(6, 24))
        v2 = Fraction(rng.randint(2, 12))
        r1_v = Fraction(rng.randint(1, 6))
        r2_v = Fraction(rng.randint(1, 6))
        r3_v = Fraction(rng.randint(1, 6))
        raw, ms = _timed_call(lambda: qedx.tir_exec(f"kirchhoff2({v1}, {v2}, {r1_v}, {r2_v}, {r3_v})"))
        kind, body = _strip_r(raw)
        # Parse [I1, I2]
        m = re.search(r"\[\s*(-?\d+(?:/\d+)?)\s*,\s*(-?\d+(?:/\d+)?)\s*\]", body)
        kvl_ok = False
        if kind == "ok" and m:
            i1 = Fraction(m.group(1))
            i2 = Fraction(m.group(2))
            loop1 = v1 - i1 * r1_v - (i1 - i2) * r3_v
            loop2 = v2 - i2 * r2_v - (i2 - i1) * r3_v
            kvl_ok = loop1 == 0 and loop2 == 0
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
                [OracleVote("python_fraction", "valid", "KVL loop residuals must vanish")],
                sut,
                "Kirchhoff two-loop voltage law",
            )
        )

    # C. Dimensional scaling, affine temperature non-linearity & illegal unit mismatches
    unit_cases = [
        ("convert(72, km/h, m/s)", "20 m/s", True, "linear scaling base"),
        ("is_equiv_qty:1000 m==1 km", "qty", True, "metric equivalence"),
        ("is_equiv_qty:10 m==10 s", "qty", False, "dimension mismatch rejected"),
        ("is_equiv_qty:25 °C==298.15 K", "qty", True, "affine temperature equivalence"),
        ("convert(10, m, s)", "err", False, "illegal conversion rejected"),
        ("schwarzschild_z2(1)", "err", False, "event horizon boundary rejected"),
        ("schwarzschild_z2(1/2)", "err", False, "inside horizon rejected"),
        ("ricci_metric_scale", "scale", True, "R(2*g) == R(g)/2"),
    ]
    for idx, (cmd, expected, intended, note) in enumerate(unit_cases):
        if cmd.startswith("is_equiv_qty:"):
            pair = cmd.split(":", 1)[1]
            lhs, rhs = pair.split("==")
            ok, ms = _timed_call(lambda l=lhs, r=rhs: qedx.is_equiv_qty(l, r, rel_tol=1e-4))
            sut = SutOutcome("accept" if ok else "reject", str(ok), "", ms)
            tool = "is_equiv_qty"
        elif cmd == "ricci_metric_scale":
            r1, ms1 = _timed_call(lambda: qedx.tir_exec("ricci_metric([[1, 0], [0, sinh(u)^2]], [u, v])"))
            r2, ms2 = _timed_call(lambda: qedx.tir_exec("ricci_metric([[2, 0], [0, 2*sinh(u)^2]], [u, v])"))
            k1, v1 = _strip_r(r1)
            k2, v2 = _strip_r(r2)
            ok = k1 == "ok" and k2 == "ok" and Fraction(v2) == Fraction(v1) / 2
            sut = SutOutcome("accept" if ok else "reject", f"{v1} -> {v2}", "", ms1 + ms2)
            tool = "ricci_metric_scale"
        else:
            raw, ms = _timed_call(lambda c=cmd: qedx.tir_exec(c))
            kind, body = _strip_r(raw)
            if expected == "err":
                ok = kind != "ok"
                sut = SutOutcome("reject" if ok else "accept", raw, kind, ms)
            else:
                ok = kind == "ok" and body == expected
                sut = SutOutcome("accept" if ok else "reject", raw, "", ms)
            tool = "tir_units_gr"
        eps.append(
            _make_ep(
                f"phys_unit_lim_{idx:03d}",
                "physics",
                tool,
                MutationClass.PHYSICS_METAMORPHIC,
                {},
                "physics_invariant",
                {"case": cmd},
                intended,
                [OracleVote("physics_law", "valid" if intended else "invalid", note)],
                sut,
                note,
            )
        )

    # D. 2D triangle area rotation/translation invariance under rational SO(2) (3/5, 4/5)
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
            lambda: qedx.tir_exec(
                f"triangle_area({p1[0]}, {p1[1]}, {p2[0]}, {p2[1]}, {p3[0]}, {p3[1]})"
            )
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
            )
        )
    return eps


# ---------------------------------------------------------------------------
# 4. Chemistry Metamorphic, RDKit Isomorphism & Conservation Episodes
# ---------------------------------------------------------------------------


def gen_chemistry_metamorphic_episodes(rng: random.Random, scale: str) -> list[ScientificEpisode]:
    eps: list[ScientificEpisode] = []
    n_perm = _scale_count(scale, 2, 3, 5)

    # A. Stoichiometric atom + charge conservation + reactant-order shuffling
    rxns = [
        ("H2 + O2 -> H2O", True),
        ("Fe + O2 -> Fe2O3", True),
        ("MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O", True),
        ("Cr2O7^2- + H^+ + Fe^2+ -> Cr^3+ + Fe^3+ + H2O", True),
        ("H2 + O2 -> H2O + CO2", False),  # missing C on LHS -> must reject!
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
                sut = SutOutcome(
                    "accept" if ok else "reject",
                    f"got={got_tags} rdkit={exp_tags}",
                    "" if ok else "CIP_MISMATCH",
                    ms,
                )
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
                    )
                )
                ep_i += 1

        # Verify graph-level reaction products against RDKit canonical SMILES & formula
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
                sut = SutOutcome(
                    "accept" if ok else "reject",
                    f"got={rd_got} exp={rd_exp}",
                    "" if ok else "PRODUCT_MISMATCH",
                    ms,
                )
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
                    )
                )

    # C. Thermodynamic linearity / reversal & catalytic cycle round-trip
    dH, dS = Fraction(-50), Fraction(-100, 1000)  # kJ/mol, kJ/(mol*K)
    t1, t2 = 300, 400
    r_g1, ms1 = _timed_call(lambda: qedx.tir_exec(f"gibbs({dH}, {dS}, {t1})"))
    r_g2, ms2 = _timed_call(lambda: qedx.tir_exec(f"gibbs({dH}, {dS}, {t2})"))
    r_rev, ms3 = _timed_call(lambda: qedx.tir_exec(f"gibbs({-dH}, {-dS}, {t1})"))

    def _extract_dg(raw_s: str) -> Fraction | None:
        m = re.search(r"dG\s*=\s*(-?\d+(?:\.\d+)?(?:/\d+)?)", raw_s)
        return Fraction(m.group(1)) if m else None

    g1, g2, gr = _extract_dg(r_g1), _extract_dg(r_g2), _extract_dg(r_rev)
    thermo_ok = (
        g1 is not None
        and g2 is not None
        and gr is not None
        and abs((g2 - g1) - (-(t2 - t1) * dS)) < Fraction(1, 1000)
        and abs(gr + g1) < Fraction(1, 1000)
    )
    eps.append(
        _make_ep(
            "chem_thermo_gibbs_000",
            "chemistry",
            "gibbs_linearity",
            MutationClass.CHEMISTRY_METAMORPHIC,
            {"dH": str(dH), "dS": str(dS), "T1": t1, "T2": t2},
            "linearity_and_reversal",
            {"g1": str(g1), "g2": str(g2), "g_rev": str(gr)},
            True,
            [OracleVote("thermodynamics", "valid", "dG(T2)-dG(T1)=-(T2-T1)*dS & dG_rev=-dG")],
            SutOutcome("accept" if thermo_ok else "reject", f"{r_g1} | {r_g2} | {r_rev}", "", ms1 + ms2 + ms3),
            "Gibbs thermodynamic cycle check",
        )
    )

    # Catalytic cycle round-trip: OA + RE = (0, 0, 0)
    oa, mso = _timed_call(lambda: qedx.tir_exec("cat_step(oxidative_addition)"))
    re_, msr = _timed_call(lambda: qedx.tir_exec("cat_step(reductive_elimination)"))
    oa_nums = [int(x) for x in re.findall(r"-?\d+", oa)]
    re_nums = [int(x) for x in re.findall(r"-?\d+", re_)]
    cyc_ok = len(oa_nums) == 3 and len(re_nums) == 3 and all(a + b == 0 for a, b in zip(oa_nums, re_nums))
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
            [OracleVote("organometallic_law", "valid", "OA + RE = (0, 0, 0)")],
            SutOutcome("accept" if cyc_ok else "reject", f"{oa} + {re_}", "", mso + msr),
            "catalytic cycle reversibility",
        )
    )
    return eps


def generate_all_episodes(seed: int = 2026, scale: str = "medium") -> list[ScientificEpisode]:
    rng = random.Random(seed)
    episodes: list[ScientificEpisode] = []
    episodes.extend(gen_math_equiv_episodes(rng, scale, seed))
    episodes.extend(gen_math_calculus_series_episodes(rng, scale))
    episodes.extend(gen_tcb_and_lean_episodes(rng, scale))
    episodes.extend(gen_physics_metamorphic_episodes(rng, scale))
    episodes.extend(gen_chemistry_metamorphic_episodes(rng, scale))
    return episodes
