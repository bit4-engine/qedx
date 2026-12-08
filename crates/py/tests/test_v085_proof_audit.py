"""Permanent SymPy 1.14.0 differential proof & adversarial audit suite for qedx v0.8.5."""

from __future__ import annotations

import statistics
import time

import sympy as sp

import qedx


def _bench_us(fn, iters: int = 400) -> tuple[float, float]:
    times = []
    for _ in range(iters):
        t0 = time.perf_counter_ns()
        fn()
        t1 = time.perf_counter_ns()
        times.append((t1 - t0) / 1000.0)
    times.sort()
    p50 = statistics.median(times)
    p99 = times[int(0.99 * len(times))]
    return p50, p99


def run_audit() -> None:
    passes: list[str] = []
    failures: list[tuple[str, str]] = []

    def check(name: str, cond: bool, detail: str = "") -> None:
        if cond:
            passes.append(name)
        else:
            failures.append((name, detail))
            print(f"FAIL [{name}]: {detail}")

    # 1. SymPy differential check: Laplace & Inverse Laplace (including damped quadratics!)
    for cmd, expected in [
        ("laplace(t^3, t, s)", "6/s^4"),
        ("laplace(exp(-2*t)*sin(3*t), t, s)", "3/((s+2)^2 + 9)"),
        ("laplace(exp(4*t)*cos(5*t), t, s)", "(s-4)/((s-4)^2 + 25)"),
        ("laplace(sinh(3*t), t, s)", "3/(s^2 - 9)"),
        ("laplace(cosh(2*t), t, s)", "s/(s^2 - 4)"),
        ("laplace(t^2*exp(3*t), t, s)", "2/(s-3)^3"),
        ("inv_laplace(1/((s-1)*(s-3)), s, t)", "(exp(3*t) - exp(t))/2"),
        ("inv_laplace((2*s + 5)/(s^2 + 4*s + 13), s, t)", "exp(-2*t)*(2*cos(3*t) + (1/3)*sin(3*t))"),
        ("inv_laplace(1/(s-2)^3, s, t)", "(1/2)*t^2*exp(2*t)"),
    ]:
        out = qedx.tir_exec(cmd)
        ok = out.startswith("<r>") and qedx.is_equiv(out[3:-4], expected)
        check(cmd, ok, f"got={out}, expected={expected}")

    # 2. Lagrange multipliers: circle + ellipse constraints (Groebner elimination)
    out_circ = qedx.tir_exec("lagrange2d(3*x + 4*y, x^2 + y^2 - 25, x, y)")
    check(
        "lagrange2d_circle",
        out_circ.startswith("<r>") and "(3, 4)" in out_circ and "(-3, -4)" in out_circ,
        f"got={out_circ}",
    )
    out_ell = qedx.tir_exec("lagrange2d(x*y, x^2 + 4*y^2 - 8, x, y)")
    check(
        "lagrange2d_ellipse",
        out_ell.startswith("<r>") and "(2, 1) -> f=2" in out_ell and "(-2, -1) -> f=2" in out_ell,
        f"got={out_ell}",
    )

    # 3. Cauchy residues: real poles + Gaussian complex poles (single & double)
    for cmd, expected in [
        ("residue(1/((z-1)*(z-3)), z, 1)", "-1/2"),
        ("residue(1/((z-1)^2*(z-2)), z, 1)", "-1"),
        ("residue(exp(2*z)/z^3, z, 0)", "2"),
        ("residue((1 - cos(z))/z^3, z, 0)", "1/2"),
        ("residue(1/(z^2 + 1), z, i)", "-i/2"),
        ("residue(1/(z^2 + 1)^2, z, i)", "-i/4"),
        ("residue(z/(z^2 + 9), z, 3*i)", "1/2"),
    ]:
        out = qedx.tir_exec(cmd)
        ok = out.startswith("<r>") and qedx.is_equiv(out[3:-4], expected)
        check(cmd, ok, f"got={out}, expected={expected}")

    # 4. Real-axis contour integrals vs SymPy (both even and coupled linear-numerator forms)
    x = sp.Symbol("x", real=True)
    for num, den in [
        ("1", "x^2 + 4"),
        ("1", "(x^2 + 1)*(x^2 + 4)"),
        ("x^2", "(x^2 + 1)^2"),
        ("1", "x^2 + 2*x + 5"),
        ("x + 3", "(x^2 + 4)^2"),
        ("x + 1", "(x^2 + 1)*(x^2 + 4)"),
    ]:
        cmd = f"contour_int({num}, {den}, x)"
        out = qedx.tir_exec(cmd)
        sp_expr = sp.sympify(f"({num})/({den})".replace("^", "**"), locals={"x": x})
        sp_val = sp.simplify(sp.integrate(sp_expr, (x, -sp.oo, sp.oo)))
        ok = out.startswith("<r>") and qedx.is_equiv(out[3:-4], str(sp_val).replace("**", "^"))
        check(cmd, ok, f"got={out}, sympy={sp_val}")

    # 5. Groebner twisted cubic, Vieta 3-var, unit ideal
    out_tc = qedx.tir_exec("groebner(x - t; y - t^2; z - t^3, t, x, y, z)")
    check("groebner_twisted_cubic", out_tc.startswith("<r>") and "y" in out_tc and "z" in out_tc, f"got={out_tc}")
    out_v3 = qedx.tir_exec("groebner(x + y + z - 6; x*y + y*z + z*x - 11; x*y*z - 6, x, y, z)")
    check("groebner_vieta_3var", out_v3.startswith("<r>") and "z^3 - 6*z^2 + 11*z - 6" in out_v3, f"got={out_v3}")
    out_inc = qedx.tir_exec("groebner(x^2 + 1; x^2 + 2, x)")
    check("groebner_unit_ideal", out_inc == "<r>[1]</r>", f"got={out_inc}")

    # 6. Euler-Lagrange (time-dependent, pendulum) + Hamiltonian
    for cmd, expected in [
        ("euler_lagrange(exp(2*t)*((1/2)*m*dq^2 - (1/2)*k*q^2), q, dq)", "exp(2*t)*(m*ddq + 2*m*dq + k*q)"),
        ("euler_lagrange((1/2)*m*l^2*dq^2 + m*g*l*cos(q), q, dq)", "m*l^2*ddq + m*g*l*sin(q)"),
        ("hamiltonian((1/2)*m*dq^2 + a*q*dq - (1/2)*k*q^2, dq, p)", "(p - a*q)^2/(2*m) + (1/2)*k*q^2"),
    ]:
        out = qedx.tir_exec(cmd)
        ok = out.startswith("<r>") and qedx.is_equiv(out[3:-4], expected)
        check(cmd, ok, f"got={out}, expected={expected}")

    # 7. matrix_exp_2x2 vs SymPy Matrix.exp() across all 3 eigenvalue regimes
    t = sp.Symbol("t", real=True)
    for name, a00, a01, a10, a11 in [
        ("distinct_real", 3, 1, 0, 1),
        ("distinct_real_non_tri", 2, 1, 1, 2),
        ("repeated_jordan", 2, 1, 0, 2),
        ("complex_conj_rot", 0, 2, -2, 0),
        ("complex_conj_damped", -1, 3, -3, -1),
    ]:
        out = qedx.tir_exec(f"expm2({a00}, {a01}, {a10}, {a11}, t)")
        M = sp.Matrix([[a00, a01], [a10, a11]]) * t
        E = M.exp()
        rows = out[3:-4][2:-2].split("], [")
        q_entries = [sp.sympify(c.replace("^", "**"), locals={"t": t}) for r in rows for c in r.split(", ")]
        s_entries = [E[0, 0], E[0, 1], E[1, 0], E[1, 1]]
        max_err = max(abs(complex(q.subs(t, 0.37) - s.subs(t, 0.37))) for q, s in zip(q_entries, s_entries))
        check(f"expm2_{name}", max_err < 1e-12, f"max_err={max_err}")

    # 8. PDE symbolic zero residuals verified independently by SymPy
    xs, ts, ys = sp.symbols("x t y", real=True)
    for kind, param, length, n_m in [("heat", 2, 1, 3), ("wave", 3, 2, 2), ("laplace", 1, 1, 2)]:
        out = qedx.tir_exec(f"pde_mode({kind}, {param}, {length}, {n_m})")
        u = sp.sympify(out[3:-4].replace("^", "**"), locals={"x": xs, "t": ts, "y": ys, "pi": sp.pi})
        if kind == "heat":
            res = sp.simplify(sp.diff(u, ts) - param * sp.diff(u, xs, 2))
        elif kind == "wave":
            res = sp.simplify(sp.diff(u, ts, 2) - (param**2) * sp.diff(u, xs, 2))
        else:
            res = sp.simplify(sp.diff(u, xs, 2) + sp.diff(u, ys, 2))
        check(f"pde_sympy_residual_{kind}", res == 0, f"res={res}")

    # 9. Series tests: Bertrand, alternating harmonic, ratio, factorial
    for cmd, want_substr in [
        ("series_test((-1)^n / n, n)", "Convergent"),
        ("series_test((-1)^n * n / (n + 1), n)", "Divergent"),
        ("series_test(3^n / n!, n)", "Convergent"),
        ("series_test((3/2)^n, n)", "Divergent"),
        ("series_test((2/3)^n * n^4, n)", "Convergent"),
        ("series_test(1/(n*ln(n)), n)", "Divergent"),
        ("series_test(1/(n*ln(n)^2), n)", "Convergent"),
    ]:
        out = qedx.tir_exec(cmd)
        check(cmd, out.startswith("<r>") and want_substr in out, f"got={out}, want={want_substr}")

    # 10. Huckel MO linear & cyclic n=4..10 vs SymPy graph eigenvalues
    for cyclic in [False, True]:
        for n in [4, 5, 6, 8, 10]:
            A = sp.zeros(n, n)
            for i in range(n - 1):
                A[i, i + 1] = 1
                A[i + 1, i] = 1
            if cyclic:
                A[0, n - 1] = 1
                A[n - 1, 0] = 1
            eigs = sorted([complex(ev.evalf()).real for ev, mult in A.eigenvals().items() for _ in range(mult)], reverse=True)
            rem = n
            epi = 0.0
            for ev in eigs:
                occ = min(rem, 2)
                epi += occ * ev
                rem -= occ
            out = qedx.tir_exec(f"huckel({'cyclic' if cyclic else 'linear'}, {n})")
            q_epi = float(out.split("E_pi=")[1].split(" beta")[0])
            check(f"huckel_{'cyclic' if cyclic else 'linear'}_{n}", abs(q_epi - epi) < 1e-3, f"q={q_epi}, sp={epi}")

    # 11. All 6 Point Group tables (including corrected Oh!)
    for grp, chars, want in [
        ("C2v", "9, -1, 1, 3", "3A1 + A2 + 2B1 + 3B2"),
        ("C3v", "4, 1, 2", "2A1 + E"),
        ("D2h", "8, 0, 0, 0, 0, 0, 0, 0", "Ag + B1g + B2g + B3g + Au + B1u + B2u + B3u"),
        ("D3h", "3, 0, 1, 3, 0, 1", "A1' + E'"),
        ("Td", "4, 1, 0, 0, 2", "A1 + T2"),
        ("Oh", "6, 0, 0, 2, 2, 0, 0, 0, 4, 2", "A1g + Eg + T1u"),
    ]:
        out = qedx.tir_exec(f"point_group({grp}, {chars})")
        check(f"pg_{grp}", out == f"<r>{want}</r>", f"got={out}, want=<r>{want}</r>")

    # 12. Ball64 + TCB + Proof-Chain PRM + TIR TCB verbs
    check("tcb_poly_eq_ok", qedx.tcb_check_poly_eq("(x + y)^3", "x^3 + 3*x^2*y + 3*x*y^2 + y^3") is True)
    check("tcb_sqrt_rejected", qedx.tcb_check_poly_eq("sqrt(x^2)", "x") is False)
    check("tcb_div0_rejected", qedx.tcb_check_poly_eq("1/0", "1/0") is False)
    check("tcb_deriv_ok", qedx.tcb_check_deriv("sin(x^2)", "x", "2*x*cos(x^2)") is True)
    check("tcb_deriv_bad", qedx.tcb_check_deriv("sin(x^2)", "x", "cos(x^2)") is False)
    check("tcb_antideriv_chain", qedx.tcb_check_antideriv("2*x/(x^2 + 1)", "x", "ln(x^2 + 1)") is True)
    check("tcb_tir_sos_ok", qedx.tir_exec("tcb_sos(2*x^2 - 4*x + 5, 2, x - 1, 3, 1)").startswith("<r>valid"))
    check("tcb_tir_sos_neg_reject", qedx.tir_exec("tcb_sos(x^2 - 1, 1, x, -1, 1)").startswith("<err"))
    proof_rep = qedx.score_proof_chain_tcb([
        "(x + 1)^2 - (x - 1)^2 = (x^2 + 2*x + 1) - (x^2 - 2*x + 1)",
        "(x^2 + 2*x + 1) - (x^2 - 2*x + 1) = 4*x",
        "antideriv(4*x, x) = 2*x^2",
    ])
    check("score_proof_chain_tcb_valid", proof_rep["soundness"] == 1.0 and not proof_rep["any_tampered"], str(proof_rep))
    b = qedx.eval_ball("sin(1)^2 + cos(1)^2 - 1")
    check("ball_pyth_contains_zero", b["contains_zero"] is True and b["rad"] < 1e-10, str(b))

    # 13. 200-sample graduate generator parity + PRM + diversity
    samples = qedx.generate_samples(count=200, seed=42, domain="mixed", curriculum="grad", trace_mode="tir")
    by_fam: dict[str, set[str]] = {}
    for s in samples:
        by_fam.setdefault(s["family"], set()).add(s["prompt"])
        resp = s["response"]
        cmd = resp.split("<c>", 1)[1].split("</c>", 1)[0]
        exp_r = resp.split("<r>", 1)[1].split("</r>", 1)[0]
        live_r = qedx.tir_exec(cmd)
        check(f"gen_tir_{s['id']}", live_r == f"<r>{exp_r}</r>", f"{cmd} -> {live_r} != {exp_r}")
        prm = qedx.score_prm(resp.splitlines(), problem=s["prompt"], reference=s["final_answer"])
        check(f"gen_prm_{s['id']}", prm["overall_score"] > 0.5, f"{s['family']} prm={prm}")
    for fam, pset in sorted(by_fam.items()):
        check(f"diversity_{fam}", len(pset) >= 15, f"{fam} only {len(pset)} unique prompts")

    print(f"\nAUDIT RESULT: {len(passes)} PASSED, {len(failures)} FAILED")
    if failures:
        raise SystemExit(1)

    # Live M2 Max C-ABI vs SymPy timings for transparency
    qp_lap, _ = _bench_us(lambda: qedx.tir_exec("laplace(exp(-2*t)*sin(3*t), t, s)"), 400)
    sp_t, sp_s = sp.symbols("t s", real=True)
    sp_lap, _ = _bench_us(lambda: sp.laplace_transform(sp.exp(-2 * sp_t) * sp.sin(3 * sp_t), sp_t, sp_s), 30)
    qp_gb, _ = _bench_us(lambda: qedx.tir_exec("groebner(x + y + z - 6; x*y + y*z + z*x - 11; x*y*z - 6, x, y, z)"), 200)
    sx, sy, sz = sp.symbols("x y z")
    sp_gb, _ = _bench_us(lambda: sp.groebner([sx + sy + sz - 6, sx * sy + sy * sz + sz * sx - 11, sx * sy * sz - 6], sx, sy, sz, order="lex"), 30)
    qp_tcb, _ = _bench_us(lambda: qedx.tcb_check_poly_eq("(x + y)^3", "x^3 + 3*x^2*y + 3*x*y^2 + y^3"), 400)
    print(f"BENCH laplace: qedx={qp_lap:.1f} us vs SymPy={sp_lap:.1f} us ({sp_lap/qp_lap:.1f}x)")
    print(f"BENCH groebner(Vieta3): qedx={qp_gb:.1f} us vs SymPy={sp_gb:.1f} us ({sp_gb/qp_gb:.1f}x)")
    print(f"BENCH tcb_poly_eq((x+y)^3): qedx={qp_tcb:.1f} us")


if __name__ == "__main__":
    run_audit()
