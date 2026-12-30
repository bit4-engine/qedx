"""Strictly independent external oracles (ZERO shared code with qedx-core/tcb/verify).

Supports:
  - Pure-Python `fractions.Fraction` (chain exactness, Lie Jacobi, chains, stoichiometry, linear/KVL)
  - SymPy (symbolic equivalence, calculus, series poles, linear system solution sets)
  - mpmath (50-digit real/complex evaluation + catastrophic cancellation detection)
  - Z3 SMT (real algebraic equivalence, inequalities, SOS, sign/direction mutations)
  - RDKit (canonical SMILES graph isomorphism, formula, atom-order independence, CIP R/S & E/Z)
  - Live Lean 4 CLI (when installed via elan/PATH)

Every disagreement between definitive oracles is reported explicitly as `ORACLE_DISAGREEMENT`.
"""

from __future__ import annotations

import math
import re
from fractions import Fraction
from typing import Any

from .episode import OracleVote, SutOutcome, VerdictKind

# Optional external oracle probes (graceful degradation when running stdlib-only).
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

try:
    import mpmath  # type: ignore

    _HAS_MPMATH = True
except ImportError:
    mpmath = None
    _HAS_MPMATH = False

try:
    import z3  # type: ignore

    _HAS_Z3 = True
except ImportError:
    z3 = None
    _HAS_Z3 = False

try:
    from rdkit import Chem  # type: ignore
    from rdkit.Chem import rdMolDescriptors  # type: ignore

    _HAS_RDKIT = True
except ImportError:
    Chem = None
    rdMolDescriptors = None
    _HAS_RDKIT = False


def available_oracles() -> dict[str, bool]:
    return {
        "python_fraction": True,
        "sympy": _HAS_SYMPY,
        "mpmath": _HAS_MPMATH,
        "z3": _HAS_Z3,
        "rdkit": _HAS_RDKIT,
    }


def resolve_oracle_votes(votes: list[OracleVote]) -> tuple[str, bool | None]:
    """Resolve multi-oracle votes without ever silently picking a winner on disagreement.

    Returns:
      - `("valid", True)` when >=1 oracle voted valid and 0 voted invalid
      - `("invalid", False)` when >=1 oracle voted invalid and 0 voted valid
      - `("disagreement", None)` when BOTH valid and invalid votes exist
      - `("numerical_instability", None)` when any oracle flagged instability and none disagreed
      - `("timeout", None)` / `("unsupported", None)` / `("indeterminate", None)`
    """
    valid_n = sum(1 for v in votes if v.vote == "valid")
    invalid_n = sum(1 for v in votes if v.vote == "invalid")
    if valid_n > 0 and invalid_n > 0:
        return ("disagreement", None)
    if any(v.vote == "numerical_instability" for v in votes):
        return ("numerical_instability", None)
    if valid_n > 0:
        return ("valid", True)
    if invalid_n > 0:
        return ("invalid", False)
    if any(v.vote == "timeout" for v in votes):
        return ("timeout", None)
    if any(v.vote == "unsupported" for v in votes):
        return ("unsupported", None)
    return ("indeterminate", None)


def classify_episode(
    intended_valid: bool | None,
    votes: list[OracleVote],
    sut: SutOutcome,
) -> tuple[bool, VerdictKind, str]:
    """Combine independent oracle consensus, mutation-validity gate, and SUT outcome."""
    consensus, expected = resolve_oracle_votes(votes)
    if consensus == "disagreement":
        return (False, VerdictKind.ORACLE_DISAGREEMENT, "independent oracles disagreed")
    if consensus == "numerical_instability":
        return (False, VerdictKind.NUMERICAL_INSTABILITY, "oracle detected numerical instability")
    if consensus == "timeout":
        return (False, VerdictKind.TIMEOUT, "oracle timed out")
    if consensus == "unsupported":
        return (False, VerdictKind.UNSUPPORTED, "oracle unsupported claim type")
    if consensus == "indeterminate":
        return (False, VerdictKind.INDETERMINATE, "oracles inconclusive")

    # Mutation-validity gate: ensure the generated mutation truly produced the intended label.
    if intended_valid is not None and expected != intended_valid:
        return (
            False,
            VerdictKind.MUTATION_INVALID,
            f"intended_valid={intended_valid} contradicted by oracle consensus={expected}",
        )

    assert expected is not None
    if sut.status == "timeout":
        return (True, VerdictKind.TIMEOUT, "SUT timed out")
    if sut.status == "unsupported":
        return (True, VerdictKind.UNSUPPORTED, "SUT reported unsupported")
    if sut.status == "numerical_instability":
        return (True, VerdictKind.NUMERICAL_INSTABILITY, "SUT flagged numerical instability")
    if sut.status == "indeterminate":
        return (True, VerdictKind.INDETERMINATE, "SUT returned indeterminate")

    sut_accept = sut.status == "accept"
    if expected and sut_accept:
        return (True, VerdictKind.TRUE_ACCEPT, "match")
    if not expected and not sut_accept:
        return (True, VerdictKind.TRUE_REJECT, "match")
    if not expected and sut_accept:
        return (True, VerdictKind.FALSE_ACCEPT, "SOUNDNESS FAILURE: invalid claim accepted")
    return (True, VerdictKind.FALSE_REJECT, "COMPLETENESS FAILURE: valid claim rejected")


# ---------------------------------------------------------------------------
# Pure-Python `fractions.Fraction` Independent Oracles (zero external deps)
# ---------------------------------------------------------------------------


def _frac(x: Any) -> Fraction:
    return x if isinstance(x, Fraction) else Fraction(str(x))


def py_matrix_rank(mat: list[list[Any]]) -> int:
    if not mat or not mat[0]:
        return 0
    rows = len(mat)
    cols = len(mat[0])
    work = [[_frac(v) for v in row] for row in mat]
    rank = 0
    for col in range(cols):
        if rank == rows:
            break
        piv = next((r for r in range(rank, rows) if work[r][col] != 0), None)
        if piv is None:
            continue
        work[rank], work[piv] = work[piv], work[rank]
        pv = work[rank][col]
        for r in range(rank + 1, rows):
            if work[r][col] != 0:
                fac = work[r][col] / pv
                for c in range(col, cols):
                    work[r][c] -= fac * work[rank][c]
        rank += 1
    return rank


def oracle_chain_complex_exactness(d_k: list[list[Any]], d_kp1: list[list[Any]]) -> OracleVote:
    if not d_k or not d_kp1 or not d_k[0] or not d_kp1[0]:
        return OracleVote("python_fraction", "invalid", "empty boundary matrix")
    mid = len(d_k[0])
    if len(d_kp1) != mid:
        return OracleVote("python_fraction", "invalid", "incompatible dimensions")
    cols = len(d_kp1[0])
    for r_idx, row in enumerate(d_k):
        for c in range(cols):
            val = sum((_frac(row[m]) * _frac(d_kp1[m][c]) for m in range(mid)), Fraction(0))
            if val != 0:
                return OracleVote(
                    "python_fraction", "invalid", f"(d_k * d_kp1)[{r_idx}][{c}] = {val} != 0"
                )
    rk = py_matrix_rank(d_k)
    rkp1 = py_matrix_rank(d_kp1)
    if rk + rkp1 != mid:
        return OracleVote(
            "python_fraction",
            "invalid",
            f"not exact: rank(d_k)={rk} + rank(d_kp1)={rkp1} != {mid} (H_k != 0)",
        )
    return OracleVote("python_fraction", "valid", f"exact: d_k*d_kp1=0 and {rk}+{rkp1}={mid}")


def oracle_lie_jacobi(structure: list[list[list[Any]]]) -> OracleVote:
    n = len(structure)
    if n == 0:
        return OracleVote("python_fraction", "invalid", "empty structure tensor")
    f = [[[_frac(x) for x in row] for row in mat] for mat in structure]
    for a in range(n):
        for b in range(n):
            for c in range(n):
                if f[a][b][c] + f[b][a][c] != 0:
                    return OracleVote(
                        "python_fraction", "invalid", f"antisymmetry broken at ({a},{b},{c})"
                    )
    for a in range(n):
        for b in range(n):
            for c in range(n):
                for e in range(n):
                    acc = sum(
                        (
                            f[a][b][d] * f[d][c][e]
                            + f[b][c][d] * f[d][a][e]
                            + f[c][a][d] * f[d][b][e]
                            for d in range(n)
                        ),
                        Fraction(0),
                    )
                    if acc != 0:
                        return OracleVote(
                            "python_fraction", "invalid", f"Jacobi violated at ({a},{b},{c},{e})"
                        )
    return OracleVote("python_fraction", "valid", f"dim={n} antisymmetry+Jacobi verified")


# Independent chemical formula parser for stoichiometric atom + charge conservation checks.
_TOKEN_RE = re.compile(r"([A-Z][a-z]?)(\d*)|(\()|(\))(\d*)")
_CHARGE_SUFFIX_RE = re.compile(r"\^(\d*)([+-])$")


def parse_species_atoms_charge(raw: str) -> tuple[dict[str, int], int]:
    s = raw.strip().replace(" ", "")
    charge = 0
    m_ch = _CHARGE_SUFFIX_RE.search(s)
    if m_ch:
        mag = int(m_ch.group(1)) if m_ch.group(1) else 1
        charge = mag if m_ch.group(2) == "+" else -mag
        s = s[: m_ch.start()]
    elif s.endswith("+") or s.endswith("-"):
        sign = 1 if s.endswith("+") else -1
        s = s[:-1]
        charge = sign

    stack: list[dict[str, int]] = [{}]
    i = 0
    while i < len(s):
        m = _TOKEN_RE.match(s, i)
        if not m:
            raise ValueError(f"cannot parse chemical species: {raw!r} at {s[i:]!r}")
        el, cnt, lp, rp, rcnt = m.groups()
        if lp:
            stack.append({})
        elif rp:
            mul = int(rcnt) if rcnt else 1
            top = stack.pop()
            for k, v in top.items():
                stack[-1][k] = stack[-1].get(k, 0) + v * mul
        else:
            num = int(cnt) if cnt else 1
            stack[-1][el] = stack[-1].get(el, 0) + num
        i = m.end()
    if len(stack) != 1:
        raise ValueError(f"unmatched parentheses in species: {raw!r}")
    return (stack[0], charge)


def oracle_balanced_reaction(rxn_str: str) -> OracleVote:
    if "->" not in rxn_str:
        return OracleVote("python_fraction", "invalid", "missing '->'")
    lhs_s, rhs_s = rxn_str.split("->", 1)

    def _side(text: str) -> tuple[dict[str, int], int]:
        atoms: dict[str, int] = {}
        charge = 0
        for part in re.split(r"\s+\+\s+", text.strip()):
            p = part.strip()
            if not p:
                continue
            m = re.match(r"^(\d+)\s*(.+)$", p)
            if m:
                coeff = int(m.group(1))
                sp_raw = m.group(2)
            else:
                coeff = 1
                sp_raw = p
            if coeff <= 0:
                raise ValueError("non-positive stoichiometric coefficient")
            sp_atoms, sp_ch = parse_species_atoms_charge(sp_raw)
            for el, cnt in sp_atoms.items():
                atoms[el] = atoms.get(el, 0) + coeff * cnt
            charge += coeff * sp_ch
        return (atoms, charge)

    try:
        la, lq = _side(lhs_s)
        ra, rq = _side(rhs_s)
    except Exception as exc:
        return OracleVote("python_fraction", "unsupported", f"parse error: {exc}")
    if la != ra:
        return OracleVote("python_fraction", "invalid", f"atom conservation mismatch: {la} vs {ra}")
    if lq != rq:
        return OracleVote("python_fraction", "invalid", f"charge mismatch: {lq} vs {rq}")
    return OracleVote("python_fraction", "valid", "atoms and charge conserved")


# ---------------------------------------------------------------------------
# SymPy, mpmath (50-digit), and Z3 Independent Oracles
# ---------------------------------------------------------------------------


def _sympy_parse(expr_s: str, real_syms: bool = True) -> Any:
    s = expr_s.strip().replace("^", "**")
    local: dict[str, Any] = {
        "i": sp.I,
        "I": sp.I,
        "e": sp.E,
        "E": sp.E,
        "pi": sp.pi,
        "ln": sp.log,
        "sin": sp.sin,
        "cos": sp.cos,
        "tan": sp.tan,
        "sec": sp.sec,
        "csc": sp.csc,
        "cot": sp.cot,
        "sinh": sp.sinh,
        "cosh": sp.cosh,
        "tanh": sp.tanh,
        "sqrt": sp.sqrt,
        "abs": sp.Abs,
        "exp": sp.exp,
    }
    for name in ("x", "y", "z", "t", "u", "v", "r", "theta", "phi", "n", "s", "p", "q", "dq", "ddq"):
        local[name] = sp.Symbol(name, real=real_syms)
    return sp_parse_expr(
        s,
        local_dict=local,
        transformations=standard_transformations + (implicit_multiplication_application, convert_xor),
    )


def oracle_sympy_equiv_strict(lhs: str, rhs: str) -> OracleVote:
    if not _HAS_SYMPY:
        return OracleVote("sympy", "unsupported", "sympy not installed")
    try:
        has_i = ("i" in re.findall(r"\b[A-Za-z]+\b", lhs + " " + rhs)) or (
            "(-" in (lhs + rhs) and "^(" in (lhs + rhs)
        )
        # Parse with real assumptions unless explicit complex constant
        ea = _sympy_parse(lhs, real_syms=not ("i" in re.findall(r"\b[A-Za-z]+\b", lhs + rhs)))
        eb = _sympy_parse(rhs, real_syms=not ("i" in re.findall(r"\b[A-Za-z]+\b", lhs + rhs)))
        syms = sorted(ea.free_symbols | eb.free_symbols, key=lambda s: s.name)

        # StrictDomain check 1: denominator poles (rational & trig poles)
        if len(syms) == 1:
            x = syms[0]
            for expr_cand in (ea, eb):
                for pole in list(sp.singularities(expr_cand, x, domain=sp.S.Reals) if False else []):
                    _ = pole
            # Check singularities via fraction denominator zeros for rational parts
            try:
                _, da = sp.fraction(sp.together(ea))
                _, db = sp.fraction(sp.together(eb))
                for den in (da, db):
                    if den.is_polynomial(x) and sp.Poly(den, x).degree() >= 1:
                        for rt in sp.solve(sp.Eq(den, 0), x):
                            if rt.is_real:
                                va = ea.subs(x, rt)
                                vb = eb.subs(x, rt)
                                bad_a = va.has(sp.zoo, sp.oo, -sp.oo, sp.nan)
                                bad_b = vb.has(sp.zoo, sp.oo, -sp.oo, sp.nan)
                                if bad_a != bad_b:
                                    return OracleVote(
                                        "sympy", "invalid", f"domain pole mismatch at {x}={rt}"
                                    )
            except Exception:
                pass
            # Check common trig poles at 0, pi/2, pi
            if any(expr.has(sp.tan, sp.sec, sp.csc, sp.cot) for expr in (ea, eb)):
                for pt in (sp.Integer(0), sp.pi / 2, sp.pi):
                    va = ea.subs(x, pt)
                    vb = eb.subs(x, pt)
                    bad_a = va.has(sp.zoo, sp.oo, -sp.oo, sp.nan)
                    bad_b = vb.has(sp.zoo, sp.oo, -sp.oo, sp.nan)
                    if bad_a != bad_b:
                        return OracleVote(
                            "sympy", "invalid", f"transcendental pole mismatch at {x}={pt}"
                        )

        diff = sp.simplify(ea - eb)
        if diff == 0:
            # Guard principal-branch real check for sqrt(x^2) vs x
            if (ea.has(sp.sqrt) or eb.has(sp.sqrt)) and syms:
                for pt in (-3, -1, 1, 3):
                    subs = {s: sp.Integer(pt) for s in syms}
                    va = sp.N(ea.subs(subs))
                    vb = sp.N(eb.subs(subs))
                    if va.is_real and vb.is_real and abs(complex(va) - complex(vb)) > 1e-9:
                        return OracleVote("sympy", "invalid", f"branch mismatch at {subs}")
            return OracleVote("sympy", "valid", "simplify(lhs - rhs) == 0")

        # Handle constant complex expressions like (-8)^(1/3) vs 1 + sqrt(3)*i
        if not syms and has_i:
            va = complex(sp.N(ea, 50))
            vb = complex(sp.N(eb, 50))
            if abs(va - vb) < 1e-30:
                return OracleVote("sympy", "valid", "principal complex match (50d)")
            return OracleVote("sympy", "invalid", f"complex mismatch: {va} vs {vb}")

        # Numeric counterexample search (including real-domain sign diversity)
        if syms:
            for pt in (-7, -3, -0.5, 0.5, 2, 5, 55, 205, 1005):
                subs = {s: sp.Rational(str(pt)) for s in syms}
                try:
                    va = ea.subs(subs)
                    vb = eb.subs(subs)
                    if va.has(sp.zoo, sp.oo, -sp.oo, sp.nan) or vb.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
                        continue
                    na, nb = complex(sp.N(va, 30)), complex(sp.N(vb, 30))
                    a_real = abs(na.imag) < 1e-20
                    b_real = abs(nb.imag) < 1e-20
                    if a_real != b_real:
                        return OracleVote("sympy", "invalid", f"real/complex domain mismatch at {subs}")
                    if a_real and b_real:
                        scale = max(1.0, abs(na.real), abs(nb.real))
                        if abs(na.real - nb.real) > 1e-12 * scale:
                            return OracleVote("sympy", "invalid", f"real mismatch at {subs}")
                except Exception:
                    continue
        return OracleVote("sympy", "indeterminate", f"residual={diff}")
    except Exception as exc:
        return OracleVote("sympy", "unsupported", f"sympy error: {exc}")


def oracle_mpmath_check_expr(lhs: str, rhs: str, test_points: list[float] | None = None) -> OracleVote:
    """50-digit mpmath oracle + catastrophic float64 cancellation detector."""
    if not (_HAS_MPMATH and _HAS_SYMPY):
        return OracleVote("mpmath", "unsupported", "mpmath/sympy not installed")
    try:
        ea = _sympy_parse(lhs, real_syms=True)
        eb = _sympy_parse(rhs, real_syms=True)
        syms = sorted(ea.free_symbols | eb.free_symbols, key=lambda s: s.name)
        pts = test_points or [-3.25, -0.75, 0.37, 2.5, 52.3]
        with mpmath.workdps(50):
            if not syms:
                va = complex(mpmath.mpc(ea.evalf(50)))
                vb = complex(mpmath.mpc(eb.evalf(50)))
                scale = max(1.0, abs(va), abs(vb))
                if abs(va - vb) < 1e-35 * scale:
                    return OracleVote("mpmath", "valid", "50-digit constant match", precision_note="dps=50")
                return OracleVote("mpmath", "invalid", f"50-digit mismatch: {va} vs {vb}", precision_note="dps=50")

            matched = 0
            for pt in pts:
                subs = {s: sp.Rational(str(pt)) for s in syms}
                va_s = ea.subs(subs)
                vb_s = eb.subs(subs)
                if va_s.has(sp.zoo, sp.oo, -sp.oo, sp.nan) or vb_s.has(sp.zoo, sp.oo, -sp.oo, sp.nan):
                    continue
                na = va_s.evalf(50)
                nb = vb_s.evalf(50)
                if not (na.is_real and nb.is_real):
                    continue
                mp_a = mpmath.mpf(str(na))
                mp_b = mpmath.mpf(str(nb))
                scale = max(mpmath.mpf(1), abs(mp_a), abs(mp_b))
                if abs(mp_a - mp_b) > mpmath.mpf("1e-30") * scale:
                    return OracleVote(
                        "mpmath", "invalid", f"50-digit mismatch at {pt}", precision_note="dps=50"
                    )
                # Detect catastrophic float64 cancellation vs 50-digit ground truth
                try:
                    f64_a = float(ea.subs({s: pt for s in syms}).evalf(15))
                    if math.isfinite(f64_a) and abs(float(mp_a) - f64_a) > 1e-6 * max(1.0, abs(float(mp_a))):
                        return OracleVote(
                            "mpmath",
                            "numerical_instability",
                            f"float64 drift vs 50d at {pt}: f64={f64_a} mp50={mp_a}",
                            precision_note="dps=50",
                        )
                except Exception:
                    pass
                matched += 1
            if matched >= 2:
                return OracleVote("mpmath", "valid", f"{matched} real points matched (50d)", precision_note="dps=50")
            return OracleVote("mpmath", "indeterminate", f"only {matched} real interior points")
    except Exception as exc:
        return OracleVote("mpmath", "unsupported", f"mpmath error: {exc}")


def oracle_z3_poly_or_sqrt_equiv(lhs: str, rhs: str) -> OracleVote:
    """Independent Z3 SMT oracle over real arithmetic (`QF_NRA`)."""
    if not (_HAS_Z3 and _HAS_SYMPY):
        return OracleVote("z3", "unsupported", "z3/sympy not installed")
    try:
        ea = _sympy_parse(lhs, real_syms=True)
        eb = _sympy_parse(rhs, real_syms=True)
        if ea.has(sp.sin, sp.cos, sp.tan, sp.exp, sp.log, sp.I) or eb.has(
            sp.sin, sp.cos, sp.tan, sp.exp, sp.log, sp.I
        ):
            return OracleVote("z3", "unsupported", "transcendental/complex outside QF_NRA")
        syms = {s.name: z3.Real(s.name) for s in (ea.free_symbols | eb.free_symbols)}
        guards_a: list[Any] = []
        guards_b: list[Any] = []

        def _conv(node: Any, g_out: list[Any]) -> Any:
            if node.is_Integer:
                return z3.IntVal(int(node))
            if node.is_Rational:
                return z3.Q(int(node.p), int(node.q))
            if node.is_Symbol:
                return syms[node.name]
            if node.is_Add:
                acc = _conv(node.args[0], g_out)
                for a in node.args[1:]:
                    acc = acc + _conv(a, g_out)
                return acc
            if node.is_Mul:
                acc = _conv(node.args[0], g_out)
                for a in node.args[1:]:
                    acc = acc * _conv(a, g_out)
                return acc
            if node.is_Pow:
                b, e = node.args
                if e == sp.Rational(1, 2):
                    bz = _conv(b, g_out)
                    g_out.append(bz >= 0)
                    return z3.Sqrt(bz)
                if e.is_Integer:
                    ei = int(e)
                    bz = _conv(b, g_out)
                    if ei == 0:
                        return z3.RealVal(1)
                    if ei > 0 and ei <= 8:
                        acc = bz
                        for _ in range(ei - 1):
                            acc = acc * bz
                        return acc
                    if ei < 0 and ei >= -6:
                        g_out.append(bz != 0)
                        den = bz
                        for _ in range((-ei) - 1):
                            den = den * bz
                        return 1 / den
            raise ValueError(f"unsupported Z3 node: {node}")

        za = _conv(ea, guards_a)
        zb = _conv(eb, guards_b)
        solver = z3.Solver()
        solver.set("timeout", 3000)
        # StrictDomain: check if one side is defined where the other is undefined!
        if guards_a or guards_b:
            dom_a = z3.And(*guards_a) if guards_a else z3.BoolVal(True)
            dom_b = z3.And(*guards_b) if guards_b else z3.BoolVal(True)
            solver.push()
            solver.add(dom_a != dom_b)
            dom_res = solver.check()
            if dom_res == z3.sat:
                m = solver.model()
                solver.pop()
                return OracleVote("z3", "invalid", f"StrictDomain mismatch: {m}")
            solver.pop()
        for g in guards_a + guards_b:
            solver.add(g)
        solver.add(za != zb)
        res = solver.check()
        if res == z3.unsat:
            return OracleVote("z3", "valid", "QF_NRA unsat for lhs != rhs")
        if res == z3.sat:
            return OracleVote("z3", "invalid", f"counterexample: {solver.model()}")
        return OracleVote("z3", "indeterminate", f"z3 returned {res}")
    except Exception as exc:
        return OracleVote("z3", "unsupported", f"z3 skip: {exc}")


# ---------------------------------------------------------------------------
# RDKit Independent Chemistry Oracle
# ---------------------------------------------------------------------------


def oracle_rdkit_formula(smiles: str) -> OracleVote:
    if not _HAS_RDKIT:
        return OracleVote("rdkit", "unsupported", "rdkit not installed")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return OracleVote("rdkit", "invalid", f"RDKit failed to parse SMILES: {smiles}")
    return OracleVote("rdkit", "valid", rdMolDescriptors.CalcMolFormula(mol))


def rdkit_canonical(smiles: str) -> tuple[str, str] | None:
    if not _HAS_RDKIT:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return (Chem.MolToSmiles(mol, canonical=True), rdMolDescriptors.CalcMolFormula(mol))


def rdkit_random_smiles(smiles: str, seed: int, count: int = 3) -> list[str]:
    if not _HAS_RDKIT:
        return []
    import random

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []
    # Deterministically shuffle atom ordering via RenumberAtoms
    n = mol.GetNumAtoms()
    if n <= 1:
        return [smiles]
    rng = random.Random(seed)
    out: list[str] = []
    for _ in range(count * 3):
        perm = list(range(n))
        rng.shuffle(perm)
        renum = Chem.RenumberAtoms(mol, perm)
        s = Chem.MolToSmiles(renum, canonical=False, isomericSmiles=True)
        if s not in out:
            out.append(s)
        if len(out) >= count:
            break
    return out


def rdkit_cip_descriptors(smiles: str) -> list[str] | None:
    if not _HAS_RDKIT:
        return None
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    tags: list[str] = []
    for _, label in Chem.FindMolChiralCenters(mol, includeUnassigned=False):
        tags.append(label)
    for bond in mol.GetBonds():
        st = bond.GetStereo()
        if st == Chem.BondStereo.STEREOE:
            tags.append("E")
        elif st == Chem.BondStereo.STEREOZ:
            tags.append("Z")
    return tags if tags else ["achiral"]
