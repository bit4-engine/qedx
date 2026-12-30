"""Zero-dependency replay suite for permanent adversarial counterexample regressions."""

from __future__ import annotations

import json
import re
from pathlib import Path

import qedx
from qedx.audit import (
    analyze_structural_novelty,
    discover_all_tir_verbs,
    normalize_math_structure,
    run_ball64_mpmath_audit,
    summarize_episodes,
)
from qedx.audit.generators import generate_all_episodes, verify_antitrivial_canary, verify_mutant_canaries
from qedx.audit.stats import clopper_pearson, clopper_pearson_upper_one_sided
from qedx.lean_bridge import LeanVerifier

REPO_ROOT = Path(__file__).resolve().parents[3]
CORPUS = REPO_ROOT / "tests" / "regressions" / "adversarial_counterexamples.jsonl"


def test_stats_clopper_pearson_sanity() -> None:
    lo, hi = clopper_pearson(0, 100, 0.95)
    assert lo == 0.0 and 0.03 < hi < 0.04, (lo, hi)
    u95 = clopper_pearson_upper_one_sided(0, 100, 0.95)
    assert 0.029 < u95 < 0.031, u95


def test_replay_all_counterexamples() -> None:
    lines = [ln.strip() for ln in CORPUS.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) >= 20
    lean = LeanVerifier()
    for raw in lines:
        rec = json.loads(raw)
        kind = rec["kind"]
        rid = rec["id"]
        if kind == "tcb_exactness":
            res = qedx.tcb_check_exactness(rec["d_k"], rec["d_kp1"])
            assert bool(res["ok"]) is bool(rec["expect_ok"]), (rid, res)
        elif kind == "tcb_chain":
            res = qedx.tcb_check_chain(rec["steps"], equality_only=bool(rec["equality_only"]))
            assert bool(res["ok"]) is bool(rec["expect_ok"]), (rid, res)
        elif kind == "tcb_lie_jacobi":
            res = qedx.tcb_check_lie_jacobi(rec["structure"])
            assert bool(res["ok"]) is bool(rec["expect_ok"]), (rid, res)
        elif kind == "equiv":
            res = qedx.is_equiv_detailed(rec["lhs"], rec["rhs"])
            assert bool(res["equivalent"]) is bool(rec["expect_equiv"]), (rid, res)
        elif kind == "tir_err":
            out = qedx.tir_exec(rec["cmd"])
            assert out.startswith("<err "), (rid, out)
        elif kind == "tir_contains":
            out = qedx.tir_exec(rec["cmd"])
            assert rec["must_contain"] in out, (rid, out)
        elif kind == "tir_smiles_ring":
            out = qedx.tir_exec(rec["cmd"])
            m = re.match(r"^<r>(\S+)\s+\(([^)]+)\)</r>$", out.strip())
            assert m is not None, (rid, out)
            smi, formula = m.group(1), m.group(2)
            assert formula == rec["expect_formula"], (rid, out)
            assert smi.count(rec["ring_digit"]) == 2, (rid, smi)
        elif kind == "prm_offtask":
            rep = qedx.score_prm([rec["trace"]], problem=rec["problem"], reference=rec["reference"])
            assert float(rep["overall_score"]) == 0.0, (rid, rep)
            assert rep["steps"][0]["error_kind"] == "OffTask", (rid, rep)
        elif kind == "tir_lt":
            out = qedx.tir_exec(rec["cmd"])
            m = re.search(r"<r>\s*([+-]?\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)", out)
            assert m is not None, (rid, out)
            assert float(m.group(1)) < float(rec["max_val"]), (rid, out)
        elif kind == "ball_enclose":
            b = qedx.eval_ball(rec["expr"])
            assert b["ok"] is True, (rid, b)
            exp_v = float(rec["expected"])
            assert float(b["lo"]) <= exp_v <= float(b["hi"]), (rid, b, exp_v)
            if "max_rad" in rec:
                assert float(b["rad"]) <= float(rec["max_rad"]), (rid, b)
            if "max_rel_rad" in rec and exp_v != 0.0:
                assert float(b["rad"]) / abs(exp_v) <= float(rec["max_rel_rad"]), (rid, b)
        elif kind == "lean_reject":
            rep = lean.verify(rec["header"], rec["src"])
            assert not rep.verified and rep.reward == 0.0, (rid, rep)
        else:
            raise AssertionError(f"unknown regression kind: {kind}")
    print(f"ALL {len(lines)} PERMANENT ADVERSARIAL REGRESSIONS PASSED")


def test_structural_novelty_and_antitrivial_canary() -> None:
    # Alpha + numeric normalization collapses parametric variants while preserving topology
    assert normalize_math_structure("(x^2 - 4)/(x - 2)") == normalize_math_structure("(y^2 - 81)/(y - 9)")
    assert normalize_math_structure("(x^2 - 4)/(x - 2)") != normalize_math_structure("sqrt(x^2) - x")

    # Live TIR verb discovery finds all 134 verbs dynamically
    verbs = discover_all_tir_verbs(REPO_ROOT)
    assert len(verbs) == 134, len(verbs)
    assert "dirac_slash4" in verbs and "balance_chem" in verbs and "eyring" in verbs

    # ConstantZeroSut canary must fail 0/8 on non-zero reference anchors
    canary = verify_antitrivial_canary()
    assert canary["total"] == 8 and canary["passed"] == 0 and canary["caught_all"] is True, canary

    # 6-mutant canary suite must achieve 6/6 (100%) Mutation Score
    canaries = verify_mutant_canaries()
    assert canaries["mutants_total"] == 6 and canaries["mutants_killed"] == 6 and canaries["all_caught"] is True, canaries

    # 100-digit mpmath Ball64 audit (when mpmath installed)
    _, ball_summ = run_ball64_mpmath_audit()
    if ball_summ["available"]:
        assert ball_summ["enclosure_violations"] == 0, ball_summ
        assert ball_summ["tightness_violations"] == 0, ball_summ
        assert ball_summ["max_overest_ratio_normal"] <= 1e-8, ball_summ

    # Novelty report & 134/134 TIR coverage integrate cleanly
    eps = generate_all_episodes(seed=2026, scale="small", include_ball_audit=True)
    nov = analyze_structural_novelty(eps, repo_root=REPO_ROOT)
    assert nov["tir_coverage"]["covered_count"] == 134, nov["tir_coverage"]
    assert nov["physics_chem_regimes"]["distinct_regime_count"] >= 20, nov["physics_chem_regimes"]
    assert nov["non_degeneracy"]["episodes_with_nonzero_reference_anchor"] > 0, nov["non_degeneracy"]

    summary = summarize_episodes(eps)
    assert "by_mutation_class" in summary and len(summary["by_mutation_class"]) >= 5
    for bucket in summary["by_mutation_class"].values():
        assert "unique_structures" in bucket
        assert "far_cp95_upper" in bucket and "far_cp99_upper" in bucket
    print("STRUCTURAL NOVELTY (134/134), BALL64 MP100, BY_MUTATION_CLASS, AND 6-MUTANT CANARY TESTS PASSED")


if __name__ == "__main__":
    test_stats_clopper_pearson_sanity()
    test_replay_all_counterexamples()
    test_structural_novelty_and_antitrivial_canary()
