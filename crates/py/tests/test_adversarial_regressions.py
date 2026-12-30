"""Zero-dependency replay suite for permanent adversarial counterexample regressions."""

from __future__ import annotations

import json
import re
from pathlib import Path

import qedx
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
        elif kind == "lean_reject":
            rep = lean.verify(rec["header"], rec["src"])
            assert not rep.verified and rep.reward == 0.0, (rid, rep)
        else:
            raise AssertionError(f"unknown regression kind: {kind}")
    print(f"ALL {len(lines)} PERMANENT ADVERSARIAL REGRESSIONS PASSED")


if __name__ == "__main__":
    test_stats_clopper_pearson_sanity()
    test_replay_all_counterexamples()
