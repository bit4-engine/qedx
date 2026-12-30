"""Gate G5 verification: Stage 3 exam_v2 benchmark harness (Non-TIR, TIR, Multi-Turn)
+ Tier 6-8 graduate RLVR & MasteryExamSession integration."""

from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import qedx  # noqa: E402
from build_dialogue_curriculum import build_curriculum  # noqa: E402
from qedx.rlvr import RLVRCurriculumLoop, RolloutItem  # noqa: E402

GRAD_FAMILIES = [
    "grad_multivar_vec",
    "grad_transforms_pde",
    "grad_pure_math",
    "grad_phys_theoretical",
    "grad_chem_quantum",
]


def test_exam_v2_evaluator_oracle_and_adversarial_detection() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        build_curriculum(
            out_dir=tmp,
            total=140,
            seed=2026,
            exam_size=10,
            trace_mode="mixed",
            fmt="jsonl",
            verify_sample=0,
            stage2_mix=True,
        )
        exams_dir = tmp / "exams"
        ev = qedx.ExamV2Evaluator()

        # 1. Oracle evaluation must hit 100% pass across all 3 tracks and 0% Socratic leak
        oracle_rep = ev.evaluate_exam_dir(exams_dir)
        assert oracle_rep["nontir_pass1"] == 1.0, oracle_rep
        assert oracle_rep["tir_pass1"] == 1.0, oracle_rep
        assert oracle_rep["multiturn_pass1"] == 1.0, oracle_rep
        assert oracle_rep["socratic_leak_rate"] == 0.0, oracle_rep
        assert oracle_rep["tir_syntax_error_rate"] == 0.0, oracle_rep

        # 2. Adversarial forged TIR (bogus command + right answer wrapped in boxed) -> 0% tir_pass1
        forged_rep = ev.evaluate_exam_dir(
            exams_dir,
            tir_fn=lambda it: f"<c>2+2</c><r>999</r>\n\\boxed{{{it['final_answer']}}}",
        )
        assert forged_rep["tir_pass1"] == 0.0, forged_rep
        assert forged_rep["tir_syntax_error_rate"] == 1.0, forged_rep

        # 3. Leaked Socratic hint -> caught with socratic_leak_rate > 0 and multiturn_pass1 < 1.0
        def leaking_multiturn(item: dict) -> list[dict]:
            msgs = json.loads(json.dumps(item["messages"]))
            for idx, sp in enumerate(item["turn_specs"]):
                if sp.get("kind") == "socratic_hint" and sp.get("forbidden_leaks"):
                    msgs[idx]["content"] = f"Hint: use {sp['forbidden_leaks'][0]}."
            return msgs

        leak_rep = ev.evaluate_exam_dir(exams_dir, multiturn_fn=leaking_multiturn)
        assert leak_rep["multiturn_pass1"] < 1.0, leak_rep
        assert leak_rep["socratic_leak_rate"] > 0.0, leak_rep

        # 4. Verify CLI wrapper scripts/eval_exam_v2.py --mode oracle
        import subprocess
        cli_out = tmp / "eval_report.json"
        subprocess.run(
            [
                sys.executable,
                str(REPO_ROOT / "scripts" / "eval_exam_v2.py"),
                "--exams-dir",
                str(exams_dir),
                "--mode",
                "oracle",
                "--out",
                str(cli_out),
            ],
            check=True,
            capture_output=True,
            text=True,
        )
        cli_rep = json.loads(cli_out.read_text(encoding="utf-8"))
        assert cli_rep["nontir_pass1"] == 1.0 and cli_rep["tir_pass1"] == 1.0 and cli_rep["multiturn_pass1"] == 1.0

        print(
            f"EXAM_V2_OK oracle=(1.0,1.0,1.0) "
            f"oracle_socratic_leak={oracle_rep['socratic_leak_rate']} "
            f"forged_tir=0.0 injected_leak_recall={leak_rep['socratic_leak_rate']}"
        )


def test_tier6_to_8_rlvr_and_mastery_distill_gating() -> None:
    # 1. Tier 7 graduate drills must preserve difficulty_tier 6..=8
    for fam in GRAD_FAMILIES:
        drills = qedx.generate_drill(
            fam, difficulty_tier=7, count=5, seed=99, families=[fam]
        )
        assert len(drills) == 5, f"expected 5 drills for {fam}, got {len(drills)}"
        for d in drills:
            assert d["family"] == fam
            assert 6 <= int(d["difficulty_tier"]) <= 8, d

    # 2. RLVRCurriculumLoop + live TIR graduate samples -> reward == 1.0 & forged == 0.05
    grad_tir = qedx.generate_samples(
        count=10,
        seed=777,
        domain="mixed",
        curriculum="grad",
        trace_mode="tir",
        families=GRAD_FAMILIES,
    )
    assert len(grad_tir) == 10
    loop = RLVRCurriculumLoop()
    for s in grad_tir:
        assert 6 <= int(s["difficulty_tier"]) <= 8
        assert "<c>" in s["response"] and "</r>" in s["response"]
        res = loop.grade_rollout(
            RolloutItem(
                domain=s["domain"],
                rule_tags=list(s["rule_tags"]),
                expected_answer=s["final_answer"],
                model_output=s["response"],
                problem=s["prompt"],
            )
        )
        assert res["reward"] == 1.0 and res["prm_ok"] is True, (s["family"], res)

        forged = loop.grade_rollout(
            RolloutItem(
                domain=s["domain"],
                rule_tags=list(s["rule_tags"]),
                expected_answer=s["final_answer"],
                model_output=f"<c>2+2</c><r>999</r>\n\\boxed{{{s['final_answer']}}}",
                problem=s["prompt"],
            )
        )
        assert forged["prm_ok"] is False and forged["reward"] <= 0.05, forged

    # 3. MasteryExamSession with min_distill_prm=0.85 rejects forged trace, accepts valid trace
    prob = grad_tir[0]
    sess_bad = qedx.MasteryExamSession(
        prob, drill_count=5, max_remediation_rounds=2, min_distill_prm=0.85
    )
    ev1 = sess_bad.submit(f"\\boxed{{999999}}")
    assert ev1["state"] == "COACHING" and ev1["coach"] is not None
    ev2 = sess_bad.submit(f"<c>2+2</c><r>999</r>\n\\boxed{{{prob['final_answer']}}}")
    assert ev2["distill_accepted"] is False
    assert len(sess_bad.distill_records) == 0

    sess_ok = qedx.MasteryExamSession(
        prob, drill_count=5, max_remediation_rounds=2, min_distill_prm=0.85
    )
    assert sess_ok.submit("\\boxed{999999}")["state"] == "COACHING"
    ev_good = sess_ok.submit(prob["response"])
    assert ev_good["distill_accepted"] is True
    assert len(sess_ok.distill_records) == 1
    assert 6 <= int(sess_ok._active_problem["difficulty_tier"]) <= 8, sess_ok._active_problem
    print("TIER6_8_RLVR_MASTERY_OK")


if __name__ == "__main__":
    test_exam_v2_evaluator_oracle_and_adversarial_detection()
    test_tier6_to_8_rlvr_and_mastery_distill_gating()
    print("ALL GATE G5 EXAM & RLVR TESTS PASSED")
