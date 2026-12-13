"""Gate G2 anti-hack verification suite for live TIR, RLVR, MasteryExam, and dialogue checks."""

from __future__ import annotations

import json
from pathlib import Path

import qedx
from qedx.mastery import MasteryExamSession
from qedx.rlvr import RLVRCurriculumLoop, RolloutItem


def test_live_tir_score_prm() -> None:
    prob = "Solve 2*x + 4 = 10 for x."

    forged = qedx.score_prm(
        ["<c>solve(2*x + 4 = 10, x)</c><r>x = 999</r>\n\\boxed{3}"],
        problem=prob,
        reference="3",
    )
    assert forged["first_error_step"] is not None, forged
    assert forged["overall_score"] <= 0.02, forged

    trivial = qedx.score_prm(
        ["<c>eval(3)</c><r>3</r>\n\\boxed{3}"],
        problem=prob,
        reference="3",
    )
    assert trivial["first_error_step"] == 0, trivial
    assert trivial["steps"][0]["error_kind"] == "OffTask", trivial

    valid = qedx.score_prm(
        ["<c>solve(2*x + 4 = 10, x)</c><r>x in {3}</r>\n\\boxed{3}"],
        problem=prob,
        reference="3",
    )
    assert valid["first_error_step"] is None, valid
    assert valid["overall_score"] >= 0.8, valid
    print("OK live TIR score_prm")


def test_rlvr_curriculum_antihack_and_sliding_window() -> None:
    loop = RLVRCurriculumLoop(window_size=3)

    # 1. Forged TIR with right boxed answer capped at 0.05
    r_forged = loop.grade_rollout(
        RolloutItem(
            domain="math",
            rule_tags=["LinearSolve"],
            expected_answer="3",
            model_output="<c>solve(2*x + 4 = 10, x)</c><r>x = 999</r>\n\\boxed{3}",
            problem="Solve 2*x + 4 = 10 for x.",
        )
    )
    assert r_forged["outcome_ok"] is True
    assert r_forged["prm_ok"] is False
    assert r_forged["reward"] == 0.05, r_forged
    assert loop.failed_rules["LinearSolve"] == 1
    assert loop.failed_domains["math"] == 1

    # 2. Answer-only rollout without steps capped at 0.70
    r_nosteps = loop.grade_rollout(
        RolloutItem(
            domain="math",
            rule_tags=["LinearSolve"],
            expected_answer="3",
            model_output="\\boxed{3}",
            steps=None,
            problem="Solve 2*x + 4 = 10 for x.",
        )
    )
    assert r_nosteps["outcome_ok"] is True
    assert r_nosteps["reward"] == 0.70, r_nosteps

    # 3. Non-TIR broken reasoning steps capped at 0.10
    r_broken = loop.grade_rollout(
        RolloutItem(
            domain="math",
            rule_tags=["LinearSolve"],
            expected_answer="7",
            model_output="\\boxed{7}",
            steps=["2*x + 4 = 10", "2*x = 14", "x = 7"],
            problem="Solve 2*x + 4 = 10 for x.",
        )
    )
    assert r_broken["outcome_ok"] is True
    assert r_broken["prm_ok"] is False
    assert r_broken["reward"] == 0.10, r_broken

    # 4. Valid TIR gets full 1.0 and ages out oldest failure when window rolls over
    ok_item = RolloutItem(
        domain="math",
        rule_tags=["LinearSolve"],
        expected_answer="3",
        model_output="<c>solve(2*x + 4 = 10, x)</c><r>x in {3}</r>\n\\boxed{3}",
        problem="Solve 2*x + 4 = 10 for x.",
    )
    r_ok1 = loop.grade_rollout(ok_item)
    assert r_ok1["reward"] == 1.0, r_ok1
    # Push two more clean passes (window_size=3 -> evicts r_forged and r_broken)
    loop.grade_rollout(ok_item)
    loop.grade_rollout(ok_item)
    assert not loop.failed_rules, f"expected evicted rules, got {loop.failed_rules}"
    assert not loop.failed_domains, f"expected evicted domains, got {loop.failed_domains}"
    print("OK RLVRCurriculumLoop anti-hack + sliding window")


def test_mastery_distill_gating_and_retry_coaching() -> None:
    prob = {
        "prompt": "Solve 2*x + 4 = 10 for x.",
        "final_answer": "3",
        "domain": "math",
        "family": "linear_1var",
        "difficulty_tier": 1,
    }
    drills = [
        {
            "prompt": f"Solve 2*x + {2 * i} = {6 + 2 * i} for x.",
            "final_answer": "3",
            "domain": "math",
            "family": "linear_1var",
            "difficulty_tier": 1,
        }
        for i in range(1, 6)
    ]

    # Case A: Retry coaching round 2 on fail + reject forged TIR distill
    sess = MasteryExamSession(
        prob,
        drill_count=5,
        max_remediation_rounds=2,
        retry_coaching_on_fail=True,
        drill_fn=lambda *a, **kw: drills,
    )
    ev0 = sess.submit("\\boxed{99}")
    assert ev0["state"] == "COACHING"
    ev1 = sess.submit("\\boxed{98}")
    assert ev1["state"] == "COACHING", f"expected round-2 coaching retry, got {ev1}"
    assert sess.remediation_rounds_used == 2

    # Forged <r> in coaching pass must NOT enter distill_records
    ev2 = sess.submit("<c>solve(2*x + 4 = 10, x)</c><r>x = 999</r>\n\\boxed{3}")
    assert ev2["correct"] is True
    assert ev2["distill_accepted"] is False
    assert len(sess.distill_records) == 0

    # Broken non-TIR derivation in drill must NOT enter distill_records
    ev3 = sess.submit("Step 1: 2*x + 2 = 8\nStep 2: 2*x = 10\nStep 3: x = 5\n\\boxed{3}")
    assert ev3["correct"] is True
    assert ev3["distill_accepted"] is False
    assert len(sess.distill_records) == 0

    # Valid TIR drill pass IS accepted into distill_records
    ev4 = sess.submit("<c>solve(2*x + 4 = 10, x)</c><r>x in {3}</r>\n\\boxed{3}")
    assert ev4["correct"] is True
    assert ev4["distill_accepted"] is True
    assert len(sess.distill_records) == 1

    # Case B: Default retry_coaching_on_fail=False still ends on round-1 fail
    sess_default = MasteryExamSession(
        prob,
        drill_count=5,
        drill_fn=lambda *a, **kw: drills,
    )
    sess_default.submit("\\boxed{99}")
    ev_end = sess_default.submit("\\boxed{98}")
    assert ev_end["state"] == "DONE"
    assert sess_default.passed_mastery is False
    print("OK MasteryExamSession distill gating + coaching retry")


def test_verify_dialogue_python_antihack() -> None:
    bad_tir = qedx.verify_dialogue(
        messages=[
            {"role": "user", "content": "Solve 2*x + 4 = 10 for x."},
            {
                "role": "assistant",
                "content": "<c>solve(2*x + 4 = 10, x)</c><r>x = 999</r>\n\\boxed{3}",
            },
        ],
        skeleton=[
            {"role": "user", "kind": "problem", "require_tir": True},
            {"role": "assistant", "kind": "solve", "expected_answer": "3", "require_tir": True},
        ],
    )
    assert not bad_tir["verified"]
    assert bad_tir["reject_reason"] == "BadTir", bad_tir

    drift_step = qedx.verify_dialogue(
        messages=[
            {"role": "user", "content": "Solve 2*x + 4 = 10 for x."},
            {"role": "assistant", "content": "2*x + 4 = 10\n2*x = 14\n\\boxed{3}"},
        ],
        skeleton=[
            {"role": "user", "kind": "problem"},
            {"role": "assistant", "kind": "solve", "expected_answer": "3"},
        ],
    )
    assert not drift_step["verified"]
    assert drift_step["reject_reason"] == "DriftStep", drift_step

    drift_prompt = qedx.verify_dialogue(
        messages=[
            {"role": "user", "content": "Solve 2*x + 5 = 11 for x."},
            {"role": "assistant", "content": "2*x = 6\nx = 3\n\\boxed{3}"},
        ],
        skeleton=[
            {"role": "user", "kind": "problem"},
            {"role": "assistant", "kind": "solve", "expected_answer": "3"},
        ],
        source_messages=[
            {"role": "user", "content": "Solve 2*x + 4 = 10 for x."},
            {"role": "assistant", "content": ""},
        ],
    )
    assert not drift_prompt["verified"]
    assert drift_prompt["reject_reason"] == "DriftPrompt", drift_prompt

    cmp_ok = qedx.verify_dialogue(
        messages=[
            {"role": "user", "content": "Compare 13/32 and 10/11."},
            {
                "role": "assistant",
                "content": "<c>eval(13/32 - 10/11)</c><r>-177/352</r>\n\\boxed{13/32 < 10/11}",
            },
        ],
        skeleton=[
            {"role": "user", "kind": "problem"},
            {"role": "assistant", "kind": "solve", "expected_answer": "13/32 < 10/11", "require_tir": True},
        ],
    )
    assert cmp_ok["verified"], cmp_ok

    cmp_flipped = qedx.verify_dialogue(
        messages=[
            {"role": "user", "content": "Compare 13/32 and 10/11."},
            {
                "role": "assistant",
                "content": "<c>eval(13/32 - 10/11)</c><r>-177/352</r>\n\\boxed{13/32 > 10/11}",
            },
        ],
        skeleton=[
            {"role": "user", "kind": "problem"},
            {"role": "assistant", "kind": "solve", "expected_answer": "13/32 > 10/11", "require_tir": True},
        ],
    )
    assert not cmp_flipped["verified"]
    assert cmp_flipped["reject_reason"] == "BadTir", cmp_flipped

    # Optional sanity check on known defect rows if local gold dump exists
    gold_path = Path("out/qedx_dialogue_gold/dialogues.jsonl")
    if gold_path.exists():
        sample_checked = 0
        with gold_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                if sample_checked >= 25:
                    break
                row = json.loads(line)
                if "messages" in row and "turn_specs" in row:
                    rep = qedx.verify_dialogue(row["messages"], row["turn_specs"])
                    assert isinstance(rep["verified"], bool)
                    sample_checked += 1
        assert sample_checked > 0
    print("OK qedx.verify_dialogue Python anti-hack")


if __name__ == "__main__":
    test_live_tir_score_prm()
    test_rlvr_curriculum_antihack_and_sliding_window()
    test_mastery_distill_gating_and_retry_coaching()
    test_verify_dialogue_python_antihack()
    print("ALL GATE G2 PYTHON ANTI-HACK TESTS PASSED")
