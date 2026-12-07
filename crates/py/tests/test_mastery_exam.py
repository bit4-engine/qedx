"""4-Scenario E2E Verification Suite for Diagnostic Tutor, Zero-Copy Drill & MasteryExamSession."""

from __future__ import annotations

import qedx
from qedx import MasteryExamSession, diagnose_and_coach, generate_drill, prompt_fingerprint


def _base_problem() -> dict:
    return {
        "id": 0,
        "domain": "math",
        "family": "diff_dense",
        "difficulty_tier": 3,
        "prompt": "Compute the first derivative d/dx (x^3 + 5*x^2 - 7*x + 2).",
        "final_answer": "3*x^2 + 10*x - 7",
    }


def _assert_coach_clean(coach: dict, ref_answer: str) -> None:
    for key in (
        "needs_coaching",
        "error_kind",
        "first_error_step",
        "diagnosis",
        "rule_tip",
        "coach_prompt",
        "answer_leaked",
    ):
        assert key in coach, f"missing key {key}"
    assert coach["needs_coaching"] is True
    assert coach["answer_leaked"] is False, f"coach leaked answer: {coach}"
    assert len(coach["coach_prompt"].split()) <= 35, f"coach_prompt > 35 words: {coach['coach_prompt']}"
    assert "<think>" not in coach["coach_prompt"].lower()
    assert "\\boxed{" not in coach["coach_prompt"]
    assert ref_answer.replace(" ", "") not in coach["coach_prompt"].replace(" ", "")


def test_scenario_1_round1_untutored_pass() -> None:
    prob = _base_problem()
    sess = MasteryExamSession(prob, drill_count=6, seed=101)
    assert sess.current_prompt() == prob["prompt"]

    ev = sess.submit(
        "Apply power rule term by term:\nd/dx(x^3) = 3*x^2, d/dx(5*x^2) = 10*x, d/dx(-7*x + 2) = -7\n"
        "Therefore, 3*x^2 + 10*x - 7."
    )
    assert ev["correct"] is True
    assert ev["reward"] == 1.00
    assert ev["total_reward"] == 1.00
    assert ev["state"] == "DONE"
    assert ev["coach"] is None
    assert sess.passed_mastery is True
    assert sess.remediation_rounds_used == 0
    assert sess.current_prompt() is None
    assert len(sess.distill_records) == 0


def test_scenario_2_round1_fail_coach1_pass_and_all_k_drills_pass() -> None:
    for k in (6, 10):
        prob = _base_problem()
        sess = MasteryExamSession(prob, drill_count=k, seed=202 + k)
        bad_attempt = "Power rule mistake:\nWRONG_STEP_MARKER\nFinal answer: x^2 + 10*x - 7"

        ev1 = sess.submit(bad_attempt, steps=["x^3 + 5*x^2 - 7*x + 2", "x^2 + 10*x - 7"])
        assert ev1["correct"] is False
        assert ev1["reward"] == -0.25
        assert ev1["total_reward"] == -0.25
        assert ev1["state"] == "COACHING"
        coach = ev1["coach"]
        _assert_coach_clean(coach, prob["final_answer"])
        assert coach["error_kind"] == "DerivativeRuleError"
        assert sess.current_prompt() == coach["coach_prompt"]

        clean_coach_resp = (
            "Power rule gives d/dx(x^3) = 3*x^2, d/dx(5*x^2) = 10*x, d/dx(-7*x) = -7.\n"
            f"Final answer: {prob['final_answer']}"
        )
        ev2 = sess.submit(clean_coach_resp)
        assert ev2["correct"] is True
        assert ev2["reward"] == 0.75
        assert ev2["total_reward"] == 0.50
        assert ev2["state"] == "DRILL"

        seen_drill_prompts: set[str] = {prob["prompt"]}
        for idx in range(k):
            target = sess.current_target()
            assert target is not None
            assert target["family"] == prob["family"]
            assert target["prompt"] not in seen_drill_prompts, f"duplicate drill prompt #{idx}"
            seen_drill_prompts.add(target["prompt"])

            ev_d = sess.submit(f"Stepwise derivative:\n\\boxed{{{target['final_answer']}}}")
            assert ev_d["correct"] is True
            assert ev_d["total_reward"] <= 0.85 < 1.00
            if idx < k - 1:
                assert ev_d["state"] == "DRILL"
            else:
                assert ev_d["state"] == "DONE"

        sm = sess.summary()
        assert sm["passed_mastery"] is True
        assert sm["remediation_rounds_used"] == 1
        assert sm["drills_passed"] == k
        assert sm["drills_failed"] == 0
        assert 0.0 < sm["drill_bonus_earned"] <= 0.35
        assert sm["total_reward"] <= 0.85 < 1.00
        expected_total = 0.80 if k == 6 else 0.85
        assert abs(sm["total_reward"] - expected_total) < 1e-6

        # Context Distillation check: 1 coached solution + K drill solutions, ZERO failed attempt / coach traces
        assert sm["distill_count"] == 1 + k
        for rec in sess.distill_records:
            assert "WRONG_STEP_MARKER" not in rec["response"]
            assert coach["coach_prompt"] not in rec["prompt"]
            assert coach["coach_prompt"] not in rec["response"]
            assert "<think>" not in rec["response"].lower()
            assert qedx.is_equiv(rec["final_answer"], prob["final_answer"]) is False or rec["source"] == "coach_distill_round_1"


def test_scenario_3_round1_fail_coach1_fail() -> None:
    prob = _base_problem()
    sess = MasteryExamSession(prob, drill_count=6, seed=303)

    ev1 = sess.submit("Final answer: x^2 + 10*x")
    assert ev1["correct"] is False
    assert ev1["reward"] == -0.25
    assert ev1["state"] == "COACHING"

    ev2 = sess.submit("Final answer: 2*x + 10")
    assert ev2["correct"] is False
    assert ev2["reward"] == -0.50
    assert ev2["total_reward"] == -0.75
    assert ev2["state"] == "DONE"
    assert sess.passed_mastery is False
    assert len(sess.distill_records) == 0


def test_scenario_4_drill_fail_triggers_round2_and_respects_caps() -> None:
    prob = {
        "id": 1,
        "domain": "math",
        "family": "v07_combinatorics",
        "difficulty_tier": 3,
        "prompt": "Compute C(8, 3).",
        "final_answer": "56",
    }
    sess = MasteryExamSession(prob, drill_count=6, max_remediation_rounds=2, seed=404)

    # Round 1 fail -> -0.25
    ev1 = sess.submit("Final answer: -56", steps=["8!/(3!*5!)", "-56"])
    assert ev1["correct"] is False
    assert ev1["reward"] == -0.25
    assert ev1["coach"]["error_kind"] == "SignError"
    _assert_coach_clean(ev1["coach"], prob["final_answer"])

    # Coach 1 pass -> +0.75 -> Wave 1 drills (6 prompts)
    ev2 = sess.submit("Answer: 56")
    assert ev2["correct"] is True
    assert ev2["reward"] == 0.75
    assert ev2["state"] == "DRILL"

    wave1_first = sess.current_target()
    assert wave1_first is not None
    # Pass first 2 drills (+0.05 + +0.05 = +0.10), then fail 3rd drill (-0.10)
    ev_d0 = sess.submit(f"Result: {wave1_first['final_answer']}")
    assert ev_d0["reward"] == 0.05
    wave1_second = sess.current_target()
    assert wave1_second is not None
    ev_d1 = sess.submit(f"Result: {wave1_second['final_answer']}")
    assert ev_d1["reward"] == 0.05

    wave1_third = sess.current_target()
    assert wave1_third is not None
    ev_d2 = sess.submit("Result: 0", steps=["bad step", "0"])
    assert ev_d2["correct"] is False
    assert ev_d2["reward"] == -0.10
    assert ev_d2["state"] == "COACHING"
    assert sess.remediation_rounds_used == 2
    _assert_coach_clean(ev_d2["coach"], wave1_third["final_answer"])

    # Coach Round 2 pass -> base +0.50 (clamped cleanly so total <= 0.85) + Wave 2 drills!
    ev_c2 = sess.submit(f"Corrected derivation\nFinal answer: {wave1_third['final_answer']}")
    assert ev_c2["correct"] is True
    assert 0.0 < ev_c2["reward"] <= 0.50
    assert ev_c2["total_reward"] <= 0.85 < 1.00
    assert ev_c2["state"] == "DRILL"

    # Verify Wave 2 drills have ZERO overlap with initial + Wave 1 prompts & complete wave 2
    seen_so_far = {
        prompt_fingerprint(prob["prompt"]),
        prompt_fingerprint(wave1_first["prompt"]),
        prompt_fingerprint(wave1_second["prompt"]),
        prompt_fingerprint(wave1_third["prompt"]),
    }
    wave2_seen = set()
    for _ in range(6):
        dt = sess.current_target()
        assert dt is not None
        fp = prompt_fingerprint(dt["prompt"])
        assert fp not in seen_so_far, "Wave 2 repeated an earlier prompt!"
        assert fp not in wave2_seen, "Wave 2 had duplicate!"
        wave2_seen.add(fp)
        ev_w2 = sess.submit(f"Final answer: {dt['final_answer']}")
        assert ev_w2["total_reward"] <= 0.85 < 1.00

    sm = sess.summary()
    assert sm["state"] == "DONE"
    assert sm["passed_mastery"] is True
    assert sm["remediation_rounds_used"] == 2
    assert sm["drill_bonus_earned"] <= 0.35
    assert sm["total_reward"] <= 0.85 < 1.00
    # 2 coached solves + 2 Wave-1 drills + 6 Wave-2 drills = 10 clean single-turn distill examples
    assert sm["distill_count"] == 10

    # Also test max_remediation_rounds cap: another failure after round 2 cannot open round 3
    sess_cap = MasteryExamSession(prob, drill_count=5, max_remediation_rounds=2, seed=505)
    sess_cap.submit("Answer: 1")
    sess_cap.submit("Answer: 56")
    # Fail drill #1 -> opens remediation round 2
    sess_cap.submit("Answer: 1")
    d2_tgt = sess_cap.current_target()
    assert sess_cap.remediation_rounds_used == 2
    sess_cap.submit(f"Answer: {d2_tgt['final_answer']}")
    # Fail Wave-2 drill -> must NOT open remediation round 3
    ev_no_r3 = sess_cap.submit("Answer: 1")
    assert ev_no_r3["state"] == "DRILL"
    assert ev_no_r3["coach"] is None
    assert sess_cap.remediation_rounds_used == 2


def test_direct_python_c_abi_helpers() -> None:
    rep = diagnose_and_coach(
        "Convert 36 km/h to m/s",
        "10 m/s",
        "36 m/s",
        steps=["36 km/h", "36 m/s"],
        family="phys_units_dense",
        domain="physics",
    )
    assert rep["needs_coaching"] is True
    assert rep["error_kind"] == "UnitMismatch"
    assert rep["answer_leaked"] is False

    drills = generate_drill("partial_fractions", difficulty_tier=3, count=6, seed=888)
    assert len(drills) == 6
    assert len({prompt_fingerprint(d["prompt"]) for d in drills}) == 6


if __name__ == "__main__":
    test_scenario_1_round1_untutored_pass()
    test_scenario_2_round1_fail_coach1_pass_and_all_k_drills_pass()
    test_scenario_3_round1_fail_coach1_fail()
    test_scenario_4_drill_fail_triggers_round2_and_respects_caps()
    test_direct_python_c_abi_helpers()
    print("ALL 4 MASTERY EXAM SCENARIOS + C-ABI HELPERS PASSED")
