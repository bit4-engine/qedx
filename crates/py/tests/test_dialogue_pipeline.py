"""End-to-end verification for qedx L0..L6 dialogue curriculum, live TirSession gate,
held-out promotion exams, Mac zero-LLM builder, and async LLM verbalizer wrapper."""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import qedx  # noqa: E402
from build_dialogue_curriculum import build_curriculum  # noqa: E402
from verbalize_dialogues import (  # noqa: E402
    build_verbalizer_prompt,
    load_concept_cards,
    parse_turn_blocks,
    verbalize_one,
)

LEVELS = ["L0", "L1", "L2", "L3", "L4", "L5", "L6"]


def test_all_seven_levels_generate_and_pass_live_verify() -> None:
    total_tir_blocks = 0
    for idx, lv in enumerate(LEVELS):
        dialogues = qedx.generate_dialogues(
            level=lv, count=100, seed=777 + idx, trace_mode="mixed", include_replay=True
        )
        assert len(dialogues) == 100, f"{lv}: expected 100 dialogues, got {len(dialogues)}"
        for d in dialogues:
            rep = qedx.verify_dialogue(d["messages"], d)
            assert rep["verified"] is True, f"{lv} failed verify: {rep} | {d['id']} | {d['arc']}"
            assert rep["answer_leaked"] is False
            total_tir_blocks += int(rep["tir_blocks_total"])

        chatml_batch = qedx.generate_dialogues(
            level=lv, count=5, seed=777 + idx, trace_mode="mixed", fmt="chatml"
        )
        assert len(chatml_batch) == 5
        assert all("<|im_start|>user" in txt and "<|im_end|>" in txt for txt in chatml_batch)

    assert total_tir_blocks > 0, "expected live TirSession checks across generated dialogues"


def test_adversarial_dialogue_rejections() -> None:
    # 1. Drifted answer in What-If follow-up
    sample = qedx.generate_dialogues(
        level="L0", count=10, seed=101, trace_mode="pure_cot", include_replay=False
    )[0]
    bad_drift = json.loads(json.dumps(sample))
    bad_drift["messages"][-1]["content"] = "Wrong result.\n\\boxed{999999}"
    rep = qedx.verify_dialogue(bad_drift["messages"], bad_drift)
    assert rep["verified"] is False
    assert rep["reject_reason"] == "DriftAnswer", rep

    # 2. Leaked Socratic hint (uses a true L4 Socratic item)
    soc_list = qedx.generate_dialogues(
        level="L4", count=10, seed=202, trace_mode="pure_cot", include_replay=False
    )
    soc = next(d for d in soc_list if d["arc"] == "student_mistake_socratic")
    leak_val = soc["turn_specs"][1]["forbidden_leaks"][0]
    bad_leak = json.loads(json.dumps(soc))
    bad_leak["messages"][1]["content"] = f"The answer is clearly {leak_val}."
    rep_leak = qedx.verify_dialogue(bad_leak["messages"], bad_leak)
    assert rep_leak["verified"] is False
    assert rep_leak["answer_leaked"] is True
    assert rep_leak["reject_reason"] == "LeakedHint", rep_leak

    # 3. Fabricated <r> in TIR (caught by live stateful TirSession inside verify_dialogue)
    tir_list = qedx.generate_dialogues(
        level="L1", count=20, seed=303, trace_mode="tir", include_replay=False
    )
    tir_item = next(
        d for d in tir_list if any(sp.get("require_tir") for sp in d["turn_specs"])
    )
    bad_tir = json.loads(json.dumps(tir_item))
    t_idx = next(i for i, sp in enumerate(bad_tir["turn_specs"]) if sp.get("require_tir"))
    ans = bad_tir["turn_specs"][t_idx]["expected_answer"]
    bad_tir["messages"][t_idx]["content"] = f"<c>2 + 2</c><r>99999</r>\n\\boxed{{{ans}}}"
    rep_tir = qedx.verify_dialogue(bad_tir["messages"], bad_tir)
    assert rep_tir["verified"] is False
    assert rep_tir["reject_reason"] == "BadTir", rep_tir

    # 4. <think> leak
    bad_think = json.loads(json.dumps(sample))
    bad_think["messages"][1]["content"] = "<think>secret</think>\n" + bad_think["messages"][1]["content"]
    rep_think = qedx.verify_dialogue(bad_think["messages"], bad_think)
    assert rep_think["verified"] is False
    assert rep_think["reject_reason"] == "ThinkingTagLeak", rep_think

    # 5. Broken turn count
    rep_len = qedx.verify_dialogue(sample["messages"][:1], sample)
    assert rep_len["verified"] is False
    assert rep_len["reject_reason"] == "TurnMismatch", rep_len


def test_held_out_exams_disjoint() -> None:
    for idx, lv in enumerate(LEVELS):
        train = qedx.generate_dialogues(level=lv, count=50, seed=42 + idx, include_replay=False)
        fps = {qedx.prompt_fingerprint(d["messages"][0]["content"]) for d in train}
        exam = qedx.generate_level_exam(
            level=lv, count=30, seed=42 + idx, trace_mode="mixed", exclude_prompt_fps=fps
        )
        assert len(exam) == 30
        exam_fps = {qedx.prompt_fingerprint(ex["prompt"]) for ex in exam}
        assert len(fps.intersection(exam_fps)) == 0, f"{lv}: overlap detected"


def test_verbalizer_helpers_and_concept_cards() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        cards_path = Path(tmp) / "cards.jsonl"
        cards_path.write_text(
            json.dumps({"family": "exact_frac_chain", "card": "Find LCM of denominators before adding."}) + "\n",
            encoding="utf-8",
        )
        cards = load_concept_cards(cards_path)
        assert "exact_frac_chain" in cards

        sk_list = qedx.generate_dialogues(
            level="L0", count=10, seed=55, trace_mode="pure_cot", include_replay=False
        )
        sk = next(d for d in sk_list if d["turn_specs"][1]["kind"] == "solve")
        sys_p, user_p = build_verbalizer_prompt(sk, concept_card=cards.get(sk["family"]))
        assert "[USER_1]" in user_p and "[ASSISTANT_1]" in user_p
        assert "STRICT OUTPUT FORMAT RULES" in sys_p

        # Mock LLM fails once (drift), receives feedback, then emits exact delimited natural turns
        calls: list[str] = []

        def mock_llm(_sys: str, u_prompt: str) -> str:
            calls.append(u_prompt)
            blocks = []
            for idx, (m, sp) in enumerate(zip(sk["messages"], sk["turn_specs"]), start=1):
                tag = f"[{sp['role'].upper()}_{(idx + 1) // 2}]"
                content = m["content"]
                if len(calls) == 1 and sp["role"] == "assistant":
                    content = "Guessing wrong answer.\n\\boxed{99999}"
                blocks.append(f"{tag}\n{content}")
            return "\n".join(blocks)

        rec, err = verbalize_one(sk, mock_llm, concept_card=cards.get(sk["family"]), max_retries=1)
        assert err is None and rec is not None, f"mock verbalize failed: {err}"
        assert len(calls) == 2 and "DriftAnswer" in calls[1]
        assert parse_turn_blocks("\n".join(f"[{sp['role'].upper()}_{(i+1)//2}] hi" for i, sp in enumerate(sk["turn_specs"])), sk["turn_specs"]) is not None


def test_mac_curriculum_builder_smoke() -> None:
    tmp = Path("/tmp/qedx_dialogue_smoke")
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        manifest = build_curriculum(
            out_dir=tmp,
            total=700,
            seed=42,
            exam_size=20,
            trace_mode="mixed",
            fmt="both",
            verify_sample=0,
        )
        assert manifest["total_dialogues"] == 700
        assert manifest["verify_pass_rate"] == 1.0
        assert manifest["verified_checked"] == 700
        for lv in LEVELS:
            assert (tmp / f"stage_{lv}.jsonl").exists()
            assert (tmp / f"stage_{lv}.chatml").exists()
            assert (tmp / "exams" / f"exam_{lv}.jsonl").exists()
        print(
            f"MAC_BUILDER_BENCH total={manifest['total_dialogues']} "
            f"dps={manifest['overall_dialogues_per_sec']} "
            f"verified={manifest['verified_passed']}/{manifest['verified_checked']}"
        )
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


if __name__ == "__main__":
    test_all_seven_levels_generate_and_pass_live_verify()
    test_adversarial_dialogue_rejections()
    test_held_out_exams_disjoint()
    test_verbalizer_helpers_and_concept_cards()
    test_mac_curriculum_builder_smoke()
    print("ALL DIALOGUE PIPELINE TESTS PASSED")
