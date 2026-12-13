"""Gate G4 verification: redesigned Stage 2 verbalizer (0-KV/cliche/compression gates)
and uncontaminated Stage 2 curriculum + 3-track exam_v2 builder."""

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
from build_dialogue_curriculum import LEVEL_ORDER, build_curriculum  # noqa: E402
from verbalize_dialogues import (  # noqa: E402
    PERSONA_HINTS,
    TUTOR_STYLE_HINTS,
    check_verbalizer_quality,
    compute_verbalizer_qc,
    verbalize_one,
)


def test_verbalizer_no_cliches_no_anaphora_compression_and_mixed_conclusions() -> None:
    # 1. Zero literal quoted catchphrases in PERSONA_HINTS / TUTOR_STYLE_HINTS
    for name, desc in list(PERSONA_HINTS.items()) + list(TUTOR_STYLE_HINTS.items()):
        assert "'" not in desc and '"' not in desc, f"quoted catchphrase leaked in {name}: {desc}"

    # 2. Pick a multi-turn L0/L1 skeleton and verify quality gates
    sk_list = qedx.generate_dialogues(level="L1", count=16, seed=88, trace_mode="pure_cot", include_replay=False)
    sk = next(d for d in sk_list if len(d["messages"]) >= 4 and d["turn_specs"][1]["kind"] == "solve")

    # DanglingAnaphora on turn >= 2 without numbers or '='
    bad_anaphora = json.loads(json.dumps(sk["messages"]))
    bad_anaphora[2]["content"] = "How would that result change if we swapped the constant sign?"
    assert check_verbalizer_quality(bad_anaphora, sk) == "DanglingAnaphora"

    # Explicit restatement passes anaphora gate
    ok_restate = json.loads(json.dumps(sk["messages"]))
    ok_restate[2]["content"] = f"For equation {sk['messages'][0]['content']} (value = 1), check consistency."
    assert check_verbalizer_quality(ok_restate, sk) is None

    # BannedCliche rejected
    bad_cliche = json.loads(json.dumps(sk["messages"]))
    bad_cliche[1]["content"] = "Great question! " + bad_cliche[1]["content"]
    assert check_verbalizer_quality(bad_cliche, sk) == "BannedCliche"

    # TokenBloat rejected
    bad_bloat = json.loads(json.dumps(sk["messages"]))
    bad_bloat[1]["content"] = ("explanatory prose padding word " * 45) + bad_bloat[1]["content"]
    assert check_verbalizer_quality(bad_bloat, sk) == "TokenBloat"

    # 3. Retry recovery from DanglingAnaphora inside verbalize_one
    calls: list[str] = []

    def mock_llm(_sys: str, u_prompt: str) -> str:
        calls.append(u_prompt)
        blocks = []
        for idx, (m, sp) in enumerate(zip(sk["messages"], sk["turn_specs"]), start=1):
            tag = f"[{sp['role'].upper()}_{(idx + 1) // 2}]"
            content = m["content"]
            if len(calls) == 1 and idx == 3:
                content = "Wait, what happens to that result under double scaling?"
            blocks.append(f"{tag}\n{content}")
        return "\n".join(blocks)

    rec, err = verbalize_one(sk, mock_llm, max_retries=1)
    assert err is None and rec is not None, f"expected recovery from DanglingAnaphora, got {err}"
    assert len(calls) == 2 and "DanglingAnaphora" in calls[1]

    # 4. QC report diversity check on varied non-cliche records
    openings = [
        "Factoring the quadratic numerator first,",
        "Rewriting both fractions over LCD 12,",
        "Checking dimensional units before solving,",
        "Isolating the linear term cleanly,",
        "Applying the derivative power rule,",
        "Balancing atom counts across the arrow,",
        "Evaluating the definite antiderivative at bounds,",
        "Testing candidate roots inside the radical,",
        "Converting km/h into SI m/s first,",
        "Row-reducing the augmented matrix stepwise,",
    ]
    sample_records = []
    for i, op in enumerate(openings):
        msgs = json.loads(json.dumps(sk["messages"]))
        msgs[1]["content"] = f"{op} {msgs[1]['content']}"
        sample_records.append({"skeleton_id": sk["skeleton_id"], "messages": msgs})
    qc = compute_verbalizer_qc(sample_records, {sk["skeleton_id"]: sk})
    assert qc["opening_4gram_diversity"] >= 0.80, qc
    assert qc["anaphora_rate"] == 0.0, qc
    assert qc["cliche_count"] == 0, qc
    assert qc["mean_token_ratio"] <= 1.35, qc


def test_stage2_mix_builder_and_3track_exam_v2_uncontaminated() -> None:
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        manifest = build_curriculum(
            out_dir=tmp,
            total=700,
            seed=42,
            exam_size=25,
            trace_mode="mixed",
            fmt="jsonl",
            verify_sample=0,
            stage2_mix=True,
            tir_ratio=0.38,
        )
        assert manifest["total_dialogues"] == 700, manifest
        assert manifest["verify_pass_rate"] == 1.0, manifest
        assert manifest["skeleton_id_collisions"] == 0, manifest
        assert manifest["exam_v2_contamination"] == 0, manifest
        assert manifest["tir_share"] >= 0.35, f"expected tir_share >= 0.35, got {manifest['tir_share']}"
        assert manifest["unique_families_total"] >= 45, manifest

        train_fps: set[int] = set()
        train_sigs: set[int] = set()
        train_sk_ids: set[int] = set()
        for lv in LEVEL_ORDER:
            for line in (tmp / f"stage_{lv}.jsonl").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                rec = json.loads(line)
                p0 = rec["messages"][0]["content"]
                train_fps.add(qedx.prompt_fingerprint(p0))
                train_sigs.add(qedx.normalized_math_signature(p0))
                assert rec["skeleton_id"] not in train_sk_ids
                train_sk_ids.add(rec["skeleton_id"])

        seen_exam_fps: set[int] = set()
        seen_exam_sigs: set[int] = set()
        for lv in LEVEL_ORDER:
            nt_rows = [json.loads(l) for l in (tmp / "exams" / f"exam_v2_nontir_{lv}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            tir_rows = [json.loads(l) for l in (tmp / "exams" / f"exam_v2_tir_{lv}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
            mt_rows = [json.loads(l) for l in (tmp / "exams" / f"exam_v2_multiturn_{lv}.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

            assert len(nt_rows) == 25, f"{lv} nontir={len(nt_rows)}"
            assert len(tir_rows) == 25, f"{lv} tir={len(tir_rows)}"
            assert len(mt_rows) == 25, f"{lv} mt={len(mt_rows)}"

            for ex in nt_rows:
                assert ex["verified"] is True
                assert "<c>" not in ex["response"]
                fp = qedx.prompt_fingerprint(ex["prompt"])
                sig = qedx.normalized_math_signature(ex["prompt"])
                assert fp not in train_fps and sig not in train_sigs
                assert fp not in seen_exam_fps and sig not in seen_exam_sigs
                seen_exam_fps.add(fp)
                seen_exam_sigs.add(sig)

            for ex in tir_rows:
                assert ex["verified"] is True
                assert "<c>" in ex["response"] and "</r>" in ex["response"]
                fp = qedx.prompt_fingerprint(ex["prompt"])
                sig = qedx.normalized_math_signature(ex["prompt"])
                assert fp not in train_fps and sig not in train_sigs
                assert fp not in seen_exam_fps and sig not in seen_exam_sigs
                seen_exam_fps.add(fp)
                seen_exam_sigs.add(sig)

            for mex in mt_rows:
                rep = qedx.verify_dialogue(mex["messages"], mex)
                assert rep["verified"] is True, f"{lv} multiturn exam failed verify: {rep}"
                assert rep["answer_leaked"] is False
                p0 = mex["messages"][0]["content"]
                fp = qedx.prompt_fingerprint(p0)
                sig = qedx.normalized_math_signature(p0)
                assert fp not in train_fps and sig not in train_sigs
                assert fp not in seen_exam_fps and sig not in seen_exam_sigs
                seen_exam_fps.add(fp)
                seen_exam_sigs.add(sig)

        print(
            f"GATE_G4_OK total={manifest['total_dialogues']} tir_share={manifest['tir_share']} "
            f"fams={manifest['unique_families_total']} exams=7x3x25 contamination=0"
        )


if __name__ == "__main__":
    test_verbalizer_no_cliches_no_anaphora_compression_and_mixed_conclusions()
    test_stage2_mix_builder_and_3track_exam_v2_uncontaminated()
    print("ALL GATE G4 SFT PIPELINE TESTS PASSED")
