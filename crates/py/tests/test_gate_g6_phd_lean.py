"""Gate G6 tests: 6 PhD families via Python/TIR, Lean 4 anti-hack RLVR bridge, and hybrid corpus."""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SCRIPTS_DIR = REPO_ROOT / "scripts"
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

import qedx  # noqa: E402
from qedx.lean_bridge import LeanVerifier  # noqa: E402
from qedx.rlvr import RLVRCurriculumLoop, RolloutItem  # noqa: E402
import build_hybrid_research_corpus as hcb  # noqa: E402

PHD_FAMILIES = [
    "phd_diffgeom_lie",
    "phd_func_analysis_ito",
    "phd_qft_second_quant",
    "phd_gr_statmech_rg",
    "phd_organomet_pericyclic",
    "phd_retrosynth_quantchem",
]


def test_phd_families_live_tir_and_forged_rejection() -> None:
    for fam in PHD_FAMILIES:
        samples = qedx.generate_samples(
            count=6,
            seed=202676,
            curriculum="grad",
            trace_mode="tir",
            families=[fam],
        )
        assert len(samples) >= 3, f"expected >= 3 TIR samples for {fam}, got {len(samples)}"
        for s in samples:
            assert s["family"] == fam
            assert "<c>" in s["response"] and "<r>" in s["response"]
            prm = qedx.score_prm([s["response"]], problem=s["prompt"], reference=s["final_answer"])
            assert float(prm["overall_score"]) >= 0.70, (fam, s, prm)

            # Forge <r> result -> must score 0.0
            r_start = s["response"].find("<r>")
            r_end = s["response"].find("</r>")
            forged = s["response"][: r_start + 3] + "999999" + s["response"][r_end:]
            bad = qedx.score_prm([forged], problem=s["prompt"], reference=s["final_answer"])
            assert float(bad["overall_score"]) == 0.0, (fam, forged, bad)
    print("OK 6 PhD families live TIR PRM + forged rejection")


def test_lean4_rlvr_antihack_and_runner() -> None:
    hdr = "theorem add_comm_nat (a b : Nat) : a + b = b + a"
    # Anti-hack rejects sorry/admit/axiom/native_decide/statement tamper even if runner returns True
    seen_wrapped: list[str] = []
    always_ok = LeanVerifier(
        runner=lambda src: (seen_wrapped.append(src) or True, "ok"),
        max_heartbeats=123_456,
    )
    for bad_proof in [
        f"{hdr} := by sorry",
        f"{hdr} := by admit",
        f"axiom helper : True\n{hdr} := Nat.add_comm a b",
        f"{hdr} := by native_decide",
        "theorem add_comm_nat (a b : Nat) : a = a := rfl",
        f"opaque magic : True\n{hdr} := Nat.add_comm a b",
        f"@[extern \"c_fake\"] constant magic : True\n{hdr} := Nat.add_comm a b",
        f"{hdr} := by exact?",
        f"local instance : Inhabited Empty := ⟨arbitrary⟩\n{hdr} := Nat.add_comm a b",
        f"theorem decoy : True := trivial\n{hdr} := Nat.add_comm a b",
        f"import EvilMod\n{hdr} := Nat.add_comm a b",
        f"attribute [simp] Nat.add_comm\n{hdr} := Nat.add_comm a b",
        f"run_cmd pure ()\n{hdr} := Nat.add_comm a b",
        f"initialize pure ()\n{hdr} := Nat.add_comm a b",
    ]:
        rep = always_ok.verify(hdr, bad_proof)
        assert not rep.verified and rep.reward == 0.0, (bad_proof, rep)
        assert rep.error_kind == "ProofHackAttempt", rep

    # Valid proof with passing runner earns reward 1.0 and receives verifier heartbeat preamble
    loop = RLVRCurriculumLoop(lean_verifier=always_ok)
    ok_res = loop.grade_rollout(
        RolloutItem(
            domain="math",
            rule_tags=["lean4"],
            expected_answer="",
            model_output=f"{hdr} := Nat.add_comm a b",
            lean_theorem_header=hdr,
        )
    )
    assert ok_res["reward"] == 1.0 and ok_res["outcome_ok"] is True, ok_res
    assert seen_wrapped and seen_wrapped[0].startswith("set_option maxHeartbeats 123456\n"), seen_wrapped

    # Without Lean installed and no runner, never fake a positive!
    no_lean = LeanVerifier(lean_bin="/nonexistent/lean")
    no_lean.lean_bin = None
    unavail = no_lean.verify(hdr, f"{hdr} := Nat.add_comm a b")
    assert not unavail.verified and unavail.reward == 0.0
    assert unavail.error_kind == "LeanNotInstalled", unavail

    # Live Lean 4 subprocess checks (when elan/lean is installed)
    live = LeanVerifier(timeout_seconds=20.0, max_heartbeats=200_000, max_memory_mb=2048)
    if live.lean_bin:
        r_ok = live.verify(hdr, f"{hdr} := Nat.add_comm a b")
        assert r_ok.verified and r_ok.reward == 1.0 and r_ok.backend == "lean_cli", r_ok
        bad_hdr = "theorem bad : 1 = 2"
        r_bad = live.verify(bad_hdr, f"{bad_hdr} := by rfl")
        assert not r_bad.verified and r_bad.reward == 0.0 and r_bad.error_kind == "LeanCompileError", r_bad
        sorry_rep = live.verify(hdr, f"{hdr} := by sorry")
        assert not sorry_rep.verified and sorry_rep.backend == "antihack", sorry_rep
        hb_hdr = "theorem heavy_decide : (List.range 400).sum = 79800"
        hb_capped = LeanVerifier(timeout_seconds=10.0, max_heartbeats=50, max_memory_mb=2048)
        r_hb = hb_capped.verify(hb_hdr, f"{hb_hdr} := by decide")
        assert not r_hb.verified and r_hb.reward == 0.0, r_hb
        print(f"OK live Lean 4 subprocess tests via {live.lean_bin}")
    print("OK LeanVerifier anti-hack + RLVRCurriculumLoop integration")


def test_hybrid_research_corpus_smoke() -> None:
    tmp = Path("/tmp/qedx_gate_g6_hybrid")
    if tmp.exists():
        shutil.rmtree(tmp)
    try:
        m = hcb.build_hybrid_corpus(out_dir=tmp, total=120, seed=7676)
        assert m["total_items"] >= 100, m
        assert m["exam_contamination"] == 0, m
        assert m["by_source"].get("qedx", 0) > 0, m
        assert m["by_source"].get("lean4", 0) > 0, m
        assert (tmp / "hybrid_train.jsonl").exists()
        assert (tmp / "hybrid_manifest.json").exists()
        print(f"OK hybrid corpus smoke: {m}")
    finally:
        if tmp.exists():
            shutil.rmtree(tmp)


if __name__ == "__main__":
    test_phd_families_live_tir_and_forged_rejection()
    test_lean4_rlvr_antihack_and_runner()
    test_hybrid_research_corpus_smoke()
    print("ALL GATE G6 PHD & LEAN4 TESTS PASSED")
