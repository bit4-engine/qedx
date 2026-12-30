"""Contract freeze & stabilization tests for `qedx.discovery` (`discovery_episode.v1`)."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from qedx.discovery import (
    ALL_WORLD_SPECS,
    ExperimentBudget,
    PublicSimulatorProxy,
    TaskFamily,
    WorldSimulator,
    build_discovery_suite,
    compute_novelty_curve,
    measure_knapsack_trap_gap,
    ref_verify_abstention,
    ref_verify_law_proposal,
    run_leakage_classifier_audit,
    verify_abstention,
    verify_law_proposal,
)

REPO_ROOT = Path(__file__).resolve().parents[3]
FIXTURES = REPO_ROOT / "tests" / "fixtures" / "discovery_v1_golden.jsonl"


def _pub_digest(pub: dict) -> str:
    raw = json.dumps(pub, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()[:16]


def test_opaque_ids_and_proxy_encapsulation() -> None:
    eps = build_discovery_suite(seed=2026)
    for ep in eps:
        eid = ep.public_view.episode_id
        assert eid.startswith("ep_") and len(eid) == 15, eid
        assert ep.hidden_world.world_id not in eid, (eid, ep.hidden_world.world_id)
        if ep.public_view.task_family in (
            TaskFamily.LAW_DISCOVERY.value,
            TaskFamily.CROSS_DOMAIN_TRANSFER.value,
        ):
            assert ep.public_view.candidate_hypotheses == [], ep.public_view.episode_id
        for c in ep.public_view.candidate_hypotheses:
            assert c.hypothesis_id.startswith("h_"), c.hypothesis_id
            assert "true" not in c.hypothesis_id.lower()
            assert "true" not in c.description.lower()

    sim = WorldSimulator(ALL_WORLD_SPECS["rc_decay"], ExperimentBudget(2, 10.0), seed=1)
    proxy = PublicSimulatorProxy(sim)
    for hidden_attr in ("_world", "true_parameters", "ground_truth_expr", "predict_noiseless"):
        assert not hasattr(proxy, hidden_attr), f"proxy leaked {hidden_attr}"
    pt = proxy.intervene({"t": 1.0})
    assert pt.is_intervention is True and proxy.experiments_used == 1


def test_empirical_leakage_classifier_and_canary() -> None:
    eps = build_discovery_suite(seed=2026)
    rep = run_leakage_classifier_audit(eps, seed=2026)
    assert rep["passed"] is True, rep
    assert rep["candidate_idx_audit"]["candidate_id_mi_bits"] == 0.0, rep
    assert rep["candidate_idx_audit"]["candidate_desc_mi_bits"] == 0.0, rep
    assert rep["canary_leak_detector"]["canary_detected"] is True, rep


def test_non_myopic_dp_vs_myopic_knapsack_gap() -> None:
    gap = measure_knapsack_trap_gap()
    assert gap["dp_bits"] > gap["myopic_bits"] + 0.3, gap
    assert gap["gap_pct"] > 20.0, gap


def test_procedural_novelty_curve_1k_10k_100k() -> None:
    res = compute_novelty_curve((1_000, 10_000, 100_000), seed=2026)
    rows = res["curve"]
    assert len(rows) == 3
    assert rows[0]["n_episodes"] == 1_000
    assert rows[1]["n_episodes"] == 10_000
    assert rows[2]["n_episodes"] == 100_000
    assert rows[2]["unique_composite_topologies"] > rows[1]["unique_composite_topologies"] > rows[0]["unique_composite_topologies"]


def test_independent_reference_verifier_and_golden_fixtures() -> None:
    assert FIXTURES.exists(), f"missing golden fixture file: {FIXTURES}"
    lines = [ln.strip() for ln in FIXTURES.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 21, len(lines)
    fams = set()
    for ln in lines:
        rec = json.loads(ln)
        ep_dict = rec["episode"]
        pub = ep_dict["public_view"]
        assert _pub_digest(pub) == rec["public_sha256_16"], rec["episode_id"]
        fams.add(pub["task_family"])
        # Re-verify against independent reference verifier
        from qedx.discovery import DiscoveryEpisode
        ep = DiscoveryEpisode.from_dict(ep_dict)
        if pub["task_family"] == TaskFamily.SCIENTIFIC_UNCERTAINTY.value:
            s_main = verify_abstention(ep, True).final_status
            s_ref = ref_verify_abstention(ep_dict, True)
            assert s_main == s_ref == rec["expected_status"], (rec["episode_id"], s_main, s_ref)
        else:
            gt = ep.hidden_world.ground_truth_expr
            s_main = verify_law_proposal(ep, gt).final_status
            s_ref = ref_verify_law_proposal(ep_dict, gt)
            assert s_main == s_ref == rec["expected_status"], (rec["episode_id"], s_main, s_ref)
    assert len(fams) == 7, fams
    print("DISCOVERY CONTRACT V1 FREEZE TESTS PASSED (21/21 golden fixtures, 7/7 families)")


if __name__ == "__main__":
    test_opaque_ids_and_proxy_encapsulation()
    test_empirical_leakage_classifier_and_canary()
    test_non_myopic_dp_vs_myopic_knapsack_gap()
    test_procedural_novelty_curve_1k_10k_100k()
    test_independent_reference_verifier_and_golden_fixtures()
