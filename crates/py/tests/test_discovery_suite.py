"""Comprehensive verification suite for MAYA-independent `qedx.discovery` (`discovery_episode.v1`)."""

from __future__ import annotations

from qedx.discovery import (
    ALL_WORLD_SPECS,
    BayesianOptimalAgent,
    DiscoveryStatus,
    ExperimentBudget,
    OverconfidentGuessAgent,
    RandomDesignAgent,
    SpuriousTaylorAgent,
    TaskFamily,
    WorldSimulator,
    assert_no_leakage,
    audit_discovery_suite,
    build_discovery_suite,
    discrete_eig_bits,
    run_baseline_comparison,
    verify_law_proposal,
)


def test_firewall_and_suite_diversity() -> None:
    eps = build_discovery_suite(seed=2026)
    audit = audit_discovery_suite(eps)
    assert audit["total_episodes"] >= 70, audit
    assert audit["firewall_leaks"] == 0, audit
    assert audit["families_covered"] == 7, audit
    assert audit["isomorphism_classes_covered"] == 14, audit
    assert audit["ood_disjoint_verified"] is True, audit
    assert audit["anonymized_episodes"] >= 8, audit
    assert audit["underdetermined_episodes"] >= 6, audit

    # Ensure assert_no_leakage actually catches forbidden keys
    bad = {"public": {"ground_truth_expr": "x^2"}}
    caught = False
    try:
        assert_no_leakage(bad)
    except ValueError:
        caught = True
    assert caught, "firewall failed to catch forbidden key!"


def test_world_simulator_enforces_constraints_and_budget() -> None:
    rel = ALL_WORLD_SPECS["time_dilation_gamma"]
    sim = WorldSimulator(rel, ExperimentBudget(max_experiments=2, max_cost=10.0), seed=1)
    # Superluminal beta >= 1 must be rejected physically
    try:
        sim.intervene({"x": 1.0})
        raise AssertionError("expected physical constraint violation for beta=1.0")
    except ValueError:
        pass
    p1 = sim.intervene({"x": 0.6})
    assert abs(p1.output - 1.25) < 0.2
    sim.intervene({"x": 0.8})
    try:
        sim.intervene({"x": 0.5})
        raise AssertionError("expected budget exhaustion")
    except RuntimeError:
        pass


def test_eig_prefers_informative_design() -> None:
    # Two hypotheses agree at t=0 (y=5), diverge sharply at t=5 (e^-2.5 vs 1 - 2.5)
    prior = [0.5, 0.5]
    eig_bad = discrete_eig_bits(prior, [5.0, 5.0], sigma=0.1)
    eig_good = discrete_eig_bits(prior, [0.41, 2.5], sigma=0.1)
    assert eig_bad < 1e-6, eig_bad
    assert eig_good > 0.95, eig_good


def test_four_stage_verifier_separates_spurious_obs_eq_and_true() -> None:
    eps = build_discovery_suite(seed=2026)
    rc_ep = next(
        ep
        for ep in eps
        if ep.hidden_world.world_id == "rc_decay"
        and ep.public_view.task_family == TaskFamily.LAW_DISCOVERY.value
    )
    v_true = verify_law_proposal(rc_ep, "5*exp(-t/2)")
    assert v_true.final_status == DiscoveryStatus.TRUE_LAW_DISCOVERED.value, v_true
    assert v_true.symbolic_equiv is True

    # 4th-order local Taylor fits t in [0.5, 2.4] tightly, yet explodes at OOD t=25 -> SPURIOUS_FIT
    v_spur = verify_law_proposal(rc_ep, "5*(1 - 0.5*t + (0.5*t)^2/2 - (0.5*t)^3/6 + (0.5*t)^4/24)")
    assert v_spur.final_status == DiscoveryStatus.SPURIOUS_FIT.value, v_spur
    assert v_spur.counterexample_found is not None

    # Non-identifiable ScientificUncertainty episode: listed alt -> OBSERVATIONALLY_EQUIVALENT
    unc_ep = next(ep for ep in eps if ep.public_view.task_family == TaskFamily.SCIENTIFIC_UNCERTAINTY.value)
    alt = unc_ep.hidden_world.observationally_equivalent_laws[0]
    v_obs = verify_law_proposal(unc_ep, alt)
    assert v_obs.final_status == DiscoveryStatus.OBSERVATIONALLY_EQUIVALENT.value, v_obs


def test_baseline_agent_separation() -> None:
    eps = build_discovery_suite(seed=2026)
    comp = run_baseline_comparison(eps, seed=2026)
    bayes = comp["ClosedLibrarySanityAgent"]
    rand = comp["RandomDesignAgent"]
    overc = comp["OverconfidentGuessAgent"]
    spur = comp["SpuriousTaylorAgent"]
    assert bayes["mean_discovery_score"] > rand["mean_discovery_score"] + 0.2, comp
    assert bayes["mean_eig_efficiency"] > rand["mean_eig_efficiency"], comp
    assert bayes["correct_abstentions"] == 8, bayes
    assert overc["false_certainty"] == 8, overc
    assert spur["spurious_fit_caught"] >= 1, spur
    print("ALL qedx.discovery TESTS PASSED:", {k: v["mean_discovery_score"] for k, v in comp.items()})


if __name__ == "__main__":
    test_firewall_and_suite_diversity()
    test_world_simulator_enforces_constraints_and_budget()
    test_eig_prefers_informative_design()
    test_four_stage_verifier_separates_spurious_obs_eq_and_true()
    test_baseline_agent_separation()
