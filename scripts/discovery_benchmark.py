"""CLI runner for qedx's frozen Scientific Discovery Contract v1 (`discovery_episode.v1`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qedx.discovery import (
    TaskFamily,
    audit_discovery_suite,
    audit_wl_vs_exact_collisions,
    build_cross_context_matrix,
    build_discovery_suite,
    build_orthogonal_ood_axes,
    compute_5d_novelty_curve,
    compute_novelty_curve,
    measure_knapsack_trap_gap,
    ref_verify_abstention,
    ref_verify_law_proposal,
    run_baseline_comparison,
    run_leakage_classifier_audit,
    verify_abstention,
    verify_causal_twins,
    verify_law_proposal,
)


def _cross_check_ref_verifier(episodes: list) -> dict[str, int]:
    checked = 0
    mismatches = 0
    for ep in episodes:
        d = ep.to_dict()
        if ep.public_view.task_family == TaskFamily.SCIENTIFIC_UNCERTAINTY.value:
            for ab in (True, False):
                s1 = verify_abstention(ep, ab).final_status
                s2 = ref_verify_abstention(d, ab)
                checked += 1
                if s1 != s2:
                    mismatches += 1
        elif ep.public_view.task_family in (
            TaskFamily.LAW_DISCOVERY.value,
            TaskFamily.HYPOTHESIS_ELIMINATION.value,
        ):
            gt = ep.hidden_world.ground_truth_expr
            s1 = verify_law_proposal(ep, gt).final_status
            s2 = ref_verify_law_proposal(d, gt)
            checked += 1
            if s1 != s2:
                mismatches += 1
            if ep.public_view.candidate_hypotheses:
                alt = ep.public_view.candidate_hypotheses[0].expression
                a1 = verify_law_proposal(ep, alt).final_status
                a2 = ref_verify_law_proposal(d, alt)
                checked += 1
                if a1 != a2:
                    mismatches += 1
    return {"checked": checked, "mismatches": mismatches}


def main() -> int:
    parser = argparse.ArgumentParser(description="Run qedx Scientific Discovery Contract v1 Benchmark")
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("out/discovery_benchmark_report.json"),
    )
    parser.add_argument("--strict", action="store_true")
    args = parser.parse_args()

    episodes = build_discovery_suite(seed=args.seed)
    suite_audit = audit_discovery_suite(episodes)
    leak_audit = run_leakage_classifier_audit(episodes, seed=args.seed)
    dp_gap = measure_knapsack_trap_gap()
    novelty_curve = compute_novelty_curve((1_000, 10_000, 100_000), seed=args.seed)
    ref_xcheck = _cross_check_ref_verifier(episodes)
    baselines = run_baseline_comparison(episodes, seed=args.seed)
    wl_audit = audit_wl_vs_exact_collisions(n_graphs=1000, seed=args.seed)
    twins = verify_causal_twins(n_samples=8000, seed=args.seed)
    cc_matrix = build_cross_context_matrix()
    ood_axes = build_orthogonal_ood_axes()
    curve_5d = compute_5d_novelty_curve((1_000, 10_000, 100_000), seed=args.seed)

    print("### `qedx.discovery` Contract v1 Suite Audit (`discovery_episode.v1`)")
    print()
    print(f"- **Total episodes:** {suite_audit['total_episodes']} (open-ended: {suite_audit['open_ended_episodes']})")
    print(f"- **Information firewall leaks:** **{suite_audit['firewall_leaks']}**")
    print(f"- **Task families covered:** **{suite_audit['families_covered']} / 7**")
    print(f"- **Isomorphism classes covered:** **{suite_audit['isomorphism_classes_covered']} / 14**")
    print(
        f"- **OOD compositional split disjoint:** **{suite_audit['ood_disjoint_verified']}** "
        f"(ID={suite_audit['id_isomorphism_count']} vs OOD={suite_audit['ood_holdout_isomorphism_count']})"
    )
    print(
        f"- **Unique structural signatures / causal DAGs:** "
        f"{suite_audit['unique_structural_signatures']} / {suite_audit['unique_causal_dags']}"
    )
    print(
        f"- **Anonymized (`LSR-Transform`) / Underdetermined:** "
        f"{suite_audit['anonymized_episodes']} / {suite_audit['underdetermined_episodes']}"
    )
    print(
        f"- **Independent reference verifier cross-check:** "
        f"{ref_xcheck['checked']} checks, **{ref_xcheck['mismatches']} mismatches**"
    )
    print()
    print("### Empirical Metadata Leakage Classifier")
    print()
    ca = leak_audit["candidate_idx_audit"]
    aa = leak_audit["anonymized_metadata_audit"]
    cn = leak_audit["canary_leak_detector"]
    print(
        f"- **Candidate-index shortcut:** CV acc=`{ca['cv_accuracy']:.3f}` (chance=`{ca['chance_baseline']:.3f}`), "
        f"`cid_MI={ca['candidate_id_mi_bits']:.4f} bits`, `cdesc_MI={ca['candidate_desc_mi_bits']:.4f} bits`"
    )
    print(
        f"- **Anonymized metadata -> isomorphism:** CV acc=`{aa['cv_accuracy']:.3f}` "
        f"(chance=`{aa['chance_baseline']:.3f}`), `eid_MI={aa['episode_id_prefix_mi_bits']:.4f} bits`"
    )
    print(
        f"- **Deliberate leak canary:** CV acc=`{cn['injected_leak_cv_accuracy']:.3f}` "
        f"(detected=`{cn['canary_detected']}`) | **Audit passed=`{leak_audit['passed']}`**"
    )
    print()
    print("### Non-Myopic Exact DP vs Greedy `EIG/cost` (2-Step Knapsack Trap)")
    print()
    print(
        f"- **Myopic `EIG/cost`:** `{dp_gap['myopic_bits']:.4f}` bits | "
        f"**Exact DP:** `{dp_gap['dp_bits']:.4f}` bits | "
        f"**Gap:** **`{dp_gap['gap_bits']:.4f}` bits (`{dp_gap['gap_pct']:.1f}%`)** "
        f"({dp_gap['dp_memo_states']} memoized belief states)"
    )
    print()
    print("### Procedural Structural Novelty Curve (`1K -> 10K -> 100K`)")
    print()
    print("| N Episodes | Unique AST | Unique DAG | Unique Composite | Unique Ratio | Marginal Novelty |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for row in novelty_curve["curve"]:
        print(
            f"| {row['n_episodes']:,} | {row['unique_ast_signatures']:,} "
            f"| {row['unique_causal_dags']:,} | {row['unique_composite_topologies']:,} "
            f"| {row['unique_ratio_pct']:.2f}% | {row['marginal_novelty_pct']:.2f}% |"
        )
    print()
    print()
    print("### ADMG / Multi-Node SCM Extension (Exact Canonicalization, Twins & 5D Curve)")
    print()
    print(
        f"- **WL-2 vs Exact Canonicalization (`{wl_audit['n_graphs']}` graphs):** "
        f"exact=`{wl_audit['exact_unique_classes']}`, wl2=`{wl_audit['wl2_unique_classes']}`, "
        f"wl2_collisions=`{wl_audit['wl2_collision_buckets']}`, "
        f"relabel_failures=`{wl_audit['relabeling_invariance_failures']}/{wl_audit['relabeling_invariance_checked']}`"
    )
    print(
        f"- **Causal Twins (identical full joint dist, distinct `do()`):** "
        f"**`{twins['pairs_passed']}/{twins['pairs_total']}` passed** "
        f"(non-Gaussian canary detected=`{twins['non_gaussian_canary']['detected']}`, "
        f"KS=`{twins['non_gaussian_canary']['sliced_ks_max']}`)"
    )
    print(
        f"- **Cross-Context Matrix (`Units x Domains x Observability`):** "
        f"`{cc_matrix['total_context_cells']}` cells (`{cc_matrix['mechanism_domain_pairs']}` mechanism-domain pairs x `{cc_matrix['unit_systems']}` units x `{cc_matrix['observability_regimes']}` obs)"
    )
    print(
        f"- **3 Orthogonal OOD Axes:** `{ood_axes['orthogonal_cells']}` cells "
        f"(disjoint: causal=`{ood_axes['axis_causal_disjoint']}`, mech=`{ood_axes['axis_mechanism_disjoint']}`, strat=`{ood_axes['axis_strategy_disjoint']}`)"
    )
    print()
    print("| N Worlds | Unique AST | Unique Exact ADMG | Unique Mechanisms | Unique ACE Behaviors | Unique Strategies |")
    print("| :---: | :---: | :---: | :---: | :---: | :---: |")
    for row in curve_5d["curve"]:
        print(
            f"| {row['n_episodes']:,} | {row['unique_ast']:,} "
            f"| {row['unique_admg_canonical']:,} | {row['unique_mechanisms']:,} "
            f"| {row['unique_interventional_behaviors']:,} | {row['unique_strategies']:,} |"
        )
    print()
    print("### Sanity Baseline Comparison (Strictly `PublicView` + `PublicSimulatorProxy`)")
    print()
    print("| Agent | Score | OOD Score | EIG Efficiency | True Law | Spurious Caught | Correct Abstain | False Certainty |")
    print("| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |")
    for name, m in baselines.items():
        print(
            f"| `{name}` | {m['mean_discovery_score']:.3f} | {m['ood_compositional_score']:.3f} "
            f"| {m['mean_eig_efficiency']:.3f} | {m['true_law_discovered']} "
            f"| {m['spurious_fit_caught']} | {m['correct_abstentions']} | {m['false_certainty']} |"
        )

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(
            {
                "seed": args.seed,
                "suite_audit": suite_audit,
                "leakage_audit": leak_audit,
                "myopic_vs_dp_gap": dp_gap,
                "novelty_curve": novelty_curve,
                "ref_verifier_crosscheck": ref_xcheck,
                "admg_scm": {
                    "wl_vs_exact": wl_audit,
                    "causal_twins": twins,
                    "cross_context": cc_matrix,
                    "orthogonal_ood_axes": ood_axes,
                    "novelty_curve_5d": curve_5d,
                },
                "baselines": baselines,
                "sample_public_view": episodes[0].export_public_only(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote JSON report to {args.report}")

    if args.strict:
        bayes = baselines["ClosedLibrarySanityAgent"]
        rand = baselines["RandomDesignAgent"]
        overc = baselines["OverconfidentGuessAgent"]
        spurious = baselines["SpuriousTaylorAgent"]
        ok = (
            suite_audit["firewall_leaks"] == 0
            and suite_audit["families_covered"] == 7
            and suite_audit["isomorphism_classes_covered"] == 14
            and suite_audit["ood_disjoint_verified"]
            and leak_audit["passed"]
            and ref_xcheck["mismatches"] == 0
            and wl_audit["exact_invariance_ok"]
            and twins["all_passed"]
            and ood_axes["axis_causal_disjoint"]
            and ood_axes["axis_mechanism_disjoint"]
            and ood_axes["axis_strategy_disjoint"]
            and dp_gap["dp_bits"] > dp_gap["myopic_bits"]
            and novelty_curve["curve"][-1]["unique_composite_topologies"] > novelty_curve["curve"][0]["unique_composite_topologies"]
            and curve_5d["curve"][-1]["unique_admg_canonical"] > 2_000
            and curve_5d["curve"][-1]["unique_strategies"] >= 50
            and bayes["mean_discovery_score"] > rand["mean_discovery_score"]
            and bayes["mean_eig_efficiency"] > rand["mean_eig_efficiency"]
            and bayes["correct_abstentions"] == suite_audit["underdetermined_episodes"]
            and overc["false_certainty"] == suite_audit["underdetermined_episodes"]
            and spurious["spurious_fit_caught"] >= 1
        )
        if not ok:
            print("STRICT CHECK FAILED!")
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
