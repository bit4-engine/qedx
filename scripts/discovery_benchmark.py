"""CLI runner for qedx's MAYA-independent Scientific Discovery Benchmark (`discovery_episode.v1`)."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qedx.discovery import audit_discovery_suite, build_discovery_suite, run_baseline_comparison


def main() -> int:
    parser = argparse.ArgumentParser(description="Run qedx Scientific Discovery Benchmark v1")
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
    baselines = run_baseline_comparison(episodes, seed=args.seed)

    print("### `qedx.discovery` Suite Audit (`discovery_episode.v1`)")
    print()
    print(f"- **Total episodes:** {suite_audit['total_episodes']}")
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
    print()
    print("### Baseline Agent Comparison (Strictly `PublicView`-Only)")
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
                "baselines": baselines,
                "sample_public_view": episodes[0].export_public_only(),
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote JSON report to {args.report}")

    if args.strict:
        bayes = baselines["BayesianOptimalAgent"]
        rand = baselines["RandomDesignAgent"]
        overc = baselines["OverconfidentGuessAgent"]
        spurious = baselines["SpuriousTaylorAgent"]
        ok = (
            suite_audit["firewall_leaks"] == 0
            and suite_audit["families_covered"] == 7
            and suite_audit["isomorphism_classes_covered"] == 14
            and suite_audit["ood_disjoint_verified"]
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
