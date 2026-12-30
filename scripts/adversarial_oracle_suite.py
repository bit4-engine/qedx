"""CLI runner for qedx's MAYA-independent adversarial & metamorphic differential oracle suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qedx.audit import (
    VerdictKind,
    analyze_structural_novelty,
    format_ball_audit_markdown,
    format_novelty_markdown,
    format_scorecard_markdown,
    run_ball64_mpmath_audit,
    summarize_episodes,
)
from qedx.audit.generators import generate_all_episodes, verify_mutant_canaries
from qedx.audit.oracles import available_oracles

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description="Run qedx adversarial differential oracle audit")
    parser.add_argument("--seed", type=int, default=2026, help="Deterministic RNG seed")
    parser.add_argument("--scale", choices=("small", "medium", "large"), default="medium")
    parser.add_argument(
        "--report",
        type=Path,
        default=Path("out/adversarial_audit_report.json"),
        help="Path for JSON audit report",
    )
    parser.add_argument(
        "--record-regressions",
        type=Path,
        default=None,
        help="Optional JSONL path to append newly discovered FALSE_ACCEPT/FALSE_REJECT episodes",
    )
    parser.add_argument(
        "--strict",
        action="store_true",
        help="Exit non-zero on any FALSE_ACCEPT, Ball64 enclosure/tightness violation, or surviving mutant",
    )
    args = parser.parse_args()

    print("Available independent oracles:", available_oracles())
    episodes = generate_all_episodes(seed=args.seed, scale=args.scale, include_ball_audit=False)
    ball_eps, ball_summary = run_ball64_mpmath_audit()
    episodes.extend(ball_eps)

    novelty = analyze_structural_novelty(episodes, repo_root=REPO_ROOT)
    canaries = verify_mutant_canaries()
    summary = summarize_episodes(episodes)

    print()
    print(format_novelty_markdown(novelty))
    if novelty["tir_coverage"]["uncovered_verbs"]:
        print(f"- **Uncovered verbs:** {novelty['tir_coverage']['uncovered_verbs']}")
    else:
        print("- **Uncovered verbs:** NONE (100.0% live TIR coverage!)")
    print()
    print(format_ball_audit_markdown(ball_summary))
    print()
    print(
        f"### Multi-Mutant Canary Mutation Score: "
        f"**{canaries['mutants_killed']}/{canaries['mutants_total']} "
        f"({canaries['mutation_score']*100:.1f}%)** mutants killed | "
        f"{canaries['checks_killed']}/{canaries['checks_total']} "
        f"({canaries['check_kill_rate']*100:.1f}%) checks killed"
    )
    print()
    print("| Mutant Canary | Checks Killed | Passed | Status |")
    print("| :--- | :---: | :---: | :---: |")
    for m in canaries["mutants"]:
        status = "KILLED (100%)" if m["caught_all"] else ("KILLED" if m["mutant_killed"] else "SURVIVED!")
        print(f"| `{m['canary_name']}` | {m['killed_checks']}/{m['total']} | {m['passed']} | {status} |")
    print()
    print(format_scorecard_markdown(summary))
    print()

    bad = [
        ep
        for ep in episodes
        if ep.final_verdict
        in (
            VerdictKind.FALSE_ACCEPT.value,
            VerdictKind.FALSE_REJECT.value,
            VerdictKind.ORACLE_DISAGREEMENT.value,
            VerdictKind.MUTATION_INVALID.value,
            VerdictKind.NUMERICAL_INSTABILITY.value,
        )
    ]
    if bad:
        print(f"Flagged episodes ({len(bad)}):")
        for ep in bad[:40]:
            print(
                f"  - [{ep.final_verdict}] {ep.episode_id} ({ep.domain}/{ep.tool}) "
                f"claim={ep.claim} sut={ep.sut_outcome.raw_output if ep.sut_outcome else None} note={ep.notes}"
            )
    else:
        print("ZERO flagged episodes across all domains!")

    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(
        json.dumps(
            {
                "seed": args.seed,
                "scale": args.scale,
                "oracles": available_oracles(),
                "novelty": novelty,
                "ball_audit": ball_summary,
                "mutant_canaries": canaries,
                "summary": summary,
                "episodes": [ep.to_dict() for ep in episodes],
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nWrote JSON report to {args.report}")

    if args.record_regressions is not None:
        failures = [
            ep
            for ep in episodes
            if ep.final_verdict in (VerdictKind.FALSE_ACCEPT.value, VerdictKind.FALSE_REJECT.value)
        ]
        if failures:
            args.record_regressions.parent.mkdir(parents=True, exist_ok=True)
            with args.record_regressions.open("a", encoding="utf-8") as fh:
                for ep in failures:
                    fh.write(json.dumps(ep.to_dict()) + "\n")
            print(f"Appended {len(failures)} failures to {args.record_regressions}")

    fa = summary["overall"]["false_accept"]
    ball_bad = ball_summary.get("enclosure_violations", 0) + ball_summary.get("tightness_violations", 0)
    if args.strict and (fa > 0 or ball_bad > 0 or not canaries["all_caught"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
