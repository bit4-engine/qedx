"""CLI runner for qedx's MAYA-independent adversarial & metamorphic differential oracle suite."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from qedx.audit import (
    VerdictKind,
    analyze_structural_novelty,
    format_novelty_markdown,
    format_scorecard_markdown,
    summarize_episodes,
)
from qedx.audit.generators import generate_all_episodes, verify_antitrivial_canary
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
        help="Exit non-zero if any FALSE_ACCEPT is observed or anti-trivial canary fails",
    )
    args = parser.parse_args()

    print("Available independent oracles:", available_oracles())
    episodes = generate_all_episodes(seed=args.seed, scale=args.scale)
    novelty = analyze_structural_novelty(episodes, repo_root=REPO_ROOT)
    canary = verify_antitrivial_canary()
    summary = summarize_episodes(episodes)

    print()
    print(format_novelty_markdown(novelty))
    print()
    print(
        f"### Anti-Trivial Canary (`{canary['canary_name']}`): "
        f"{canary['passed']}/{canary['total']} passed "
        f"({'CAUGHT ALL' if canary['caught_all'] else 'FAILED TO CATCH!'})"
    )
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
                "antitrivial_canary": canary,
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
    if args.strict and (fa > 0 or not canary["caught_all"]):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
