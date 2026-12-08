"""Closed-loop adaptive RLVR curriculum controller for Bit4 (`sft_rlvr_6l.py`)."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, field
from typing import Any

import qedx


@dataclass
class RolloutItem:
    domain: str
    rule_tags: list[str]
    expected_answer: str
    model_output: str
    steps: list[str] | None = None
    is_quantity: bool = False
    problem: str | None = None


@dataclass
class RLVRCurriculumLoop:
    """Grades model rollouts via `qedx` RLVR/PRM and mines targeted hard examples."""

    failed_rules: Counter[str] = field(default_factory=Counter)
    failed_domains: Counter[str] = field(default_factory=Counter)
    total_graded: int = 0
    total_passed: int = 0

    def grade_rollout(self, item: RolloutItem) -> dict[str, Any]:
        self.total_graded += 1
        if item.is_quantity:
            outcome_ok = qedx.is_equiv_qty(
                item.model_output,
                item.expected_answer,
                rel_tol=1e-3,
                abs_tol=1e-9,
            )
        else:
            outcome_ok = qedx.is_equiv(item.model_output, item.expected_answer, seed=self.total_graded)

        prm_report = (
            qedx.score_prm(item.steps, problem=item.problem, reference=item.expected_answer)
            if item.steps
            else None
        )
        prm_ok = True if prm_report is None else (
            prm_report["first_error_step"] is None and float(prm_report["overall_score"]) > 0.0
        )
        reward = 1.0 if (outcome_ok and prm_ok) else (0.2 if outcome_ok else 0.0)

        if outcome_ok and prm_ok:
            self.total_passed += 1
        else:
            self.failed_domains[item.domain] += 1
            for tag in item.rule_tags:
                self.failed_rules[tag] += 1

        return {
            "reward": reward,
            "outcome_ok": outcome_ok,
            "prm_report": prm_report,
        }

    def sample_hard_batch(
        self,
        count: int = 64,
        seed: int = 0,
        shard_id: int = 0,
        domain: str = "mixed",
        curriculum: str = "balanced",
        trace_mode: str = "pure_cot",
        families: list[str] | None = None,
    ) -> list[dict[str, Any]]:
        if not self.failed_rules and not self.failed_domains:
            return qedx.generate_samples(
                count=count,
                seed=seed,
                shard_id=shard_id,
                domain=domain,
                curriculum=curriculum,
                trace_mode=trace_mode,
                families=families,
            )
        return qedx.mine_hard_examples(
            failed_rules=dict(self.failed_rules),
            failed_domains=dict(self.failed_domains),
            count=count,
            seed=seed,
            shard_id=shard_id,
            curriculum=curriculum,
            trace_mode=trace_mode,
            families=families,
        )
