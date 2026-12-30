"""Closed-loop adaptive RLVR curriculum controller for Bit4 (`sft_rlvr_6l.py`)."""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass, field
from typing import Any

import qedx

from .lean_bridge import LeanVerifier
from .mastery import extract_answer


@dataclass
class RolloutItem:
    domain: str
    rule_tags: list[str]
    expected_answer: str
    model_output: str
    steps: list[str] | None = None
    is_quantity: bool = False
    problem: str | None = None
    lean_theorem_header: str | None = None


@dataclass
class RLVRCurriculumLoop:
    """Grades model rollouts via `qedx` RLVR/PRM (and optional Lean 4 proofs) and mines hard examples."""

    failed_rules: Counter[str] = field(default_factory=Counter)
    failed_domains: Counter[str] = field(default_factory=Counter)
    total_graded: int = 0
    total_passed: int = 0
    window_size: int = 500
    lean_verifier: LeanVerifier | None = None
    _window: deque[tuple[list[str], str | None]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._window = deque(maxlen=max(1, int(self.window_size)))

    def _record_window(self, tags: list[str], domain: str | None) -> None:
        if self._window.maxlen is not None and len(self._window) == self._window.maxlen:
            old_tags, old_domain = self._window[0]
            if old_domain is not None and old_domain in self.failed_domains:
                self.failed_domains[old_domain] -= 1
                if self.failed_domains[old_domain] <= 0:
                    del self.failed_domains[old_domain]
            for old_tag in old_tags:
                if old_tag in self.failed_rules:
                    self.failed_rules[old_tag] -= 1
                    if self.failed_rules[old_tag] <= 0:
                        del self.failed_rules[old_tag]
        self._window.append((tags, domain))
        if domain is not None:
            self.failed_domains[domain] += 1
        for tag in tags:
            self.failed_rules[tag] += 1

    def grade_rollout(self, item: RolloutItem) -> dict[str, Any]:
        self.total_graded += 1
        if item.lean_theorem_header is not None:
            verifier = self.lean_verifier if self.lean_verifier is not None else LeanVerifier()
            lean_rep = verifier.verify(item.lean_theorem_header, item.model_output)
            if lean_rep.verified:
                self._record_window([], None)
                self.total_passed += 1
            else:
                self._record_window(list(item.rule_tags), item.domain)
            return {
                "reward": lean_rep.reward,
                "outcome_ok": lean_rep.verified,
                "prm_ok": lean_rep.verified,
                "prm_report": None,
                "lean_report": {
                    "verified": lean_rep.verified,
                    "backend": lean_rep.backend,
                    "error_kind": lean_rep.error_kind,
                    "message": lean_rep.message,
                },
            }
        cand = extract_answer(item.model_output) or item.model_output.strip()
        if not cand:
            outcome_ok = False
        elif item.is_quantity:
            try:
                outcome_ok = qedx.is_equiv_qty(
                    cand,
                    item.expected_answer,
                    rel_tol=1e-3,
                    abs_tol=1e-9,
                )
            except ValueError:
                outcome_ok = False
        else:
            ref = item.expected_answer.strip()
            try:
                outcome_ok = qedx.is_equiv(cand, ref, seed=self.total_graded)
            except ValueError:
                outcome_ok = False
            if not outcome_ok and (("->" in ref) or ("," in ref and "=" in ref)):
                outcome_ok = " ".join(cand.split()).lower() == " ".join(ref.split()).lower()

        has_tir = "<c>" in item.model_output or "<r>" in item.model_output
        prm_report: dict[str, Any] | None = None
        if item.steps is not None or has_tir:
            eval_steps = item.steps if item.steps is not None else [item.model_output]
            if eval_steps:
                prm_report = qedx.score_prm(
                    eval_steps,
                    problem=item.problem,
                    reference=item.expected_answer,
                )
            else:
                prm_report = {"first_error_step": 0, "overall_score": 0.0, "step_scores": []}

        score = (
            float(prm_report.get("overall_score", prm_report.get("mean_prm", 0.0)))
            if prm_report is not None
            else 0.0
        )
        bad_kinds = {
            "OffTask",
            "ToolSyntaxError",
            "ToolResultMismatch",
            "AlgebraicMismatch",
            "ExtraneousRoot",
            "AnswerMismatch",
        }
        has_bad_kind = bool(
            prm_report
            and any(
                str(st.get("error_kind", "")) in bad_kinds
                for st in (prm_report.get("steps") or prm_report.get("step_scores") or [])
            )
        )

        if not outcome_ok:
            prm_ok = False
            reward = 0.0
        elif has_tir:
            if (
                prm_report is None
                or prm_report.get("first_error_step") is not None
                or score < 0.70
                or has_bad_kind
            ):
                prm_ok = False
                reward = 0.05
            else:
                prm_ok = True
                reward = 1.0
        elif item.steps is None:
            prm_ok = False
            reward = 0.70
        else:
            if (
                prm_report is None
                or prm_report.get("first_error_step") is not None
                or score < 0.50
                or has_bad_kind
            ):
                prm_ok = False
                reward = 0.10
            else:
                prm_ok = True
                reward = 1.0

        is_failure = (
            not outcome_ok
            or (has_tir and not prm_ok)
            or (item.steps is not None and not prm_ok)
        )
        if is_failure:
            self._record_window(list(item.rule_tags), item.domain)
        else:
            self._record_window([], None)

        if outcome_ok and (prm_ok or (not has_tir and item.steps is None)):
            self.total_passed += 1

        return {
            "reward": reward,
            "outcome_ok": outcome_ok,
            "prm_ok": prm_ok,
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
