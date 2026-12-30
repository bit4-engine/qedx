"""Diagnostic Tutor, Zero-Copy Mastery Drill, Shared lexq/qedx Exam State Machine & Context Distillation."""

from __future__ import annotations

import re
from typing import Any, Callable


REWARD_ROUND1_PASS = 1.00
REWARD_ROUND1_FAIL = -0.25
REWARD_COACH_ROUND1_PASS = 0.75
REWARD_COACH_ROUND2_PASS = 0.50
REWARD_COACH_FAIL = -0.50
REWARD_DRILL_FAIL = -0.10
MAX_DRILL_BONUS = 0.35
MAX_COACHED_TOTAL_REWARD = 0.85

_THINK_RE = re.compile(r"<think>.*?</think>", flags=re.IGNORECASE | re.DOTALL)
_CONCLUSION_PREFIX_RE = re.compile(
    r"^(?:"
    r"final\s+answer\s*:|answer\s*:|result\s*:|conclusion\s*:|exact\s+answer\s*:|final\s+value\s*:|"
    r"therefore\s*,?\s*(?:the\s+(?:final\s+)?(?:answer|result|value)\s+is|we\s+obtain)?\s*|"
    r"hence\s*,?\s*(?:the\s+(?:final\s+)?(?:answer|result|value)\s+is)?\s*|"
    r"thus\s*,?\s*(?:the\s+(?:final\s+)?(?:answer|result|value)\s+is)?\s*|"
    r"so\s+(?:the\s+(?:final\s+)?(?:answer|result|value)\s+is|we\s+obtain)\s*|"
    r"the\s+(?:exact\s+)?(?:value|result|answer)\s+is\s+|"
    r"evaluating\s+the\s+exact\s+terms\s+yields\s+|"
    r"that\s+establishes\s+"
    r")",
    flags=re.IGNORECASE,
)


def _extract_boxed(text: str) -> str | None:
    idx = text.rfind("\\boxed{")
    if idx < 0:
        return None
    start = idx + len("\\boxed{")
    depth = 1
    i = start
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start:i].strip()
        i += 1
    return None


def extract_answer(response: str) -> str:
    clean = _THINK_RE.sub("", response).strip()
    boxed = _extract_boxed(clean)
    if boxed is not None:
        return boxed
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    if not lines:
        return ""
    last = lines[-1]
    prev = None
    while prev != last:
        prev = last
        last = _CONCLUSION_PREFIX_RE.sub("", last).strip()
    if last.lower().endswith(" directly."):
        last = last[: -len(" directly.")].strip()
    elif last.lower().endswith(" directly"):
        last = last[: -len(" directly")].strip()
    if last.endswith(".") and not last.endswith(".."):
        last = last[:-1].strip()
    return last


def strip_think_blocks(text: str) -> str:
    return _THINK_RE.sub("", text).strip()


def _split_steps(response: str) -> list[str]:
    clean = strip_think_blocks(response)
    lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
    return lines


class MasteryExamSession:
    """Shared lexq/qedx Mastery Exam state machine + Context Distillation buffer for Bit4 RLVR/GRPO."""

    def __init__(
        self,
        problem: dict[str, Any],
        *,
        drill_count: int = 6,
        max_remediation_rounds: int = 2,
        seed: int = 2026,
        coach_fn: Callable[..., dict[str, Any]] | None = None,
        drill_fn: Callable[..., list[dict[str, Any]]] | None = None,
        equiv_fn: Callable[[str, str], bool] | None = None,
        equiv_qty_fn: Callable[..., bool] | None = None,
        fingerprint_fn: Callable[[str], int] | None = None,
        score_prm_fn: Callable[..., dict[str, Any]] | None = None,
        min_distill_prm: float | None = None,
        retry_coaching_on_fail: bool = False,
    ) -> None:
        if not (5 <= drill_count <= 10):
            raise ValueError(f"drill_count must be in 5..=10, got {drill_count}")
        if max_remediation_rounds < 1:
            raise ValueError("max_remediation_rounds must be >= 1")

        import qedx

        self._coach_fn = coach_fn or qedx.diagnose_and_coach
        self._drill_fn = drill_fn or qedx.generate_drill
        self._equiv_fn = equiv_fn or qedx.is_equiv
        self._equiv_qty_fn = equiv_qty_fn or qedx.is_equiv_qty
        self._fingerprint_fn = fingerprint_fn or qedx.prompt_fingerprint
        self._score_prm_fn = score_prm_fn or qedx.score_prm
        self.min_distill_prm = min_distill_prm
        self.retry_coaching_on_fail = retry_coaching_on_fail

        self.initial_problem = dict(problem)
        self.drill_count = drill_count
        self.max_remediation_rounds = max_remediation_rounds
        self._seed = seed
        self._wave_seq = 0

        self.state: str = "INITIAL"  # INITIAL | COACHING | DRILL | DONE
        self.passed_mastery: bool = False
        self.total_reward: float = 0.0
        self.remediation_rounds_used: int = 0
        self.drills_passed: int = 0
        self.drills_failed: int = 0
        self.drill_bonus_earned: float = 0.0
        self._unresolved_drill_fail: bool = False
        self._drill_queue: list[dict[str, Any]] = []
        self._active_problem: dict[str, Any] = dict(problem)
        self._last_coach: dict[str, Any] | None = None
        self._seen_fps: set[int] = {self._fingerprint_fn(str(problem.get("prompt", "")))}

        self.events: list[dict[str, Any]] = []
        self.distill_records: list[dict[str, Any]] = []

    def current_prompt(self) -> str | None:
        if self.state == "DONE":
            return None
        if self.state == "COACHING" and self._last_coach is not None:
            return str(self._last_coach["coach_prompt"])
        return str(self._active_problem.get("prompt", ""))

    def current_target(self) -> dict[str, Any] | None:
        if self.state == "DONE":
            return None
        return dict(self._active_problem)

    def _is_correct(self, candidate: str, reference: str, domain: str) -> bool:
        if not candidate.strip():
            return False
        dom = domain.lower()
        ref_has_unit = bool(
            re.search(r"\d\s+[a-zA-Z]", reference.strip()) and "=" not in reference and "->" not in reference
        )
        if dom == "physics" or ref_has_unit:
            try:
                if self._equiv_qty_fn(candidate, reference, rel_tol=1e-4, abs_tol=1e-6, check_sig_figs=False):
                    return True
            except ValueError:
                pass
        try:
            if bool(self._equiv_fn(candidate, reference)):
                return True
        except ValueError:
            pass
        ref_t = reference.strip()
        if ("->" in ref_t) or ("," in ref_t and "=" in ref_t):
            return " ".join(candidate.split()).lower() == " ".join(ref_t.split()).lower()
        return False

    def _add_reward(self, delta: float) -> float:
        if self.remediation_rounds_used > 0 and delta > 0.0:
            headroom = max(0.0, MAX_COACHED_TOTAL_REWARD - self.total_reward)
            applied = min(delta, headroom)
        else:
            applied = delta
        self.total_reward = round(self.total_reward + applied, 6)
        return round(applied, 6)

    def _spawn_drill_wave(self, target_problem: dict[str, Any]) -> None:
        self._wave_seq += 1
        family = str(target_problem.get("family") or target_problem.get("rule") or "AlgebraicMismatch")
        tier = int(target_problem.get("difficulty_tier", 2) or 2)
        drills = self._drill_fn(
            family,
            difficulty_tier=tier,
            count=self.drill_count,
            seed=self._seed + self._wave_seq * 9973,
            exclude_prompt_fps=sorted(self._seen_fps),
        )
        filtered: list[dict[str, Any]] = []
        for d in drills:
            fp = self._fingerprint_fn(str(d.get("prompt", "")))
            self._seen_fps.add(fp)
            filtered.append(d)
        self._drill_queue = filtered
        if self._drill_queue:
            self._active_problem = self._drill_queue.pop(0)
            self.state = "DRILL"
        else:
            self.state = "DONE"

    def _record_distill(self, prob: dict[str, Any], clean_response: str, source: str) -> None:
        self.distill_records.append(
            {
                "prompt": str(prob.get("prompt", "")),
                "response": strip_think_blocks(clean_response),
                "final_answer": str(prob.get("final_answer", "")),
                "family": str(prob.get("family", "")),
                "difficulty_tier": int(prob.get("difficulty_tier", 2) or 2),
                "source": source,
                "remediation_round": self.remediation_rounds_used,
            }
        )

    def _check_reasoning_ok(
        self,
        prob: dict[str, Any],
        clean_resp: str,
        step_list: list[str],
        reference: str,
    ) -> tuple[bool, dict[str, Any] | None]:
        has_tir = "<c>" in clean_resp or "<r>" in clean_resp
        if has_tir:
            rep = self._score_prm_fn(
                [clean_resp],
                problem=prob.get("prompt"),
                reference=reference,
            )
            thresh = self.min_distill_prm if self.min_distill_prm is not None else 0.70
            score = float(rep.get("overall_score", rep.get("mean_prm", 0.0)))
            ok = rep.get("first_error_step") is None and score >= thresh
            return ok, rep

        if self.min_distill_prm is None and sum(1 for s in step_list if "=" in s) < 2:
            return True, None

        rep = self._score_prm_fn(
            step_list,
            problem=prob.get("prompt"),
            reference=reference,
        )
        first_err = rep.get("first_error_step")
        score = float(rep.get("overall_score", rep.get("mean_prm", 0.0)))
        if self.min_distill_prm is not None:
            return (first_err is None and score >= self.min_distill_prm), rep

        bad_kinds = {
            "AlgebraicMismatch",
            "ExtraneousRoot",
            "ToolSyntaxError",
            "ToolResultMismatch",
            "InvalidIdentity",
            "SignError",
            "DomainDropped",
        }
        if first_err is not None:
            steps_scores = rep.get("steps") or rep.get("step_scores") or []
            if isinstance(first_err, int) and 0 <= first_err < len(steps_scores):
                ek = str(steps_scores[first_err].get("error_kind", ""))
                if ek in bad_kinds:
                    return False, rep
        return True, rep

    def submit(
        self,
        response: str,
        *,
        extracted_answer: str | None = None,
        steps: list[str] | None = None,
    ) -> dict[str, Any]:
        if self.state == "DONE":
            raise RuntimeError("MasteryExamSession is already DONE")

        clean_resp = strip_think_blocks(response)
        cand = extracted_answer.strip() if extracted_answer is not None else extract_answer(clean_resp)
        prob = self._active_problem
        ref = str(prob.get("final_answer", ""))
        dom = str(prob.get("domain", "math"))
        fam = str(prob.get("family", ""))
        step_list = steps if steps is not None else _split_steps(clean_resp)
        correct = self._is_correct(cand, ref, dom)

        if self.state == "INITIAL":
            if correct:
                rew = self._add_reward(REWARD_ROUND1_PASS)
                self.state = "DONE"
                self.passed_mastery = True
                ev = {
                    "phase": "INITIAL",
                    "correct": True,
                    "reward": rew,
                    "total_reward": self.total_reward,
                    "state": self.state,
                    "coach": None,
                }
                self.events.append(ev)
                return ev

            rew = self._add_reward(REWARD_ROUND1_FAIL)
            coach = self._coach_fn(
                str(prob.get("prompt", "")),
                ref,
                cand or clean_resp,
                steps=step_list,
                family=fam,
                domain=dom,
            )
            self.remediation_rounds_used = 1
            self._last_coach = coach
            self.state = "COACHING"
            ev = {
                "phase": "INITIAL",
                "correct": False,
                "reward": rew,
                "total_reward": self.total_reward,
                "state": self.state,
                "coach": coach,
            }
            self.events.append(ev)
            return ev

        if self.state == "COACHING":
            if correct:
                base_rew = (
                    REWARD_COACH_ROUND1_PASS
                    if self.remediation_rounds_used == 1
                    else REWARD_COACH_ROUND2_PASS
                )
                rew = self._add_reward(base_rew)
                reasoning_ok, _ = self._check_reasoning_ok(prob, clean_resp, step_list, ref)
                if reasoning_ok:
                    self._record_distill(
                        prob,
                        clean_resp,
                        source=f"coach_distill_round_{self.remediation_rounds_used}",
                    )
                self._last_coach = None
                self._spawn_drill_wave(prob)
                ev = {
                    "phase": f"COACHING_R{self.remediation_rounds_used}",
                    "correct": True,
                    "reward": rew,
                    "total_reward": self.total_reward,
                    "state": self.state,
                    "coach": None,
                    "distill_accepted": reasoning_ok,
                }
                self.events.append(ev)
                return ev

            rew = self._add_reward(REWARD_COACH_FAIL)
            if self.retry_coaching_on_fail and self.remediation_rounds_used < self.max_remediation_rounds:
                self.remediation_rounds_used += 1
                coach = self._coach_fn(
                    str(prob.get("prompt", "")),
                    ref,
                    cand or clean_resp,
                    steps=step_list,
                    family=fam,
                    domain=dom,
                )
                self._last_coach = coach
                self.state = "COACHING"
                ev = {
                    "phase": f"COACHING_R{self.remediation_rounds_used}",
                    "correct": False,
                    "reward": rew,
                    "total_reward": self.total_reward,
                    "state": self.state,
                    "coach": coach,
                }
                self.events.append(ev)
                return ev

            self.state = "DONE"
            self.passed_mastery = False
            ev = {
                "phase": f"COACHING_R{self.remediation_rounds_used}",
                "correct": False,
                "reward": rew,
                "total_reward": self.total_reward,
                "state": self.state,
                "coach": None,
            }
            self.events.append(ev)
            return ev

        # self.state == "DRILL"
        if correct:
            per_drill = min(0.05, MAX_DRILL_BONUS / float(self.drill_count))
            drill_headroom = max(0.0, MAX_DRILL_BONUS - self.drill_bonus_earned)
            desired = min(per_drill, drill_headroom)
            rew = self._add_reward(desired)
            self.drill_bonus_earned = round(self.drill_bonus_earned + rew, 6)
            self.drills_passed += 1
            reasoning_ok, _ = self._check_reasoning_ok(prob, clean_resp, step_list, ref)
            if reasoning_ok:
                self._record_distill(prob, clean_resp, source="drill_pass")

            if self._drill_queue:
                self._active_problem = self._drill_queue.pop(0)
                self.state = "DRILL"
            else:
                self.state = "DONE"
                self.passed_mastery = not self._unresolved_drill_fail

            ev = {
                "phase": "DRILL",
                "correct": True,
                "reward": rew,
                "total_reward": self.total_reward,
                "state": self.state,
                "coach": None,
                "distill_accepted": reasoning_ok,
            }
            self.events.append(ev)
            return ev

        # Drill fail
        rew = self._add_reward(REWARD_DRILL_FAIL)
        self.drills_failed += 1
        if self.remediation_rounds_used < self.max_remediation_rounds:
            self.remediation_rounds_used += 1
            coach = self._coach_fn(
                str(prob.get("prompt", "")),
                ref,
                cand or clean_resp,
                steps=step_list,
                family=fam,
                domain=dom,
            )
            self._last_coach = coach
            self.state = "COACHING"
            ev = {
                "phase": "DRILL",
                "correct": False,
                "reward": rew,
                "total_reward": self.total_reward,
                "state": self.state,
                "coach": coach,
            }
            self.events.append(ev)
            return ev

        # Remediation limit exhausted: continue remaining drills in wave without opening 3rd remediation
        self._unresolved_drill_fail = True
        if self._drill_queue:
            self._active_problem = self._drill_queue.pop(0)
            self.state = "DRILL"
        else:
            self.state = "DONE"
            self.passed_mastery = False

        ev = {
            "phase": "DRILL",
            "correct": False,
            "reward": rew,
            "total_reward": self.total_reward,
            "state": self.state,
            "coach": None,
        }
        self.events.append(ev)
        return ev

    def summary(self) -> dict[str, Any]:
        return {
            "state": self.state,
            "passed_mastery": self.passed_mastery,
            "total_reward": self.total_reward,
            "remediation_rounds_used": self.remediation_rounds_used,
            "drills_passed": self.drills_passed,
            "drills_failed": self.drills_failed,
            "drill_bonus_earned": self.drill_bonus_earned,
            "distill_count": len(self.distill_records),
            "events": list(self.events),
        }
