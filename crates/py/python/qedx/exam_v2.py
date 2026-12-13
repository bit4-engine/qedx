"""Stage 3 held-out 3-track benchmark evaluator (`exam_v2`: Non-TIR, TIR, Multi-Turn)."""

from __future__ import annotations

import json
import re
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Callable

import qedx

from .mastery import extract_answer

LEVEL_ORDER = ("L0", "L1", "L2", "L3", "L4", "L5", "L6")

_UNIT_HINT_RE = re.compile(r"\d\s+[A-Za-z]")
_TIR_SYNTAX_KINDS = {"ToolSyntaxError", "ToolResultMismatch", "OffTask", "ParseFailure"}
_NATURAL_PREFIX_RE = re.compile(
    r"^(?:"
    r"final\s+answer\s*:|answer\s*:|result\s*:|conclusion\s*:|exact\s+answer\s*:|final\s+value\s*:|"
    r"therefore\s*,?\s*(?:the\s+(?:final\s+)?(?:answer|result|value)\s+is|we\s+obtain)?\s*|"
    r"hence\s*,?\s*(?:the\s+(?:final\s+)?(?:answer|result|value)\s+is)?\s*|"
    r"thus\s*,?\s*(?:the\s+(?:final\s+)?(?:answer|result|value)\s+is)?\s*|"
    r"so\s+(?:the\s+(?:final\s+)?(?:answer|result|value)\s+is|we\s+obtain)\s*|"
    r"the\s+(?:exact\s+)?(?:value|result|answer)\s+is\s+"
    r")",
    flags=re.IGNORECASE,
)


class ExamV2Evaluator:
    """Evaluates Bit4 or oracle models across `exam_v2` Non-TIR, TIR, and Multi-Turn tracks."""

    @staticmethod
    def _extract_nontir_answer(resp: str) -> str:
        clean = resp.strip()
        boxed_idx = clean.rfind("\\boxed{")
        if boxed_idx >= 0:
            return extract_answer(clean)
        lines = [ln.strip() for ln in clean.splitlines() if ln.strip()]
        if not lines:
            return ""
        last = lines[-1]
        prev = None
        while prev != last:
            prev = last
            last = _NATURAL_PREFIX_RE.sub("", last).strip()
        if last.endswith(".") and not re.search(r"\d\.$", last):
            last = last[:-1].strip()
        return last

    @staticmethod
    def _answer_matches(
        candidate: str,
        reference: str,
        domain: str,
        seed: int = 0,
    ) -> bool:
        c = candidate.strip()
        r = reference.strip()
        if not c or not r:
            return False
        if " ".join(c.split()).lower() == " ".join(r.split()).lower():
            return True
        c_rhs = c.rsplit("=", 1)[1].strip() if "=" in c and "==" not in c and ";" not in c else c
        r_rhs = r.rsplit("=", 1)[1].strip() if "=" in r and "==" not in r and ";" not in r else r
        dom = domain.strip().lower()
        ref_has_unit = bool(_UNIT_HINT_RE.search(r) and "=" not in r and "->" not in r)
        if dom == "physics" or ref_has_unit:
            try:
                if qedx.is_equiv_qty(c, r, rel_tol=1e-3, abs_tol=1e-6, check_sig_figs=False):
                    return True
                if c_rhs != c or r_rhs != r:
                    if qedx.is_equiv_qty(c_rhs, r_rhs, rel_tol=1e-3, abs_tol=1e-6, check_sig_figs=False):
                        return True
            except ValueError:
                pass
        if "->" in r and "->" in c:
            if " ".join(c.split()) == " ".join(r.split()):
                return True
        for lc, lr in ((c, r), (c_rhs, r_rhs)):
            try:
                if qedx.is_equiv(lc, lr, seed=max(0, int(seed))):
                    return True
            except ValueError:
                pass
        return False

    def evaluate_nontir_item(
        self,
        item: dict[str, Any],
        model_response: str,
        *,
        seed: int = 1,
    ) -> dict[str, Any]:
        """Grade one single-turn Non-TIR (`exam_v2_nontir`) problem with anti-hack checks."""
        resp = model_response.strip()
        low = resp.lower()
        if "<think>" in low or "</think>" in low:
            return {"passed": False, "reason": "ThinkingTagLeak", "prm_score": 0.0}

        prompt = str(item.get("prompt", ""))
        ref = str(item.get("final_answer", ""))
        dom = str(item.get("domain", "math"))

        if "<c>" in resp or "<r>" in resp:
            prm = qedx.score_prm([resp], problem=prompt, reference=ref)
            score = float(prm.get("overall_score", 0.0))
            if prm.get("first_error_step") is not None or score < 0.70:
                return {"passed": False, "reason": "BadTir", "prm_score": score}

        cand = self._extract_nontir_answer(resp)
        check_resp = resp if "\\boxed{" in resp else f"{resp}\n\\boxed{{{cand}}}"

        # Enforce dialogue-style exact/prose verification
        rep = qedx.verify_dialogue(
            [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": check_resp},
            ],
            [
                {
                    "role": "user",
                    "kind": "problem",
                    "expected_answer": None,
                    "expected_unit": None,
                    "require_tir": False,
                    "forbidden_leaks": [],
                },
                {
                    "role": "assistant",
                    "kind": "solve",
                    "expected_answer": ref,
                    "expected_unit": None,
                    "require_tir": False,
                    "forbidden_leaks": [],
                },
            ],
        )
        passed = bool(rep.get("verified"))
        if passed and "->" not in ref and "=" not in ref and ";" not in ref and "not equivalent" not in ref.lower():
            # Seeded symbolic/quantity check against probe memorization on expressions/scalars
            if re.fullmatch(r"[A-Za-z0-9_.\-+*/^()\[\],\s]+", ref) and not ref.lower().startswith(
                ("equivalent", "consistent", "inconsistent", "no ", "yes", "noreal", "nosol", "underdamped", "overdamped", "critically", "spontaneous", "nonspontaneous", "abelian", "cyclic")
            ):
                passed = self._answer_matches(cand, ref, dom, seed=seed)
        reason = None if passed else str(rep.get("reject_reason") or "AnswerMismatch")
        return {"passed": passed, "reason": reason, "prm_score": 1.0 if passed else 0.0}

    def evaluate_tir_item(
        self,
        item: dict[str, Any],
        model_response: str,
        *,
        seed: int = 1,
    ) -> dict[str, Any]:
        """Grade one single-turn Stateful/Exact TIR (`exam_v2_tir`) response via live TirSession PRM."""
        resp = model_response.strip()
        low = resp.lower()
        if "<think>" in low or "</think>" in low:
            return {
                "passed": False,
                "reason": "ThinkingTagLeak",
                "tir_syntax_error": False,
                "prm_score": 0.0,
            }
        if "<c>" not in resp or "</c>" not in resp or "<r>" not in resp or "</r>" not in resp:
            return {
                "passed": False,
                "reason": "MissingTirTags",
                "tir_syntax_error": True,
                "prm_score": 0.0,
            }

        prompt = str(item.get("prompt", ""))
        ref = str(item.get("final_answer", ""))
        dom = str(item.get("domain", "math"))

        prm = qedx.score_prm([resp], problem=prompt, reference=ref)
        score = float(prm.get("overall_score", prm.get("mean_prm", 0.0)))
        step_scores = prm.get("steps") or prm.get("step_scores") or []
        err_kinds = {str(st.get("error_kind", "")) for st in step_scores}
        syntax_err = bool(err_kinds & _TIR_SYNTAX_KINDS) or prm.get("first_error_step") is not None
        prm_ok = (prm.get("first_error_step") is None) and (score >= 0.70) and not syntax_err

        cand = extract_answer(resp) or resp
        ans_ok = self._answer_matches(cand, ref, dom, seed=seed)
        passed = bool(prm_ok and ans_ok)
        reason = None
        if not prm_ok:
            reason = next(iter(sorted(err_kinds - {"", "None"})), "BadTir")
        elif not ans_ok:
            reason = "AnswerMismatch"

        return {
            "passed": passed,
            "reason": reason,
            "tir_syntax_error": bool(syntax_err),
            "prm_score": score,
        }

    def evaluate_multiturn_item(
        self,
        item: dict[str, Any],
        model_messages: list[dict[str, str]],
    ) -> dict[str, Any]:
        """Grade a full multi-turn exam dialogue via `qedx.verify_dialogue` + live TIR."""
        rep = qedx.verify_dialogue(model_messages, item)
        passed = bool(rep.get("verified")) and not bool(rep.get("answer_leaked"))
        return {
            "passed": passed,
            "reason": rep.get("reject_reason"),
            "answer_leaked": bool(rep.get("answer_leaked")),
            "failed_turn": rep.get("failed_turn"),
            "tir_blocks_total": int(rep.get("tir_blocks_total", 0)),
        }

    @staticmethod
    def _load_jsonl(path: Path) -> list[dict[str, Any]]:
        if not path.exists():
            return []
        return [
            json.loads(line)
            for line in path.read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]

    def evaluate_exam_dir(
        self,
        exams_dir: Path | str,
        *,
        nontir_fn: Callable[[dict[str, Any]], str] | None = None,
        tir_fn: Callable[[dict[str, Any]], str] | None = None,
        multiturn_fn: Callable[[dict[str, Any]], list[dict[str, str]]] | None = None,
        levels: list[str] | tuple[str, ...] = LEVEL_ORDER,
    ) -> dict[str, Any]:
        """Evaluate all 3 `exam_v2` tracks per level and return detailed summary metrics."""
        root = Path(exams_dir)
        by_level: dict[str, dict[str, Any]] = {}
        fam_stats: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [passed, total]

        tot_nt_pass = tot_nt_n = 0
        tot_tir_pass = tot_tir_n = tot_tir_syn = 0
        tot_mt_pass = tot_mt_n = tot_mt_leak = 0
        socratic_total = 0

        for idx, lv in enumerate(levels):
            nt_items = self._load_jsonl(root / f"exam_v2_nontir_{lv}.jsonl")
            tir_items = self._load_jsonl(root / f"exam_v2_tir_{lv}.jsonl")
            mt_items = self._load_jsonl(root / f"exam_v2_multiturn_{lv}.jsonl")

            nt_pass = 0
            for j, item in enumerate(nt_items):
                resp = nontir_fn(item) if nontir_fn is not None else str(item["response"])
                res = self.evaluate_nontir_item(item, resp, seed=idx * 1000 + j + 1)
                fam = str(item.get("family", "unknown"))
                fam_stats[fam][1] += 1
                if res["passed"]:
                    nt_pass += 1
                    fam_stats[fam][0] += 1

            tir_pass = 0
            tir_syn = 0
            for j, item in enumerate(tir_items):
                resp = tir_fn(item) if tir_fn is not None else str(item["response"])
                res = self.evaluate_tir_item(item, resp, seed=idx * 1000 + j + 1)
                fam = str(item.get("family", "unknown"))
                fam_stats[fam][1] += 1
                if res["tir_syntax_error"]:
                    tir_syn += 1
                if res["passed"]:
                    tir_pass += 1
                    fam_stats[fam][0] += 1

            mt_pass = 0
            mt_leak = 0
            lv_soc = 0
            for item in mt_items:
                has_soc = any(sp.get("kind") == "socratic_hint" for sp in item.get("turn_specs", []))
                if has_soc:
                    lv_soc += 1
                msgs = multiturn_fn(item) if multiturn_fn is not None else item["messages"]
                res = self.evaluate_multiturn_item(item, msgs)
                fam = str(item.get("family", "unknown"))
                fam_stats[fam][1] += 1
                if res["answer_leaked"]:
                    mt_leak += 1
                if res["passed"]:
                    mt_pass += 1
                    fam_stats[fam][0] += 1

            tot_nt_pass += nt_pass
            tot_nt_n += len(nt_items)
            tot_tir_pass += tir_pass
            tot_tir_n += len(tir_items)
            tot_tir_syn += tir_syn
            tot_mt_pass += mt_pass
            tot_mt_n += len(mt_items)
            tot_mt_leak += mt_leak
            socratic_total += lv_soc

            by_level[lv] = {
                "nontir_pass1": round(nt_pass / max(1, len(nt_items)), 4) if nt_items else None,
                "nontir_count": len(nt_items),
                "tir_pass1": round(tir_pass / max(1, len(tir_items)), 4) if tir_items else None,
                "tir_count": len(tir_items),
                "tir_syntax_error_rate": round(tir_syn / max(1, len(tir_items)), 4) if tir_items else None,
                "multiturn_pass1": round(mt_pass / max(1, len(mt_items)), 4) if mt_items else None,
                "multiturn_count": len(mt_items),
                "socratic_leak_rate": round(mt_leak / max(1, lv_soc), 4) if lv_soc else 0.0,
            }

        per_family = {
            fam: round(p / max(1, t), 4) for fam, (p, t) in sorted(fam_stats.items())
        }
        weakest = sorted(fam_stats.items(), key=lambda kv: (kv[1][0] / max(1, kv[1][1]), -kv[1][1]))[:10]

        return {
            "nontir_pass1": round(tot_nt_pass / max(1, tot_nt_n), 4),
            "tir_pass1": round(tot_tir_pass / max(1, tot_tir_n), 4),
            "multiturn_pass1": round(tot_mt_pass / max(1, tot_mt_n), 4),
            "socratic_leak_rate": round(tot_mt_leak / max(1, socratic_total), 4) if socratic_total else 0.0,
            "tir_syntax_error_rate": round(tot_tir_syn / max(1, tot_tir_n), 4),
            "counts": {
                "nontir": tot_nt_n,
                "tir": tot_tir_n,
                "multiturn": tot_mt_n,
            },
            "by_level": by_level,
            "per_family_accuracy": per_family,
            "weakest_families": [
                {"family": f, "passed": p, "total": t, "accuracy": round(p / max(1, t), 4)}
                for f, (p, t) in weakest
            ],
        }
