#!/usr/bin/env python3
"""OpenAI-compatible async LLM verbalizer for qedx L0..L6 dialogue skeletons.

Turns exact `qedx-gen` DialogueSkeletons (and optional textbook Concept Cards) into
rich natural human English tutoring dialogues via DeepSeek API (`deepseek-flash` /
`deepseek-v4-pro`) or local vLLM / SGLang / llama-server, gating EVERY dialogue
through `qedx.verify_dialogue` (including live stateful TirSession re-execution).

Zero third-party Python dependencies (pure stdlib asyncio + urllib.request).
"""

from __future__ import annotations

import argparse
import asyncio
import http.client
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "crates" / "py" / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

import qedx  # noqa: E402

TURN_TAG_RE = re.compile(r"\[(USER|ASSISTANT)_(\d+)\]\s*", re.IGNORECASE)

PERSONA_HINTS = {
    "curious_freshman": "Curious first-year undergrad speaking casually and asking intuition-building questions about mechanisms and edge cases.",
    "exam_prep_student": "Timed-exam student speaking briskly, checking shortcuts, sign discipline, and final answer format under pressure.",
    "engineering_intern": "Practical engineering intern referencing SI dimensions, magnitudes, and physical sanity bounds explicitly.",
    "rusty_returner": "Adult learner brushing up core STEM fundamentals with earnest clarifying questions and explicit restatement of quantities.",
    "skeptical_verifier": "Careful peer double-checking edge cases, domain poles, square-root branches, and conservation invariants.",
    "fast_coder": "Direct ML/CS engineer writing tight, zero-fluff prose paired with exact symbolic or CAS verification.",
    "lab_researcher": "Experimentalist connecting abstract equations directly to measurable bench quantities and SI scales.",
    "proof_minimalist": "Mathematically crisp reader preferring tight logical justifications and explicit assumptions over wordy filler.",
}

TUTOR_STYLE_HINTS = {
    "concise_direct": "Direct, brisk, zero filler — straight to the exact mathematical or physical core.",
    "socratic_warm": "Encouraging and inquisitive — gently nudge the student toward noticing the key intermediate invariant.",
    "intuition_first": "Lead with geometric or physical intuition in plain English before executing the exact algebra.",
    "formal_rigorous": "Clean textbook rigor naming governing laws, conservation invariants, and domain constraints explicitly.",
    "step_by_step_mentor": "Structured logical progression carrying active quantities and units explicitly at each line.",
    "engineering_practical": "Unit-first and sanity-check oriented, checking scaling and dimensional consistency before concluding.",
}

ANAPHORA_PHRASES = (
    "that result",
    "that value",
    "that answer",
    "that equation",
    "the same equation",
    "previous result",
    "previous answer",
    "the above",
    "from before",
    "that expression",
)

BANNED_CLICHE_OPENERS = (
    "great question",
    "sure",
    "certainly",
    "of course",
    "absolutely",
    "watch the sign",
    "let's break this down",
    "it has been a while",
    "let me check the si units",
    "happy to help",
)

# Per 1M tokens USD pricing from api-docs.deepseek.com
DEEPSEEK_PRICING_PER_M: dict[str, dict[str, dict[str, float]]] = {
    "deepseek-flash": {
        "offpeak": {"hit": 0.003, "miss": 0.15, "out": 0.60},
        "peak": {"hit": 0.006, "miss": 0.30, "out": 1.20},
    },
    "deepseek-chat": {
        "offpeak": {"hit": 0.003, "miss": 0.15, "out": 0.60},
        "peak": {"hit": 0.006, "miss": 0.30, "out": 1.20},
    },
    "deepseek-v4-pro": {
        "offpeak": {"hit": 0.022, "miss": 0.66, "out": 1.98},
        "peak": {"hit": 0.044, "miss": 1.32, "out": 3.96},
    },
}


class InsufficientBalanceError(RuntimeError):
    """Raised when the API returns HTTP 402 Payment Required."""


def detect_pricing_tier(mode: str = "auto") -> str:
    """Detect DeepSeek Peak vs Off-Peak window from current UTC clock."""
    if mode in ("offpeak", "peak"):
        return mode
    now = datetime.now(timezone.utc)
    # Peak: Mon-Fri 01:00-04:00 and 06:00-10:00 UTC
    if now.weekday() < 5 and (1 <= now.hour < 4 or 6 <= now.hour < 10):
        return "peak"
    return "offpeak"


def compute_usage_cost_usd(model: str, tier: str, usage: dict[str, int]) -> float:
    rates = DEEPSEEK_PRICING_PER_M.get(
        model, DEEPSEEK_PRICING_PER_M["deepseek-flash"]
    ).get(tier, DEEPSEEK_PRICING_PER_M["deepseek-flash"]["offpeak"])
    hit = int(usage.get("prompt_cache_hit_tokens", 0))
    miss = int(usage.get("prompt_cache_miss_tokens", 0))
    if hit == 0 and miss == 0:
        miss = int(usage.get("prompt_tokens", 0))
    out = int(usage.get("completion_tokens", 0))
    return (hit * rates["hit"] + miss * rates["miss"] + out * rates["out"]) / 1_000_000.0


def load_concept_cards(path: str | Path | None) -> dict[str, str]:
    """Load optional family/domain textbook Concept Cards from JSONL or JSON."""
    if not path:
        return {}
    p = Path(path)
    if not p.exists():
        raise FileNotFoundError(f"Concept cards file not found: {p}")

    cards: dict[str, str] = {}
    raw = p.read_text(encoding="utf-8").strip()
    if not raw:
        return cards
    if raw.startswith("{"):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            data = None
        if isinstance(data, dict):
            if ("family" in data or "domain" in data) and any(
                k in data for k in ("card", "text", "summary")
            ):
                key = str(data.get("family") or data.get("domain") or "").strip()
                txt = str(data.get("card") or data.get("text") or data.get("summary") or "").strip()
                if key and txt:
                    cards[key] = txt
            else:
                for k, v in data.items():
                    cards[str(k)] = str(v)
            return cards
    if raw.startswith("["):
        for row in json.loads(raw):
            key = str(row.get("family") or row.get("domain") or "").strip()
            txt = str(row.get("card") or row.get("text") or row.get("summary") or "").strip()
            if key and txt:
                cards[key] = txt
        return cards

    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        row = json.loads(line)
        key = str(row.get("family") or row.get("domain") or "").strip()
        txt = str(row.get("card") or row.get("text") or row.get("summary") or "").strip()
        if key and txt:
            cards[key] = txt
    return cards


def approx_token_count(text: str) -> int:
    return max(1, len(text.split()) * 4 // 3)


def check_verbalizer_quality(
    msgs: list[dict[str, str]],
    skeleton: dict[str, Any],
) -> str | None:
    """Programmatic 0-KV anti-anaphora, anti-cliche, and token-compression gate."""
    for turn_idx, m in enumerate(msgs):
        txt = m["content"].strip()
        lower = txt.lower()
        head = re.sub(r"^[\s\"'`*_#\-:.,!?]+", "", lower[:80])
        for opener in BANNED_CLICHE_OPENERS:
            if head.startswith(opener):
                remainder = head[len(opener) :]
                if not remainder or not remainder[0].isalnum():
                    return "BannedCliche"
        if "it has been a while" in lower[:100]:
            return "BannedCliche"

        if turn_idx >= 2:
            has_anaphora = any(pat in lower for pat in ANAPHORA_PHRASES)
            has_restate = bool(re.search(r"[0-9]|=|<c>", txt))
            if has_anaphora and not has_restate:
                return "DanglingAnaphora"

    skel_tokens = sum(approx_token_count(m["content"]) for m in skeleton.get("messages", []))
    verb_tokens = sum(approx_token_count(m["content"]) for m in msgs)
    max_allowed = max(int(1.35 * skel_tokens), skel_tokens + 40)
    if skel_tokens > 0 and verb_tokens > max_allowed:
        return "TokenBloat"
    return None


def compute_verbalizer_qc(
    records: list[dict[str, Any]],
    skeletons_by_id: dict[int, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Compute Stage 2 verbalizer quality metrics across accepted records."""
    if not records:
        return {
            "opening_4gram_diversity": 0.0,
            "anaphora_rate": 0.0,
            "cliche_count": 0,
            "mean_token_ratio": 0.0,
            "tir_share": 0.0,
        }
    anaphora_hits = 0
    cliche_count = 0
    ratios: list[float] = []
    tir_count = 0
    for r in records:
        msgs = r.get("messages", [])
        if check_verbalizer_quality(msgs, {"messages": msgs}) == "BannedCliche":
            cliche_count += 1
        for tidx, m in enumerate(msgs):
            if tidx >= 2:
                lo = m["content"].lower()
                if any(pat in lo for pat in ANAPHORA_PHRASES) and not re.search(r"[0-9]|=|<c>", m["content"]):
                    anaphora_hits += 1
                    break
        if any("<c>" in m.get("content", "") for m in msgs):
            tir_count += 1
        sk_id = r.get("skeleton_id")
        if skeletons_by_id and sk_id in skeletons_by_id:
            sk_tok = sum(approx_token_count(m["content"]) for m in skeletons_by_id[sk_id]["messages"])
            vb_tok = sum(approx_token_count(m["content"]) for m in msgs)
            ratios.append(vb_tok / max(1, sk_tok))
    return {
        "opening_4gram_diversity": opening_4gram_diversity(records),
        "anaphora_rate": round(anaphora_hits / len(records), 4),
        "cliche_count": cliche_count,
        "mean_token_ratio": round(sum(ratios) / len(ratios), 4) if ratios else 1.0,
        "tir_share": round(tir_count / len(records), 4),
    }


def build_verbalizer_prompt(
    skeleton: dict[str, Any],
    concept_card: str | None = None,
    retry_reason: str | None = None,
) -> tuple[str, str]:
    """Build cache-friendly `(system_prompt, user_prompt)` for delimited turn generation."""
    specs = skeleton["turn_specs"]
    has_tir = any(sp.get("require_tir") for sp in specs)
    mix_natural = (not has_tir) and (int(skeleton.get("skeleton_id", 0)) % 10 < 3)
    rule5 = (
        "5. On every `solve` or `confirm` assistant turn, state exact_answer clearly either in a crisp natural concluding sentence or `Answer: EXACT_ANSWER` (mix naturally, no need to wrap every non-TIR answer in \\boxed{})."
        if mix_natural
        else "5. On every `solve` or `confirm` assistant turn, end cleanly with \\boxed{EXACT_ANSWER} matching exact_answer."
    )
    system_prompt = (
        "You are a creative English STEM textbook author turning dry math/science outlines into "
        "natural, distinct, human teacher-student dialogues.\n"
        "STRICT RULES:\n"
        "1. COMPLETELY REWRITE every turn's wording in the assigned persona and tutor voice. NEVER copy the outline phrasing verbatim — vary openings, transitions, and sentence rhythm every time.\n"
        "2. Output ONLY delimited blocks matching the requested tags, e.g. [USER_1] ... [ASSISTANT_1] ... [USER_2] ... [ASSISTANT_2] ...\n"
        "3. Keep dialogues crisp, clear, and concise (~100-350 words total, staying compact near outline length). Do NOT output JSON, markdown headers, or <think> tags.\n"
        "4. Preserve EVERY number, algebraic symbol, SI unit, and balanced reaction accurately. For 0-KV self-containment on Turn 2+, ALWAYS restate numbers/equations explicitly instead of vague 'that result'/'the above'.\n"
        f"{rule5}\n"
        "6. On every `socratic_hint` assistant turn, NEVER mention ANY forbidden leak value, number, equation, or \\boxed{}.\n"
        "7. On turns with require_tir=true, copy every <c>...</c><r>...</r> block VERBATIM and NEVER append ';' after </r>.\n"
        "8. Banned clichés: NEVER start with Great question, Sure, Certainly, Of course, Absolutely, Watch the sign, Let us/Let's break this down, It has been a while, or Happy to help."
    )

    persona = str(skeleton.get("persona", "curious_freshman"))
    style = str(skeleton.get("tutor_style", "concise_direct"))
    persona_desc = PERSONA_HINTS.get(persona, persona)
    style_desc = TUTOR_STYLE_HINTS.get(style, style)
    lines = [
        f"Context: domain={skeleton['domain']} | family={skeleton['family']} | level={skeleton['level']} | arc={skeleton['arc']}",
        f"Student Voice [{persona}]: {persona_desc}",
        f"Tutor Voice [{style}]: {style_desc}",
    ]
    if concept_card:
        lines.append(f"Textbook Concept Card (weave this intuition naturally):\n{concept_card.strip()}")
    if retry_reason:
        lines.append(
            f"PREVIOUS ATTEMPT FAILED VERIFICATION ({retry_reason}). Fix that exact error strictly while preserving exact_answer and <c>...</c><r>...</r>."
        )

    lines.append("\nSemantic Blueprint (paraphrase ALL English phrasing freshly in the voices above):")
    msgs = skeleton["messages"]
    for idx, (msg, sp) in enumerate(zip(msgs, specs), start=1):
        role_upper = sp["role"].upper()
        turn_num = (idx + 1) // 2
        tag = f"[{role_upper}_{turn_num}]"
        extra = [f"kind={sp['kind']}"]
        if sp.get("expected_answer") is not None and sp["kind"] != "socratic_hint":
            extra.append(f"exact_answer={sp['expected_answer']!r}")
        if sp.get("expected_unit"):
            extra.append(f"unit={sp['expected_unit']!r}")
        if sp.get("require_tir"):
            extra.append("require_tir=true (copy <c>...</c><r>...</r> verbatim)")
        if sp.get("forbidden_leaks"):
            extra.append(f"DO_NOT_REVEAL={sp['forbidden_leaks']}")
        lines.append(f"{tag} ({', '.join(extra)})\nBlueprint: {msg['content']}")

    expected_tags = [
        f"[{sp['role'].upper()}_{(idx + 1) // 2}]" for idx, sp in enumerate(specs, start=1)
    ]
    lines.append(f"\nWrite the fresh natural dialogue now using exact tags: {' '.join(expected_tags)}")
    return system_prompt, "\n".join(lines)


def parse_turn_blocks(
    raw_text: str,
    expected_specs: list[dict[str, Any]],
) -> list[dict[str, str]] | None:
    """Parse `[USER_i]` / `[ASSISTANT_i]` delimited LLM output into ordered message dicts."""
    matches = list(TURN_TAG_RE.finditer(raw_text))
    if len(matches) != len(expected_specs):
        return None

    parsed: list[dict[str, str]] = []
    for idx, m in enumerate(matches):
        role = m.group(1).lower()
        exp_role = expected_specs[idx]["role"].lower()
        if role != exp_role:
            return None
        start = m.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(raw_text)
        body = raw_text[start:end].strip()
        if not body:
            return None
        parsed.append({"role": role, "content": body})
    return parsed


def _merge_usage(acc: dict[str, int], u: dict[str, Any] | None) -> None:
    if not u:
        return
    for k in (
        "prompt_tokens",
        "completion_tokens",
        "prompt_cache_hit_tokens",
        "prompt_cache_miss_tokens",
    ):
        acc[k] = acc.get(k, 0) + int(u.get(k, 0) or 0)


def verbalize_one_with_usage(
    skeleton: dict[str, Any],
    call_fn: Callable[[str, str], str | tuple[str, dict[str, Any]]],
    concept_card: str | None = None,
    max_retries: int = 1,
) -> tuple[dict[str, Any] | None, str | None, dict[str, int]]:
    """Verbalize one skeleton, verify via `qedx.verify_dialogue` + live TIR, return `(rec, err, usage)`."""
    retry_reason: str | None = None
    usage_totals: dict[str, int] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "prompt_cache_hit_tokens": 0,
        "prompt_cache_miss_tokens": 0,
    }
    for _attempt in range(max_retries + 1):
        sys_p, user_p = build_verbalizer_prompt(
            skeleton, concept_card=concept_card, retry_reason=retry_reason
        )
        res = call_fn(sys_p, user_p)
        if isinstance(res, tuple):
            raw, u = res
            _merge_usage(usage_totals, u)
        else:
            raw = res
        msgs = parse_turn_blocks(raw, skeleton["turn_specs"])
        if msgs is None:
            retry_reason = "FormatError"
            continue
        qual_err = check_verbalizer_quality(msgs, skeleton)
        if qual_err is not None:
            retry_reason = qual_err
            continue
        rep = qedx.verify_dialogue(msgs, skeleton)
        if rep.get("verified"):
            rec = {
                "id": skeleton["id"],
                "skeleton_id": skeleton["skeleton_id"],
                "level": skeleton["level"],
                "is_replay": skeleton.get("is_replay", False),
                "domain": skeleton["domain"],
                "family": skeleton["family"],
                "difficulty_tier": skeleton["difficulty_tier"],
                "arc": skeleton["arc"],
                "persona": skeleton["persona"],
                "tutor_style": skeleton["tutor_style"],
                "trace_mode": skeleton["trace_mode"],
                "verified": True,
                "messages": msgs,
                "turn_specs": skeleton["turn_specs"],
            }
            return rec, None, usage_totals
        retry_reason = str(rep.get("reject_reason") or "VerifyFailed")
    return None, retry_reason or "Unknown", usage_totals


def verbalize_one(
    skeleton: dict[str, Any],
    call_fn: Callable[[str, str], str | tuple[str, dict[str, Any]]],
    concept_card: str | None = None,
    max_retries: int = 1,
) -> tuple[dict[str, Any] | None, str | None]:
    """Backward-compatible wrapper returning `(accepted_record, reject_reason)`."""
    rec, err, _ = verbalize_one_with_usage(
        skeleton, call_fn, concept_card=concept_card, max_retries=max_retries
    )
    return rec, err


def openai_chat_call(
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
    reasoning_effort: str = "",
) -> Callable[[str, str], tuple[str, dict[str, Any]]]:
    endpoint = base_url.rstrip("/") + "/chat/completions"

    def _call(sys_prompt: str, user_prompt: str) -> tuple[str, dict[str, Any]]:
        body_obj: dict[str, Any] = {
            "model": model,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "messages": [
                {"role": "system", "content": sys_prompt},
                {"role": "user", "content": user_prompt},
            ],
        }
        if reasoning_effort:
            body_obj["reasoning_effort"] = reasoning_effort
        payload = json.dumps(body_obj).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"

        last_err: Exception | None = None
        for attempt in range(4):
            req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
            try:
                with urllib.request.urlopen(req, timeout=120) as resp:
                    body = json.loads(resp.read().decode("utf-8"))
                content = str(body["choices"][0]["message"]["content"])
                usage = dict(body.get("usage") or {})
                return content, usage
            except urllib.error.HTTPError as exc:
                if exc.code == 402:
                    raise InsufficientBalanceError("HTTP 402 insufficient balance") from exc
                if exc.code in (429, 500, 502, 503, 504) and attempt < 3:
                    time.sleep(1.5 * (2**attempt))
                    last_err = exc
                    continue
                raise
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                ssl.SSLError,
                TimeoutError,
                OSError,
            ) as exc:
                if attempt < 3:
                    time.sleep(1.5 * (2**attempt))
                    last_err = exc
                    continue
                raise
        assert last_err is not None
        raise last_err

    return _call


async def run_async_batch(
    level: str,
    skeletons: list[dict[str, Any]],
    call_fn: Callable[[str, str], str | tuple[str, dict[str, Any]]],
    concept_cards: dict[str, str],
    concurrency: int,
    jsonl_file: Any,
    chatml_file: Any,
    model: str,
    tier: str,
    budget_remaining_usd: float | None,
) -> dict[str, Any]:
    pool = ThreadPoolExecutor(max_workers=max(1, concurrency))
    loop = asyncio.get_running_loop()
    sem = asyncio.Semaphore(max(1, concurrency))
    io_lock = asyncio.Lock()

    rejects: Counter[str] = Counter()
    accepted_records: list[dict[str, Any]] = []
    usage_totals: dict[str, int] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "prompt_cache_hit_tokens": 0,
        "prompt_cache_miss_tokens": 0,
    }
    state: dict[str, Any] = {
        "done": 0,
        "accepted": 0,
        "cost_usd": 0.0,
        "stop_flag": False,
        "stop_reason": None,
    }
    t0 = time.perf_counter()

    async def _worker(sk: dict[str, Any]) -> None:
        if state["stop_flag"]:
            return
        card = concept_cards.get(sk["family"]) or concept_cards.get(sk["domain"])
        async with sem:
            if state["stop_flag"]:
                return
            try:
                rec, err, u = await loop.run_in_executor(
                    pool, verbalize_one_with_usage, sk, call_fn, card, 1
                )
            except InsufficientBalanceError:
                state["stop_flag"] = True
                state["stop_reason"] = "HTTP_402"
                rejects["HTTP_402"] += 1
                return
            except (
                urllib.error.URLError,
                http.client.HTTPException,
                ssl.SSLError,
                TimeoutError,
                OSError,
                KeyError,
                json.JSONDecodeError,
            ) as exc:
                rejects[type(exc).__name__] += 1
                return

        async with io_lock:
            _merge_usage(usage_totals, u)
            state["cost_usd"] = compute_usage_cost_usd(model, tier, usage_totals)
            state["done"] += 1
            if rec is not None:
                state["accepted"] += 1
                accepted_records.append(rec)
                jsonl_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
                chatml_file.write(qedx.render_chatml(rec["messages"]) + "\n")
                if state["accepted"] % 25 == 0:
                    jsonl_file.flush()
                    chatml_file.flush()
            else:
                rejects[err or "Rejected"] += 1

            if budget_remaining_usd is not None and state["cost_usd"] >= budget_remaining_usd:
                state["stop_flag"] = True
                state["stop_reason"] = "BudgetReached"

            if state["done"] % 100 == 0 or state["done"] == len(skeletons):
                elapsed_min = max(1e-6, (time.perf_counter() - t0) / 60.0)
                hit = usage_totals["prompt_cache_hit_tokens"]
                tot_in = hit + usage_totals["prompt_cache_miss_tokens"]
                hit_pct = 100.0 * hit / max(1, tot_in)
                acc_pct = 100.0 * state["accepted"] / max(1, state["done"])
                print(
                    f"[{level}] {state['done']}/{len(skeletons)} | "
                    f"ok={state['accepted']} ({acc_pct:.1f}%) | "
                    f"cache_hit={hit_pct:.1f}% | "
                    f"cost=${state['cost_usd']:.4f} | "
                    f"{state['accepted'] / elapsed_min:.1f}/min",
                    flush=True,
                )

    try:
        await asyncio.gather(*[_worker(sk) for sk in skeletons])
    finally:
        jsonl_file.flush()
        chatml_file.flush()
        pool.shutdown(wait=True)

    return {
        "accepted_records": accepted_records,
        "done": state["done"],
        "accepted": state["accepted"],
        "rejects": dict(rejects),
        "usage": usage_totals,
        "cost_usd": state["cost_usd"],
        "stop_reason": state["stop_reason"],
        "elapsed_sec": time.perf_counter() - t0,
    }


def opening_4gram_diversity(records: list[dict[str, Any]]) -> float:
    openings = []
    for r in records:
        txt = r["messages"][1]["content"].strip().lower()
        words = txt.split()[:4]
        if words:
            openings.append(" ".join(words))
    return round(len(set(openings)) / max(1, len(openings)), 4)


def parse_level_counts(levels: list[str], default_count: int, spec: str | None) -> dict[str, int]:
    out = {lv: default_count for lv in levels}
    if not spec:
        return out
    for part in spec.split(","):
        if "=" not in part:
            continue
        k, v = part.split("=", 1)
        out[k.strip().upper()] = int(v.strip())
    return out


def main() -> None:
    p = argparse.ArgumentParser(description="Async LLM verbalizer with qedx.verify_dialogue gate.")
    p.add_argument("--base-url", default="https://api.deepseek.com/v1")
    p.add_argument("--api-key", default=None)
    p.add_argument("--api-key-env", default="DEEPSEEK_API_KEY")
    p.add_argument("--model", required=True)
    p.add_argument("--levels", default="L0,L1,L2,L3,L4,L5,L6")
    p.add_argument("--count-per-level", type=int, default=1000)
    p.add_argument("--level-counts", default=None, help="Override per-level target counts, e.g. L2=4000,L3=4800,L5=4000")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=900)
    p.add_argument("--reasoning-effort", choices=["", "low", "medium", "high"], default="")
    p.add_argument("--trace-mode", choices=["pure_cot", "tir", "mixed"], default="mixed")
    p.add_argument("--concept-cards", default=None)
    p.add_argument("--pricing-tier", choices=["auto", "offpeak", "peak"], default="auto")
    p.add_argument("--budget-usd", type=float, default=0.0, help="Hard USD spend cap (0 = unlimited).")
    p.add_argument("--pilot", type=int, default=0, help="Run a quick N-example A/B benchmark.")
    p.add_argument("--out-dir", type=Path, default=Path("./out/verbalized_dialogues"))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    api_key = args.api_key if args.api_key is not None else os.environ.get(args.api_key_env, "")
    tier = detect_pricing_tier(args.pricing_tier)
    cards = load_concept_cards(args.concept_cards)
    call_fn = openai_chat_call(
        args.base_url,
        api_key,
        args.model,
        args.temperature,
        args.max_tokens,
        args.reasoning_effort,
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    levels = [lv.strip().upper() for lv in args.levels.split(",") if lv.strip()]
    level_counts = parse_level_counts(levels, args.count_per_level, args.level_counts)

    t_all = time.perf_counter()
    spent_total = 0.0
    summary: dict[str, Any] = {
        "model": args.model,
        "reasoning_effort": args.reasoning_effort or None,
        "pricing_tier": tier,
        "budget_usd": args.budget_usd,
        "levels": [],
    }

    for idx, lv in enumerate(levels):
        if args.budget_usd > 0 and spent_total >= args.budget_usd:
            break
        target_n = args.pilot if args.pilot > 0 else level_counts[lv]
        jsonl_path = args.out_dir / f"stage_{lv}.jsonl"
        chatml_path = args.out_dir / f"stage_{lv}.chatml"

        seen_sk: set[int] = set()
        if args.resume and jsonl_path.exists():
            for line in jsonl_path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    seen_sk.add(int(json.loads(line)["skeleton_id"]))

        raw_sk = qedx.generate_dialogues(
            level=lv, count=target_n, seed=args.seed + idx * 1009, trace_mode=args.trace_mode
        )
        todo = [sk for sk in raw_sk if int(sk["skeleton_id"]) not in seen_sk]
        rem_budget = (args.budget_usd - spent_total) if args.budget_usd > 0 else None

        mode = "a" if (args.resume and jsonl_path.exists()) else "w"
        with jsonl_path.open(mode, encoding="utf-8") as fj, chatml_path.open(mode, encoding="utf-8") as fc:
            res = asyncio.run(
                run_async_batch(
                    level=lv,
                    skeletons=todo,
                    call_fn=call_fn,
                    concept_cards=cards,
                    concurrency=args.concurrency,
                    jsonl_file=fj,
                    chatml_file=fc,
                    model=args.model,
                    tier=tier,
                    budget_remaining_usd=rem_budget,
                )
            )

        spent_total += float(res["cost_usd"])
        acc_recs = res["accepted_records"]
        sk_map = {int(s["skeleton_id"]): s for s in todo}
        qc = compute_verbalizer_qc(acc_recs, sk_map)
        summary["levels"].append(
            {
                "level": lv,
                "requested": len(todo),
                "done": res["done"],
                "accepted": res["accepted"],
                "pass_rate": round(res["accepted"] / max(1, res["done"]), 4),
                "dialogues_per_min": round(res["accepted"] / max(1e-6, res["elapsed_sec"] / 60.0), 1),
                "opening_4gram_diversity": qc["opening_4gram_diversity"],
                "anaphora_rate": qc["anaphora_rate"],
                "cliche_count": qc["cliche_count"],
                "mean_token_ratio": qc["mean_token_ratio"],
                "tir_share": qc["tir_share"],
                "cost_usd": round(res["cost_usd"], 5),
                "usage": res["usage"],
                "reject_reasons": res["rejects"],
                "stop_reason": res["stop_reason"],
            }
        )
        if res["stop_reason"] == "HTTP_402" or args.pilot > 0:
            break

    summary["total_cost_usd"] = round(spent_total, 5)
    summary["total_seconds"] = round(time.perf_counter() - t_all, 2)
    (args.out_dir / "verbalizer_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
