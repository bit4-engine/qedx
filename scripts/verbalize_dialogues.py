#!/usr/bin/env python3
"""Optional OpenAI-compatible async LLM verbalizer for qedx L0..L6 dialogue skeletons.

Turns exact `qedx-gen` DialogueSkeletons (and optional textbook Concept Cards) into
rich natural human English tutoring dialogues via vLLM / SGLang / llama-server
(e.g., Bonsai 2.5 27B Ternary or K2 Horizon 3.7B FP8 on Vast.ai or MLX on Mac),
gating EVERY dialogue through `qedx.verify_dialogue` (with live TirSession checks).

Zero third-party Python dependencies (pure stdlib asyncio + urllib.request).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "crates" / "py" / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

import qedx  # noqa: E402

TURN_TAG_RE = re.compile(r"\[(USER|ASSISTANT)_(\d+)\]\s*", re.IGNORECASE)

PERSONA_HINTS = {
    "curious_freshman": "Curious first-year undergrad asking concise intuition questions.",
    "exam_prep_student": "Timed-exam student focused on clean fast steps and avoiding sign slips.",
    "engineering_intern": "Practical engineering intern checking units and physical magnitude.",
    "rusty_returner": "Adult learner brushing up fundamentals who appreciates calm clarity.",
    "skeptical_verifier": "Careful peer asking for sanity checks and boundary conditions.",
    "fast_coder": "Direct CS/ML engineer wanting minimal prose and exact symbolic checks.",
    "lab_researcher": "Experimentalist connecting formulas cleanly back to physical observables.",
    "proof_minimalist": "Mathematically precise reader valuing crisp justifications.",
}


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


def build_verbalizer_prompt(
    skeleton: dict[str, Any],
    concept_card: str | None = None,
    retry_reason: str | None = None,
) -> tuple[str, str]:
    """Build cache-friendly `(system_prompt, user_prompt)` for delimited turn generation."""
    system_prompt = (
        "You are an expert English STEM textbook dialogue writer. Rewrite structured, "
        "mathematically verified tutoring skeletons into natural, varied human conversations "
        "while preserving EVERY number, algebraic expression, SI unit, balanced equation, "
        "and exact <c>...</c><r>...</r> tool call.\n"
        "STRICT OUTPUT FORMAT RULES:\n"
        "1. Output ONLY delimited blocks: [USER_1] ... [ASSISTANT_1] ... [USER_2] ... [ASSISTANT_2] ...\n"
        "2. Do NOT output JSON. Do NOT emit <think> or </think> tags.\n"
        "3. On any `solve` or `confirm` assistant turn, end cleanly with \\boxed{EXACT_ANSWER}.\n"
        "4. On any `socratic_hint` turn, NEVER reveal any forbidden leak value, number, or \\boxed{}.\n"
        "5. On turns requiring TIR (`require_tir=true`), copy every <c>...</c><r>...</r> block verbatim "
        "and NEVER append ';' after </r>.\n"
        "6. Avoid repetitive clichés like 'Great question!' or 'Let's break this down step by step!'."
    )

    persona = str(skeleton.get("persona", "curious_freshman"))
    persona_desc = PERSONA_HINTS.get(persona, persona)
    lines = [
        f"Domain: {skeleton['domain']} | Family: {skeleton['family']} | Level: {skeleton['level']} | Arc: {skeleton['arc']}",
        f"Student persona: {persona} ({persona_desc})",
        f"Tutor style: {skeleton.get('tutor_style', 'concise_direct')}",
    ]
    if concept_card:
        lines.append(f"Textbook Concept Card (ground explanations strictly in this):\n{concept_card.strip()}")
    if retry_reason:
        lines.append(
            f"PREVIOUS ATTEMPT REJECTED BY VERIFIER ({retry_reason}). Fix that exact issue without changing ground-truth values."
        )

    lines.append("\nExact turn blueprint to verbalize naturally:")
    specs = skeleton["turn_specs"]
    msgs = skeleton["messages"]
    for idx, (msg, sp) in enumerate(zip(msgs, specs), start=1):
        role_upper = sp["role"].upper()
        turn_num = (idx + 1) // 2
        tag = f"[{role_upper}_{turn_num}]"
        extra = [f"kind={sp['kind']}"]
        if sp.get("expected_answer") is not None:
            extra.append(f"exact_answer={sp['expected_answer']!r}")
        if sp.get("expected_unit"):
            extra.append(f"unit={sp['expected_unit']!r}")
        if sp.get("require_tir"):
            extra.append("require_tir=true (keep <c>...</c><r>...</r> exact)")
        if sp.get("forbidden_leaks"):
            extra.append(f"FORBIDDEN_LEAKS={sp['forbidden_leaks']}")
        lines.append(f"{tag} ({', '.join(extra)})\nDraft: {msg['content']}")

    expected_tags = []
    for idx, sp in enumerate(specs, start=1):
        expected_tags.append(f"[{sp['role'].upper()}_{(idx + 1) // 2}]")
    lines.append(f"\nNow write the natural dialogue using exact tags: {' '.join(expected_tags)}")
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


def verbalize_one(
    skeleton: dict[str, Any],
    call_fn: Callable[[str, str], str],
    concept_card: str | None = None,
    max_retries: int = 1,
) -> tuple[dict[str, Any] | None, str | None]:
    """Verbalize one skeleton using `call_fn(sys_prompt, user_prompt)` + live `qedx.verify_dialogue` gate."""
    retry_reason: str | None = None
    for _attempt in range(max_retries + 1):
        sys_p, user_p = build_verbalizer_prompt(
            skeleton, concept_card=concept_card, retry_reason=retry_reason
        )
        raw = call_fn(sys_p, user_p)
        msgs = parse_turn_blocks(raw, skeleton["turn_specs"])
        if msgs is None:
            retry_reason = "FormatError"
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
            return rec, None
        retry_reason = str(rep.get("reject_reason") or "VerifyFailed")
    return None, retry_reason or "Unknown"


def openai_chat_call(
    base_url: str,
    api_key: str,
    model: str,
    temperature: float,
    max_tokens: int,
) -> Callable[[str, str], str]:
    endpoint = base_url.rstrip("/") + "/chat/completions"

    def _call(sys_prompt: str, user_prompt: str) -> str:
        payload = json.dumps(
            {
                "model": model,
                "temperature": temperature,
                "max_tokens": max_tokens,
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": user_prompt},
                ],
            }
        ).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if api_key:
            headers["Authorization"] = f"Bearer {api_key}"
        req = urllib.request.Request(endpoint, data=payload, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=120) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        return str(body["choices"][0]["message"]["content"])

    return _call


async def run_async_batch(
    skeletons: list[dict[str, Any]],
    call_fn: Callable[[str, str], str],
    concept_cards: dict[str, str],
    concurrency: int,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    pool = ThreadPoolExecutor(max_workers=max(1, concurrency))
    loop = asyncio.get_running_loop()
    sem = asyncio.Semaphore(max(1, concurrency))
    rejects: Counter[str] = Counter()
    accepted: list[dict[str, Any]] = []

    async def _worker(sk: dict[str, Any]) -> None:
        card = concept_cards.get(sk["family"]) or concept_cards.get(sk["domain"])
        async with sem:
            try:
                rec, err = await loop.run_in_executor(pool, verbalize_one, sk, call_fn, card, 1)
            except (urllib.error.URLError, TimeoutError, KeyError, json.JSONDecodeError) as exc:
                rejects[type(exc).__name__] += 1
                return
        if rec is not None:
            accepted.append(rec)
        else:
            rejects[err or "Rejected"] += 1

    try:
        await asyncio.gather(*[_worker(sk) for sk in skeletons])
    finally:
        pool.shutdown(wait=True)
    return accepted, rejects


def opening_4gram_diversity(records: list[dict[str, Any]]) -> float:
    openings = []
    for r in records:
        txt = r["messages"][1]["content"].strip().lower()
        words = txt.split()[:4]
        if words:
            openings.append(" ".join(words))
    return round(len(set(openings)) / max(1, len(openings)), 4)


def main() -> None:
    p = argparse.ArgumentParser(description="Async LLM verbalizer with qedx.verify_dialogue gate.")
    p.add_argument("--base-url", default="http://127.0.0.1:8000/v1")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--model", required=True)
    p.add_argument("--levels", default="L0,L1,L2,L3,L4,L5,L6")
    p.add_argument("--count-per-level", type=int, default=1000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--concurrency", type=int, default=32)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--trace-mode", choices=["pure_cot", "tir", "mixed"], default="mixed")
    p.add_argument("--concept-cards", default=None)
    p.add_argument("--pilot", type=int, default=0, help="Run a quick N-example A/B benchmark.")
    p.add_argument("--out-dir", type=Path, default=Path("./out/verbalized_dialogues"))
    p.add_argument("--resume", action="store_true")
    args = p.parse_args()

    cards = load_concept_cards(args.concept_cards)
    call_fn = openai_chat_call(
        args.base_url, args.api_key, args.model, args.temperature, args.max_tokens
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    levels = [lv.strip().upper() for lv in args.levels.split(",") if lv.strip()]

    t_all = time.perf_counter()
    summary: dict[str, Any] = {"model": args.model, "levels": []}

    for idx, lv in enumerate(levels):
        target_n = args.pilot if args.pilot > 0 else args.count_per_level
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
        t0 = time.perf_counter()
        accepted, rejects = asyncio.run(
            run_async_batch(todo, call_fn, cards, args.concurrency)
        )
        dt = time.perf_counter() - t0

        mode = "a" if (args.resume and jsonl_path.exists()) else "w"
        with jsonl_path.open(mode, encoding="utf-8") as fj, chatml_path.open(mode, encoding="utf-8") as fc:
            for rec in accepted:
                fj.write(json.dumps(rec, ensure_ascii=False) + "\n")
                fc.write(qedx.render_chatml(rec["messages"]) + "\n")

        summary["levels"].append(
            {
                "level": lv,
                "requested": len(todo),
                "accepted": len(accepted),
                "pass_rate": round(len(accepted) / max(1, len(todo)), 4),
                "dialogues_per_min": round(len(accepted) / max(1e-6, dt / 60.0), 1),
                "opening_4gram_diversity": opening_4gram_diversity(accepted),
                "reject_reasons": dict(rejects),
            }
        )
        if args.pilot > 0:
            break

    summary["total_seconds"] = round(time.perf_counter() - t_all, 2)
    (args.out_dir / "verbalizer_report.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
