#!/usr/bin/env python3
"""Mac/CPU-native zero-LLM STEM multi-turn dialogue curriculum builder (L0 -> L6).

Generates prerequisite-ordered, 70/20/10 spiral-replayed, and qedx-verified English
STEM dialogues + held-out promotion exams using multi-core Rust (`qedx-gen`) and
`qedx.verify_dialogue` (including live stateful TirSession re-execution).

Example (Mac M2 Max, 30K golden SFT pack in ~2 seconds):
  PYTHONPATH=crates/py/python python3 scripts/build_dialogue_curriculum.py \
      --out-dir ./out/dialogue_curriculum_30k --total 30000 --verify-sample 0
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "crates" / "py" / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

import qedx  # noqa: E402

STAGE_WEIGHTS: dict[str, int] = {
    "L0": 15,
    "L1": 15,
    "L2": 15,
    "L3": 18,
    "L4": 12,
    "L5": 15,
    "L6": 10,
}

LEVEL_ORDER = ["L0", "L1", "L2", "L3", "L4", "L5", "L6"]


def allocate_stage_counts(levels: list[str], total: int) -> dict[str, int]:
    """Allocate `total` examples proportionally across requested prerequisite levels."""
    total_w = sum(STAGE_WEIGHTS.get(lv, 10) for lv in levels)
    counts: dict[str, int] = {}
    rem = total
    for idx, lv in enumerate(levels):
        if idx == len(levels) - 1:
            counts[lv] = max(0, rem)
        else:
            c = round(total * STAGE_WEIGHTS.get(lv, 10) / max(1, total_w))
            c = min(c, rem)
            counts[lv] = c
            rem -= c
    return counts


def build_curriculum(
    out_dir: Path,
    total: int = 30000,
    seed: int = 42,
    exam_size: int = 200,
    trace_mode: str = "mixed",
    fmt: str = "both",
    levels: list[str] | None = None,
    include_replay: bool = True,
    verify_sample: int = 500,
) -> dict[str, Any]:
    """Generate ordered stage files (`stage_L0..L6`), held-out exams, and manifest."""
    req_levels = [lv.strip().upper() for lv in (levels or LEVEL_ORDER) if lv.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    exams_dir = out_dir / "exams"
    exams_dir.mkdir(parents=True, exist_ok=True)

    counts = allocate_stage_counts(req_levels, total)
    t_start = time.perf_counter()

    total_dialogues = 0
    total_tokens = 0
    verified_checked = 0
    verified_passed = 0
    stage_summaries: list[dict[str, Any]] = []

    for idx, lv in enumerate(req_levels):
        cnt = counts[lv]
        stage_seed = seed + idx * 1009
        t0 = time.perf_counter()
        dialogues = qedx.generate_dialogues(
            level=lv,
            count=cnt,
            seed=stage_seed,
            trace_mode=trace_mode,
            include_replay=include_replay,
            fmt="jsonl",
        )
        gen_sec = time.perf_counter() - t0

        train_fps: set[int] = set()
        arc_hist: Counter[str] = Counter()
        fam_hist: Counter[str] = Counter()
        stage_tokens = 0
        replay_cnt = 0

        jsonl_path = out_dir / f"stage_{lv}.jsonl"
        chatml_path = out_dir / f"stage_{lv}.chatml"
        write_jsonl = fmt in ("jsonl", "both")
        write_chatml = fmt in ("chatml", "both")

        fj = jsonl_path.open("w", encoding="utf-8") if write_jsonl else None
        fc = chatml_path.open("w", encoding="utf-8") if write_chatml else None
        try:
            step_stride = 1 if verify_sample <= 0 or verify_sample >= len(dialogues) else max(1, len(dialogues) // verify_sample)
            for d_idx, item in enumerate(dialogues):
                assert isinstance(item, dict)
                first_msg = item["messages"][0]["content"]
                train_fps.add(qedx.prompt_fingerprint(first_msg))
                arc_hist[item["arc"]] += 1
                fam_hist[item["family"]] += 1
                stage_tokens += int(item["approx_tokens"])
                if item.get("is_replay"):
                    replay_cnt += 1

                if verify_sample <= 0 or (d_idx % step_stride == 0 and verified_checked < (idx + 1) * max(1, verify_sample)):
                    rep = qedx.verify_dialogue(item["messages"], item)
                    verified_checked += 1
                    if rep.get("verified"):
                        verified_passed += 1
                    else:
                        raise RuntimeError(
                            f"Verification failure at stage={lv} id={item['id']}: {rep}"
                        )

                if fj is not None:
                    fj.write(json.dumps(item, ensure_ascii=False) + "\n")
                if fc is not None:
                    fc.write(qedx.render_chatml(item["messages"]) + "\n")
        finally:
            if fj is not None:
                fj.close()
            if fc is not None:
                fc.close()

        exam_items = qedx.generate_level_exam(
            level=lv,
            count=exam_size,
            seed=seed ^ 0xA5A5 + idx * 97,
            trace_mode=trace_mode,
            exclude_prompt_fps=train_fps,
        )
        exam_path = exams_dir / f"exam_{lv}.jsonl"
        with exam_path.open("w", encoding="utf-8") as fe:
            for ex in exam_items:
                assert qedx.prompt_fingerprint(ex["prompt"]) not in train_fps
                fe.write(json.dumps(ex, ensure_ascii=False) + "\n")

        total_dialogues += len(dialogues)
        total_tokens += stage_tokens
        stage_summaries.append(
            {
                "level": lv,
                "count": len(dialogues),
                "approx_tokens": stage_tokens,
                "replay_ratio": round(replay_cnt / max(1, len(dialogues)), 4),
                "gen_seconds": round(gen_sec, 4),
                "dialogues_per_sec": round(len(dialogues) / max(1e-6, gen_sec), 1),
                "arcs": dict(arc_hist),
                "distinct_families": len(fam_hist),
                "exam_count": len(exam_items),
            }
        )

    total_sec = time.perf_counter() - t_start
    manifest = {
        "total_dialogues": total_dialogues,
        "total_approx_tokens": total_tokens,
        "trace_mode": trace_mode,
        "include_replay": include_replay,
        "seed": seed,
        "elapsed_seconds": round(total_sec, 4),
        "overall_dialogues_per_sec": round(total_dialogues / max(1e-6, total_sec), 1),
        "verified_checked": verified_checked,
        "verified_passed": verified_passed,
        "verify_pass_rate": round(verified_passed / max(1, verified_checked), 6),
        "stages": stage_summaries,
    }
    (out_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2), encoding="utf-8"
    )
    return manifest


def main() -> None:
    p = argparse.ArgumentParser(description="Build L0..L6 verified STEM dialogue curriculum (zero-LLM).")
    p.add_argument("--out-dir", type=Path, default=Path("./out/dialogue_curriculum"))
    p.add_argument("--total", type=int, default=30000)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--exam-size", type=int, default=200)
    p.add_argument("--trace-mode", choices=["pure_cot", "tir", "mixed"], default="mixed")
    p.add_argument("--format", choices=["jsonl", "chatml", "both"], default="both")
    p.add_argument("--levels", default="L0,L1,L2,L3,L4,L5,L6")
    p.add_argument("--no-replay", action="store_true")
    p.add_argument(
        "--verify-sample",
        type=int,
        default=500,
        help="Number of dialogues per stage to verify with verify_dialogue + live TIR (0 = verify ALL).",
    )
    args = p.parse_args()

    manifest = build_curriculum(
        out_dir=args.out_dir,
        total=args.total,
        seed=args.seed,
        exam_size=args.exam_size,
        trace_mode=args.trace_mode,
        fmt=args.format,
        levels=args.levels.split(","),
        include_replay=not args.no_replay,
        verify_sample=args.verify_sample,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
