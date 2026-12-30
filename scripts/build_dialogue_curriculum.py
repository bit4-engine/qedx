#!/usr/bin/env python3
"""Mac/CPU-native zero-LLM STEM multi-turn dialogue curriculum builder (L0 -> L6).

Supports Stage 2 SFT composition (`--stage2-mix`, ~62% Non-TIR + ~38% Stateful TIR),
cumulative `prompt_fingerprint` + `normalized_math_signature` deduplication, global
`skeleton_id` collision checks, and 3 uncontaminated `exam_v2` held-out tracks per
level (`nontir`, `tir`, `multiturn`) verified through `qedx.verify_dialogue` + live TIR.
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


def _dialogue_has_tir(item: dict[str, Any]) -> bool:
    if any(sp.get("require_tir") for sp in item.get("turn_specs", [])):
        return True
    return any("<c>" in m.get("content", "") for m in item.get("messages", []))


def _collect_filtered_dialogues(
    level: str,
    target_count: int,
    base_seed: int,
    trace_mode: str,
    want_tir: bool | None,
    include_replay: bool,
    seen_skeleton_ids: set[int],
) -> list[dict[str, Any]]:
    """Generate `target_count` verified dialogues optionally filtered by actual TIR presence."""
    if target_count <= 0:
        return []
    collected: list[dict[str, Any]] = []
    local_fps: set[int] = set()
    for round_idx in range(28):
        need = target_count - len(collected)
        if need <= 0:
            break
        mult = (20 if want_tir is True and level == "L0" else (8 if want_tir is True else 2))
        oversample = max(need * mult, 128 if want_tir is True else 48)
        batch_seed = base_seed + round_idx * 4099
        batch = qedx.generate_dialogues(
            level=level,
            count=oversample,
            seed=batch_seed,
            trace_mode=trace_mode,
            include_replay=include_replay,
            fmt="jsonl",
        )
        for item in batch:
            has_tir = _dialogue_has_tir(item)
            if want_tir is True and not has_tir:
                continue
            if want_tir is False and has_tir:
                continue
            sk_id = int(item["skeleton_id"])
            if sk_id in seen_skeleton_ids:
                continue
            p0 = item["messages"][0]["content"]
            fp = qedx.prompt_fingerprint(p0)
            if fp in local_fps and round_idx < 20:
                continue
            seen_skeleton_ids.add(sk_id)
            local_fps.add(fp)
            collected.append(item)
            if len(collected) >= target_count:
                break
    return collected


def _collect_singleturn_exam_track(
    level: str,
    target_count: int,
    base_seed: int,
    trace_mode: str,
    exclude_fps: set[int],
    exclude_sigs: set[int],
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    for round_idx in range(12):
        need = target_count - len(collected)
        if need <= 0:
            break
        req = max(need * 2, 24)
        batch = qedx.generate_level_exam(
            level=level,
            count=req,
            seed=(base_seed + round_idx * 7919) & 0xFFFF_FFFF,
            trace_mode=trace_mode,
            exclude_prompt_fps=exclude_fps,
        )
        for ex in batch:
            fp = qedx.prompt_fingerprint(ex["prompt"])
            sig = qedx.normalized_math_signature(ex["prompt"])
            if fp in exclude_fps or sig in exclude_sigs:
                continue
            exclude_fps.add(fp)
            exclude_sigs.add(sig)
            ex["id"] = len(collected)
            collected.append(ex)
            if len(collected) >= target_count:
                break
    return collected


def _collect_multiturn_exam_track(
    level: str,
    target_count: int,
    base_seed: int,
    exclude_fps: set[int],
    exclude_sigs: set[int],
) -> list[dict[str, Any]]:
    collected: list[dict[str, Any]] = []
    for round_idx in range(12):
        need = target_count - len(collected)
        if need <= 0:
            break
        req = max(need * 2, 24)
        batch = qedx.generate_level_exam_multiturn(
            level=level,
            count=req,
            seed=(base_seed + round_idx * 7927) & 0xFFFF_FFFF,
            exclude_prompt_fps=exclude_fps,
        )
        for ex in batch:
            p0 = ex["messages"][0]["content"]
            fp = qedx.prompt_fingerprint(p0)
            sig = qedx.normalized_math_signature(p0)
            if fp in exclude_fps or sig in exclude_sigs:
                continue
            exclude_fps.add(fp)
            exclude_sigs.add(sig)
            ex["id"] = len(collected)
            collected.append(ex)
            if len(collected) >= target_count:
                break
    return collected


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
    stage2_mix: bool = False,
    tir_ratio: float = 0.38,
) -> dict[str, Any]:
    """Generate ordered stage files (`stage_L0..L6`), 3 uncontaminated `exam_v2` tracks, and manifest."""
    req_levels = [lv.strip().upper() for lv in (levels or LEVEL_ORDER) if lv.strip()]
    out_dir.mkdir(parents=True, exist_ok=True)
    exams_dir = out_dir / "exams"
    exams_dir.mkdir(parents=True, exist_ok=True)

    counts = allocate_stage_counts(req_levels, total)
    t_start = time.perf_counter()

    total_dialogues = 0
    total_tokens = 0
    total_tir_dialogues = 0
    verified_checked = 0
    verified_passed = 0
    skeleton_id_collisions = 0
    cumulative_train_fps: set[int] = set()
    cumulative_train_sigs: set[int] = set()
    cumulative_families: set[str] = set()
    seen_skeleton_ids: set[int] = set()
    stage_summaries: list[dict[str, Any]] = []

    for idx, lv in enumerate(req_levels):
        cnt = counts[lv]
        stage_seed = seed + idx * 1009
        t0 = time.perf_counter()
        if stage2_mix:
            n_tir = round(cnt * max(0.0, min(1.0, tir_ratio)))
            n_nontir = max(0, cnt - n_tir)
            nontir_items = _collect_filtered_dialogues(
                lv,
                n_nontir,
                stage_seed,
                "pure_cot",
                want_tir=False,
                include_replay=include_replay,
                seen_skeleton_ids=seen_skeleton_ids,
            )
            tir_items = _collect_filtered_dialogues(
                lv,
                n_tir,
                stage_seed + 50_003,
                "tir",
                want_tir=True,
                include_replay=include_replay,
                seen_skeleton_ids=seen_skeleton_ids,
            )
            if len(nontir_items) + len(tir_items) < cnt:
                extra = _collect_filtered_dialogues(
                    lv,
                    cnt - len(nontir_items) - len(tir_items),
                    stage_seed + 90_007,
                    "pure_cot",
                    want_tir=False,
                    include_replay=include_replay,
                    seen_skeleton_ids=seen_skeleton_ids,
                )
                nontir_items.extend(extra)
            # Interleave deterministically so every batch shard has balanced TIR + Non-TIR mix
            dialogues: list[dict[str, Any]] = []
            i_nt = 0
            i_t = 0
            while i_nt < len(nontir_items) or i_t < len(tir_items):
                if i_nt < len(nontir_items):
                    dialogues.append(nontir_items[i_nt])
                    i_nt += 1
                if i_nt < len(nontir_items):
                    dialogues.append(nontir_items[i_nt])
                    i_nt += 1
                if i_t < len(tir_items):
                    dialogues.append(tir_items[i_t])
                    i_t += 1
            for new_id, d in enumerate(dialogues):
                d["id"] = new_id
        else:
            dialogues = qedx.generate_dialogues(
                level=lv,
                count=cnt,
                seed=stage_seed,
                trace_mode=trace_mode,
                include_replay=include_replay,
                fmt="jsonl",
            )
            for item in dialogues:
                sk_id = int(item["skeleton_id"])
                if sk_id in seen_skeleton_ids:
                    skeleton_id_collisions += 1
                else:
                    seen_skeleton_ids.add(sk_id)
        gen_sec = time.perf_counter() - t0

        arc_hist: Counter[str] = Counter()
        fam_hist: Counter[str] = Counter()
        stage_tokens = 0
        stage_tir = 0
        replay_cnt = 0

        jsonl_path = out_dir / f"stage_{lv}.jsonl"
        chatml_path = out_dir / f"stage_{lv}.chatml"
        write_jsonl = fmt in ("jsonl", "both")
        write_chatml = fmt in ("chatml", "both")

        fj = jsonl_path.open("w", encoding="utf-8") if write_jsonl else None
        fc = chatml_path.open("w", encoding="utf-8") if write_chatml else None
        try:
            step_stride = (
                1
                if verify_sample <= 0 or verify_sample >= len(dialogues)
                else max(1, len(dialogues) // verify_sample)
            )
            for d_idx, item in enumerate(dialogues):
                assert isinstance(item, dict)
                first_msg = item["messages"][0]["content"]
                cumulative_train_fps.add(qedx.prompt_fingerprint(first_msg))
                cumulative_train_sigs.add(qedx.normalized_math_signature(first_msg))
                arc_hist[item["arc"]] += 1
                fam_hist[item["family"]] += 1
                cumulative_families.add(item["family"])
                stage_tokens += int(item["approx_tokens"])
                if _dialogue_has_tir(item):
                    stage_tir += 1
                if item.get("is_replay"):
                    replay_cnt += 1

                if verify_sample <= 0 or (
                    d_idx % step_stride == 0 and verified_checked < (idx + 1) * max(1, verify_sample)
                ):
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

        total_dialogues += len(dialogues)
        total_tokens += stage_tokens
        total_tir_dialogues += stage_tir
        stage_summaries.append(
            {
                "level": lv,
                "count": len(dialogues),
                "approx_tokens": stage_tokens,
                "tir_count": stage_tir,
                "tir_share": round(stage_tir / max(1, len(dialogues)), 4),
                "replay_ratio": round(replay_cnt / max(1, len(dialogues)), 4),
                "gen_seconds": round(gen_sec, 4),
                "dialogues_per_sec": round(len(dialogues) / max(1e-6, gen_sec), 1),
                "arcs": dict(arc_hist),
                "distinct_families": len(fam_hist),
            }
        )

    # Generate held-out exam_v2 tracks AFTER all L0..L6 train/replay fingerprints & signatures are collected
    exam_seen_fps: set[int] = set(cumulative_train_fps)
    exam_seen_sigs: set[int] = set(cumulative_train_sigs)
    exam_v2_contamination = 0

    for idx, lv in enumerate(req_levels):
        ex_seed_base = (seed ^ 0xA5A5) + idx * 313
        ex_nontir = _collect_singleturn_exam_track(
            lv, exam_size, ex_seed_base + 11, "pure_cot", exam_seen_fps, exam_seen_sigs
        )
        ex_tir = _collect_singleturn_exam_track(
            lv, exam_size, ex_seed_base + 29, "tir", exam_seen_fps, exam_seen_sigs
        )
        ex_multi = _collect_multiturn_exam_track(
            lv, exam_size, ex_seed_base + 53, exam_seen_fps, exam_seen_sigs
        )

        # Verify 0 contamination across cumulative train sets + all tracks
        for item in ex_nontir + ex_tir:
            fp = qedx.prompt_fingerprint(item["prompt"])
            sig = qedx.normalized_math_signature(item["prompt"])
            if fp in cumulative_train_fps or sig in cumulative_train_sigs:
                exam_v2_contamination += 1
        for mitem in ex_multi:
            p0 = mitem["messages"][0]["content"]
            fp = qedx.prompt_fingerprint(p0)
            sig = qedx.normalized_math_signature(p0)
            if fp in cumulative_train_fps or sig in cumulative_train_sigs:
                exam_v2_contamination += 1

        # Legacy `exam_{lv}.jsonl` mirrors single-turn track matching trace_mode (backward compatible)
        legacy_track = ex_tir if trace_mode == "tir" else ex_nontir
        for fname, rows in (
            (f"exam_{lv}.jsonl", legacy_track),
            (f"exam_v2_nontir_{lv}.jsonl", ex_nontir),
            (f"exam_v2_tir_{lv}.jsonl", ex_tir),
            (f"exam_v2_multiturn_{lv}.jsonl", ex_multi),
        ):
            with (exams_dir / fname).open("w", encoding="utf-8") as fe:
                for row in rows:
                    fe.write(json.dumps(row, ensure_ascii=False) + "\n")

        stage_summaries[idx]["exam_count"] = len(legacy_track)
        stage_summaries[idx]["exam_v2_counts"] = {
            "nontir": len(ex_nontir),
            "tir": len(ex_tir),
            "multiturn": len(ex_multi),
        }

    total_sec = time.perf_counter() - t_start
    manifest = {
        "total_dialogues": total_dialogues,
        "total_approx_tokens": total_tokens,
        "trace_mode": "stage2_mix" if stage2_mix else trace_mode,
        "stage2_mix": stage2_mix,
        "tir_share": round(total_tir_dialogues / max(1, total_dialogues), 4),
        "unique_families_total": len(cumulative_families),
        "skeleton_id_collisions": skeleton_id_collisions,
        "exam_v2_contamination": exam_v2_contamination,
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
    p.add_argument("--stage2-mix", action="store_true", help="Compose 62%% Non-TIR + 38%% Stateful TIR SFT curriculum.")
    p.add_argument("--tir-ratio", type=float, default=0.38, help="Target TIR fraction when --stage2-mix is set.")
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
        stage2_mix=args.stage2_mix,
        tir_ratio=args.tir_ratio,
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
