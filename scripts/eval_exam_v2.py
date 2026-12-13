#!/usr/bin/env python3
"""Evaluate Bit4 or oracle predictions across Stage 3 `exam_v2` (Non-TIR, TIR, Multi-Turn)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
PY_ROOT = REPO_ROOT / "crates" / "py" / "python"
if str(PY_ROOT) not in sys.path:
    sys.path.insert(0, str(PY_ROOT))

import qedx  # noqa: E402
from qedx.exam_v2 import LEVEL_ORDER  # noqa: E402


def _load_predictions(path: Path | None) -> tuple[dict[str, str], dict[str, str], dict[str, list[dict[str, str]]]]:
    nontir: dict[str, str] = {}
    tir: dict[str, str] = {}
    multiturn: dict[str, list[dict[str, str]]] = {}
    if path is None:
        return nontir, tir, multiturn
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        key = f"{row.get('level', '')}:{row.get('id', '')}"
        track = str(row.get("track", "nontir")).lower()
        if track == "tir":
            tir[key] = str(row.get("response", ""))
        elif track == "multiturn":
            multiturn[key] = list(row.get("messages", []))
        else:
            nontir[key] = str(row.get("response", ""))
    return nontir, tir, multiturn


def main() -> None:
    p = argparse.ArgumentParser(description="Stage 3 exam_v2 evaluator across L0..L6.")
    p.add_argument("--exams-dir", type=Path, required=True)
    p.add_argument("--mode", choices=["oracle", "predictions"], default="oracle")
    p.add_argument("--predictions", type=Path, default=None)
    p.add_argument("--levels", default=",".join(LEVEL_ORDER))
    p.add_argument("--out", type=Path, default=None)
    args = p.parse_args()

    ev = qedx.ExamV2Evaluator()
    levels = [lv.strip().upper() for lv in args.levels.split(",") if lv.strip()]

    if args.mode == "oracle":
        report = ev.evaluate_exam_dir(args.exams_dir, levels=levels)
    else:
        if args.predictions is None:
            raise SystemExit("--predictions is required when --mode predictions")
        nt_preds, tir_preds, mt_preds = _load_predictions(args.predictions)
        report = ev.evaluate_exam_dir(
            args.exams_dir,
            nontir_fn=lambda it: nt_preds.get(f"{it.get('level', '')}:{it.get('id', '')}", ""),
            tir_fn=lambda it: tir_preds.get(f"{it.get('level', '')}:{it.get('id', '')}", ""),
            multiturn_fn=lambda it: mt_preds.get(f"{it.get('level', '')}:{it.get('id', '')}", []),
            levels=levels,
        )

    rendered = json.dumps(report, indent=2)
    if args.out is not None:
        args.out.write_text(rendered + "\n", encoding="utf-8")
    print(rendered)


if __name__ == "__main__":
    main()
