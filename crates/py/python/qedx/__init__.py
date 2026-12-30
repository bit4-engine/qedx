"""Microsecond STEM verifier, PRM scorer, and synthetic data bridge for Bit4 / RLVR."""

from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any


def _find_library() -> Path:
    env_path = os.environ.get("QEDX_LIB_PATH")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p

    if sys.platform == "darwin":
        lib_name = "libqedx_py.dylib"
    elif sys.platform.startswith("win"):
        lib_name = "qedx_py.dll"
    else:
        lib_name = "libqedx_py.so"

    repo_root = Path(__file__).resolve().parents[4]
    candidates = [
        repo_root / "target" / "release" / lib_name,
        repo_root / "target" / "debug" / lib_name,
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not locate {lib_name}. Build with `cargo build -p qedx-py --release` or set QEDX_LIB_PATH."
    )


_LIB = ctypes.CDLL(str(_find_library()))

_LIB.qedx_is_equiv.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_LIB.qedx_is_equiv.restype = ctypes.c_int

_LIB.qedx_is_equiv_seeded.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64]
_LIB.qedx_is_equiv_seeded.restype = ctypes.c_int

_LIB.qedx_is_equiv_qty.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_double,
    ctypes.c_double,
    ctypes.c_int,
]
_LIB.qedx_is_equiv_qty.restype = ctypes.c_int

_LIB.qedx_score_prm_json.argtypes = [ctypes.c_char_p]
_LIB.qedx_score_prm_json.restype = ctypes.c_void_p

_LIB.qedx_score_prm_grounded_json.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
_LIB.qedx_score_prm_grounded_json.restype = ctypes.c_void_p

_LIB.qedx_balance_reaction.argtypes = [ctypes.c_char_p]
_LIB.qedx_balance_reaction.restype = ctypes.c_void_p

_LIB.qedx_generate_jsonl.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
]
_LIB.qedx_generate_jsonl.restype = ctypes.c_void_p

_LIB.qedx_generate_jsonl_with.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.qedx_generate_jsonl_with.restype = ctypes.c_void_p

_LIB.qedx_generate_jsonl_filtered.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.qedx_generate_jsonl_filtered.restype = ctypes.c_void_p

_LIB.qedx_mine_hard_jsonl.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.qedx_mine_hard_jsonl.restype = ctypes.c_void_p

_LIB.qedx_mine_hard_jsonl_with.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.qedx_mine_hard_jsonl_with.restype = ctypes.c_void_p

_LIB.qedx_mine_hard_jsonl_filtered.argtypes = [
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_size_t,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.qedx_mine_hard_jsonl_filtered.restype = ctypes.c_void_p

_LIB.qedx_tir_exec.argtypes = [ctypes.c_char_p]
_LIB.qedx_tir_exec.restype = ctypes.c_void_p

_LIB.qedx_diff.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_LIB.qedx_diff.restype = ctypes.c_void_p

_LIB.qedx_grad.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_LIB.qedx_grad.restype = ctypes.c_void_p

_LIB.qedx_solve.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_LIB.qedx_solve.restype = ctypes.c_void_p

_LIB.qedx_integrate.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_LIB.qedx_integrate.restype = ctypes.c_void_p

_LIB.qedx_limit.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
_LIB.qedx_limit.restype = ctypes.c_void_p

_LIB.qedx_stats_json.argtypes = [ctypes.c_char_p]
_LIB.qedx_stats_json.restype = ctypes.c_void_p

_LIB.qedx_linreg_json.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_LIB.qedx_linreg_json.restype = ctypes.c_void_p

_LIB.qedx_matrix_op_json.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
_LIB.qedx_matrix_op_json.restype = ctypes.c_void_p

_LIB.qedx_diagnose_and_coach_json.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.qedx_diagnose_and_coach_json.restype = ctypes.c_void_p

_LIB.qedx_generate_drill_jsonl.argtypes = [
    ctypes.c_char_p,
    ctypes.c_uint8,
    ctypes.c_size_t,
    ctypes.c_uint64,
    ctypes.c_char_p,
]
_LIB.qedx_generate_drill_jsonl.restype = ctypes.c_void_p

_LIB.qedx_generate_drill_jsonl_filtered.argtypes = [
    ctypes.c_char_p,
    ctypes.c_uint8,
    ctypes.c_size_t,
    ctypes.c_uint64,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.qedx_generate_drill_jsonl_filtered.restype = ctypes.c_void_p

_LIB.qedx_prompt_fingerprint.argtypes = [ctypes.c_char_p]
_LIB.qedx_prompt_fingerprint.restype = ctypes.c_uint64

_LIB.qedx_tcb_check_poly_eq.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_LIB.qedx_tcb_check_poly_eq.restype = ctypes.c_int

_LIB.qedx_tcb_check_deriv.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
_LIB.qedx_tcb_check_deriv.restype = ctypes.c_int

_LIB.qedx_tcb_check_antideriv.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_char_p]
_LIB.qedx_tcb_check_antideriv.restype = ctypes.c_int

_LIB.qedx_score_proof_chain_tcb_json.argtypes = [ctypes.c_char_p]
_LIB.qedx_score_proof_chain_tcb_json.restype = ctypes.c_void_p

_LIB.qedx_eval_ball_json.argtypes = [ctypes.c_char_p]
_LIB.qedx_eval_ball_json.restype = ctypes.c_void_p

_LIB.qedx_generate_dialogues_jsonl.argtypes = [
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.c_uint64,
    ctypes.c_char_p,
    ctypes.c_bool,
    ctypes.c_char_p,
]
_LIB.qedx_generate_dialogues_jsonl.restype = ctypes.c_void_p

_LIB.qedx_generate_level_exam_jsonl.argtypes = [
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.c_uint64,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.qedx_generate_level_exam_jsonl.restype = ctypes.c_void_p

_LIB.qedx_generate_level_exam_multiturn_jsonl.argtypes = [
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.c_uint64,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.qedx_generate_level_exam_multiturn_jsonl.restype = ctypes.c_void_p

_LIB.qedx_generate_didactic_jsonl.argtypes = [
    ctypes.c_size_t,
    ctypes.c_uint64,
    ctypes.c_char_p,
]
_LIB.qedx_generate_didactic_jsonl.restype = ctypes.c_void_p

_LIB.qedx_normalized_math_signature.argtypes = [ctypes.c_char_p]
_LIB.qedx_normalized_math_signature.restype = ctypes.c_uint64

_LIB.qedx_verify_dialogue_json.argtypes = [ctypes.c_char_p]
_LIB.qedx_verify_dialogue_json.restype = ctypes.c_void_p

_LIB.qedx_generate_stream_json.argtypes = [
    ctypes.c_char_p,
    ctypes.c_uint64,
    ctypes.c_uint32,
    ctypes.c_uint64,
    ctypes.c_uint64,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
]
_LIB.qedx_generate_stream_json.restype = ctypes.c_void_p

_LIB.qedx_filter_dataset_json.argtypes = [
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_char_p,
    ctypes.c_double,
    ctypes.c_int,
    ctypes.c_char_p,
    ctypes.c_size_t,
]
_LIB.qedx_filter_dataset_json.restype = ctypes.c_void_p

_LIB.qedx_is_equiv_detailed_json.argtypes = [ctypes.c_char_p, ctypes.c_char_p, ctypes.c_uint64]
_LIB.qedx_is_equiv_detailed_json.restype = ctypes.c_void_p

_LIB.qedx_tcb_check_exactness_json.argtypes = [ctypes.c_char_p, ctypes.c_char_p]
_LIB.qedx_tcb_check_exactness_json.restype = ctypes.c_void_p

_LIB.qedx_tcb_check_lie_jacobi_json.argtypes = [ctypes.c_char_p]
_LIB.qedx_tcb_check_lie_jacobi_json.restype = ctypes.c_void_p

_LIB.qedx_tcb_check_chain_json.argtypes = [ctypes.c_char_p, ctypes.c_int]
_LIB.qedx_tcb_check_chain_json.restype = ctypes.c_void_p

_LIB.qedx_free_str.argtypes = [ctypes.c_void_p]
_LIB.qedx_free_str.restype = None


def _take_c_str(ptr: int | None) -> str:
    if not ptr:
        return ""
    try:
        return ctypes.cast(ptr, ctypes.c_char_p).value.decode("utf-8")
    finally:
        _LIB.qedx_free_str(ptr)


def is_equiv(lhs: str, rhs: str, seed: int = 0) -> bool:
    if seed == 0:
        rc = _LIB.qedx_is_equiv(lhs.encode("utf-8"), rhs.encode("utf-8"))
    else:
        rc = _LIB.qedx_is_equiv_seeded(lhs.encode("utf-8"), rhs.encode("utf-8"), int(seed))
    if rc < 0:
        raise ValueError("Invalid input passed to qedx_is_equiv")
    return rc == 1


def is_equiv_qty(
    lhs: str,
    rhs: str,
    rel_tol: float = 0.0,
    abs_tol: float = 0.0,
    check_sig_figs: bool = False,
) -> bool:
    rc = _LIB.qedx_is_equiv_qty(
        lhs.encode("utf-8"),
        rhs.encode("utf-8"),
        rel_tol,
        abs_tol,
        int(check_sig_figs),
    )
    if rc < 0:
        raise ValueError("Invalid input passed to qedx_is_equiv_qty")
    return rc == 1


def score_prm(
    steps: list[str],
    problem: str | None = None,
    reference: str | None = None,
) -> dict[str, Any]:
    joined = " || ".join(steps)
    if problem is None and reference is None:
        raw_json = _take_c_str(_LIB.qedx_score_prm_json(joined.encode("utf-8")))
    else:
        raw_json = _take_c_str(
            _LIB.qedx_score_prm_grounded_json(
                joined.encode("utf-8"),
                problem.encode("utf-8") if problem is not None else None,
                reference.encode("utf-8") if reference is not None else None,
            )
        )
    return json.loads(raw_json)


def balance_reaction(rxn: str) -> str:
    out = _take_c_str(_LIB.qedx_balance_reaction(rxn.encode("utf-8")))
    if out.startswith("ERR:"):
        raise ValueError(out[4:])
    return out


def generate_samples(
    count: int = 32,
    seed: int = 42,
    shard_id: int = 0,
    domain: str = "mixed",
    curriculum: str = "balanced",
    trace_mode: str = "pure_cot",
    families: list[str] | None = None,
) -> list[dict[str, Any]]:
    if families:
        fams_csv = ",".join(str(f).strip() for f in families if str(f).strip())
        raw = _take_c_str(
            _LIB.qedx_generate_jsonl_filtered(
                seed,
                shard_id,
                count,
                domain.encode("utf-8"),
                curriculum.encode("utf-8"),
                trace_mode.encode("utf-8"),
                fams_csv.encode("utf-8"),
            )
        )
    else:
        raw = _take_c_str(
            _LIB.qedx_generate_jsonl_with(
                seed,
                shard_id,
                count,
                domain.encode("utf-8"),
                curriculum.encode("utf-8"),
                trace_mode.encode("utf-8"),
            )
        )
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def grad(expr: str, vars: str = "x,y") -> str:
    out = _take_c_str(_LIB.qedx_grad(expr.encode("utf-8"), vars.encode("utf-8")))
    if out.startswith("ERR:"):
        raise ValueError(out[4:])
    return out


def generate_stream(
    out_dir: str,
    target_tokens: int = 10_000_000,
    shard_tokens: int = 5_000_000,
    seed: int = 2026,
    start_shard_id: int = 0,
    domain: str = "mixed",
    output_format: str = "textbook",
    trace_mode: str = "pure_cot",
    curriculum: str = "balanced",
    compress: str = "zstd",
) -> dict[str, Any]:
    raw_json = _take_c_str(
        _LIB.qedx_generate_stream_json(
            out_dir.encode("utf-8"),
            seed,
            start_shard_id,
            target_tokens,
            shard_tokens,
            domain.encode("utf-8"),
            output_format.encode("utf-8"),
            trace_mode.encode("utf-8"),
            curriculum.encode("utf-8"),
            compress.encode("utf-8"),
        )
    )
    res = json.loads(raw_json)
    if "error" in res:
        raise RuntimeError(res["error"])
    return res


def filter_dataset(
    input_path: str,
    out_pass: str,
    out_reject: str | None = None,
    min_prm: float = 0.85,
    reject_first_error: bool = False,
    prose_steps_mode: str = "extract",
    max_records: int | None = None,
) -> dict[str, Any]:
    raw_json = _take_c_str(
        _LIB.qedx_filter_dataset_json(
            input_path.encode("utf-8"),
            out_pass.encode("utf-8"),
            out_reject.encode("utf-8") if out_reject else None,
            min_prm,
            int(reject_first_error),
            prose_steps_mode.encode("utf-8"),
            max_records or 0,
        )
    )
    res = json.loads(raw_json)
    if "error" in res:
        raise RuntimeError(res["error"])
    return res


def tir_exec(cmd: str) -> str:
    return _take_c_str(_LIB.qedx_tir_exec(cmd.encode("utf-8")))


def diff(expr: str, var: str = "x") -> str:
    out = _take_c_str(_LIB.qedx_diff(expr.encode("utf-8"), var.encode("utf-8")))
    if out.startswith("ERR:"):
        raise ValueError(out[4:])
    return out


def mine_hard_examples(
    failed_rules: dict[str, int] | None = None,
    failed_domains: dict[str, int] | None = None,
    count: int = 32,
    seed: int = 42,
    shard_id: int = 0,
    curriculum: str = "balanced",
    trace_mode: str = "pure_cot",
    families: list[str] | None = None,
) -> list[dict[str, Any]]:
    rules_csv = ",".join(f"{k}:{v}" for k, v in (failed_rules or {}).items())
    doms_csv = ",".join(f"{k}:{v}" for k, v in (failed_domains or {}).items())
    if families:
        fams_csv = ",".join(str(f).strip() for f in families if str(f).strip())
        raw = _take_c_str(
            _LIB.qedx_mine_hard_jsonl_filtered(
                seed,
                shard_id,
                count,
                rules_csv.encode("utf-8"),
                doms_csv.encode("utf-8"),
                curriculum.encode("utf-8"),
                trace_mode.encode("utf-8"),
                fams_csv.encode("utf-8"),
            )
        )
    else:
        raw = _take_c_str(
            _LIB.qedx_mine_hard_jsonl_with(
                seed,
                shard_id,
                count,
                rules_csv.encode("utf-8"),
                doms_csv.encode("utf-8"),
                curriculum.encode("utf-8"),
                trace_mode.encode("utf-8"),
            )
        )
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def solve(eq: str, var: str = "x") -> str:
    out = _take_c_str(_LIB.qedx_solve(eq.encode("utf-8"), var.encode("utf-8")))
    if out.startswith("ERR:"):
        raise ValueError(out[4:])
    return out


def integrate(expr: str, var: str = "x") -> str:
    out = _take_c_str(_LIB.qedx_integrate(expr.encode("utf-8"), var.encode("utf-8")))
    if out.startswith("ERR:"):
        raise ValueError(out[4:])
    return out


def limit(expr: str, var: str = "x", point: str = "0") -> str:
    out = _take_c_str(
        _LIB.qedx_limit(expr.encode("utf-8"), var.encode("utf-8"), str(point).encode("utf-8"))
    )
    if out.startswith("ERR:"):
        raise ValueError(out[4:])
    return out


def stats(values: list[float] | str) -> dict[str, Any]:
    csv = ",".join(str(v) for v in values) if isinstance(values, (list, tuple)) else str(values)
    res = json.loads(_take_c_str(_LIB.qedx_stats_json(csv.encode("utf-8"))))
    if "error" in res:
        raise ValueError(res["error"])
    return res


def linreg(xs: list[float] | str, ys: list[float] | str) -> dict[str, Any]:
    x_csv = ",".join(str(v) for v in xs) if isinstance(xs, (list, tuple)) else str(xs)
    y_csv = ",".join(str(v) for v in ys) if isinstance(ys, (list, tuple)) else str(ys)
    res = json.loads(_take_c_str(_LIB.qedx_linreg_json(x_csv.encode("utf-8"), y_csv.encode("utf-8"))))
    if "error" in res:
        raise ValueError(res["error"])
    return res


def matrix_op(op: str, matrix_a: str, extra_b: str = "") -> dict[str, Any]:
    res = json.loads(
        _take_c_str(
            _LIB.qedx_matrix_op_json(
                op.encode("utf-8"),
                matrix_a.encode("utf-8"),
                extra_b.encode("utf-8"),
            )
        )
    )
    if not res.get("ok", False):
        raise ValueError(res.get("error", "matrix_op failed"))
    return res


def diagnose_and_coach(
    problem_prompt: str,
    reference_answer: str,
    model_answer: str,
    steps: list[str] | None = None,
    family: str = "",
    domain: str = "",
) -> dict[str, Any]:
    joined = " || ".join(steps or [])
    raw = _take_c_str(
        _LIB.qedx_diagnose_and_coach_json(
            problem_prompt.encode("utf-8"),
            reference_answer.encode("utf-8"),
            model_answer.encode("utf-8"),
            joined.encode("utf-8"),
            family.encode("utf-8"),
            domain.encode("utf-8"),
        )
    )
    return json.loads(raw)


def generate_drill(
    family_or_rule: str,
    difficulty_tier: int = 2,
    count: int = 6,
    seed: int = 42,
    exclude_prompt_fps: list[int] | set[int] | None = None,
    families: list[str] | None = None,
) -> list[dict[str, Any]]:
    csv = ",".join(str(int(fp)) for fp in (exclude_prompt_fps or []))
    if families:
        fams_csv = ",".join(str(f).strip() for f in families if str(f).strip())
        raw = _take_c_str(
            _LIB.qedx_generate_drill_jsonl_filtered(
                family_or_rule.encode("utf-8"),
                int(difficulty_tier),
                int(count),
                int(seed),
                csv.encode("utf-8"),
                fams_csv.encode("utf-8"),
            )
        )
    else:
        raw = _take_c_str(
            _LIB.qedx_generate_drill_jsonl(
                family_or_rule.encode("utf-8"),
                int(difficulty_tier),
                int(count),
                int(seed),
                csv.encode("utf-8"),
            )
        )
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def prompt_fingerprint(prompt: str) -> int:
    return int(_LIB.qedx_prompt_fingerprint(prompt.encode("utf-8")))


def tcb_check_poly_eq(lhs: str, rhs: str) -> bool:
    """Verify polynomial identity in the physically isolated LCF qedx-tcb checker."""
    rc = _LIB.qedx_tcb_check_poly_eq(lhs.encode("utf-8"), rhs.encode("utf-8"))
    if rc < 0:
        raise RuntimeError("qedx_tcb_check_poly_eq failed")
    return bool(rc)


def tcb_check_deriv(expr: str, var: str, claimed: str) -> bool:
    """Verify formal derivative d(expr)/d(var) == claimed in isolated qedx-tcb."""
    rc = _LIB.qedx_tcb_check_deriv(
        expr.encode("utf-8"), var.encode("utf-8"), claimed.encode("utf-8")
    )
    if rc < 0:
        raise RuntimeError("qedx_tcb_check_deriv failed")
    return bool(rc)


def tcb_check_antideriv(integrand: str, var: str, claimed: str) -> bool:
    """Verify antiderivative d(claimed)/d(var) == integrand in isolated qedx-tcb."""
    rc = _LIB.qedx_tcb_check_antideriv(
        integrand.encode("utf-8"), var.encode("utf-8"), claimed.encode("utf-8")
    )
    if rc < 0:
        raise RuntimeError("qedx_tcb_check_antideriv failed")
    return bool(rc)


def is_equiv_detailed(lhs: str, rhs: str, seed: int = 0) -> dict[str, Any]:
    """Return structured equivalence status (`Equivalent`/`NotEquivalent`/`Indeterminate`)."""
    raw = _take_c_str(
        _LIB.qedx_is_equiv_detailed_json(lhs.encode("utf-8"), rhs.encode("utf-8"), int(seed))
    )
    return json.loads(raw)


def tcb_check_exactness(d_k: list[list[Any]], d_kp1: list[list[Any]]) -> dict[str, Any]:
    """Check full exactness (`d_k * d_{k+1} = 0` and `im = ker`) in isolated qedx-tcb."""
    a = json.dumps([[str(x) for x in r] for r in d_k]).encode("utf-8")
    b = json.dumps([[str(x) for x in r] for r in d_kp1]).encode("utf-8")
    return json.loads(_take_c_str(_LIB.qedx_tcb_check_exactness_json(a, b)))


def tcb_check_lie_jacobi(structure: list[list[list[Any]]]) -> dict[str, Any]:
    """Check Lie algebra antisymmetry and Jacobi identity in isolated qedx-tcb."""
    s = json.dumps([[[str(x) for x in row] for row in mat] for mat in structure]).encode("utf-8")
    return json.loads(_take_c_str(_LIB.qedx_tcb_check_lie_jacobi_json(s)))


def tcb_check_chain(steps: list[list[str]], equality_only: bool = True) -> dict[str, Any]:
    """Check continuous `EquationalChain` or `DerivationChain` in isolated qedx-tcb."""
    payload = json.dumps(steps).encode("utf-8")
    return json.loads(
        _take_c_str(_LIB.qedx_tcb_check_chain_json(payload, int(bool(equality_only))))
    )


def score_proof_chain_tcb(steps: list[str]) -> dict[str, Any]:
    """Strategy-agnostic TCB verification across equational, derivative, and antiderivative steps."""
    joined = " || ".join(steps)
    return json.loads(_take_c_str(_LIB.qedx_score_proof_chain_tcb_json(joined.encode("utf-8"))))


def eval_ball(expr: str) -> dict[str, Any]:
    """Evaluate expression with outward-rounded Ball64 interval arithmetic (`mid +/- rad`)."""
    res = json.loads(_take_c_str(_LIB.qedx_eval_ball_json(expr.encode("utf-8"))))
    if not res.get("ok", False):
        raise ValueError(res.get("error", "eval_ball failed"))
    return res


def render_chatml(messages: list[dict[str, str]]) -> str:
    """Format a multi-turn message list into standard ChatML text."""
    parts = []
    for m in messages:
        parts.append(f"<|im_start|>{m['role']}\n{m['content'].strip()}<|im_end|>")
    return "\n".join(parts)


def generate_dialogues(
    level: str = "L0",
    count: int = 64,
    seed: int = 42,
    trace_mode: str = "mixed",
    include_replay: bool = True,
    families: list[str] | None = None,
    fmt: str = "jsonl",
) -> list[dict[str, Any]] | list[str]:
    """Generate prerequisite-ordered multi-turn verified STEM dialogues (`L0..L6`)."""
    fams_csv = ",".join(str(f).strip() for f in (families or []) if str(f).strip())
    raw = _take_c_str(
        _LIB.qedx_generate_dialogues_jsonl(
            level.encode("utf-8"),
            int(count),
            int(seed),
            trace_mode.encode("utf-8"),
            bool(include_replay),
            fams_csv.encode("utf-8"),
        )
    )
    items = [json.loads(line) for line in raw.splitlines() if line.strip()]
    if fmt.lower() == "chatml":
        return [render_chatml(it["messages"]) for it in items]
    return items


def generate_level_exam(
    level: str = "L0",
    count: int = 200,
    seed: int = 99991,
    trace_mode: str = "mixed",
    exclude_prompt_fps: list[int] | set[int] | None = None,
) -> list[dict[str, Any]]:
    """Generate a held-out single-turn promotion exam strictly scoped to `level`."""
    csv = ",".join(str(int(fp)) for fp in (exclude_prompt_fps or []))
    raw = _take_c_str(
        _LIB.qedx_generate_level_exam_jsonl(
            level.encode("utf-8"),
            int(count),
            int(seed),
            trace_mode.encode("utf-8"),
            csv.encode("utf-8"),
        )
    )
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def generate_level_exam_multiturn(
    level: str = "L0",
    count: int = 100,
    seed: int = 99991,
    trace_mode: str = "mixed",
    exclude_prompt_fps: list[int] | set[int] | None = None,
) -> list[dict[str, Any]]:
    """Generate a held-out multi-turn (WhatIf/Socratic/MultiTurnTir) promotion exam strictly scoped to `level`."""
    csv = ",".join(str(int(fp)) for fp in (exclude_prompt_fps or []))
    raw = _take_c_str(
        _LIB.qedx_generate_level_exam_multiturn_jsonl(
            level.encode("utf-8"),
            int(count),
            int(seed),
            trace_mode.encode("utf-8"),
            csv.encode("utf-8"),
        )
    )
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def generate_didactic(
    count: int = 64,
    seed: int = 42,
    families: list[str] | None = None,
) -> list[dict[str, Any]]:
    """Generate Stage 1A Pure-CoT `DidacticDoc` pretraining micro-chapters."""
    fams_csv = ",".join(str(f).strip() for f in (families or []) if str(f).strip())
    raw = _take_c_str(
        _LIB.qedx_generate_didactic_jsonl(
            int(count),
            int(seed),
            fams_csv.encode("utf-8"),
        )
    )
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def normalized_math_signature(prompt: str) -> int:
    """Case-folded, whitespace/punctuation-normalized 64-bit hash for near-clone train/exam deduplication."""
    return int(_LIB.qedx_normalized_math_signature(prompt.encode("utf-8")))


def verify_dialogue(
    messages: list[dict[str, Any]],
    skeleton: dict[str, Any] | list[dict[str, Any]],
    source_messages: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Verify every turn of a multi-turn STEM dialogue (equivalence, anti-leak Socratic hint, live TIR)."""
    turn_specs = skeleton["turn_specs"] if isinstance(skeleton, dict) else list(skeleton)
    payload_obj: dict[str, Any] = {"messages": messages, "turn_specs": turn_specs}
    src_msgs = source_messages
    if src_msgs is None and isinstance(skeleton, dict) and "messages" in skeleton and messages is not skeleton["messages"]:
        src_msgs = skeleton["messages"]
    if src_msgs is not None:
        payload_obj["source_messages"] = src_msgs
    payload = json.dumps(payload_obj)
    return json.loads(_take_c_str(_LIB.qedx_verify_dialogue_json(payload.encode("utf-8"))))


from .mastery import MasteryExamSession  # noqa: E402, F401
from .exam_v2 import ExamV2Evaluator  # noqa: E402, F401
from .lean_bridge import LeanVerifier, LeanVerifyReport  # noqa: E402, F401
