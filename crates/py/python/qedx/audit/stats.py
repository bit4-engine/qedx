"""Exact binomial confidence intervals (Clopper-Pearson, Wilson) and scorecard reporting."""

from __future__ import annotations

import math
from collections import defaultdict
from typing import Any

from .episode import ScientificEpisode, VerdictKind


def _betacf(a: float, b: float, x: float) -> float:
    """Lentz continued fraction for regularized incomplete beta I_x(a, b)."""
    max_iter = 200
    eps = 3.0e-12
    fpmin = 1.0e-300
    qab = a + b
    qap = a + 1.0
    qam = a - 1.0
    c = 1.0
    d = 1.0 - qab * x / qap
    if abs(d) < fpmin:
        d = fpmin
    d = 1.0 / d
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        if abs(d) < fpmin:
            d = fpmin
        c = 1.0 + aa / c
        if abs(c) < fpmin:
            c = fpmin
        d = 1.0 / d
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(
        math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x)
    )
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def _beta_ppf(q: float, a: float, b: float) -> float:
    lo, hi = 0.0, 1.0
    for _ in range(90):
        mid = 0.5 * (lo + hi)
        if _betainc(a, b, mid) < q:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def clopper_pearson(k: int, n: int, confidence: float = 0.95) -> tuple[float, float]:
    """Exact two-sided Clopper-Pearson binomial confidence interval `[lo, hi]`."""
    if n <= 0:
        return (0.0, 1.0)
    k = max(0, min(k, n))
    alpha = 1.0 - confidence
    if k == 0:
        # One-sided/exact upper bound at alpha (for rule-of-zero reporting, use alpha/2 for two-sided)
        lo = 0.0
        hi = 1.0 - (alpha / 2.0) ** (1.0 / n)
        return (lo, hi)
    if k == n:
        lo = (alpha / 2.0) ** (1.0 / n)
        hi = 1.0
        return (lo, hi)
    lo = _beta_ppf(alpha / 2.0, float(k), float(n - k + 1))
    hi = _beta_ppf(1.0 - alpha / 2.0, float(k + 1), float(n - k))
    return (lo, hi)


def clopper_pearson_upper_one_sided(k: int, n: int, confidence: float = 0.95) -> float:
    """Exact one-sided Clopper-Pearson upper bound on true failure rate `p`."""
    if n <= 0:
        return 1.0
    k = max(0, min(k, n))
    if k == n:
        return 1.0
    alpha = 1.0 - confidence
    if k == 0:
        return 1.0 - alpha ** (1.0 / n)
    return _beta_ppf(confidence, float(k + 1), float(n - k))


def wilson_interval(k: int, n: int, z: float = 1.959963984540054) -> tuple[float, float]:
    """Wilson score interval for binomial proportion `k / n`."""
    if n <= 0:
        return (0.0, 1.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _bucket_stats(eps: list[ScientificEpisode]) -> dict[str, Any]:
    counts: dict[str, int] = defaultdict(int)
    for ep in eps:
        counts[ep.final_verdict] += 1

    ta = counts[VerdictKind.TRUE_ACCEPT.value]
    tr = counts[VerdictKind.TRUE_REJECT.value]
    fa = counts[VerdictKind.FALSE_ACCEPT.value]
    fr = counts[VerdictKind.FALSE_REJECT.value]
    ind = counts[VerdictKind.INDETERMINATE.value]
    tmo = counts[VerdictKind.TIMEOUT.value]
    uns = counts[VerdictKind.UNSUPPORTED.value]
    nst = counts[VerdictKind.NUMERICAL_INSTABILITY.value]
    od = counts[VerdictKind.ORACLE_DISAGREEMENT.value]
    mi = counts[VerdictKind.MUTATION_INVALID.value]

    n_inv = tr + fa + sum(
        1
        for ep in eps
        if ep.expected_valid is False
        and ep.mutation_verified
        and ep.final_verdict
        in (
            VerdictKind.INDETERMINATE.value,
            VerdictKind.TIMEOUT.value,
            VerdictKind.UNSUPPORTED.value,
            VerdictKind.NUMERICAL_INSTABILITY.value,
        )
    )
    n_val = ta + fr + sum(
        1
        for ep in eps
        if ep.expected_valid is True
        and ep.mutation_verified
        and ep.final_verdict
        in (
            VerdictKind.INDETERMINATE.value,
            VerdictKind.TIMEOUT.value,
            VerdictKind.UNSUPPORTED.value,
            VerdictKind.NUMERICAL_INSTABILITY.value,
        )
    )

    far = (fa / n_inv) if n_inv > 0 else 0.0
    frr = (fr / n_val) if n_val > 0 else 0.0
    n_scored = n_inv + n_val
    ir = (ind / n_scored) if n_scored > 0 else 0.0
    unique_structs = len({ep.structural_signature for ep in eps if ep.structural_signature})

    return {
        "n_total": len(eps),
        "unique_structures": unique_structs,
        "n_valid_expected": n_val,
        "n_invalid_expected": n_inv,
        "true_accept": ta,
        "true_reject": tr,
        "false_accept": fa,
        "false_reject": fr,
        "indeterminate": ind,
        "timeout": tmo,
        "unsupported": uns,
        "numerical_instability": nst,
        "oracle_disagreement": od,
        "mutation_invalid": mi,
        "far": far,
        "far_cp95_upper": clopper_pearson_upper_one_sided(fa, n_inv, 0.95),
        "far_cp99_upper": clopper_pearson_upper_one_sided(fa, n_inv, 0.99),
        "frr": frr,
        "frr_cp95": clopper_pearson(fr, n_val, 0.95),
        "frr_wilson95": wilson_interval(fr, n_val),
        "ir": ir,
    }


def summarize_episodes(episodes: list[ScientificEpisode]) -> dict[str, Any]:
    """Compute overall, per-(domain, tool), and per-mutation_class FAR/FRR/IR stats with CP bounds."""
    groups: dict[str, list[ScientificEpisode]] = defaultdict(list)
    mut_groups: dict[str, list[ScientificEpisode]] = defaultdict(list)
    for ep in episodes:
        groups[f"{ep.domain}/{ep.tool}"].append(ep)
        mut_groups[ep.mutation_class].append(ep)
    by_tool = {key: _bucket_stats(groups[key]) for key in sorted(groups)}
    by_mutation_class = {key: _bucket_stats(mut_groups[key]) for key in sorted(mut_groups)}
    return {
        "overall": _bucket_stats(episodes),
        "by_tool": by_tool,
        "by_mutation_class": by_mutation_class,
    }


def _render_table(header_label: str, rows: list[tuple[str, dict[str, Any]]]) -> list[str]:
    lines = [
        f"| {header_label} | Uniq | N_inv | N_val | FA | FAR | CP95 Upper (FAR) | CP99 Upper (FAR) | FR | FRR | FRR CP95 | Indet | OracleDis | MutInv | Tmo/Uns/Instab |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for name, s in rows:
        fl, fh = s["frr_cp95"]
        lines.append(
            f"| `{name}` | {s['unique_structures']} | {s['n_invalid_expected']} | {s['n_valid_expected']} "
            f"| {s['false_accept']} | {s['far']*100:.2f}% "
            f"| {s['far_cp95_upper']*100:.2f}% | {s['far_cp99_upper']*100:.2f}% "
            f"| {s['false_reject']} | {s['frr']*100:.2f}% | [{fl*100:.1f}%, {fh*100:.1f}%] "
            f"| {s['indeterminate']} | {s['oracle_disagreement']} | {s['mutation_invalid']} "
            f"| {s['timeout']}/{s['unsupported']}/{s['numerical_instability']} |"
        )
    return lines


def format_scorecard_markdown(summary: dict[str, Any]) -> str:
    """Format `summarize_episodes(...)` output as Markdown tables (By Tool & By Mutation Class)."""
    tool_rows = [("OVERALL", summary["overall"])] + list(summary["by_tool"].items())
    mut_rows = [("OVERALL", summary["overall"])] + list(summary.get("by_mutation_class", {}).items())
    parts = [
        "### Scorecard — By Tool",
        "",
        *_render_table("Domain / Tool", tool_rows),
        "",
        "### Scorecard — By Mutation Class",
        "",
        *_render_table("Mutation Class", mut_rows),
    ]
    return "\n".join(parts)
