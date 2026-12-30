"""Verification suite for the ADMG / Multi-Node SCM structural & behavioral diversity phase."""

from __future__ import annotations

from qedx.discovery import (
    audit_wl_vs_exact_collisions,
    build_cross_context_matrix,
    build_orthogonal_ood_axes,
    compute_5d_novelty_curve,
    verify_causal_twins,
)


def test_exact_canonicalization_and_wl2_audit() -> None:
    rep = audit_wl_vs_exact_collisions(n_graphs=1000, seed=2026)
    assert rep["exact_invariance_ok"] is True, rep
    assert rep["relabeling_invariance_failures"] == 0, rep
    assert rep["exact_unique_classes"] > 500, rep
    print("WL2_VS_EXACT_AUDIT:", rep)


def test_causal_twins_observational_eq_interventional_div() -> None:
    rep = verify_causal_twins(n_samples=8000, seed=2026)
    assert rep["all_passed"] is True and rep["pairs_passed"] == 4, rep
    print("CAUSAL_TWINS:", [(p["pair_id"], p["passive_cov_max_diff"], p["interventional_gap"]) for p in rep["pairs"]])


def test_cross_context_matrix_and_orthogonal_ood_axes() -> None:
    cc = build_cross_context_matrix()
    assert cc["mechanisms"] == 4 and cc["unit_systems"] == 3 and cc["observability_regimes"] == 3
    assert cc["total_context_cells"] == 90 and cc["dimensionless_invariant_verified"] is True, cc

    axes = build_orthogonal_ood_axes()
    assert axes["axis_causal_disjoint"] is True
    assert axes["axis_mechanism_disjoint"] is True
    assert axes["axis_strategy_disjoint"] is True
    assert axes["orthogonal_cells"] == 8, axes
    print("CROSS_CONTEXT_AND_OOD_AXES_OK:", cc["total_context_cells"], "cells |", axes["orthogonal_cells"], "orthogonal OOD cells")


def test_5d_novelty_curve_1k_10k_100k() -> None:
    res = compute_5d_novelty_curve((1_000, 10_000, 100_000), seed=2026)
    c = res["curve"]
    assert len(c) == 3
    assert c[-1]["unique_admg_canonical"] > 2_000, c
    assert c[-1]["unique_interventional_behaviors"] > 200, c
    assert c[-1]["unique_admg_canonical"] > c[1]["unique_admg_canonical"] > c[0]["unique_admg_canonical"]
    print("5D_NOVELTY_CURVE:", c)


if __name__ == "__main__":
    test_exact_canonicalization_and_wl2_audit()
    test_causal_twins_observational_eq_interventional_div()
    test_cross_context_matrix_and_orthogonal_ood_axes()
    test_5d_novelty_curve_1k_10k_100k()
    print("ALL ADMG/SCM PHASE TESTS PASSED")
