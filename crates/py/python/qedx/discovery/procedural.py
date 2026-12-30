"""Pure-Python procedural structural novelty curve generator (`1K -> 10K -> 100K`).

Measures structural saturation across:
  - Normalized symbolic AST compositions (`motif_a OP motif_b` + nesting + arity)
  - Causal DAG topologies (chain, fork, collider, mediated, coupled, conservation, threshold)
  - Composite physical/dimensional regimes

Zero external dependencies, zero MAYA coupling.
"""

from __future__ import annotations

import random
from typing import Any

BASE_MOTIFS = (
    "exp",
    "cos",
    "sin",
    "ln",
    "sqrt",
    "inv_pow",
    "poly2",
    "poly3",
    "rational_sat",
    "logistic",
    "gaussian",
    "damped_osc",
    "lorentz_gamma",
    "boltzmann",
    "power_frac",
)

BINARY_OPS = ("+", "*", "/", "compose", "minus")
UNARY_MODS = ("id", "neg", "sq", "abs", "recip", "shift")
DAG_TOPOLOGIES = (
    "single_cause",
    "chain_2",
    "chain_3",
    "fork_confounder",
    "collider",
    "mediated",
    "coupled_2loop",
    "conservation_pin",
    "threshold_piecewise",
    "latent_factor",
)
REGIME_TAGS = (
    "linear",
    "decay",
    "oscillatory",
    "singular_boundary",
    "saturation",
    "relativistic",
    "thermal_activated",
    "coupled_system",
)


def compute_novelty_curve(
    checkpoints: tuple[int, ...] = (1_000, 10_000, 100_000),
    seed: int = 2026,
) -> dict[str, Any]:
    """Sample up to `max(checkpoints)` procedural discovery episodes and report novelty growth."""
    rng = random.Random(seed)
    ordered = sorted(set(int(c) for c in checkpoints if c > 0))
    target = ordered[-1]

    ast_sigs: set[tuple[Any, ...]] = set()
    dag_sigs: set[tuple[Any, ...]] = set()
    comp_sigs: set[tuple[Any, ...]] = set()

    curve: list[dict[str, Any]] = []
    prev_n = 0
    prev_comp = 0
    cp_idx = 0

    for i in range(1, target + 1):
        depth = rng.choices((1, 2, 3), weights=(15, 50, 35))[0]
        m1 = rng.choice(BASE_MOTIFS)
        u1 = rng.choice(UNARY_MODS)
        if depth == 1:
            ast_sig: tuple[Any, ...] = (u1, m1)
        elif depth == 2:
            op = rng.choice(BINARY_OPS)
            m2 = rng.choice(BASE_MOTIFS)
            u2 = rng.choice(UNARY_MODS)
            ast_sig = (op, u1, m1, u2, m2)
        else:
            op1 = rng.choice(BINARY_OPS)
            op2 = rng.choice(BINARY_OPS)
            m2 = rng.choice(BASE_MOTIFS)
            m3 = rng.choice(BASE_MOTIFS)
            ast_sig = (op1, u1, m1, op2, m2, m3)

        dag_base = rng.choice(DAG_TOPOLOGIES)
        n_vars = rng.randint(1, 4)
        n_hidden = rng.randint(0, 1)
        dag_sig = (dag_base, n_vars, n_hidden)

        regime = rng.choice(REGIME_TAGS)
        comp_sig = (ast_sig, dag_sig, regime)

        ast_sigs.add(ast_sig)
        dag_sigs.add(dag_sig)
        comp_sigs.add(comp_sig)

        if cp_idx < len(ordered) and i == ordered[cp_idx]:
            batch = i - prev_n
            new_comp = len(comp_sigs) - prev_comp
            curve.append(
                {
                    "n_episodes": i,
                    "unique_ast_signatures": len(ast_sigs),
                    "unique_causal_dags": len(dag_sigs),
                    "unique_composite_topologies": len(comp_sigs),
                    "unique_ratio_pct": round(len(comp_sigs) / i * 100.0, 2),
                    "marginal_novelty_pct": round(new_comp / max(batch, 1) * 100.0, 2),
                }
            )
            prev_n = i
            prev_comp = len(comp_sigs)
            cp_idx += 1

    return {
        "seed": seed,
        "checkpoints": ordered,
        "curve": curve,
        "saturated_at_100k": curve[-1]["marginal_novelty_pct"] < 5.0 if curve else False,
    }
