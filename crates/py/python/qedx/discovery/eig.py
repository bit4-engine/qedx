"""Deterministic seeded Bayesian Experimental Design (BED) & EIG engine (`O(K^2)` exact quadrature).

Supports:
  - Discrete competing hypotheses (`discrete_posterior_update`, `discrete_eig_bits`, `cost_weighted_voi`)
  - Continuous parameter grids (`continuous_grid_posterior_update`, `continuous_eig_bits`)

Zero external dependencies (pure stdlib `math`), 100% reproducible, zero Monte Carlo jitter.
"""

from __future__ import annotations

import math
from typing import Any, Callable


def _log_gauss_pdf(y: float, mu: float, sigma: float) -> float:
    s = max(sigma, 1e-12)
    z = (y - mu) / s
    return -0.5 * z * z - math.log(s * math.sqrt(2.0 * math.pi))


def _normalize_log_probs(log_ps: list[float]) -> list[float]:
    if not log_ps:
        return []
    m = max(log_ps)
    exps = [math.exp(lp - m) for lp in log_ps]
    tot = sum(exps)
    if tot <= 0.0 or not math.isfinite(tot):
        return [1.0 / len(log_ps)] * len(log_ps)
    return [e / tot for e in exps]


def entropy_bits(probs: list[float]) -> float:
    """Shannon entropy `H(p)` in bits."""
    h = 0.0
    for p in probs:
        if p > 1e-15:
            h -= p * math.log2(p)
    return max(0.0, h)


def discrete_posterior_update(
    prior: list[float],
    predictions: list[float],
    y_obs: float,
    sigma: float,
) -> list[float]:
    """Log-sum-exp stabilized Bayes update under Gaussian observation likelihood."""
    if len(prior) != len(predictions):
        raise ValueError("prior and predictions must have equal length")
    log_post = [
        (math.log(max(p, 1e-300)) + _log_gauss_pdf(y_obs, mu, sigma))
        for p, mu in zip(prior, predictions)
    ]
    return _normalize_log_probs(log_post)


# Deterministic standard-normal quantile grid (symmetric 15-point Simpson/midpoint quadrature)
def _norm_ppf_approx(q: float) -> float:
    """Beasley-Springer-Moro style rational approximation to Phi^{-1}(q) for q in (0, 1)."""
    q = min(max(q, 1e-9), 1.0 - 1e-9)
    p = q - 0.5
    if abs(p) <= 0.42:
        r = p * p
        num = (((-25.44106049637 * r + 41.39119773534) * r - 18.61500062529) * r + 2.50662823884) * p
        den = (((3.13082909833 * r - 21.06224101826) * r + 23.08336743743) * r - 8.47351093090) * r + 1.0
        return num / den
    r = q if p < 0.0 else 1.0 - q
    r = math.sqrt(-math.log(r))
    # Abramowitz & Stegun 26.2.23 tail approximation
    val = r - (2.515517 + 0.802853 * r + 0.010328 * r * r) / (
        1.0 + 1.432788 * r + 0.189269 * r * r + 0.001308 * r * r * r
    )
    return -val if p < 0.0 else val


def _std_normal_quadrature(n_quad: int) -> list[float]:
    n = max(5, n_quad)
    return [_norm_ppf_approx((i + 0.5) / n) for i in range(n)]


def discrete_eig_bits(
    prior: list[float],
    predictions: list[float],
    sigma: float,
    n_quad: int = 15,
) -> float:
    """Expected Information Gain `I(H; Y | xi)` in bits via deterministic quantile quadrature."""
    if not prior or len(prior) != len(predictions):
        return 0.0
    s = max(sigma, 1e-12)
    h_prior = entropy_bits(prior)
    if h_prior <= 1e-12:
        return 0.0
    z_nodes = _std_normal_quadrature(n_quad)
    w = 1.0 / len(z_nodes)
    exp_post_h = 0.0
    for p_h, mu_h in zip(prior, predictions):
        if p_h <= 1e-12:
            continue
        inner = 0.0
        for z in z_nodes:
            y = mu_h + s * z
            post = discrete_posterior_update(prior, predictions, y, s)
            inner += w * entropy_bits(post)
        exp_post_h += p_h * inner
    return max(0.0, h_prior - exp_post_h)


def cost_weighted_voi(
    prior: list[float],
    predictions: list[float],
    sigma: float,
    cost: float,
    n_quad: int = 15,
) -> float:
    """Value of Information per unit cost: `EIG(xi) / max(cost, 1e-9)`."""
    return discrete_eig_bits(prior, predictions, sigma, n_quad=n_quad) / max(cost, 1e-9)


def select_optimal_design(
    prior: list[float],
    candidate_designs: list[tuple[dict[str, float], float]],
    predict_fn: Callable[[dict[str, float]], list[float]],
    sigma: float,
    n_quad: int = 15,
) -> dict[str, Any]:
    """Rank candidate designs by `EIG / cost` and return the optimal design with full scores."""
    scored: list[dict[str, Any]] = []
    for design, cost in candidate_designs:
        preds = predict_fn(design)
        eig = discrete_eig_bits(prior, preds, sigma, n_quad=n_quad)
        voi = eig / max(cost, 1e-9)
        scored.append(
            {
                "design": design,
                "cost": float(cost),
                "eig_bits": eig,
                "voi": voi,
            }
        )
    scored.sort(key=lambda d: (-d["voi"], -d["eig_bits"], d["cost"]))
    best = scored[0] if scored else {"design": {}, "cost": 0.0, "eig_bits": 0.0, "voi": 0.0}
    return {
        "best": best,
        "ranked": scored,
    }


def continuous_grid_posterior_update(
    grid_prior: list[float],
    grid_predictions: list[float],
    y_obs: float,
    sigma: float,
) -> list[float]:
    """Posterior update over a discretized continuous parameter grid (for `InverseProblem`)."""
    return discrete_posterior_update(grid_prior, grid_predictions, y_obs, sigma)


def continuous_eig_bits(
    grid_prior: list[float],
    grid_predictions: list[float],
    sigma: float,
    n_quad: int = 11,
) -> float:
    """EIG in bits over a discretized continuous parameter grid."""
    return discrete_eig_bits(grid_prior, grid_predictions, sigma, n_quad=n_quad)


# ---------------------------------------------------------------------------
# Non-Myopic Exact Sequential Dynamic Programming (Bellman Backward Induction)
# ---------------------------------------------------------------------------


def _belief_key(probs: list[float]) -> tuple[int, ...]:
    return tuple(round(p * 1000.0) for p in probs)


def dp_optimal_sequential_eig(
    prior: list[float],
    candidate_designs: list[tuple[dict[str, float], float]],
    predict_fn: Callable[[dict[str, float]], list[float]],
    sigma: float,
    max_steps: int,
    max_cost: float,
    n_quad: int = 5,
) -> dict[str, Any]:
    """Exact Bellman backward induction over `(belief_state, remaining_steps, remaining_budget)`.

    Computes the globally optimal non-myopic expected total information gain (in bits)
    for small discrete design spaces and returns the optimal step-1 design.
    """
    s = max(sigma, 1e-12)
    z_nodes = _std_normal_quadrature(n_quad)
    w = 1.0 / len(z_nodes)
    preds_cache = [predict_fn(inp) for inp, _ in candidate_designs]
    costs = [float(c) for _, c in candidate_designs]
    memo: dict[tuple[tuple[int, ...], int, int], tuple[float, int | None]] = {}

    def _solve(belief: list[float], rem_steps: int, rem_cost: float) -> tuple[float, int | None]:
        h_cur = entropy_bits(belief)
        if rem_steps <= 0 or h_cur <= 1e-6:
            return (0.0, None)
        cost_key = round(rem_cost * 100.0)
        key = (_belief_key(belief), rem_steps, cost_key)
        if key in memo:
            return memo[key]

        best_val = 0.0
        best_idx: int | None = None
        for idx, cost in enumerate(costs):
            if cost > rem_cost + 1e-9:
                continue
            preds = preds_cache[idx]
            exp_total = 0.0
            for p_h, mu_h in zip(belief, preds):
                if p_h <= 1e-9:
                    continue
                inner = 0.0
                for z in z_nodes:
                    y = mu_h + s * z
                    post = discrete_posterior_update(belief, preds, y, s)
                    step_ig = max(0.0, h_cur - entropy_bits(post))
                    future_ig, _ = _solve(post, rem_steps - 1, rem_cost - cost)
                    inner += w * (step_ig + future_ig)
                exp_total += p_h * inner
            if exp_total > best_val + 1e-12:
                best_val = exp_total
                best_idx = idx
        res = (best_val, best_idx)
        memo[key] = res
        return res

    total_bits, first_idx = _solve(prior, max_steps, max_cost)
    return {
        "dp_total_eig_bits": round(total_bits, 6),
        "best_first_idx": first_idx,
        "best_first_design": candidate_designs[first_idx][0] if first_idx is not None else None,
        "memo_states": len(memo),
    }


def myopic_sequential_eig(
    prior: list[float],
    candidate_designs: list[tuple[dict[str, float], float]],
    predict_fn: Callable[[dict[str, float]], list[float]],
    sigma: float,
    max_steps: int,
    max_cost: float,
    n_quad: int = 5,
) -> dict[str, Any]:
    """Expected total information gain of greedy `EIG/cost` policy under the exact same tree."""
    s = max(sigma, 1e-12)
    z_nodes = _std_normal_quadrature(n_quad)
    w = 1.0 / len(z_nodes)
    preds_cache = [predict_fn(inp) for inp, _ in candidate_designs]
    costs = [float(c) for _, c in candidate_designs]

    def _rollout(belief: list[float], rem_steps: int, rem_cost: float) -> float:
        h_cur = entropy_bits(belief)
        if rem_steps <= 0 or h_cur <= 1e-6:
            return 0.0
        best_voi = -1.0
        pick: int | None = None
        for idx, cost in enumerate(costs):
            if cost > rem_cost + 1e-9:
                continue
            eig1 = discrete_eig_bits(belief, preds_cache[idx], s, n_quad=n_quad)
            voi = eig1 / max(cost, 1e-9)
            if voi > best_voi + 1e-12:
                best_voi = voi
                pick = idx
        if pick is None:
            return 0.0
        preds = preds_cache[pick]
        cost = costs[pick]
        exp_total = 0.0
        for p_h, mu_h in zip(belief, preds):
            if p_h <= 1e-9:
                continue
            inner = 0.0
            for z in z_nodes:
                y = mu_h + s * z
                post = discrete_posterior_update(belief, preds, y, s)
                step_ig = max(0.0, h_cur - entropy_bits(post))
                inner += w * (step_ig + _rollout(post, rem_steps - 1, rem_cost - cost))
            exp_total += p_h * inner
        return exp_total

    total_bits = _rollout(prior, max_steps, max_cost)
    return {"myopic_total_eig_bits": round(total_bits, 6)}


def measure_myopic_vs_dp_gap(
    prior: list[float],
    candidate_designs: list[tuple[dict[str, float], float]],
    predict_fn: Callable[[dict[str, float]], list[float]],
    sigma: float,
    max_steps: int,
    max_cost: float,
    n_quad: int = 5,
) -> dict[str, Any]:
    """Compare greedy myopic `EIG/cost` against globally optimal non-myopic DP."""
    dp = dp_optimal_sequential_eig(prior, candidate_designs, predict_fn, sigma, max_steps, max_cost, n_quad=n_quad)
    my = myopic_sequential_eig(prior, candidate_designs, predict_fn, sigma, max_steps, max_cost, n_quad=n_quad)
    gap = max(0.0, dp["dp_total_eig_bits"] - my["myopic_total_eig_bits"])
    gap_pct = (gap / dp["dp_total_eig_bits"] * 100.0) if dp["dp_total_eig_bits"] > 1e-9 else 0.0
    return {
        "myopic_bits": my["myopic_total_eig_bits"],
        "dp_bits": dp["dp_total_eig_bits"],
        "gap_bits": round(gap, 6),
        "gap_pct": round(gap_pct, 2),
        "dp_memo_states": dp["memo_states"],
        "dp_best_first": dp["best_first_design"],
    }


def measure_knapsack_trap_gap() -> dict[str, Any]:
    """Canonical 2-step budget-knapsack benchmark where myopic `EIG/cost` is strictly suboptimal.

    Budget = 3.0, max_steps = 2, 4 uniform hypotheses:
      - `d_greedy`: cost 1.6 -> splits `{0,1}` vs `{2,3}` (EIG = 1.0 bit, VoI = 0.625, leaves 1.4!)
      - `d_pair_a`: cost 1.5 -> splits `{0}` vs `{1,2,3}` (EIG = 0.811 bit, VoI = 0.541)
      - `d_pair_b`: cost 1.5 -> splits `{1}` vs `{0,2,3}` (EIG = 0.811 bit, VoI = 0.541)
      - `d_pair_c`: cost 1.5 -> splits `{2}` vs `{0,1,3}` (EIG = 0.811 bit, VoI = 0.541)
    Myopic picks `d_greedy` (1.0 bit, cannot afford any 2nd step -> 1.00 bit total).
    Non-myopic DP picks `d_pair_a` then adapts to `{d_pair_b}` -> **1.50 bits total (33.3% gap!)**.
    """
    prior = [0.25, 0.25, 0.25, 0.25]
    designs = [
        ({"probe": 0.0}, 1.6),  # greedy trap: 0,1 vs 2,3
        ({"probe": 1.0}, 1.5),  # isolates h0
        ({"probe": 2.0}, 1.5),  # isolates h1
        ({"probe": 3.0}, 1.5),  # isolates h2
    ]
    table = {
        0.0: [0.0, 0.0, 10.0, 10.0],
        1.0: [10.0, 0.0, 0.0, 0.0],
        2.0: [0.0, 10.0, 0.0, 0.0],
        3.0: [0.0, 0.0, 10.0, 0.0],
    }
    return measure_myopic_vs_dp_gap(
        prior,
        designs,
        lambda inp: table[inp["probe"]],
        sigma=0.25,
        max_steps=2,
        max_cost=3.0,
        n_quad=5,
    )
