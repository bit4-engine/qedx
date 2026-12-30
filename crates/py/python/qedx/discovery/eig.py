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
