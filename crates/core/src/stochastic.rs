use crate::budget::Budget;
use crate::combinatorics::{binomial_prob, hypergeometric_prob};
use crate::error::{QedxError, QedxResult};
use crate::num::ExactRat;

fn ensure_prob(p: &ExactRat, name: &'static str, budget: &mut Budget) -> QedxResult<()> {
    if p.is_neg() {
        return Err(QedxError::DomainError(name));
    }
    let one_minus = ExactRat::one().sub(p, budget)?;
    if one_minus.is_neg() {
        return Err(QedxError::DomainError(name));
    }
    Ok(())
}

/// Exact Bayesian posterior probability:
/// `P(A | B) = P(A) * P(B | A) / (P(A) * P(B | A) + (1 - P(A)) * P(B | ~A))`.
pub fn bayes_posterior(
    prior: &ExactRat,
    likelihood: &ExactRat,
    false_pos: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    ensure_prob(prior, "prior must be in [0, 1]", budget)?;
    ensure_prob(likelihood, "likelihood must be in [0, 1]", budget)?;
    ensure_prob(false_pos, "false_pos must be in [0, 1]", budget)?;

    let num = prior.mul(likelihood, budget)?;
    let comp = ExactRat::one().sub(prior, budget)?;
    let neg_term = comp.mul(false_pos, budget)?;
    let denom = num.add(&neg_term, budget)?;
    if denom.is_zero() {
        return Err(QedxError::DivisionByZero);
    }
    num.div(&denom, budget)
}

/// Exact stationary distribution `(pi_0, pi_1)` of an irreducible 2-state Markov chain
/// with transition probabilities `p01 = P(0 -> 1)` and `p10 = P(1 -> 0)`.
pub fn markov_steady_state_2x2(
    p01: &ExactRat,
    p10: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<(ExactRat, ExactRat)> {
    ensure_prob(p01, "p01 must be in (0, 1]", budget)?;
    ensure_prob(p10, "p10 must be in (0, 1]", budget)?;
    if p01.is_zero() || p10.is_zero() {
        return Err(QedxError::DomainError(
            "p01 and p10 must be strictly > 0 for unique steady state",
        ));
    }
    let denom = p01.add(p10, budget)?;
    let pi0 = p10.div(&denom, budget)?;
    let pi1 = p01.div(&denom, budget)?;
    Ok((pi0, pi1))
}

/// Exact mean `E[X]` and variance `Var[X]` for a finite discrete random variable.
pub fn discrete_moments(
    vals: &[ExactRat],
    probs: &[ExactRat],
    budget: &mut Budget,
) -> QedxResult<(ExactRat, ExactRat)> {
    if vals.is_empty() || vals.len() != probs.len() {
        return Err(QedxError::InvalidExpression(
            "vals and probs must be non-empty and equal length",
        ));
    }
    let mut sum_p = ExactRat::zero();
    let mut mean = ExactRat::zero();
    let mut e_x2 = ExactRat::zero();
    for (v, p) in vals.iter().zip(probs.iter()) {
        ensure_prob(p, "each probability must be in [0, 1]", budget)?;
        sum_p = sum_p.add(p, budget)?;
        let vp = v.mul(p, budget)?;
        mean = mean.add(&vp, budget)?;
        let v2p = v.mul(&vp, budget)?;
        e_x2 = e_x2.add(&v2p, budget)?;
    }
    if sum_p != ExactRat::one() {
        return Err(QedxError::DomainError("probabilities must sum to 1"));
    }
    let mean_sq = mean.mul(&mean, budget)?;
    let var = e_x2.sub(&mean_sq, budget)?;
    Ok((mean, var))
}

/// Exact mean and variance of `Uniform(a, b)`: `((a + b) / 2, (b - a)^2 / 12)`.
pub fn uniform_moments(
    a: &ExactRat,
    b: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<(ExactRat, ExactRat)> {
    let width = b.sub(a, budget)?;
    if width.is_zero() || width.is_neg() {
        return Err(QedxError::DomainError("uniform distribution requires a < b"));
    }
    let mean = a.add(b, budget)?.div(&ExactRat::from_i64(2), budget)?;
    let var = width
        .mul(&width, budget)?
        .div(&ExactRat::from_i64(12), budget)?;
    Ok((mean, var))
}

/// Exact Binomial PMF `P(X = k) = C(n, k) * p^k * (1 - p)^(n - k)`, capped at `n <= 20`.
pub fn binomial_pmf(
    n: u32,
    k: u32,
    p: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    if n > 20 {
        return Err(QedxError::DomainError("binomial trial count n must be <= 20"));
    }
    if k > n {
        return Err(QedxError::DomainError("success count k must be <= n"));
    }
    ensure_prob(p, "probability p must be in [0, 1]", budget)?;
    binomial_prob(n, k, p, budget)
}

/// Exact Geometric PMF (first success on trial `k`): `P(X = k) = (1 - p)^(k - 1) * p`,
/// with `k in 1..=20` and `p in (0, 1]`.
pub fn geometric_pmf(k: u32, p: &ExactRat, budget: &mut Budget) -> QedxResult<ExactRat> {
    if k == 0 || k > 20 {
        return Err(QedxError::DomainError("geometric trial k must be in 1..=20"));
    }
    ensure_prob(p, "probability p must be in (0, 1]", budget)?;
    if p.is_zero() {
        return Err(QedxError::DomainError("geometric probability p must be > 0"));
    }
    let q = ExactRat::one().sub(p, budget)?;
    let mut acc = ExactRat::one();
    for _ in 0..(k - 1) {
        budget.consume(1)?;
        acc = acc.mul(&q, budget)?;
    }
    acc.mul(p, budget)
}

/// Exact Hypergeometric PMF `C(K, k) * C(N - K, n - k) / C(N, n)`.
pub fn hypergeometric_pmf(
    pop_n: u32,
    succ_k: u32,
    draws_n: u32,
    obs_k: u32,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    if pop_n == 0 || pop_n > 30 {
        return Err(QedxError::DomainError("population N must be in 1..=30"));
    }
    if succ_k > pop_n || draws_n > pop_n {
        return Err(QedxError::DomainError("K and n must be <= N"));
    }
    hypergeometric_prob(pop_n, succ_k, draws_n, obs_k, budget)
}

/// Exact standardized z-score `(x - mu) / sigma`, requiring `sigma > 0`.
pub fn z_score_exact(
    x: &ExactRat,
    mu: &ExactRat,
    sigma: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    if sigma.is_neg() || sigma.is_zero() {
        return Err(QedxError::DomainError("standard deviation sigma must be > 0"));
    }
    x.sub(mu, budget)?.div(sigma, budget)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::ExactInt;
    use alloc::string::ToString;

    fn r(n: i64, d: i64, b: &mut Budget) -> ExactRat {
        ExactRat::new(ExactInt::from_i64(n), ExactInt::from_i64(d), b).unwrap()
    }

    #[test]
    fn bayes_markov_and_moments_exact() {
        let mut b = Budget::default_native();
        let post = bayes_posterior(&r(1, 100, &mut b), &r(9, 10, &mut b), &r(1, 20, &mut b), &mut b).unwrap();
        assert_eq!(post.to_string(), "2/13");
        assert!(bayes_posterior(&r(3, 2, &mut b), &r(1, 2, &mut b), &r(1, 2, &mut b), &mut b).is_err());

        let p01 = r(1, 4, &mut b);
        let p10 = r(3, 4, &mut b);
        let (pi0, pi1) = markov_steady_state_2x2(&p01, &p10, &mut b).unwrap();
        assert_eq!(pi0, r(3, 4, &mut b));
        assert_eq!(pi1, r(1, 4, &mut b));
        // Stationary balance: pi0 * p01 == pi1 * p10
        assert_eq!(pi0.mul(&p01, &mut b).unwrap(), pi1.mul(&p10, &mut b).unwrap());

        let (mu, var) = discrete_moments(
            &[ExactRat::from_i64(0), ExactRat::from_i64(2), ExactRat::from_i64(4)],
            &[r(1, 4, &mut b), r(1, 2, &mut b), r(1, 4, &mut b)],
            &mut b,
        )
        .unwrap();
        assert_eq!(mu, ExactRat::from_i64(2));
        assert_eq!(var, ExactRat::from_i64(2));

        let (um, uv) = uniform_moments(&ExactRat::from_i64(2), &ExactRat::from_i64(8), &mut b).unwrap();
        assert_eq!(um, ExactRat::from_i64(5));
        assert_eq!(uv, ExactRat::from_i64(3));

        assert_eq!(binomial_pmf(4, 2, &r(1, 2, &mut b), &mut b).unwrap().to_string(), "3/8");
        assert_eq!(geometric_pmf(3, &r(1, 4, &mut b), &mut b).unwrap().to_string(), "9/64");
        assert_eq!(hypergeometric_pmf(5, 3, 2, 1, &mut b).unwrap().to_string(), "3/5");
        assert_eq!(
            z_score_exact(&ExactRat::from_i64(14), &ExactRat::from_i64(10), &ExactRat::from_i64(8), &mut b)
                .unwrap()
                .to_string(),
            "1/2"
        );
    }
}
