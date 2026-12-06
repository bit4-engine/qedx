//! Pure `#![no_std]` descriptive statistics, OLS linear regression, and normal probability functions.

use crate::error::{QedxError, QedxResult};
use crate::float_math::{exp_f64, sqrt_f64};

#[derive(Debug, Clone, PartialEq)]
pub struct StatsSummary {
    pub count: usize,
    pub mean: f64,
    pub variance_pop: f64,
    pub variance_sample: f64,
    pub std_pop: f64,
    pub std_sample: f64,
    pub median: f64,
    pub q1: f64,
    pub q3: f64,
    pub min: f64,
    pub max: f64,
}

#[derive(Debug, Clone, PartialEq)]
pub struct LinRegResult {
    pub slope: f64,
    pub intercept: f64,
    pub r: f64,
    pub r_squared: f64,
    pub rmse: f64,
}

fn check_finite_slice(xs: &[f64], op: &'static str) -> QedxResult<()> {
    if xs.is_empty() {
        return Err(QedxError::DomainError(op));
    }
    if xs.iter().any(|v| !v.is_finite()) {
        return Err(QedxError::InvalidExpression(
            "statistics input must contain only finite numbers",
        ));
    }
    Ok(())
}

pub fn mean(xs: &[f64]) -> QedxResult<f64> {
    check_finite_slice(xs, "mean requires non-empty input")?;
    let sum: f64 = xs.iter().copied().sum();
    let m = sum / (xs.len() as f64);
    if !m.is_finite() {
        return Err(QedxError::DomainError("mean overflow"));
    }
    Ok(m)
}

pub fn variance(xs: &[f64], sample: bool) -> QedxResult<f64> {
    check_finite_slice(xs, "variance requires non-empty input")?;
    if sample && xs.len() < 2 {
        return Err(QedxError::DomainError(
            "sample variance requires at least 2 observations",
        ));
    }
    let m = mean(xs)?;
    let mut sum_sq = 0.0_f64;
    let mut comp = 0.0_f64;
    for &x in xs {
        let d = x - m;
        sum_sq += d * d;
        comp += d;
    }
    let denom = if sample {
        (xs.len() - 1) as f64
    } else {
        xs.len() as f64
    };
    let var = ((sum_sq - (comp * comp) / (xs.len() as f64)) / denom).max(0.0);
    if !var.is_finite() {
        return Err(QedxError::DomainError("variance overflow"));
    }
    Ok(var)
}

pub fn std_dev(xs: &[f64], sample: bool) -> QedxResult<f64> {
    Ok(sqrt_f64(variance(xs, sample)?))
}

pub fn quantile(xs: &[f64], p: f64) -> QedxResult<f64> {
    check_finite_slice(xs, "quantile requires non-empty input")?;
    if !p.is_finite() || !(0.0..=1.0).contains(&p) {
        return Err(QedxError::DomainError("quantile p must be in [0, 1]"));
    }
    let mut sorted = xs.to_vec();
    sorted.sort_by(f64::total_cmp);
    if sorted.len() == 1 {
        return Ok(sorted[0]);
    }
    let pos = p * ((sorted.len() - 1) as f64);
    let lo = pos as usize;
    let hi = (lo + 1).min(sorted.len() - 1);
    let frac = pos - (lo as f64);
    Ok(sorted[lo] * (1.0 - frac) + sorted[hi] * frac)
}

pub fn median(xs: &[f64]) -> QedxResult<f64> {
    quantile(xs, 0.5)
}

pub fn summarize(xs: &[f64]) -> QedxResult<StatsSummary> {
    check_finite_slice(xs, "summarize requires non-empty input")?;
    let mut sorted = xs.to_vec();
    sorted.sort_by(f64::total_cmp);
    let m = mean(&sorted)?;
    let v_pop = variance(&sorted, false)?;
    let v_samp = if sorted.len() >= 2 {
        variance(&sorted, true)?
    } else {
        0.0
    };
    let med = quantile(&sorted, 0.5)?;
    let q1 = quantile(&sorted, 0.25)?;
    let q3 = quantile(&sorted, 0.75)?;
    Ok(StatsSummary {
        count: sorted.len(),
        mean: m,
        variance_pop: v_pop,
        variance_sample: v_samp,
        std_pop: sqrt_f64(v_pop),
        std_sample: sqrt_f64(v_samp),
        median: med,
        q1,
        q3,
        min: sorted[0],
        max: sorted[sorted.len() - 1],
    })
}

pub fn covariance(xs: &[f64], ys: &[f64], sample: bool) -> QedxResult<f64> {
    if xs.len() != ys.len() {
        return Err(QedxError::InvalidExpression(
            "covariance requires equal-length vectors",
        ));
    }
    check_finite_slice(xs, "covariance requires non-empty input")?;
    check_finite_slice(ys, "covariance requires non-empty input")?;
    if sample && xs.len() < 2 {
        return Err(QedxError::DomainError(
            "sample covariance requires at least 2 observations",
        ));
    }
    let mx = mean(xs)?;
    let my = mean(ys)?;
    let mut sum = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        sum += (x - mx) * (y - my);
    }
    let denom = if sample {
        (xs.len() - 1) as f64
    } else {
        xs.len() as f64
    };
    Ok(sum / denom)
}

pub fn correlation(xs: &[f64], ys: &[f64]) -> QedxResult<f64> {
    if xs.len() != ys.len() {
        return Err(QedxError::InvalidExpression(
            "correlation requires equal-length vectors",
        ));
    }
    check_finite_slice(xs, "correlation requires non-empty input")?;
    check_finite_slice(ys, "correlation requires non-empty input")?;
    if xs.len() < 2 {
        return Err(QedxError::DomainError(
            "correlation requires at least 2 observations",
        ));
    }
    let mx = mean(xs)?;
    let my = mean(ys)?;
    let mut sxx = 0.0_f64;
    let mut syy = 0.0_f64;
    let mut sxy = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    let denom = sqrt_f64(sxx * syy);
    if !denom.is_finite() || denom <= 1e-15 {
        return Err(QedxError::DomainError(
            "correlation undefined when variance is zero",
        ));
    }
    Ok((sxy / denom).clamp(-1.0, 1.0))
}

pub fn linear_regression(xs: &[f64], ys: &[f64]) -> QedxResult<LinRegResult> {
    if xs.len() != ys.len() {
        return Err(QedxError::InvalidExpression(
            "linear_regression requires equal-length vectors",
        ));
    }
    check_finite_slice(xs, "linear_regression requires non-empty input")?;
    check_finite_slice(ys, "linear_regression requires non-empty input")?;
    if xs.len() < 2 {
        return Err(QedxError::DomainError(
            "linear_regression requires at least 2 points",
        ));
    }
    let mx = mean(xs)?;
    let my = mean(ys)?;
    let mut sxx = 0.0_f64;
    let mut syy = 0.0_f64;
    let mut sxy = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let dx = x - mx;
        let dy = y - my;
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    if sxx <= 1e-15 {
        return Err(QedxError::DomainError(
            "linear_regression requires non-zero variance in x",
        ));
    }
    let slope = sxy / sxx;
    let intercept = my - slope * mx;
    let r = if syy <= 1e-15 {
        0.0
    } else {
        (sxy / sqrt_f64(sxx * syy)).clamp(-1.0, 1.0)
    };
    let r_squared = r * r;
    let mut sse = 0.0_f64;
    for (&x, &y) in xs.iter().zip(ys.iter()) {
        let err = y - (slope * x + intercept);
        sse += err * err;
    }
    let rmse = sqrt_f64(sse / (xs.len() as f64));
    Ok(LinRegResult {
        slope,
        intercept,
        r,
        r_squared,
        rmse,
    })
}

/// Pure `#![no_std]` Gauss error function `erf(x)` accurate to ~1e-15 across all real inputs.
pub fn erf_f64(x: f64) -> f64 {
    if !x.is_finite() {
        return if x.is_nan() {
            f64::NAN
        } else if x.is_sign_positive() {
            1.0
        } else {
            -1.0
        };
    }
    if x == 0.0 {
        return 0.0;
    }
    let sign = if x < 0.0 { -1.0 } else { 1.0 };
    let ax = x.abs();
    if ax >= 6.0 {
        return sign;
    }
    let two_over_sqrt_pi = core::f64::consts::FRAC_2_SQRT_PI;
    if ax <= 2.5 {
        let x2 = ax * ax;
        let mut term = ax;
        let mut sum = ax;
        for k in 1..=45 {
            term *= -x2 / f64::from(k);
            let add = term / f64::from(2 * k + 1);
            sum += add;
            if add.abs() <= 1e-16 * sum.abs() {
                break;
            }
        }
        return (sign * two_over_sqrt_pi * sum).clamp(-1.0, 1.0);
    }

    // Continued fraction for erfc(z) = exp(-z^2) / sqrt(pi) * 1 / (z + 0.5 / (z + 1.0 / (z + ...)))
    let mut cf = 0.0_f64;
    for k in (1..=32).rev() {
        cf = (0.5 * f64::from(k)) / (ax + cf);
    }
    let exp_neg_x2 = exp_f64(-(ax * ax)).unwrap_or(0.0);
    let erfc_ax = (exp_neg_x2 * (0.5 * two_over_sqrt_pi)) / (ax + cf);
    (sign * (1.0 - erfc_ax)).clamp(-1.0, 1.0)
}

pub fn normal_pdf(x: f64, mu: f64, sigma: f64) -> QedxResult<f64> {
    if !x.is_finite() || !mu.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
        return Err(QedxError::DomainError(
            "normal_pdf requires finite x, mu and sigma > 0",
        ));
    }
    let z = (x - mu) / sigma;
    let inv_sqrt_2pi = core::f64::consts::FRAC_2_SQRT_PI / (2.0 * core::f64::consts::SQRT_2);
    let e = exp_f64(-0.5 * z * z).unwrap_or(0.0);
    Ok((inv_sqrt_2pi / sigma) * e)
}

pub fn normal_cdf(x: f64, mu: f64, sigma: f64) -> QedxResult<f64> {
    if !x.is_finite() || !mu.is_finite() || !sigma.is_finite() || sigma <= 0.0 {
        return Err(QedxError::DomainError(
            "normal_cdf requires finite x, mu and sigma > 0",
        ));
    }
    let z = (x - mu) / (sigma * core::f64::consts::SQRT_2);
    Ok((0.5 * (1.0 + erf_f64(z))).clamp(0.0, 1.0))
}
