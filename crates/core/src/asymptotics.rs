use alloc::format;
use alloc::string::String;
use alloc::vec;

use crate::ast::{ExprArena, ExprId, ExprNode, SymId, UnaryOp};
use crate::budget::Budget;
use crate::calculus::{LimitPoint, LimitValue, limit, substitute};
use crate::error::QedxResult;
use crate::float_math::{exp_f64, ln_f64};
use crate::identities::simplify_identities;
use crate::numeric::eval_expr_f64;
use crate::poly::UniPoly;
use crate::num::ExactRat;
use crate::transforms::extract_rat_polys;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AsymptoticClass {
    Zero,
    Constant,
    Power,
    Exponential,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AsymptoticResult {
    pub dominant: ExprId,
    pub exponent: Option<ExactRat>,
    pub class: AsymptoticClass,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ConvergenceVerdict {
    Convergent,
    Divergent,
    Inconclusive,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ConvergenceReport {
    pub verdict: ConvergenceVerdict,
    pub test_name: &'static str,
    pub detail: String,
}

/// Leading asymptotic term of `expr` as `x -> +∞` for rational, power, and exponential expressions.
pub fn asymptotic_inf(
    arena: &mut ExprArena,
    expr: ExprId,
    x: SymId,
    budget: &mut Budget,
) -> QedxResult<AsymptoticResult> {
    let e = simplify_identities(arena, expr, budget)?.final_expr;
    if let Ok((numer, denom)) = extract_rat_polys(arena, e, x, budget) {
        if numer.is_zero() {
            return Ok(AsymptoticResult {
                dominant: arena.int(0, budget)?,
                exponent: None,
                class: AsymptoticClass::Zero,
            });
        }
        let dp = numer.degree() as i64;
        let dq = denom.degree() as i64;
        let deg_diff = dp - dq;
        let coeff = numer.leading_coeff().div(&denom.leading_coeff(), budget)?;
        let c_id = arena.rat(coeff, budget)?;
        let vx = arena.sym_var(x, budget)?;
        let dom = if deg_diff == 0 {
            c_id
        } else if deg_diff == 1 {
            arena.mul(vec![c_id, vx], budget)?
        } else {
            let p_id = arena.int(deg_diff, budget)?;
            let xp = arena.pow(vx, p_id, budget)?;
            arena.mul(vec![c_id, xp], budget)?
        };
        let dom_s = simplify_identities(arena, dom, budget)?.final_expr;
        return Ok(AsymptoticResult {
            dominant: dom_s,
            exponent: Some(ExactRat::from_i64(deg_diff)),
            class: if deg_diff == 0 {
                AsymptoticClass::Constant
            } else {
                AsymptoticClass::Power
            },
        });
    }

    // Fallback: check leading power via finite limit `x^k` heuristic or exponential dominance
    if contains_exp_in(arena, e, x) {
        return Ok(AsymptoticResult {
            dominant: e,
            exponent: None,
            class: AsymptoticClass::Exponential,
        });
    }

    if let Ok(LimitValue::Finite(v)) = limit(arena, e, x, LimitPoint::PosInf, budget) {
        let vs = simplify_identities(arena, v, budget)?.final_expr;
        let is_z = matches!(arena.node(vs), ExprNode::Rat(r) if r.is_zero());
        if is_z {
            if matches!(arena.node(e), ExprNode::Rat(r) if r.is_zero()) {
                return Ok(AsymptoticResult {
                    dominant: vs,
                    exponent: None,
                    class: AsymptoticClass::Zero,
                });
            }
            return Err(crate::error::QedxError::DomainError(
                "non-zero decaying expression cannot have asymptotic 0 (f ~ 0 is undefined)",
            ));
        }
        return Ok(AsymptoticResult {
            dominant: vs,
            exponent: Some(ExactRat::zero()),
            class: AsymptoticClass::Constant,
        });
    }

    Ok(AsymptoticResult {
        dominant: e,
        exponent: None,
        class: AsymptoticClass::Power,
    })
}

fn contains_exp_in(arena: &ExprArena, id: ExprId, var: SymId) -> bool {
    match arena.node(id) {
        ExprNode::Unary(UnaryOp::Exp, arg) => arena.free_vars(*arg).contains(&var),
        ExprNode::Pow(b, e) => {
            arena.free_vars(*e).contains(&var)
                || contains_exp_in(arena, *b, var)
                || contains_exp_in(arena, *e, var)
        }
        ExprNode::Unary(_, inner) => contains_exp_in(arena, *inner, var),
        ExprNode::Add(v) | ExprNode::Mul(v) => v.iter().any(|&c| contains_exp_in(arena, c, var)),
        _ => false,
    }
}

fn has_positive_int_pole(denom: &UniPoly, budget: &mut Budget) -> bool {
    let Ok(fact) = denom.factor_over_q(budget) else {
        return false;
    };
    for (factor, _) in fact.factors {
        if factor.degree() == 1 && !factor.coeffs[1].is_zero()
            && let Ok(neg_c0) = factor.coeffs[0].neg(budget)
            && let Ok(root) = neg_c0.div(&factor.coeffs[1], budget)
            && root.is_int()
            && !root.is_neg()
            && !root.is_zero()
        {
            return true;
        }
    }
    false
}

fn collect_term_denoms(arena: &ExprArena, id: ExprId, out: &mut alloc::vec::Vec<ExprId>) {
    match arena.node(id) {
        ExprNode::Pow(base, exp) => {
            if let ExprNode::Rat(r) = arena.node(*exp)
                && r.is_neg()
                && !out.contains(base)
            {
                out.push(*base);
            }
            collect_term_denoms(arena, *base, out);
            collect_term_denoms(arena, *exp, out);
        }
        ExprNode::Add(xs) | ExprNode::Mul(xs) => {
            for &x in xs {
                collect_term_denoms(arena, x, out);
            }
        }
        ExprNode::Unary(_, inner) => collect_term_denoms(arena, *inner, out),
        ExprNode::Rel(_, l, r) => {
            collect_term_denoms(arena, *l, out);
            collect_term_denoms(arena, *r, out);
        }
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => {}
    }
}

fn expr_has_positive_int_pole(arena: &ExprArena, expr: ExprId, n: SymId, budget: &mut Budget) -> bool {
    let mut denoms = alloc::vec::Vec::new();
    collect_term_denoms(arena, expr, &mut denoms);
    for d in denoms {
        if let Ok(Some(poly)) = UniPoly::from_expr(arena, d, n, budget)
            && poly.degree() >= 1
            && has_positive_int_pole(&poly, budget)
        {
            return true;
        }
    }
    false
}

/// Rigorous infinite series convergence analyzer `∑_{n >= 1} a_n` combining:
/// 1. Rational Limit Comparison / p-series (`deg(Q) - deg(P) >= 2`),
/// 2. Factorial / exponential Ratio Test (`lim |a_{n+1}/a_n|`),
/// 3. Divergence test (`lim a_n != 0`).
pub fn series_convergence(
    arena: &mut ExprArena,
    term: ExprId,
    n: SymId,
    budget: &mut Budget,
) -> QedxResult<ConvergenceReport> {
    let e = simplify_identities(arena, term, budget)?.final_expr;

    // 0. Check for undefined terms at positive integer indices n >= 1
    if expr_has_positive_int_pole(arena, e, n, budget) {
        return Ok(ConvergenceReport {
            verdict: ConvergenceVerdict::Divergent,
            test_name: "pole_at_integer_index",
            detail: String::from("denominator vanishes at a positive integer index n >= 1"),
        });
    }

    // 1. Exact rational series ∑ P(n)/Q(n) -> converges iff deg(Q) >= deg(P) + 2 (or P == 0)
    if let Ok((numer, denom)) = extract_rat_polys(arena, e, n, budget) {
        if numer.is_zero() {
            return Ok(ConvergenceReport {
                verdict: ConvergenceVerdict::Convergent,
                test_name: "zero_series",
                detail: String::from("term is identically zero"),
            });
        }
        if has_positive_int_pole(&denom, budget) {
            return Ok(ConvergenceReport {
                verdict: ConvergenceVerdict::Divergent,
                test_name: "pole_at_integer_index",
                detail: String::from("denominator vanishes at a positive integer index n >= 1"),
            });
        }
        let dp = numer.degree() as i64;
        let dq = denom.degree() as i64;
        let p_eff = dq - dp;
        if p_eff >= 2 {
            return Ok(ConvergenceReport {
                verdict: ConvergenceVerdict::Convergent,
                test_name: "p_series_limit_comparison",
                detail: format!("a_n ~ c * n^(-{p_eff}), p = {p_eff} > 1"),
            });
        }
        return Ok(ConvergenceReport {
            verdict: ConvergenceVerdict::Divergent,
            test_name: if p_eff <= 0 {
                "nth_term_divergence_test"
            } else {
                "p_series_limit_comparison"
            },
            detail: format!("a_n ~ c * n^(-{p_eff}), p = {p_eff} <= 1"),
        });
    }

    // 2. Exponential / geometric or alternating-series patterns via Ratio a_{n+1} / a_n
    if let Some((base_r, p_eff)) = extract_power_ratio(arena, e, n, budget) {
        let abs_r = base_r.abs(budget)?;
        if abs_r < ExactRat::one() {
            return Ok(ConvergenceReport {
                verdict: ConvergenceVerdict::Convergent,
                test_name: "ratio_test",
                detail: format!("Ratio limit L = {abs_r} < 1"),
            });
        }
        if abs_r > ExactRat::one() {
            return Ok(ConvergenceReport {
                verdict: ConvergenceVerdict::Divergent,
                test_name: "ratio_test",
                detail: format!("Ratio limit L = {abs_r} > 1"),
            });
        }
        // |r| == 1 boundary: check alternating Leibniz or rational p-series
        if base_r == ExactRat::from_i32(-1) && p_eff >= 1 {
            return Ok(ConvergenceReport {
                verdict: ConvergenceVerdict::Convergent,
                test_name: "alternating_leibniz_test",
                detail: format!("(-1)^n * O(n^(-{p_eff})), p_eff = {p_eff} >= 1"),
            });
        }
        if p_eff >= 2 {
            return Ok(ConvergenceReport {
                verdict: ConvergenceVerdict::Convergent,
                test_name: "p_series_limit_comparison",
                detail: format!("|r| = 1 with rational decay p_eff = {p_eff} >= 2"),
            });
        }
        return Ok(ConvergenceReport {
            verdict: ConvergenceVerdict::Divergent,
            test_name: "nth_term_divergence_test",
            detail: format!("|r| = 1 with insufficient decay p_eff = {p_eff}"),
        });
    }

    // 3. Factorial / self-power / superexponential Ratio Test (Stirling asymptotic form)
    if let Some(report) = classify_factorial_series(arena, e, n, budget) {
        return Ok(report);
    }

    // 3b. Bertrand logarithmic-power integral test: `c * n^(-a) * ln(n)^(-b)`
    if let Some((a_exp, b_exp)) = extract_bertrand_exponents(arena, e, n, budget) {
        let one = ExactRat::one();
        if a_exp > one || (a_exp == one && b_exp > one) {
            return Ok(ConvergenceReport {
                verdict: ConvergenceVerdict::Convergent,
                test_name: "bertrand_integral_test",
                detail: format!("a = {a_exp}, b = {b_exp} (converges by Cauchy condensation / integral test)"),
            });
        }
        return Ok(ConvergenceReport {
            verdict: ConvergenceVerdict::Divergent,
            test_name: "bertrand_integral_test",
            detail: format!("a = {a_exp}, b = {b_exp} (diverges by Cauchy condensation / integral test)"),
        });
    }

    // 4. General symbolic limit for divergence test and ratio test
    let vn = arena.sym_var(n, budget)?;
    let one = arena.int(1, budget)?;
    let n_plus_1 = arena.add(vec![vn, one], budget)?;
    let term_next = substitute(arena, e, n, n_plus_1, budget)?;
    let ratio = arena.div(term_next, e, budget)?;
    let ratio_abs = arena.unary(UnaryOp::Abs, ratio, budget)?;
    if let Ok(LimitValue::Finite(l_id)) = limit(arena, ratio_abs, n, LimitPoint::PosInf, budget) {
        let ls = simplify_identities(arena, l_id, budget)?.final_expr;
        if let ExprNode::Rat(r) = arena.node(ls) {
            if *r < ExactRat::one() {
                return Ok(ConvergenceReport {
                    verdict: ConvergenceVerdict::Convergent,
                    test_name: "ratio_test",
                    detail: format!("Ratio limit L = {r} < 1"),
                });
            }
            if *r > ExactRat::one() {
                return Ok(ConvergenceReport {
                    verdict: ConvergenceVerdict::Divergent,
                    test_name: "ratio_test",
                    detail: format!("Ratio limit L = {r} > 1"),
                });
            }
        }
    }

    Ok(ConvergenceReport {
        verdict: ConvergenceVerdict::Inconclusive,
        test_name: "none",
        detail: String::from("series requires specialized convergence analysis"),
    })
}

fn linear_n_coeff(arena: &ExprArena, id: ExprId, n: SymId) -> Option<i32> {
    match arena.node(id) {
        ExprNode::Var(v) if *v == n => Some(1),
        ExprNode::Rat(_) => Some(0),
        ExprNode::Unary(UnaryOp::Neg, inner) => linear_n_coeff(arena, *inner, n).map(|k| -k),
        ExprNode::Add(terms) => {
            let mut acc = 0i32;
            for &t in terms {
                acc = acc.checked_add(linear_n_coeff(arena, t, n)?)?;
            }
            Some(acc)
        }
        ExprNode::Mul(factors) => {
            let mut coeff = 1i32;
            let mut saw_n = false;
            for &f in factors {
                match arena.node(f) {
                    ExprNode::Rat(r) if r.is_int() => {
                        coeff = coeff.checked_mul(r.num().to_i32()?)?;
                    }
                    ExprNode::Var(v) if *v == n && !saw_n => {
                        saw_n = true;
                    }
                    _ => return None,
                }
            }
            Some(if saw_n { coeff } else { 0 })
        }
        _ => None,
    }
}

fn extract_power_ratio(
    arena: &mut ExprArena,
    expr: ExprId,
    n: SymId,
    budget: &mut Budget,
) -> Option<(ExactRat, i64)> {
    match arena.node(expr).clone() {
        ExprNode::Pow(base, exp) => {
            if let ExprNode::Rat(r) = arena.node(base).clone()
                && let Some(k) = linear_n_coeff(arena, exp, n)
                && k != 0
            {
                if k < 0 && r.is_zero() {
                    return None;
                }
                return Some((r.pow_i32(k, budget).ok()?, 0));
            }
            // Handle nested power like `(2^n)^(-1)`
            if let ExprNode::Rat(outer_e) = arena.node(exp).clone()
                && outer_e.is_int()
                && let Some(oe) = outer_e.num().to_i32()
                && let Some((inner_r, inner_p)) = extract_power_ratio(arena, base, n, budget)
            {
                if oe < 0 && inner_r.is_zero() {
                    return None;
                }
                let scaled_p = inner_p.saturating_mul(i64::from(oe));
                return Some((inner_r.pow_i32(oe, budget).ok()?, scaled_p));
            }
            None
        }
        ExprNode::Mul(factors) => {
            let mut geom_r = ExactRat::one();
            let mut saw_geom = false;
            let mut p_eff = 0i64;
            for f in factors {
                if let Some((r, sub_p)) = extract_power_ratio(arena, f, n, budget) {
                    geom_r = geom_r.mul(&r, budget).ok()?;
                    p_eff += sub_p;
                    saw_geom = true;
                } else if let Ok((numer, denom)) = extract_rat_polys(arena, f, n, budget) {
                    if !numer.is_zero() {
                        p_eff += denom.degree() as i64 - numer.degree() as i64;
                    }
                } else {
                    return None;
                }
            }
            if saw_geom { Some((geom_r, p_eff)) } else { None }
        }
        _ => None,
    }
}

#[derive(Default)]
struct FactRatioState {
    saw_factorial: bool,
    fact_nlogn: f64,
    self_pow_nlogn: f64,
    ln_stirling_ratio: f64,
    has_pos_super_exp: bool,
    has_neg_super_exp: bool,
}

fn eval_const_poly_one(poly: &UniPoly) -> bool {
    poly.degree() == 0
        && poly.coeffs.first().is_some_and(|c| *c == ExactRat::one())
}

fn collect_fact_factors(
    arena: &mut ExprArena,
    id: ExprId,
    n: SymId,
    exp_mult: i32,
    st: &mut FactRatioState,
    budget: &mut Budget,
) -> bool {
    if exp_mult == 0 {
        return true;
    }
    match arena.node(id).clone() {
        ExprNode::Rat(r) => !r.is_zero(),
        ExprNode::Unary(UnaryOp::Neg, inner) => {
            collect_fact_factors(arena, inner, n, exp_mult, st, budget)
        }
        ExprNode::Mul(factors) => factors
            .into_iter()
            .all(|f| collect_fact_factors(arena, f, n, exp_mult, st, budget)),
        ExprNode::Unary(UnaryOp::Factorial, arg) => {
            if let Ok((num, den)) = extract_rat_polys(arena, arg, n, budget)
                && eval_const_poly_one(&den)
                && num.degree() == 1
                && let Some(k) = num.coeffs.get(1)
            {
                let kf = k.to_f64_approx();
                if !kf.is_finite() || kf <= 0.0 {
                    return false;
                }
                let lk = match ln_f64(kf) {
                    Some(v) if v.is_finite() => v,
                    _ => return false,
                };
                st.saw_factorial = true;
                let w = f64::from(exp_mult) * kf;
                st.fact_nlogn += w;
                st.ln_stirling_ratio += w * lk;
                return true;
            }
            false
        }
        ExprNode::Pow(base, exp) => {
            if arena.free_vars(exp).is_empty() {
                if let ExprNode::Rat(r) = arena.node(exp).clone()
                    && r.is_int()
                    && let Some(k) = r.num().to_i32()
                    && k.abs() <= 16
                {
                    return collect_fact_factors(
                        arena,
                        base,
                        n,
                        exp_mult.saturating_mul(k),
                        st,
                        budget,
                    );
                }
                if extract_rat_polys(arena, base, n, budget).is_ok() {
                    return true;
                }
                return false;
            }
            if let Ok((exp_num, exp_den)) = extract_rat_polys(arena, exp, n, budget)
                && eval_const_poly_one(&exp_den)
            {
                let deg = exp_num.degree();
                if deg >= 2 {
                    if let Some(bv) = eval_expr_f64(arena, base, &[])
                        && bv.abs() > 1.0
                        && let Some(lc) = exp_num.coeffs.last()
                    {
                        let sgn = f64::from(exp_mult) * lc.to_f64_approx();
                        if sgn > 0.0 {
                            st.has_pos_super_exp = true;
                            return true;
                        } else if sgn < 0.0 {
                            st.has_neg_super_exp = true;
                            return true;
                        }
                    }
                    return false;
                }
                if deg == 1 {
                    let lin_k = exp_num
                        .coeffs
                        .get(1)
                        .map(ExactRat::to_f64_approx)
                        .unwrap_or(0.0);
                    if lin_k == 0.0 {
                        return true;
                    }
                    if let Some(bv) = eval_expr_f64(arena, base, &[]) {
                        let abs_b = bv.abs();
                        if abs_b <= 0.0 || !abs_b.is_finite() {
                            return false;
                        }
                        let lb = match ln_f64(abs_b) {
                            Some(v) if v.is_finite() => v,
                            _ => return false,
                        };
                        st.ln_stirling_ratio += f64::from(exp_mult) * lin_k * lb;
                        return true;
                    }
                    if let Ok((b_num, b_den)) = extract_rat_polys(arena, base, n, budget)
                        && eval_const_poly_one(&b_den)
                        && b_num.degree() == 1
                        && let Some(ak) = b_num.coeffs.get(1)
                    {
                        let akf = ak.to_f64_approx();
                        if !akf.is_finite() || akf <= 0.0 {
                            return false;
                        }
                        let la = match ln_f64(akf) {
                            Some(v) if v.is_finite() => v,
                            _ => return false,
                        };
                        let w = f64::from(exp_mult) * lin_k;
                        st.self_pow_nlogn += w;
                        st.ln_stirling_ratio += w * (la + 1.0);
                        return true;
                    }
                }
            }
            false
        }
        _ => extract_rat_polys(arena, id, n, budget).is_ok(),
    }
}

fn classify_factorial_series(
    arena: &mut ExprArena,
    expr: ExprId,
    n: SymId,
    budget: &mut Budget,
) -> Option<ConvergenceReport> {
    let mut st = FactRatioState::default();
    if !collect_fact_factors(arena, expr, n, 1, &mut st, budget) || !st.saw_factorial {
        return None;
    }
    if st.has_pos_super_exp && !st.has_neg_super_exp {
        return Some(ConvergenceReport {
            verdict: ConvergenceVerdict::Divergent,
            test_name: "ratio_test_superexponential",
            detail: String::from("Superexponential numerator dominates factorial denominator (L = +inf)"),
        });
    }
    if st.has_neg_super_exp && !st.has_pos_super_exp {
        return Some(ConvergenceReport {
            verdict: ConvergenceVerdict::Convergent,
            test_name: "ratio_test_superexponential",
            detail: String::from("Superexponential denominator dominates numerator (L = 0)"),
        });
    }
    if st.has_pos_super_exp && st.has_neg_super_exp {
        return None;
    }

    let net_nlogn = st.fact_nlogn + st.self_pow_nlogn;
    if net_nlogn < -1e-9 {
        return Some(ConvergenceReport {
            verdict: ConvergenceVerdict::Convergent,
            test_name: "ratio_test_factorial",
            detail: String::from("Ratio limit L = 0 < 1 (factorial growth in denominator dominates)"),
        });
    }
    if net_nlogn > 1e-9 {
        return Some(ConvergenceReport {
            verdict: ConvergenceVerdict::Divergent,
            test_name: "ratio_test_factorial",
            detail: String::from("Ratio limit L = +inf > 1 (factorial growth in numerator dominates)"),
        });
    }

    let ratio_l = exp_f64(st.ln_stirling_ratio)?;
    if ratio_l < 1.0 - 1e-9 {
        Some(ConvergenceReport {
            verdict: ConvergenceVerdict::Convergent,
            test_name: "ratio_test_factorial",
            detail: format!("Stirling ratio limit L = {ratio_l:.6} < 1"),
        })
    } else if ratio_l > 1.0 + 1e-9 {
        Some(ConvergenceReport {
            verdict: ConvergenceVerdict::Divergent,
            test_name: "ratio_test_factorial",
            detail: format!("Stirling ratio limit L = {ratio_l:.6} > 1"),
        })
    } else {
        None
    }
}

/// Extract `(a, b)` for Bertrand terms `c * n^(-a) * ln(n)^(-b)` (returns exponents of decay in denominator).
fn extract_bertrand_exponents(
    arena: &ExprArena,
    expr: ExprId,
    n: SymId,
    budget: &mut Budget,
) -> Option<(ExactRat, ExactRat)> {
    match arena.node(expr) {
        ExprNode::Var(v) if *v == n => Some((ExactRat::from_i64(-1), ExactRat::zero())),
        ExprNode::Unary(UnaryOp::Ln, arg) if arena.node(*arg) == &ExprNode::Var(n) => {
            Some((ExactRat::zero(), ExactRat::from_i64(-1)))
        }
        ExprNode::Rat(_) => Some((ExactRat::zero(), ExactRat::zero())),
        ExprNode::Pow(base, exp) => {
            let ExprNode::Rat(k) = arena.node(*exp) else {
                return None;
            };
            let (ia, ib) = extract_bertrand_exponents(arena, *base, n, budget)?;
            Some((ia.mul(k, budget).ok()?, ib.mul(k, budget).ok()?))
        }
        ExprNode::Mul(factors) => {
            let mut a_tot = ExactRat::zero();
            let mut b_tot = ExactRat::zero();
            for &f in factors {
                let (fa, fb) = extract_bertrand_exponents(arena, f, n, budget)?;
                a_tot = a_tot.add(&fa, budget).ok()?;
                b_tot = b_tot.add(&fb, budget).ok()?;
            }
            Some((a_tot, b_tot))
        }
        _ => None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn asymptotic_and_series_convergence_checks() {
        let mut arena = ExprArena::new();
        let mut budget = Budget::default_native();
        let x = arena.intern_sym("x");
        let n = arena.intern_sym("n");
        let vx = arena.sym_var(x, &mut budget).unwrap();
        let vn = arena.sym_var(n, &mut budget).unwrap();
        let two = arena.int(2, &mut budget).unwrap();
        let three = arena.int(3, &mut budget).unwrap();
        let x3 = arena.pow(vx, three, &mut budget).unwrap();
        let x2 = arena.pow(vx, two, &mut budget).unwrap();
        let one = arena.int(1, &mut budget).unwrap();
        let num = arena.mul(vec![three, x3], &mut budget).unwrap();
        let den = arena.add(vec![x2, one], &mut budget).unwrap();
        let rat = arena.div(num, den, &mut budget).unwrap();

        let asym = asymptotic_inf(&mut arena, rat, x, &mut budget).unwrap();
        assert_eq!(asym.exponent, Some(ExactRat::one()));
        assert_eq!(asym.class, AsymptoticClass::Power);

        // ∑ 1 / n^2 converges, ∑ 1 / n diverges, ∑ n^2 / 2^n converges, ∑ 1 / n! converges
        let n2 = arena.pow(vn, two, &mut budget).unwrap();
        let inv_n2 = arena.div(one, n2, &mut budget).unwrap();
        let r1 = series_convergence(&mut arena, inv_n2, n, &mut budget).unwrap();
        assert_eq!(r1.verdict, ConvergenceVerdict::Convergent);

        let inv_n = arena.div(one, vn, &mut budget).unwrap();
        let r2 = series_convergence(&mut arena, inv_n, n, &mut budget).unwrap();
        assert_eq!(r2.verdict, ConvergenceVerdict::Divergent);

        let two_n = arena.pow(two, vn, &mut budget).unwrap();
        let n2_over_2n = arena.div(n2, two_n, &mut budget).unwrap();
        let r3 = series_convergence(&mut arena, n2_over_2n, n, &mut budget).unwrap();
        assert_eq!(r3.verdict, ConvergenceVerdict::Convergent);

        let nfact = arena.unary(UnaryOp::Factorial, vn, &mut budget).unwrap();
        let inv_nfact = arena.div(one, nfact, &mut budget).unwrap();
        let r4 = series_convergence(&mut arena, inv_nfact, n, &mut budget).unwrap();
        assert_eq!(r4.verdict, ConvergenceVerdict::Convergent);

        // Bertrand: 1/(n*ln(n)) Divergent, 1/(n*ln(n)^2) Convergent
        let lnn = arena.unary(UnaryOp::Ln, vn, &mut budget).unwrap();
        let d1 = arena.mul(vec![vn, lnn], &mut budget).unwrap();
        let b1 = arena.div(one, d1, &mut budget).unwrap();
        let rb1 = series_convergence(&mut arena, b1, n, &mut budget).unwrap();
        assert_eq!(rb1.verdict, ConvergenceVerdict::Divergent);

        let lnn2 = arena.pow(lnn, two, &mut budget).unwrap();
        let d2 = arena.mul(vec![vn, lnn2], &mut budget).unwrap();
        let b2 = arena.div(one, d2, &mut budget).unwrap();
        let rb2 = series_convergence(&mut arena, b2, n, &mut budget).unwrap();
        assert_eq!(rb2.verdict, ConvergenceVerdict::Convergent);

        // Poles at positive integer indices n >= 1 must be Divergent
        let n_minus_2 = arena.sub(vn, two, &mut budget).unwrap();
        let nm2_sq = arena.pow(n_minus_2, two, &mut budget).unwrap();
        let pole_s = arena.div(one, nm2_sq, &mut budget).unwrap();
        let rp = series_convergence(&mut arena, pole_s, n, &mut budget).unwrap();
        assert_eq!(rp.verdict, ConvergenceVerdict::Divergent);
        assert_eq!(rp.test_name, "pole_at_integer_index");

        let neg_one = arena.int(-1, &mut budget).unwrap();
        let alt_num = arena.pow(neg_one, vn, &mut budget).unwrap();
        let n_minus_3 = arena.sub(vn, three, &mut budget).unwrap();
        let alt_pole = arena.div(alt_num, n_minus_3, &mut budget).unwrap();
        let rap = series_convergence(&mut arena, alt_pole, n, &mut budget).unwrap();
        assert_eq!(rap.verdict, ConvergenceVerdict::Divergent);
        assert_eq!(rap.test_name, "pole_at_integer_index");

        // Non-zero decaying function must NOT claim asymptotic ~ 0
        let lnx = arena.unary(UnaryOp::Ln, vx, &mut budget).unwrap();
        let inv_lnx = arena.div(one, lnx, &mut budget).unwrap();
        if let Ok(a_ln) = asymptotic_inf(&mut arena, inv_lnx, x, &mut budget) {
            assert_ne!(a_ln.class, AsymptoticClass::Zero);
        }
        let sqx = arena.unary(UnaryOp::Sqrt, vx, &mut budget).unwrap();
        let inv_sqx = arena.div(one, sqx, &mut budget).unwrap();
        if let Ok(a_sq) = asymptotic_inf(&mut arena, inv_sqx, x, &mut budget) {
            assert_ne!(a_sq.class, AsymptoticClass::Zero);
        }

        // Identically zero expression still returns Zero
        let zero = arena.int(0, &mut budget).unwrap();
        assert_eq!(
            asymptotic_inf(&mut arena, zero, x, &mut budget).unwrap().class,
            AsymptoticClass::Zero
        );
    }
}
