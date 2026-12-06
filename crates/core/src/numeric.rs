use alloc::vec::Vec;

use crate::ast::{ConstKind, ExprArena, ExprId, ExprNode, SymId, UnaryOp};
use crate::budget::Budget;
use crate::calculus::{diff, substitute};
use crate::error::{QedxError, QedxResult};
use crate::float_math::{
    acos_f64, acosh_f64, asin_f64, asinh_f64, atan_f64, atanh_f64, ceil_f64, cos_f64, cosh_f64,
    cot_f64, csc_f64, exp_f64, factorial_f64, floor_f64, ln_f64, log2_f64, log10_f64,
    pow_f64_strict, round_f64, sec_f64, sign_f64, sin_f64, sinh_f64, sqrt_f64, tan_f64, tanh_f64,
};
use crate::poly::UniPoly;
use crate::simplify::simplify;

#[derive(Debug, Clone, PartialEq)]
pub struct PlotSampleReport {
    pub segments: Vec<Vec<(f64, f64)>>,
    pub roots: Vec<f64>,
    pub extrema: Vec<(f64, f64)>,
    pub poles: Vec<f64>,
    pub holes: Vec<(f64, f64)>,
}

/// Evaluate an AST expression in `f64` with explicit variable bindings under domain strictness.
pub fn eval_expr_f64(arena: &ExprArena, id: ExprId, env: &[(SymId, f64)]) -> Option<f64> {
    let out = match arena.node(id) {
        ExprNode::Rat(r) => r.to_f64_approx(),
        ExprNode::Const(ConstKind::Pi) => core::f64::consts::PI,
        ExprNode::Const(ConstKind::E) => core::f64::consts::E,
        ExprNode::Const(ConstKind::ImagI) => return None,
        ExprNode::Var(sym) => env.iter().find(|(s, _)| s == sym).map(|(_, v)| *v)?,
        ExprNode::Add(xs) => {
            let mut sum = 0.0_f64;
            for &x in xs {
                sum += eval_expr_f64(arena, x, env)?;
            }
            sum
        }
        ExprNode::Mul(xs) => {
            let mut prod = 1.0_f64;
            for &x in xs {
                prod *= eval_expr_f64(arena, x, env)?;
            }
            prod
        }
        ExprNode::Pow(b, e) => {
            let bv = eval_expr_f64(arena, *b, env)?;
            let ev = eval_expr_f64(arena, *e, env)?;
            pow_f64_strict(bv, ev)?
        }
        ExprNode::Unary(op, x) => {
            let v = eval_expr_f64(arena, *x, env)?;
            match op {
                UnaryOp::Neg => -v,
                UnaryOp::Abs => v.abs(),
                UnaryOp::Sqrt => {
                    if v < 0.0 {
                        return None;
                    }
                    sqrt_f64(v)
                }
                UnaryOp::Sin => sin_f64(v),
                UnaryOp::Cos => cos_f64(v),
                UnaryOp::Tan => tan_f64(v)?,
                UnaryOp::Sec => sec_f64(v)?,
                UnaryOp::Csc => csc_f64(v)?,
                UnaryOp::Cot => cot_f64(v)?,
                UnaryOp::Asin => asin_f64(v)?,
                UnaryOp::Acos => acos_f64(v)?,
                UnaryOp::Atan => atan_f64(v),
                UnaryOp::Sinh => sinh_f64(v)?,
                UnaryOp::Cosh => cosh_f64(v)?,
                UnaryOp::Tanh => tanh_f64(v),
                UnaryOp::Asinh => asinh_f64(v)?,
                UnaryOp::Acosh => acosh_f64(v)?,
                UnaryOp::Atanh => atanh_f64(v)?,
                UnaryOp::Ln => ln_f64(v)?,
                UnaryOp::Log10 => log10_f64(v)?,
                UnaryOp::Log2 => log2_f64(v)?,
                UnaryOp::Exp => exp_f64(v)?,
                UnaryOp::Factorial => factorial_f64(v)?,
                UnaryOp::Floor => floor_f64(v),
                UnaryOp::Ceil => ceil_f64(v),
                UnaryOp::Round => round_f64(v),
                UnaryOp::Sign => sign_f64(v),
            }
        }
        ExprNode::Rel(_, _, _) => return None,
    };
    out.is_finite().then_some(out)
}

/// Adaptive Simpson numerical quadrature on `[a, b]` with fuel budgeting.
pub fn nintegrate_simpson(
    arena: &ExprArena,
    expr: ExprId,
    var: SymId,
    a: f64,
    b: f64,
    tol: f64,
    budget: &mut Budget,
) -> QedxResult<f64> {
    if !a.is_finite() || !b.is_finite() || !tol.is_finite() || tol <= 0.0 {
        return Err(QedxError::InvalidExpression("invalid integration bounds or tolerance"));
    }
    if (b - a).abs() <= f64::EPSILON {
        return Ok(0.0);
    }
    if b < a {
        return Ok(-nintegrate_simpson(arena, expr, var, b, a, tol, budget)?);
    }

    let fa = eval_at_var(arena, expr, var, a)?;
    let fb = eval_at_var(arena, expr, var, b)?;
    let mid = 0.5 * (a + b);
    let fm = eval_at_var(arena, expr, var, mid)?;
    let whole = (b - a) / 6.0 * (fa + 4.0 * fm + fb);

    simpson_rec(arena, expr, var, a, b, tol, whole, fa, fm, fb, 14, budget)
}

fn eval_at_var(arena: &ExprArena, expr: ExprId, var: SymId, x: f64) -> QedxResult<f64> {
    eval_expr_f64(arena, expr, &[(var, x)])
        .ok_or(QedxError::DomainError("integrand undefined or non-finite in interval"))
}

#[allow(clippy::too_many_arguments)]
fn simpson_rec(
    arena: &ExprArena,
    expr: ExprId,
    var: SymId,
    a: f64,
    b: f64,
    tol: f64,
    whole: f64,
    fa: f64,
    fm: f64,
    fb: f64,
    depth: u8,
    budget: &mut Budget,
) -> QedxResult<f64> {
    budget.consume(1)?;
    let mid = 0.5 * (a + b);
    let lm = 0.5 * (a + mid);
    let rm = 0.5 * (mid + b);
    let flm = eval_at_var(arena, expr, var, lm)?;
    let frm = eval_at_var(arena, expr, var, rm)?;

    let left = (mid - a) / 6.0 * (fa + 4.0 * flm + fm);
    let right = (b - mid) / 6.0 * (fm + 4.0 * frm + fb);
    let delta = left + right - whole;

    if depth == 0 || delta.abs() <= 15.0 * tol {
        return Ok(left + right + delta / 15.0);
    }

    let l_val = simpson_rec(
        arena,
        expr,
        var,
        a,
        mid,
        tol * 0.5,
        left,
        fa,
        flm,
        fm,
        depth - 1,
        budget,
    )?;
    let r_val = simpson_rec(
        arena,
        expr,
        var,
        mid,
        b,
        tol * 0.5,
        right,
        fm,
        frm,
        fb,
        depth - 1,
        budget,
    )?;
    Ok(l_val + r_val)
}

/// Bracketed + bisection root scanner on `[a, b]`, filtering vertical asymptotes (`|f(r)| < 1e-4`).
pub fn nroots_interval(
    arena: &ExprArena,
    expr: ExprId,
    var: SymId,
    a: f64,
    b: f64,
    samples: usize,
    budget: &mut Budget,
) -> QedxResult<Vec<f64>> {
    if !a.is_finite() || !b.is_finite() || b <= a {
        return Err(QedxError::InvalidExpression("invalid interval for root finding"));
    }
    let n = samples.clamp(32, 1000);
    let h = (b - a) / (n as f64);
    let mut roots: Vec<f64> = Vec::new();

    let mut prev_x = a;
    let mut prev_y = eval_expr_f64(arena, expr, &[(var, prev_x)]);
    if let Some(y0) = prev_y
        && y0.abs() < 1e-10
    {
        roots.push(prev_x);
    }

    for i in 1..=n {
        budget.consume(1)?;
        let cur_x = if i == n { b } else { a + (i as f64) * h };
        let cur_y = eval_expr_f64(arena, expr, &[(var, cur_x)]);

        if let (Some(y0), Some(y1)) = (prev_y, cur_y) {
            if y1.abs() < 1e-10 {
                push_unique_root(&mut roots, cur_x);
            } else if ((y0 < 0.0 && y1 > 0.0) || (y0 > 0.0 && y1 < 0.0))
                && let Some(r) = bisect_root(arena, expr, var, prev_x, y0, cur_x)
            {
                push_unique_root(&mut roots, r);
            }
        }
        prev_x = cur_x;
        prev_y = cur_y;
    }

    Ok(roots)
}

fn bisect_root(
    arena: &ExprArena,
    expr: ExprId,
    var: SymId,
    mut lo: f64,
    mut flo: f64,
    mut hi: f64,
) -> Option<f64> {
    for _ in 0..54 {
        let mid = 0.5 * (lo + hi);
        let fmid = eval_expr_f64(arena, expr, &[(var, mid)])?;
        if fmid.abs() < 1e-14 || (hi - lo).abs() < 1e-13 {
            return (fmid.abs() < 1e-4).then_some(mid);
        }
        if (flo < 0.0 && fmid < 0.0) || (flo > 0.0 && fmid > 0.0) {
            lo = mid;
            flo = fmid;
        } else {
            hi = mid;
        }
    }
    let mid = 0.5 * (lo + hi);
    let fmid = eval_expr_f64(arena, expr, &[(var, mid)])?;
    (fmid.abs() < 1e-4).then_some(mid)
}

fn push_unique_root(roots: &mut Vec<f64>, val: f64) {
    let clean = if val.abs() < 1e-12 { 0.0 } else { val };
    if !roots.iter().any(|&r| (r - clean).abs() < 1e-5) {
        roots.push(clean);
    }
}

/// 4th-order Runge-Kutta numerical solver for 1st-order IVP `dy/dt = rhs(t, y), y(t0) = y0`.
#[allow(clippy::too_many_arguments)]
pub fn ode_rk4_1st(
    arena: &ExprArena,
    rhs: ExprId,
    t_sym: SymId,
    y_sym: SymId,
    t0: f64,
    y0: f64,
    t1: f64,
    steps: usize,
    budget: &mut Budget,
) -> QedxResult<Vec<(f64, f64)>> {
    if !t0.is_finite() || !t1.is_finite() || !y0.is_finite() {
        return Err(QedxError::InvalidExpression("non-finite RK4 initial condition"));
    }
    let n = steps.clamp(1, 2000);
    let h = (t1 - t0) / (n as f64);
    let mut out = Vec::with_capacity(n + 1);
    let mut t = t0;
    let mut y = y0;
    out.push((t, y));

    for i in 0..n {
        budget.consume(1)?;
        let f = |tt: f64, yy: f64| -> QedxResult<f64> {
            eval_expr_f64(arena, rhs, &[(t_sym, tt), (y_sym, yy)])
                .ok_or(QedxError::DomainError("ODE RHS undefined during RK4 step"))
        };
        let k1 = f(t, y)?;
        let k2 = f(t + 0.5 * h, y + 0.5 * h * k1)?;
        let k3 = f(t + 0.5 * h, y + 0.5 * h * k2)?;
        let k4 = f(t + h, y + h * k3)?;
        y += (h / 6.0) * (k1 + 2.0 * k2 + 2.0 * k3 + k4);
        if !y.is_finite() {
            return Err(QedxError::DomainError("RK4 solution diverged"));
        }
        t = if i + 1 == n { t1 } else { t0 + ((i + 1) as f64) * h };
        out.push((t, y));
    }
    Ok(out)
}

/// 4th-order Runge-Kutta numerical solver for 2nd-order IVP `y'' = rhs(t, y, v), y(t0)=y0, v(t0)=v0`.
#[allow(clippy::too_many_arguments)]
pub fn ode_rk4_2nd(
    arena: &ExprArena,
    rhs: ExprId,
    t_sym: SymId,
    y_sym: SymId,
    v_sym: SymId,
    t0: f64,
    y0: f64,
    v0: f64,
    t1: f64,
    steps: usize,
    budget: &mut Budget,
) -> QedxResult<Vec<(f64, f64, f64)>> {
    if !t0.is_finite() || !t1.is_finite() || !y0.is_finite() || !v0.is_finite() {
        return Err(QedxError::InvalidExpression("non-finite RK4 initial condition"));
    }
    let n = steps.clamp(1, 2000);
    let h = (t1 - t0) / (n as f64);
    let mut out = Vec::with_capacity(n + 1);
    let mut t = t0;
    let mut y = y0;
    let mut v = v0;
    out.push((t, y, v));

    for i in 0..n {
        budget.consume(1)?;
        let acc = |tt: f64, yy: f64, vv: f64| -> QedxResult<f64> {
            eval_expr_f64(arena, rhs, &[(t_sym, tt), (y_sym, yy), (v_sym, vv)])
                .ok_or(QedxError::DomainError("ODE RHS undefined during RK4 step"))
        };
        let ky1 = v;
        let kv1 = acc(t, y, v)?;

        let ky2 = v + 0.5 * h * kv1;
        let kv2 = acc(t + 0.5 * h, y + 0.5 * h * ky1, ky2)?;

        let ky3 = v + 0.5 * h * kv2;
        let kv3 = acc(t + 0.5 * h, y + 0.5 * h * ky2, ky3)?;

        let ky4 = v + h * kv3;
        let kv4 = acc(t + h, y + h * ky3, ky4)?;

        y += (h / 6.0) * (ky1 + 2.0 * ky2 + 2.0 * ky3 + ky4);
        v += (h / 6.0) * (kv1 + 2.0 * kv2 + 2.0 * kv3 + kv4);
        if !y.is_finite() || !v.is_finite() {
            return Err(QedxError::DomainError("RK4 solution diverged"));
        }
        t = if i + 1 == n { t1 } else { t0 + ((i + 1) as f64) * h };
        out.push((t, y, v));
    }
    Ok(out)
}

/// Sample a 2D curve over `[xmin, xmax]` with asymptote-aware segment splitting plus exact
/// numeric roots, critical-point extrema, vertical asymptotes (`poles`), and removable `holes`.
#[allow(clippy::too_many_arguments)]
pub fn sample_plot_2d(
    arena: &mut ExprArena,
    expr: ExprId,
    var: SymId,
    params: &[(SymId, f64)],
    xmin: f64,
    xmax: f64,
    samples: usize,
    budget: &mut Budget,
) -> QedxResult<PlotSampleReport> {
    if !xmin.is_finite() || !xmax.is_finite() || xmax <= xmin {
        return Err(QedxError::InvalidExpression("invalid plot domain [xmin, xmax]"));
    }

    // Substitute parameter bindings into a working expression while leaving `var` symbolic.
    let mut work_expr = expr;
    for &(sym, val) in params {
        if sym == var || !val.is_finite() {
            continue;
        }
        let val_rat = rat_from_f64(val, budget)?;
        let val_id = arena.rat(val_rat, budget)?;
        work_expr = substitute(arena, work_expr, sym, val_id, budget)?;
    }

    let n = samples.clamp(64, 600);
    let mut raw_pts: Vec<(f64, Option<f64>)> = Vec::with_capacity(n + 1);
    let mut finite_ys: Vec<f64> = Vec::with_capacity(n + 1);
    for i in 0..=n {
        budget.consume(1)?;
        let x = if i == n {
            xmax
        } else {
            xmin + (xmax - xmin) * (i as f64) / (n as f64)
        };
        let y = eval_expr_f64(arena, work_expr, &[(var, x)]);
        if let Some(yv) = y
            && yv.abs() < 1e6
        {
            finite_ys.push(yv);
        }
        raw_pts.push((x, y));
    }

    // Estimate robust y-scale for asymptote jump detection
    let mut y_scale = 10.0_f64;
    if finite_ys.len() >= 4 {
        finite_ys.sort_by(|a, b| a.total_cmp(b));
        let lo = finite_ys[finite_ys.len() / 10];
        let hi = finite_ys[(finite_ys.len() * 9) / 10];
        y_scale = (hi - lo).max(2.0);
    }
    let jump_limit = 18.0 * y_scale;

    let mut segments: Vec<Vec<(f64, f64)>> = Vec::new();
    let mut current: Vec<(f64, f64)> = Vec::new();
    for (x, y_opt) in raw_pts {
        match y_opt {
            Some(y) if y.abs() < 1e4 => {
                if let Some(&(px, py)) = current.last() {
                    let sign_flip = (py > 0.0 && y < 0.0) || (py < 0.0 && y > 0.0);
                    if sign_flip && (y - py).abs() > jump_limit && (x - px).abs() < (xmax - xmin) * 0.05 {
                        if current.len() >= 2 {
                            segments.push(core::mem::take(&mut current));
                        } else {
                            current.clear();
                        }
                    }
                }
                current.push((x, y));
            }
            _ => {
                if current.len() >= 2 {
                    segments.push(core::mem::take(&mut current));
                } else {
                    current.clear();
                }
            }
        }
    }
    if current.len() >= 2 {
        segments.push(current);
    }

    // Collect rational denominator poles in (xmin, xmax) and classify holes vs vertical poles
    let mut poles: Vec<f64> = Vec::new();
    let mut holes: Vec<(f64, f64)> = Vec::new();
    let mut denoms = Vec::new();
    collect_neg_pow_bases(arena, work_expr, &mut denoms);
    for denom in denoms {
        if let Ok(Some(poly)) = UniPoly::from_expr(arena, denom, var, budget)
            && let Ok(fact) = poly.factor_over_q(budget)
        {
            for (f, _) in fact.factors {
                if f.degree() == 1 && !f.coeffs[1].is_zero() {
                    let root_rat = f.coeffs[0].neg(budget)?.div(&f.coeffs[1], budget)?;
                    let p = root_rat.to_f64_approx();
                    if p > xmin && p < xmax && !poles.iter().any(|&v: &f64| (v - p).abs() < 1e-6) {
                        let yl = eval_expr_f64(arena, work_expr, &[(var, p - 1e-5)]);
                        let yr = eval_expr_f64(arena, work_expr, &[(var, p + 1e-5)]);
                        if let (Some(a), Some(b)) = (yl, yr)
                            && (a - b).abs() < 1e-2 * a.abs().max(b.abs()).max(1.0)
                        {
                            let y_hole = 0.5 * (a + b);
                            if !holes.iter().any(|&(hx, _)| (hx - p).abs() < 1e-6) {
                                holes.push((p, y_hole));
                            }
                            continue;
                        }
                        poles.push(p);
                    }
                }
            }
        }
    }

    // Compute roots and extrema, excluding singular poles/holes
    let raw_roots = nroots_interval(arena, work_expr, var, xmin, xmax, n.min(240), budget)?;
    let roots: Vec<f64> = raw_roots
        .into_iter()
        .filter(|r| {
            !poles.iter().any(|&p| (r - p).abs() < 1e-3)
                && !holes.iter().any(|&(h, _)| (r - h).abs() < 1e-3)
        })
        .collect();

    let mut extrema = Vec::new();
    let simp_work = simplify(arena, work_expr, budget)?.final_expr;
    if let Ok(deriv) = diff(arena, simp_work, var, budget)
        && let Ok(crit_xs) = nroots_interval(arena, deriv, var, xmin, xmax, n.min(200), budget)
    {
        for cx in crit_xs {
            if poles.iter().any(|&p| (cx - p).abs() < 1e-3)
                || holes.iter().any(|&(h, _)| (cx - h).abs() < 1e-3)
            {
                continue;
            }
            if let Some(cy) = eval_expr_f64(arena, work_expr, &[(var, cx)])
                && cy.abs() < 1e4
            {
                extrema.push((cx, cy));
            }
        }
    }

    Ok(PlotSampleReport {
        segments,
        roots,
        extrema,
        poles,
        holes,
    })
}

fn collect_neg_pow_bases(arena: &ExprArena, id: ExprId, out: &mut Vec<ExprId>) {
    match arena.node(id) {
        ExprNode::Pow(base, exp) => {
            if let ExprNode::Rat(r) = arena.node(*exp)
                && r.is_neg()
                && !out.contains(base)
            {
                out.push(*base);
            }
            collect_neg_pow_bases(arena, *base, out);
            collect_neg_pow_bases(arena, *exp, out);
        }
        ExprNode::Add(xs) | ExprNode::Mul(xs) => {
            for &x in xs {
                collect_neg_pow_bases(arena, x, out);
            }
        }
        ExprNode::Unary(_, x) => collect_neg_pow_bases(arena, *x, out),
        ExprNode::Rel(_, l, r) => {
            collect_neg_pow_bases(arena, *l, out);
            collect_neg_pow_bases(arena, *r, out);
        }
        ExprNode::Rat(_) | ExprNode::Const(_) | ExprNode::Var(_) => {}
    }
}

fn rat_from_f64(val: f64, budget: &mut Budget) -> QedxResult<crate::num::ExactRat> {
    let scale = 1_000_000.0;
    let rounded = crate::float_math::round_f64(val * scale) as i64;
    crate::num::ExactRat::new(
        crate::num::ExactInt::from_i64(rounded),
        crate::num::ExactInt::from_i64(1_000_000),
        budget,
    )
}
