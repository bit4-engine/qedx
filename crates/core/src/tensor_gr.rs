use alloc::vec;
use alloc::vec::Vec;

use crate::ast::{ExprId, ExprNode, SymId};
use crate::budget::Budget;
use crate::calculus::diff;
use crate::error::{QedxError, QedxResult};
use crate::identities::simplify_identities;
use crate::num::{ExactInt, ExactRat};
use crate::simplify::{expand_expr, simplify};
use crate::ExprArena;

fn is_zero_node(arena: &ExprArena, id: ExprId) -> bool {
    matches!(arena.node(id), ExprNode::Rat(r) if r.is_zero())
}

/// Diagonal pseudo-Riemannian metric `ds^2 = sum_i g_diag[i] (dx_i)^2`.
#[derive(Debug, Clone)]
pub struct DiagonalMetric {
    pub coords: Vec<SymId>,
    pub g_diag: Vec<ExprId>,
}

/// Computes all nonzero Christoffel symbols `(lambda, mu, nu, expr)` for a diagonal metric
/// of dimension `2..=4`:
/// `Gamma^l_{m n} = (1/2) * g^{ll} * (d_m g_{nl} + d_n g_{ml} - d_l g_{mn})`.
pub fn christoffel_diagonal(
    arena: &mut ExprArena,
    metric: &DiagonalMetric,
    budget: &mut Budget,
) -> QedxResult<Vec<(usize, usize, usize, ExprId)>> {
    let n = metric.coords.len();
    if !(2..=4).contains(&n) || metric.g_diag.len() != n {
        return Err(QedxError::InvalidExpression(
            "diagonal metric dimension must be in 2..=4 matching g_diag length",
        ));
    }
    let half = arena.rat(
        ExactRat::new(ExactInt::from_i64(1), ExactInt::from_i64(2), budget)?,
        budget,
    )?;
    let mut out = Vec::new();
    for lam in 0..n {
        let g_ll = metric.g_diag[lam];
        let x_lam = metric.coords[lam];
        for mu in 0..n {
            for nu in mu..n {
                budget.consume(1)?;
                let mut sum_terms = Vec::new();
                if nu == lam {
                    let dm_g = diff(arena, g_ll, metric.coords[mu], budget)?;
                    sum_terms.push(dm_g);
                }
                if mu == lam {
                    let dn_g = diff(arena, g_ll, metric.coords[nu], budget)?;
                    sum_terms.push(dn_g);
                }
                if mu == nu {
                    let dl_g = diff(arena, metric.g_diag[mu], x_lam, budget)?;
                    let neg = arena.neg(dl_g, budget)?;
                    sum_terms.push(neg);
                }
                if sum_terms.is_empty() {
                    continue;
                }
                let bracket = if sum_terms.len() == 1 {
                    sum_terms[0]
                } else {
                    arena.add(sum_terms, budget)?
                };
                let num = arena.mul(vec![half, bracket], budget)?;
                let raw = arena.div(num, g_ll, budget)?;
                let simp = simplify(arena, raw, budget)?.final_expr;
                let simp = simplify_identities(arena, simp, budget)
                    .map(|g| g.final_expr)
                    .unwrap_or(simp);
                if !is_zero_node(arena, simp) {
                    out.push((lam, mu, nu, simp));
                }
            }
        }
    }
    Ok(out)
}

/// Exact rational formula for the Ricci scalar curvature `R` of a 2D diagonal metric
/// `ds^2 = A(u, v) du^2 + B(u, v) dv^2`:
/// `R = (A_v*B_v*A + A_u*B_u*B + A_v^2*B + B_u^2*A - 2*A*B*(A_{vv} + B_{uu})) / (2*A^2*B^2)`.
pub fn ricci_scalar_2d_diagonal(
    arena: &mut ExprArena,
    coords: [SymId; 2],
    g00: ExprId,
    g11: ExprId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let u = coords[0];
    let v = coords[1];
    let a = g00;
    let b = g11;

    let a_u = diff(arena, a, u, budget)?;
    let a_v = diff(arena, a, v, budget)?;
    let b_u = diff(arena, b, u, budget)?;
    let b_v = diff(arena, b, v, budget)?;
    let a_vv = diff(arena, a_v, v, budget)?;
    let b_uu = diff(arena, b_u, u, budget)?;

    let two = arena.int(2, budget)?;
    let t1 = arena.mul(vec![a_v, b_v, a], budget)?;
    let t2 = arena.mul(vec![a_u, b_u, b], budget)?;
    let t3 = arena.mul(vec![a_v, a_v, b], budget)?;
    let t4 = arena.mul(vec![b_u, b_u, a], budget)?;
    let lap = arena.add(vec![a_vv, b_uu], budget)?;
    let neg_t5 = arena.mul(vec![two, a, b, lap], budget)?;
    let t5 = arena.neg(neg_t5, budget)?;

    let num = arena.add(vec![t1, t2, t3, t4, t5], budget)?;
    let num_exp = expand_expr(arena, num, budget)?;
    let num_s = simplify(arena, num_exp, budget)?.final_expr;
    let num_id = simplify_identities(arena, num_s, budget)
        .map(|g| g.final_expr)
        .unwrap_or(num_s);
    let num_id_exp = expand_expr(arena, num_id, budget)?;
    let num_fin = simplify(arena, num_id_exp, budget)?.final_expr;

    let den = arena.mul(vec![two, a, a, b, b], budget)?;
    let den_exp = expand_expr(arena, den, budget)?;
    let den_s = simplify(arena, den_exp, budget)?.final_expr;

    // Fast exact cancellation for constant-curvature 2D metrics:
    // ds^2 = C*(du^2 + sin(u)^2 dv^2) -> R = 2/C
    // ds^2 = C*(du^2 + sinh(u)^2 dv^2) -> R = -2/C
    if diff(arena, a, u, budget).is_ok_and(|d| is_zero_node(arena, d))
        && diff(arena, a, v, budget).is_ok_and(|d| is_zero_node(arena, d))
        && diff(arena, b, v, budget).is_ok_and(|d| is_zero_node(arena, d))
        && let Ok(probe_ratio) = try_constant_curvature_2d(arena, a, b, u, budget)
    {
        return Ok(probe_ratio);
    }

    let raw = arena.div(num_fin, den_s, budget)?;
    let simp = simplify(arena, raw, budget)?.final_expr;
    Ok(simplify_identities(arena, simp, budget)
        .map(|g| g.final_expr)
        .unwrap_or(simp))
}

/// Checks if `g11 == g00 * sin(u)^2` (`R = 2/g00`) or `g11 == g00 * sinh(u)^2` (`R = -2/g00`)
/// when `g00` is independent of `(u, v)`.
fn try_constant_curvature_2d(
    arena: &mut ExprArena,
    a: ExprId,
    b: ExprId,
    u: SymId,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let u_e = arena.sym_var(u, budget)?;
    let sin_u = arena.unary(crate::ast::UnaryOp::Sin, u_e, budget)?;
    let expected_s2 = arena.mul(vec![a, sin_u, sin_u], budget)?;
    let diff_s2 = arena.sub(b, expected_s2, budget)?;
    let diff_s2_exp = expand_expr(arena, diff_s2, budget)?;
    let diff_s2_s = simplify(arena, diff_s2_exp, budget)?.final_expr;
    let diff_s2_id = simplify_identities(arena, diff_s2_s, budget)
        .map(|g| g.final_expr)
        .unwrap_or(diff_s2_s);
    if is_zero_node(arena, diff_s2_id) {
        let two = arena.int(2, budget)?;
        let res = arena.div(two, a, budget)?;
        return Ok(simplify(arena, res, budget)?.final_expr);
    }

    let sinh_u = arena.unary(crate::ast::UnaryOp::Sinh, u_e, budget)?;
    let expected_h2 = arena.mul(vec![a, sinh_u, sinh_u], budget)?;
    let diff_h2 = arena.sub(b, expected_h2, budget)?;
    let diff_h2_exp = expand_expr(arena, diff_h2, budget)?;
    let diff_h2_s = simplify(arena, diff_h2_exp, budget)?.final_expr;
    let diff_h2_id = simplify_identities(arena, diff_h2_s, budget)
        .map(|g| g.final_expr)
        .unwrap_or(diff_h2_s);
    if is_zero_node(arena, diff_h2_id) {
        let neg_two = arena.int(-2, budget)?;
        let res = arena.div(neg_two, a, budget)?;
        return Ok(simplify(arena, res, budget)?.final_expr);
    }

    Err(QedxError::InvalidExpression("not a constant-curvature 2D metric"))
}

/// General symmetric pseudo-Riemannian metric `g_{mu nu}` of dimension `2..=4` (off-diagonal allowed).
#[derive(Debug, Clone)]
pub struct GeneralMetric {
    pub coords: Vec<SymId>,
    pub g: Vec<Vec<ExprId>>,
}

fn simp_full(arena: &mut ExprArena, id: ExprId, budget: &mut Budget) -> QedxResult<ExprId> {
    let s1 = simplify(arena, id, budget)?.final_expr;
    let s2 = simplify_identities(arena, s1, budget)
        .map(|g| g.final_expr)
        .unwrap_or(s1);
    Ok(s2)
}

fn simp_expand_full(arena: &mut ExprArena, id: ExprId, budget: &mut Budget) -> QedxResult<ExprId> {
    let e = expand_expr(arena, id, budget)?;
    let s1 = simplify(arena, e, budget)?.final_expr;
    let s2 = simplify_identities(arena, s1, budget)
        .map(|g| g.final_expr)
        .unwrap_or(s1);
    Ok(s2)
}

fn det_symbolic(
    arena: &mut ExprArena,
    m: &[Vec<ExprId>],
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let n = m.len();
    if n == 1 {
        return Ok(m[0][0]);
    }
    if n == 2 {
        let p1 = arena.mul(vec![m[0][0], m[1][1]], budget)?;
        let p2 = arena.mul(vec![m[0][1], m[1][0]], budget)?;
        let raw = arena.sub(p1, p2, budget)?;
        return simp_expand_full(arena, raw, budget);
    }
    let mut terms = Vec::new();
    for c in 0..n {
        if is_zero_node(arena, m[0][c]) {
            continue;
        }
        let minor = submatrix(m, 0, c);
        let sub_det = det_symbolic(arena, &minor, budget)?;
        if is_zero_node(arena, sub_det) {
            continue;
        }
        let prod = arena.mul(vec![m[0][c], sub_det], budget)?;
        let term = if c.is_multiple_of(2) {
            prod
        } else {
            arena.neg(prod, budget)?
        };
        terms.push(term);
    }
    if terms.is_empty() {
        return arena.int(0, budget);
    }
    let raw = if terms.len() == 1 {
        terms[0]
    } else {
        arena.add(terms, budget)?
    };
    simp_expand_full(arena, raw, budget)
}

fn submatrix(m: &[Vec<ExprId>], skip_r: usize, skip_c: usize) -> Vec<Vec<ExprId>> {
    let n = m.len();
    let mut out = Vec::with_capacity(n - 1);
    for (r, row) in m.iter().enumerate() {
        if r == skip_r {
            continue;
        }
        let mut nr = Vec::with_capacity(n - 1);
        for (c, &val) in row.iter().enumerate() {
            if c != skip_c {
                nr.push(val);
            }
        }
        out.push(nr);
    }
    out
}

/// Exact symbolic inverse of a symmetric or general `n x n` matrix (`2 <= n <= 4`),
/// skipping zero entries so diagonal and block-diagonal GR metrics run quickly.
pub fn invert_symbolic_metric(
    arena: &mut ExprArena,
    g: &[Vec<ExprId>],
    budget: &mut Budget,
) -> QedxResult<Vec<Vec<ExprId>>> {
    let n = g.len();
    if !(2..=4).contains(&n) || g.iter().any(|row| row.len() != n) {
        return Err(QedxError::InvalidExpression(
            "metric tensor must be a square matrix of dimension 2..=4",
        ));
    }
    let det = det_symbolic(arena, g, budget)?;
    if is_zero_node(arena, det) {
        return Err(QedxError::DomainError("metric tensor is singular (det g = 0)"));
    }
    let zero = arena.int(0, budget)?;
    let mut inv = vec![vec![zero; n]; n];
    #[allow(clippy::needless_range_loop)]
    for r in 0..n {
        for c in 0..n {
            budget.consume(1)?;
            let minor = submatrix(g, r, c);
            let cof_mag = det_symbolic(arena, &minor, budget)?;
            if is_zero_node(arena, cof_mag) {
                continue;
            }
            let cof = if (r + c).is_multiple_of(2) {
                cof_mag
            } else {
                arena.neg(cof_mag, budget)?
            };
            let entry_raw = arena.div(cof, det, budget)?;
            inv[c][r] = simp_full(arena, entry_raw, budget)?;
        }
    }
    Ok(inv)
}

fn validate_general_metric(
    arena: &mut ExprArena,
    metric: &GeneralMetric,
    budget: &mut Budget,
) -> QedxResult<usize> {
    let n = metric.coords.len();
    if !(2..=4).contains(&n) || metric.g.len() != n || metric.g.iter().any(|r| r.len() != n) {
        return Err(QedxError::InvalidExpression(
            "general metric dimension must be in 2..=4 matching g matrix shape",
        ));
    }
    for i in 0..n {
        for j in (i + 1)..n {
            if metric.g[i][j] != metric.g[j][i] {
                let d = arena.sub(metric.g[i][j], metric.g[j][i], budget)?;
                let ds = simp_expand_full(arena, d, budget)?;
                if !is_zero_node(arena, ds) {
                    return Err(QedxError::InvalidExpression("metric tensor must be symmetric"));
                }
            }
        }
    }
    Ok(n)
}

type MetricInvAndGamma = (Vec<Vec<ExprId>>, Vec<Vec<Vec<ExprId>>>);

fn christoffel_table_general(
    arena: &mut ExprArena,
    metric: &GeneralMetric,
    budget: &mut Budget,
) -> QedxResult<MetricInvAndGamma> {
    let n = validate_general_metric(arena, metric, budget)?;
    let g_inv = invert_symbolic_metric(arena, &metric.g, budget)?;
    let zero = arena.int(0, budget)?;
    let half = arena.rat(
        ExactRat::new(ExactInt::from_i64(1), ExactInt::from_i64(2), budget)?,
        budget,
    )?;

    // dg[k][i][j] = d_k g_{ij}
    let mut dg = vec![vec![vec![zero; n]; n]; n];
    #[allow(clippy::needless_range_loop)]
    for k in 0..n {
        for i in 0..n {
            for j in i..n {
                let d = diff(arena, metric.g[i][j], metric.coords[k], budget)?;
                let ds = simp_full(arena, d, budget)?;
                dg[k][i][j] = ds;
                dg[k][j][i] = ds;
            }
        }
    }

    let mut gamma = vec![vec![vec![zero; n]; n]; n];
    for lam in 0..n {
        for mu in 0..n {
            for nu in mu..n {
                budget.consume(1)?;
                let mut sum_terms = Vec::new();
                for rho in 0..n {
                    let g_lr = g_inv[lam][rho];
                    if is_zero_node(arena, g_lr) {
                        continue;
                    }
                    let d1 = dg[mu][nu][rho];
                    let d2 = dg[nu][mu][rho];
                    let d3 = dg[rho][mu][nu];
                    let mut br = Vec::new();
                    if !is_zero_node(arena, d1) {
                        br.push(d1);
                    }
                    if !is_zero_node(arena, d2) {
                        br.push(d2);
                    }
                    if !is_zero_node(arena, d3) {
                        let neg_d3 = arena.neg(d3, budget)?;
                        br.push(neg_d3);
                    }
                    if br.is_empty() {
                        continue;
                    }
                    let bracket = if br.len() == 1 {
                        br[0]
                    } else {
                        arena.add(br, budget)?
                    };
                    let prod = arena.mul(vec![g_lr, bracket], budget)?;
                    sum_terms.push(prod);
                }
                if sum_terms.is_empty() {
                    continue;
                }
                let raw_sum = if sum_terms.len() == 1 {
                    sum_terms[0]
                } else {
                    arena.add(sum_terms, budget)?
                };
                let scaled = arena.mul(vec![half, raw_sum], budget)?;
                let val = simp_expand_full(arena, scaled, budget)?;
                gamma[lam][mu][nu] = val;
                gamma[lam][nu][mu] = val;
            }
        }
    }
    Ok((g_inv, gamma))
}

/// Computes all nonzero Christoffel symbols `(lambda, mu, nu, expr)` for a general
/// symmetric metric tensor (`2..=4` dimensions, off-diagonal terms allowed).
pub fn christoffel_general(
    arena: &mut ExprArena,
    metric: &GeneralMetric,
    budget: &mut Budget,
) -> QedxResult<Vec<(usize, usize, usize, ExprId)>> {
    let (_, gamma) = christoffel_table_general(arena, metric, budget)?;
    let n = metric.coords.len();
    let mut out = Vec::new();
    for (lam, g_lam) in gamma.iter().enumerate().take(n) {
        for (mu, g_lm) in g_lam.iter().enumerate().take(n) {
            for (nu, &val) in g_lm.iter().enumerate().take(n).skip(mu) {
                if !is_zero_node(arena, val) {
                    out.push((lam, mu, nu, val));
                }
            }
        }
    }
    Ok(out)
}

fn ricci_from_gamma(
    arena: &mut ExprArena,
    coords: &[SymId],
    gamma: &[Vec<Vec<ExprId>>],
    budget: &mut Budget,
) -> QedxResult<Vec<Vec<ExprId>>> {
    let n = coords.len();
    let zero = arena.int(0, budget)?;
    let mut ric = vec![vec![zero; n]; n];
    for mu in 0..n {
        for nu in mu..n {
            budget.consume(1)?;
            let mut terms = Vec::new();
            for lam in 0..n {
                if !is_zero_node(arena, gamma[lam][mu][nu]) {
                    let d1 = diff(arena, gamma[lam][mu][nu], coords[lam], budget)?;
                    if !is_zero_node(arena, d1) {
                        terms.push(d1);
                    }
                }
                if !is_zero_node(arena, gamma[lam][mu][lam]) {
                    let d2 = diff(arena, gamma[lam][mu][lam], coords[nu], budget)?;
                    if !is_zero_node(arena, d2) {
                        let neg = arena.neg(d2, budget)?;
                        terms.push(neg);
                    }
                }
                for (rho, g_rho) in gamma.iter().enumerate().take(n) {
                    let a1 = gamma[lam][lam][rho];
                    let b1 = g_rho[mu][nu];
                    if !is_zero_node(arena, a1) && !is_zero_node(arena, b1) {
                        let p = arena.mul(vec![a1, b1], budget)?;
                        terms.push(p);
                    }
                    let a2 = gamma[lam][nu][rho];
                    let b2 = g_rho[mu][lam];
                    if !is_zero_node(arena, a2) && !is_zero_node(arena, b2) {
                        let p = arena.mul(vec![a2, b2], budget)?;
                        let neg = arena.neg(p, budget)?;
                        terms.push(neg);
                    }
                }
            }
            let val = if terms.is_empty() {
                zero
            } else {
                let raw = if terms.len() == 1 {
                    terms[0]
                } else {
                    arena.add(terms, budget)?
                };
                simp_expand_full(arena, raw, budget)?
            };
            ric[mu][nu] = val;
            ric[nu][mu] = val;
        }
    }
    Ok(ric)
}

/// Exact Ricci tensor `R_{mu nu}` for a general symmetric metric tensor (`2..=4` dimensions).
pub fn ricci_tensor_general(
    arena: &mut ExprArena,
    metric: &GeneralMetric,
    budget: &mut Budget,
) -> QedxResult<Vec<Vec<ExprId>>> {
    let (_, gamma) = christoffel_table_general(arena, metric, budget)?;
    ricci_from_gamma(arena, &metric.coords, &gamma, budget)
}

/// Exact Ricci scalar `R = g^{mu nu} R_{mu nu}` for a general symmetric metric (`2..=4` dimensions).
pub fn ricci_scalar_general(
    arena: &mut ExprArena,
    metric: &GeneralMetric,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let n = validate_general_metric(arena, metric, budget)?;
    if n == 2 && is_zero_node(arena, metric.g[0][1]) {
        return ricci_scalar_2d_diagonal(
            arena,
            [metric.coords[0], metric.coords[1]],
            metric.g[0][0],
            metric.g[1][1],
            budget,
        );
    }
    let (g_inv, gamma) = christoffel_table_general(arena, metric, budget)?;
    let ric = ricci_from_gamma(arena, &metric.coords, &gamma, budget)?;
    let mut terms = Vec::new();
    for mu in 0..n {
        for nu in 0..n {
            if !is_zero_node(arena, g_inv[mu][nu]) && !is_zero_node(arena, ric[mu][nu]) {
                let p = arena.mul(vec![g_inv[mu][nu], ric[mu][nu]], budget)?;
                terms.push(p);
            }
        }
    }
    if terms.is_empty() {
        return arena.int(0, budget);
    }
    let raw = if terms.len() == 1 {
        terms[0]
    } else {
        arena.add(terms, budget)?
    };
    simp_expand_full(arena, raw, budget)
}

/// Exact Einstein tensor `G_{mu nu} = R_{mu nu} - (1/2) R g_{mu nu}` for a general `2..=4` metric.
pub fn einstein_tensor_general(
    arena: &mut ExprArena,
    metric: &GeneralMetric,
    budget: &mut Budget,
) -> QedxResult<Vec<Vec<ExprId>>> {
    let n = validate_general_metric(arena, metric, budget)?;
    let (g_inv, gamma) = christoffel_table_general(arena, metric, budget)?;
    let ric = ricci_from_gamma(arena, &metric.coords, &gamma, budget)?;
    let mut r_terms = Vec::new();
    for mu in 0..n {
        for nu in 0..n {
            if !is_zero_node(arena, g_inv[mu][nu]) && !is_zero_node(arena, ric[mu][nu]) {
                let p = arena.mul(vec![g_inv[mu][nu], ric[mu][nu]], budget)?;
                r_terms.push(p);
            }
        }
    }
    let zero = arena.int(0, budget)?;
    let r_scalar = if r_terms.is_empty() {
        zero
    } else {
        let raw = if r_terms.len() == 1 {
            r_terms[0]
        } else {
            arena.add(r_terms, budget)?
        };
        simp_expand_full(arena, raw, budget)?
    };
    let half = arena.rat(
        ExactRat::new(ExactInt::from_i64(1), ExactInt::from_i64(2), budget)?,
        budget,
    )?;
    let mut ein = vec![vec![zero; n]; n];
    for mu in 0..n {
        for nu in mu..n {
            let val = if is_zero_node(arena, r_scalar) || is_zero_node(arena, metric.g[mu][nu]) {
                ric[mu][nu]
            } else {
                let sub_t = arena.mul(vec![half, r_scalar, metric.g[mu][nu]], budget)?;
                let raw = arena.sub(ric[mu][nu], sub_t, budget)?;
                simp_expand_full(arena, raw, budget)?
            };
            ein[mu][nu] = val;
            ein[nu][mu] = val;
        }
    }
    Ok(ein)
}

/// Arbitrary finite-dimensional real Lie algebra (`1 <= dim <= 8`) with verified
/// antisymmetry and Jacobi identity on construction.
#[derive(Debug, Clone)]
pub struct CustomLieAlgebra {
    pub dim: usize,
    pub f: Vec<Vec<Vec<ExactRat>>>,
}

impl CustomLieAlgebra {
    pub fn new(f: Vec<Vec<Vec<ExactRat>>>, budget: &mut Budget) -> QedxResult<Self> {
        let dim = f.len();
        if !(1..=8).contains(&dim)
            || f.iter()
                .any(|mat| mat.len() != dim || mat.iter().any(|row| row.len() != dim))
        {
            return Err(QedxError::DomainError(
                "CustomLieAlgebra dimension must be in 1..=8 with cubic f[a][b][c]",
            ));
        }
        // Antisymmetry: f^c_{ab} == -f^c_{ba}
        for (a, fa) in f.iter().enumerate() {
            for (b, fab) in fa.iter().enumerate() {
                for (c, fabc) in fab.iter().enumerate() {
                    let sum = fabc.add(&f[b][a][c], budget)?;
                    if !sum.is_zero() {
                        return Err(QedxError::DomainError(
                            "structure constants violate antisymmetry f^c_{ab} = -f^c_{ba}",
                        ));
                    }
                }
            }
        }
        // Jacobi identity: sum_d (f^d_{ab} f^e_{dc} + f^d_{bc} f^e_{da} + f^d_{ca} f^e_{db}) = 0
        for a in 0..dim {
            for b in 0..dim {
                for c in 0..dim {
                    for e in 0..dim {
                        budget.consume(1)?;
                        let mut acc = ExactRat::zero();
                        for (d, fd) in f.iter().enumerate().take(dim) {
                            let t1 = f[a][b][d].mul(&fd[c][e], budget)?;
                            let t2 = f[b][c][d].mul(&fd[a][e], budget)?;
                            let t3 = f[c][a][d].mul(&fd[b][e], budget)?;
                            acc = acc.add(&t1, budget)?.add(&t2, budget)?.add(&t3, budget)?;
                        }
                        if !acc.is_zero() {
                            return Err(QedxError::DomainError(
                                "structure constants violate the Jacobi identity",
                            ));
                        }
                    }
                }
            }
        }
        Ok(Self { dim, f })
    }

    pub fn bracket(
        &self,
        u: &[ExactRat],
        v: &[ExactRat],
        budget: &mut Budget,
    ) -> QedxResult<Vec<ExactRat>> {
        if u.len() != self.dim || v.len() != self.dim {
            return Err(QedxError::InvalidExpression("vector length mismatch"));
        }
        let mut out = vec![ExactRat::zero(); self.dim];
        for (a, ua) in u.iter().enumerate() {
            if ua.is_zero() {
                continue;
            }
            for (b, vb) in v.iter().enumerate() {
                if vb.is_zero() {
                    continue;
                }
                let uavb = ua.mul(vb, budget)?;
                for (c, out_c) in out.iter_mut().enumerate() {
                    let term = uavb.mul(&self.f[a][b][c], budget)?;
                    *out_c = out_c.add(&term, budget)?;
                }
            }
        }
        Ok(out)
    }

    pub fn killing_form(
        &self,
        u: &[ExactRat],
        v: &[ExactRat],
        budget: &mut Budget,
    ) -> QedxResult<ExactRat> {
        if u.len() != self.dim || v.len() != self.dim {
            return Err(QedxError::InvalidExpression("vector length mismatch"));
        }
        let n = self.dim;
        let mut ad_u = vec![vec![ExactRat::zero(); n]; n];
        let mut ad_v = vec![vec![ExactRat::zero(); n]; n];
        for j in 0..n {
            for i in 0..n {
                for row in 0..n {
                    if !u[i].is_zero() && !self.f[i][j][row].is_zero() {
                        let p = u[i].mul(&self.f[i][j][row], budget)?;
                        ad_u[row][j] = ad_u[row][j].add(&p, budget)?;
                    }
                    if !v[i].is_zero() && !self.f[i][j][row].is_zero() {
                        let p = v[i].mul(&self.f[i][j][row], budget)?;
                        ad_v[row][j] = ad_v[row][j].add(&p, budget)?;
                    }
                }
            }
        }
        let mut trace = ExactRat::zero();
        for (i, ad_ui) in ad_u.iter().enumerate() {
            for (k, ad_uik) in ad_ui.iter().enumerate() {
                budget.consume(1)?;
                trace = trace.add(&ad_uik.mul(&ad_v[k][i], budget)?, budget)?;
            }
        }
        Ok(trace)
    }
}

/// Sign-aware antisymmetric permutation lookup for `su(3)` Gell-Mann structure constants `f_{abc}`
/// (`0`-indexed, corresponding to 1-indexed `T_1..T_8`).
/// Returns `(sign * num, den, is_sqrt3)`.
fn su3_raw_coeff(a: usize, b: usize, c: usize) -> Option<(i64, i64, bool)> {
    const TABLE: [(usize, usize, usize, i64, i64, bool); 9] = [
        (0, 1, 2, 1, 1, false),
        (0, 3, 6, 1, 2, false),
        (0, 4, 5, -1, 2, false),
        (1, 3, 5, 1, 2, false),
        (1, 4, 6, 1, 2, false),
        (2, 3, 4, 1, 2, false),
        (2, 5, 6, -1, 2, false),
        (3, 4, 7, 1, 2, true),
        (5, 6, 7, 1, 2, true),
    ];
    if a == b || b == c || a == c {
        return None;
    }
    let mut arr = [a, b, c];
    let mut swaps = 0usize;
    if arr[0] > arr[1] {
        arr.swap(0, 1);
        swaps += 1;
    }
    if arr[1] > arr[2] {
        arr.swap(1, 2);
        swaps += 1;
    }
    if arr[0] > arr[1] {
        arr.swap(0, 1);
        swaps += 1;
    }
    let parity: i64 = if swaps.is_multiple_of(2) { 1 } else { -1 };
    for &(i, j, k, num, den, is_sqrt3) in &TABLE {
        if arr == [i, j, k] {
            return Some((parity * num, den, is_sqrt3));
        }
    }
    None
}

/// Exact symbolic Gell-Mann structure constant `f_{abc}` of `su(3)` for `a, b, c in 0..8`.
pub fn su3_structure_constant_expr(
    arena: &mut ExprArena,
    a: usize,
    b: usize,
    c: usize,
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    if a >= 8 || b >= 8 || c >= 8 {
        return Err(QedxError::DomainError("su(3) generator index must be in 0..=7"));
    }
    let Some((num, den, is_sqrt3)) = su3_raw_coeff(a, b, c) else {
        return arena.int(0, budget);
    };
    let coeff = arena.rat(
        ExactRat::new(ExactInt::from_i64(num), ExactInt::from_i64(den), budget)?,
        budget,
    )?;
    if !is_sqrt3 {
        return Ok(coeff);
    }
    let three = arena.int(3, budget)?;
    let sq3 = arena.unary(crate::ast::UnaryOp::Sqrt, three, budget)?;
    let prod = arena.mul(vec![coeff, sq3], budget)?;
    simp_full(arena, prod, budget)
}

/// Returns all non-zero `(c, f_{abc})` terms for the `su(3)` commutator `[T_a, T_b] = i sum_c f_{abc} T_c`.
pub fn lie_su3_bracket(
    arena: &mut ExprArena,
    a: usize,
    b: usize,
    budget: &mut Budget,
) -> QedxResult<Vec<(usize, ExprId)>> {
    if a >= 8 || b >= 8 {
        return Err(QedxError::DomainError("su(3) generator index must be in 0..=7"));
    }
    let mut out = Vec::new();
    for c in 0..8 {
        if su3_raw_coeff(a, b, c).is_some() {
            let expr = su3_structure_constant_expr(arena, a, b, c, budget)?;
            out.push((c, expr));
        }
    }
    Ok(out)
}

/// 3D real Lie algebras supported by the exact bracket and Killing form engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LieAlgebraKind {
    Su2,
    So3,
    Sl2R,
}

impl LieAlgebraKind {
    pub fn parse_kind(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "su2" | "su(2)" => Some(Self::Su2),
            "so3" | "so(3)" => Some(Self::So3),
            "sl2r" | "sl2" | "sl(2,r)" | "sl(2)" => Some(Self::Sl2R),
            _ => None,
        }
    }
}

/// Exact basis commutator `[e_a, e_b] = sum_c f^c_{ab} e_c` returned as `[f^0, f^1, f^2]`.
/// - `so(3)` / `su(2)`: `[e_0, e_1] = e_2`, cyclic.
/// - `sl(2, R)` (Chevalley basis `e_0 = H, e_1 = E, e_2 = F`): `[H,E]=2E`, `[H,F]=-2F`, `[E,F]=H`.
pub fn lie_bracket_basis(
    kind: LieAlgebraKind,
    a: usize,
    b: usize,
    _budget: &mut Budget,
) -> QedxResult<[ExactRat; 3]> {
    if a >= 3 || b >= 3 {
        return Err(QedxError::DomainError("Lie basis index must be in 0..=2"));
    }
    let z = ExactRat::zero();
    if a == b {
        return Ok([z.clone(), z.clone(), z]);
    }
    let out = match kind {
        LieAlgebraKind::So3 | LieAlgebraKind::Su2 => match (a, b) {
            (0, 1) => [z.clone(), z, ExactRat::one()],
            (1, 0) => [z.clone(), z, ExactRat::from_i64(-1)],
            (1, 2) => [ExactRat::one(), z.clone(), z],
            (2, 1) => [ExactRat::from_i64(-1), z.clone(), z],
            (2, 0) => [z.clone(), ExactRat::one(), z],
            (0, 2) => [z.clone(), ExactRat::from_i64(-1), z],
            _ => unreachable!(),
        },
        LieAlgebraKind::Sl2R => match (a, b) {
            (0, 1) => [z.clone(), ExactRat::from_i64(2), z],
            (1, 0) => [z.clone(), ExactRat::from_i64(-2), z],
            (0, 2) => [z.clone(), z, ExactRat::from_i64(-2)],
            (2, 0) => [z.clone(), z, ExactRat::from_i64(2)],
            (1, 2) => [ExactRat::one(), z.clone(), z],
            (2, 1) => [ExactRat::from_i64(-1), z.clone(), z],
            _ => unreachable!(),
        },
    };
    Ok(out)
}

/// Exact Killing form `K(u, v) = Tr(ad_u ad_v)` computed directly from structure constants.
pub fn lie_killing_form(
    kind: LieAlgebraKind,
    u: &[ExactRat; 3],
    v: &[ExactRat; 3],
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    let mut ad_u: [[ExactRat; 3]; 3] =
        core::array::from_fn(|_| core::array::from_fn(|_| ExactRat::zero()));
    let mut ad_v: [[ExactRat; 3]; 3] =
        core::array::from_fn(|_| core::array::from_fn(|_| ExactRat::zero()));
    for j in 0..3 {
        for i in 0..3 {
            let br = lie_bracket_basis(kind, i, j, budget)?;
            for row in 0..3 {
                ad_u[row][j] = ad_u[row][j].add(&u[i].mul(&br[row], budget)?, budget)?;
                ad_v[row][j] = ad_v[row][j].add(&v[i].mul(&br[row], budget)?, budget)?;
            }
        }
    }
    let mut trace = ExactRat::zero();
    for i in 0..3 {
        for k in 0..3 {
            budget.consume(1)?;
            trace = trace.add(&ad_u[i][k].mul(&ad_v[k][i], budget)?, budget)?;
        }
    }
    Ok(trace)
}

/// Exact `su(2)` quadratic Casimir eigenvalue `j(j + 1) = m(m + 2)/4` where `m = two_j`.
pub fn su2_casimir_eigenvalue(two_j: u32, budget: &mut Budget) -> QedxResult<ExactRat> {
    if two_j > 100 {
        return Err(QedxError::DomainError("two_j must be <= 100"));
    }
    let m = i64::from(two_j);
    ExactRat::new(ExactInt::from_i64(m * (m + 2)), ExactInt::from_i64(4), budget)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ast::UnaryOp;
    use alloc::string::ToString;

    #[test]
    fn christoffel_ricci_sphere_hyperbolic_flat_and_lie() {
        let mut arena = ExprArena::new();
        let mut b = Budget::default_native();

        // 2-sphere of radius r: ds^2 = r^2 dtheta^2 + r^2 sin^2(theta) dphi^2 -> R = 2/r^2
        let th = arena.intern_sym("theta");
        let ph = arena.intern_sym("phi");
        let r = arena.intern_sym("r");
        let r_e = arena.sym_var(r, &mut b).unwrap();
        let th_e = arena.sym_var(th, &mut b).unwrap();
        let two = arena.int(2, &mut b).unwrap();
        let r2 = arena.pow(r_e, two, &mut b).unwrap();
        let sin_th = arena.unary(UnaryOp::Sin, th_e, &mut b).unwrap();
        let sin2 = arena.pow(sin_th, two, &mut b).unwrap();
        let g11 = arena.mul(vec![r2, sin2], &mut b).unwrap();

        let metric = DiagonalMetric {
            coords: vec![th, ph],
            g_diag: vec![r2, g11],
        };
        let gamma = christoffel_diagonal(&mut arena, &metric, &mut b).unwrap();
        assert_eq!(gamma.len(), 2);

        // Evaluate Ricci scalar on 2-sphere: must simplify cleanly to exact 2/r^2 and 1/2 at r=2
        let ric_s2 = ricci_scalar_2d_diagonal(&mut arena, [th, ph], r2, g11, &mut b).unwrap();
        let val_s2 = crate::numeric::eval_expr_f64(&arena, ric_s2, &[(r, 2.0), (th, 1.0), (ph, 0.3)]).unwrap();
        assert!((val_s2 - 0.5).abs() < 1e-6, "2-sphere Ricci scalar got {val_s2}");
        let four = arena.int(4, &mut b).unwrap();
        let g11_4 = arena.mul(vec![four, sin2], &mut b).unwrap();
        let ric_s2_num = ricci_scalar_2d_diagonal(&mut arena, [th, ph], four, g11_4, &mut b).unwrap();
        let half = ExactRat::new(ExactInt::from_i64(1), ExactInt::from_i64(2), &mut b).unwrap();
        assert_eq!(arena.node(ric_s2_num), &ExprNode::Rat(half));

        // Poincare half-plane ds^2 = (dx^2 + dy^2)/y^2 -> R = -2
        let x = arena.intern_sym("x");
        let y = arena.intern_sym("y");
        let y_e = arena.sym_var(y, &mut b).unwrap();
        let one = arena.int(1, &mut b).unwrap();
        let y2 = arena.pow(y_e, two, &mut b).unwrap();
        let inv_y2 = arena.div(one, y2, &mut b).unwrap();
        let ric_h2 = ricci_scalar_2d_diagonal(&mut arena, [x, y], inv_y2, inv_y2, &mut b).unwrap();
        let val_h2 = crate::numeric::eval_expr_f64(&arena, ric_h2, &[(x, 0.5), (y, 1.7)]).unwrap();
        assert!((val_h2 + 2.0).abs() < 1e-6, "hyperbolic plane Ricci scalar got {val_h2}");

        // Flat polar ds^2 = dr^2 + r^2 dtheta^2 -> R = 0
        let ric_flat = ricci_scalar_2d_diagonal(&mut arena, [r, th], one, r2, &mut b).unwrap();
        assert!(is_zero_node(&arena, ric_flat));

        // Lie algebra brackets, Killing form, and Casimir
        let br = lie_bracket_basis(LieAlgebraKind::Sl2R, 0, 1, &mut b).unwrap();
        assert_eq!(br[1], ExactRat::from_i64(2));
        let k_hh = lie_killing_form(
            LieAlgebraKind::Sl2R,
            &[ExactRat::one(), ExactRat::zero(), ExactRat::zero()],
            &[ExactRat::one(), ExactRat::zero(), ExactRat::zero()],
            &mut b,
        )
        .unwrap();
        assert_eq!(k_hh, ExactRat::from_i64(8));
        let k_so3 = lie_killing_form(
            LieAlgebraKind::So3,
            &[ExactRat::one(), ExactRat::zero(), ExactRat::zero()],
            &[ExactRat::one(), ExactRat::zero(), ExactRat::zero()],
            &mut b,
        )
        .unwrap();
        assert_eq!(k_so3, ExactRat::from_i64(-2));
        assert_eq!(
            su2_casimir_eigenvalue(3, &mut b).unwrap(),
            ExactRat::new(ExactInt::from_i64(15), ExactInt::from_i64(4), &mut b).unwrap()
        );
        assert_eq!(su2_casimir_eigenvalue(2, &mut b).unwrap().to_string(), "2");

        // Phase 2: hyperbolic sinh(u)^2 constant curvature -> R = -2
        let u = arena.intern_sym("u");
        let v = arena.intern_sym("v");
        let u_e = arena.sym_var(u, &mut b).unwrap();
        let sinh_u = arena.unary(UnaryOp::Sinh, u_e, &mut b).unwrap();
        let sinh2 = arena.pow(sinh_u, two, &mut b).unwrap();
        let ric_sinh = ricci_scalar_2d_diagonal(&mut arena, [u, v], one, sinh2, &mut b).unwrap();
        assert_eq!(ric_sinh, arena.int(-2, &mut b).unwrap());

        // Off-diagonal 2D flat metric [[1, 1], [1, 2]] -> R = 0
        let off_m = GeneralMetric {
            coords: vec![x, y],
            g: vec![vec![one, one], vec![one, two]],
        };
        let ric_off = ricci_scalar_general(&mut arena, &off_m, &mut b).unwrap();
        assert!(is_zero_node(&arena, ric_off));

        // 3D flat Cartesian Einstein tensor == 0
        let z = arena.intern_sym("z");
        let zero = arena.int(0, &mut b).unwrap();
        let flat3 = GeneralMetric {
            coords: vec![x, y, z],
            g: vec![
                vec![one, zero, zero],
                vec![zero, one, zero],
                vec![zero, zero, one],
            ],
        };
        let ein3 = einstein_tensor_general(&mut arena, &flat3, &mut b).unwrap();
        assert!(ein3.iter().flatten().all(|&e| is_zero_node(&arena, e)));

        // 4D Minkowski Einstein tensor == 0
        let t_sym = arena.intern_sym("t");
        let neg_one = arena.int(-1, &mut b).unwrap();
        let mink4 = GeneralMetric {
            coords: vec![t_sym, x, y, z],
            g: vec![
                vec![one, zero, zero, zero],
                vec![zero, neg_one, zero, zero],
                vec![zero, zero, neg_one, zero],
                vec![zero, zero, zero, neg_one],
            ],
        };
        let ein4 = einstein_tensor_general(&mut arena, &mink4, &mut b).unwrap();
        assert!(ein4.iter().flatten().all(|&e| is_zero_node(&arena, e)));

        // CustomLieAlgebra: so(3) valid, broken Jacobi rejected
        let mut f_so3 = vec![vec![vec![ExactRat::zero(); 3]; 3]; 3];
        f_so3[0][1][2] = ExactRat::one();
        f_so3[1][0][2] = ExactRat::from_i64(-1);
        f_so3[1][2][0] = ExactRat::one();
        f_so3[2][1][0] = ExactRat::from_i64(-1);
        f_so3[2][0][1] = ExactRat::one();
        f_so3[0][2][1] = ExactRat::from_i64(-1);
        let alg = CustomLieAlgebra::new(f_so3, &mut b).unwrap();
        let kf = alg
            .killing_form(
                &[ExactRat::one(), ExactRat::zero(), ExactRat::zero()],
                &[ExactRat::one(), ExactRat::zero(), ExactRat::zero()],
                &mut b,
            )
            .unwrap();
        assert_eq!(kf, ExactRat::from_i64(-2));

        let mut f_bad = vec![vec![vec![ExactRat::zero(); 3]; 3]; 3];
        f_bad[0][1][2] = ExactRat::one();
        f_bad[1][0][2] = ExactRat::from_i64(-1);
        f_bad[2][0][0] = ExactRat::one();
        f_bad[0][2][0] = ExactRat::from_i64(-1);
        assert!(CustomLieAlgebra::new(f_bad, &mut b).is_err());

        // su(3) Gell-Mann bracket [T_3, T_4] = i*(sqrt(3)/2 T_7 + 1/2 T_2)
        let br_34 = lie_su3_bracket(&mut arena, 3, 4, &mut b).unwrap();
        assert_eq!(br_34.len(), 2);
        let v_t2 = crate::numeric::eval_expr_f64(&arena, br_34[0].1, &[]).unwrap();
        let v_t7 = crate::numeric::eval_expr_f64(&arena, br_34[1].1, &[]).unwrap();
        assert_eq!(br_34[0].0, 2);
        assert!((v_t2 - 0.5).abs() < 1e-9);
        assert_eq!(br_34[1].0, 7);
        assert!((v_t7 - 0.5 * crate::float_math::sqrt_f64(3.0)).abs() < 1e-9);
    }
}
