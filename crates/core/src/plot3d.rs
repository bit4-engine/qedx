use alloc::vec::Vec;

use crate::ast::{ExprArena, ExprId, SymId};
use crate::budget::Budget;
use crate::calculus::substitute;
use crate::error::{QedxError, QedxResult};
use crate::float_math::round_f64;
use crate::num::{ExactInt, ExactRat};
use crate::numeric::eval_expr_f64;

#[derive(Debug, Clone, PartialEq)]
pub struct ImplicitPlotReport {
    pub segments: Vec<((f64, f64), (f64, f64))>,
}

#[derive(Debug, Clone, PartialEq)]
pub struct Surface3DReport {
    pub nx: usize,
    pub ny: usize,
    pub xs: Vec<f64>,
    pub ys: Vec<f64>,
    pub zs: Vec<Option<f64>>,
    pub z_min: f64,
    pub z_max: f64,
}

fn bind_params_2d(
    arena: &mut ExprArena,
    expr: ExprId,
    x_sym: SymId,
    y_sym: SymId,
    params: &[(SymId, f64)],
    budget: &mut Budget,
) -> QedxResult<ExprId> {
    let mut work_expr = expr;
    for &(sym, val) in params {
        if sym == x_sym || sym == y_sym || !val.is_finite() {
            continue;
        }
        let scale = 1_000_000.0;
        let rounded = round_f64(val * scale) as i64;
        let val_rat = ExactRat::new(
            ExactInt::from_i64(rounded),
            ExactInt::from_i64(1_000_000),
            budget,
        )?;
        let val_id = arena.rat(val_rat, budget)?;
        work_expr = substitute(arena, work_expr, sym, val_id, budget)?;
    }
    Ok(work_expr)
}

#[inline]
fn lerp_edge(p0: (f64, f64), p1: (f64, f64), v0: f64, v1: f64) -> (f64, f64) {
    let denom = v0 - v1;
    let t = if denom.abs() <= 1e-15 {
        0.5
    } else {
        (v0 / denom).clamp(0.0, 1.0)
    };
    (p0.0 + t * (p1.0 - p0.0), p0.1 + t * (p1.1 - p0.1))
}

/// Sample zero level-set `F(x, y) = 0` via Marching Squares over `[xmin, xmax] x [ymin, ymax]`.
#[allow(clippy::too_many_arguments)]
pub fn sample_implicit_2d(
    arena: &mut ExprArena,
    expr: ExprId,
    x_sym: SymId,
    y_sym: SymId,
    params: &[(SymId, f64)],
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
    grid_n: usize,
    budget: &mut Budget,
) -> QedxResult<ImplicitPlotReport> {
    if !xmin.is_finite() || !xmax.is_finite() || !ymin.is_finite() || !ymax.is_finite() || xmax <= xmin || ymax <= ymin {
        return Err(QedxError::InvalidExpression("invalid 2D plot domain"));
    }

    let work_expr = bind_params_2d(arena, expr, x_sym, y_sym, params, budget)?;
    let n = grid_n.clamp(24, 120);
    let stride = n + 1;
    let dx = (xmax - xmin) / (n as f64);
    let dy = (ymax - ymin) / (n as f64);

    let mut grid: Vec<Option<f64>> = Vec::with_capacity(stride * stride);
    for iy in 0..stride {
        let y = ymin + (iy as f64) * dy;
        for ix in 0..stride {
            budget.consume(1)?;
            let x = xmin + (ix as f64) * dx;
            let val = eval_expr_f64(arena, work_expr, &[(x_sym, x), (y_sym, y)])
                .filter(|v| v.is_finite() && v.abs() <= 1e6);
            grid.push(val);
        }
    }

    let mut segments = Vec::new();
    for iy in 0..n {
        let y0 = ymin + (iy as f64) * dy;
        let y1 = y0 + dy;
        for ix in 0..n {
            let x0 = xmin + (ix as f64) * dx;
            let x1 = x0 + dx;

            // Cell corners: c0=BL (0,0), c1=BR (1,0), c2=TR (1,1), c3=TL (0,1)
            let Some(v0) = grid[iy * stride + ix] else { continue };
            let Some(v1) = grid[iy * stride + ix + 1] else { continue };
            let Some(v2) = grid[(iy + 1) * stride + ix + 1] else { continue };
            let Some(v3) = grid[(iy + 1) * stride + ix] else { continue };

            let mut mask = 0u8;
            if v0 >= 0.0 { mask |= 1; }
            if v1 >= 0.0 { mask |= 2; }
            if v2 >= 0.0 { mask |= 4; }
            if v3 >= 0.0 { mask |= 8; }
            if mask == 0 || mask == 15 {
                continue;
            }

            let e0 = lerp_edge((x0, y0), (x1, y0), v0, v1); // bottom
            let e1 = lerp_edge((x1, y0), (x1, y1), v1, v2); // right
            let e2 = lerp_edge((x1, y1), (x0, y1), v2, v3); // top
            let e3 = lerp_edge((x0, y1), (x0, y0), v3, v0); // left

            match mask {
                1 | 14 => segments.push((e3, e0)),
                2 | 13 => segments.push((e0, e1)),
                3 | 12 => segments.push((e3, e1)),
                4 | 11 => segments.push((e1, e2)),
                6 | 9 => segments.push((e0, e2)),
                7 | 8 => segments.push((e3, e2)),
                5 => {
                    // Saddle disambiguation via center value approximation
                    let center = 0.25 * (v0 + v1 + v2 + v3);
                    if center >= 0.0 {
                        segments.push((e3, e2));
                        segments.push((e0, e1));
                    } else {
                        segments.push((e3, e0));
                        segments.push((e1, e2));
                    }
                }
                10 => {
                    let center = 0.25 * (v0 + v1 + v2 + v3);
                    if center >= 0.0 {
                        segments.push((e3, e0));
                        segments.push((e1, e2));
                    } else {
                        segments.push((e3, e2));
                        segments.push((e0, e1));
                    }
                }
                _ => {}
            }
        }
    }

    Ok(ImplicitPlotReport { segments })
}

/// Sample explicit 3D surface `z = f(x, y)` on a regular grid over `[xmin, xmax] x [ymin, ymax]`.
#[allow(clippy::too_many_arguments)]
pub fn sample_surface_3d(
    arena: &mut ExprArena,
    expr: ExprId,
    x_sym: SymId,
    y_sym: SymId,
    params: &[(SymId, f64)],
    xmin: f64,
    xmax: f64,
    ymin: f64,
    ymax: f64,
    grid_n: usize,
    budget: &mut Budget,
) -> QedxResult<Surface3DReport> {
    if !xmin.is_finite() || !xmax.is_finite() || !ymin.is_finite() || !ymax.is_finite() || xmax <= xmin || ymax <= ymin {
        return Err(QedxError::InvalidExpression("invalid 3D surface domain"));
    }

    let work_expr = bind_params_2d(arena, expr, x_sym, y_sym, params, budget)?;
    let n = grid_n.clamp(12, 56);
    let nx = n + 1;
    let ny = n + 1;
    let mut xs = Vec::with_capacity(nx);
    let mut ys = Vec::with_capacity(ny);
    for ix in 0..nx {
        xs.push(xmin + (xmax - xmin) * (ix as f64) / (n as f64));
    }
    for iy in 0..ny {
        ys.push(ymin + (ymax - ymin) * (iy as f64) / (n as f64));
    }

    let mut zs = Vec::with_capacity(nx * ny);
    let mut z_min = f64::INFINITY;
    let mut z_max = f64::NEG_INFINITY;
    for &y in &ys {
        for &x in &xs {
            budget.consume(1)?;
            let val = eval_expr_f64(arena, work_expr, &[(x_sym, x), (y_sym, y)])
                .filter(|v| v.is_finite() && v.abs() <= 1e5);
            if let Some(z) = val {
                if z < z_min { z_min = z; }
                if z > z_max { z_max = z; }
            }
            zs.push(val);
        }
    }
    if !z_min.is_finite() || !z_max.is_finite() {
        z_min = -1.0;
        z_max = 1.0;
    }

    Ok(Surface3DReport {
        nx,
        ny,
        xs,
        ys,
        zs,
        z_min,
        z_max,
    })
}
