use qedx_core::linalg::{
    ExactMatrix, LinearSolution, RowOp, solve_linear_system,
};
use qedx_core::{
    Budget, EquationSolution, ExactRat, ExprArena, QedxError, QedxResult, exact_eigenpairs,
    least_squares_qr, lu_decompose, qr_decompose, qr_eigenvalues_real, svd_decompose,
};
use qedx_parse::{FormatKind, format_expr};

use crate::api::{json_opt_str, json_str};
use crate::tir::parse_rat_or_decimal;

/// Parse a matrix from MATLAB/bracket notation (`[[1, 2]; [3, 4]]`, `[[1,2],[3,4]]`, or `1 2; 3 4`).
pub fn parse_exact_matrix(s: &str, budget: &mut Budget) -> QedxResult<ExactMatrix> {
    let mut trimmed = s.trim();
    if trimmed.is_empty() {
        return Err(QedxError::InvalidExpression("empty matrix"));
    }

    if let Some(inner) = trimmed.strip_prefix('[').and_then(|r| r.strip_suffix(']')) {
        trimmed = inner.trim();
    }
    if trimmed.is_empty() {
        return Err(QedxError::InvalidExpression("empty matrix"));
    }

    let row_strs: Vec<String> = if trimmed.contains(';') {
        trimmed
            .split(';')
            .map(str::trim)
            .filter(|r| !r.is_empty())
            .map(|r| {
                r.strip_prefix('[')
                    .and_then(|x| x.strip_suffix(']'))
                    .unwrap_or(r)
                    .trim()
                    .to_string()
            })
            .collect()
    } else if trimmed.starts_with('[') {
        let mut out = Vec::new();
        let mut depth = 0usize;
        let mut start = None;
        for (idx, ch) in trimmed.char_indices() {
            match ch {
                '[' => {
                    if depth == 0 {
                        start = Some(idx + 1);
                    }
                    depth += 1;
                }
                ']' => {
                    depth = depth.saturating_sub(1);
                    if depth == 0
                        && let Some(st) = start.take()
                    {
                        let row_slice = trimmed[st..idx].trim();
                        if !row_slice.is_empty() {
                            out.push(row_slice.to_string());
                        }
                    }
                }
                _ => {}
            }
        }
        if depth != 0 || out.is_empty() {
            return Err(QedxError::InvalidExpression("malformed bracket matrix"));
        }
        out
    } else {
        vec![trimmed.to_string()]
    };

    if row_strs.is_empty() {
        return Err(QedxError::InvalidExpression("empty matrix"));
    }

    let mut cols: Option<usize> = None;
    let mut data: Vec<ExactRat> = Vec::new();
    for row_s in &row_strs {
        let row_clean = row_s
            .strip_prefix('[')
            .and_then(|x| x.strip_suffix(']'))
            .unwrap_or(row_s)
            .trim();
        let tokens: Vec<&str> = if row_clean.contains(',') {
            row_clean
                .split(',')
                .map(str::trim)
                .filter(|t| !t.is_empty())
                .collect()
        } else {
            row_clean.split_whitespace().collect()
        };
        if tokens.is_empty() {
            return Err(QedxError::InvalidExpression("empty matrix row"));
        }
        if let Some(expected_cols) = cols {
            if tokens.len() != expected_cols {
                return Err(QedxError::InvalidExpression(
                    "matrix rows have inconsistent column counts",
                ));
            }
        } else {
            cols = Some(tokens.len());
        }
        for tok in tokens {
            data.push(parse_rat_or_decimal(tok, budget)?);
        }
    }

    ExactMatrix::new(row_strs.len(), cols.unwrap_or(0), data)
}

/// Parse a vector of exact rationals (`[1, 2, 3]` or `1; 2; 3` or `1 2 3`).
pub fn parse_rat_vector(s: &str, budget: &mut Budget) -> QedxResult<Vec<ExactRat>> {
    let trimmed = s.trim();
    let inner = trimmed
        .strip_prefix('[')
        .and_then(|x| x.strip_suffix(']'))
        .unwrap_or(trimmed)
        .trim();
    if inner.is_empty() {
        return Err(QedxError::InvalidExpression("empty vector"));
    }
    let mut out = Vec::new();
    for tok in inner
        .split([',', ';', ' ', '\t', '\n'])
        .map(str::trim)
        .filter(|t| !t.is_empty())
    {
        out.push(parse_rat_or_decimal(tok, budget)?);
    }
    if out.is_empty() {
        return Err(QedxError::InvalidExpression("empty vector"));
    }
    Ok(out)
}

pub fn format_rat_latex(r: &ExactRat) -> String {
    let s = r.to_string();
    if let Some((n, d)) = s.split_once('/') {
        if let Some(abs_n) = n.strip_prefix('-') {
            format!("-\\frac{{{abs_n}}}{{{d}}}")
        } else {
            format!("\\frac{{{n}}}{{{d}}}")
        }
    } else {
        s
    }
}

pub fn format_matrix_plain(m: &ExactMatrix) -> String {
    let mut rows = Vec::with_capacity(m.rows);
    for r in 0..m.rows {
        let mut cols = Vec::with_capacity(m.cols);
        for c in 0..m.cols {
            cols.push(m.get(r, c).to_string());
        }
        rows.push(format!("[{}]", cols.join(", ")));
    }
    format!("[{}]", rows.join(", "))
}

pub fn format_matrix_latex(m: &ExactMatrix) -> String {
    let mut rows = Vec::with_capacity(m.rows);
    for r in 0..m.rows {
        let mut cols = Vec::with_capacity(m.cols);
        for c in 0..m.cols {
            cols.push(format_rat_latex(m.get(r, c)));
        }
        rows.push(cols.join(" & "));
    }
    format!("\\begin{{bmatrix}} {} \\end{{bmatrix}}", rows.join(" \\\\ "))
}

pub fn format_vec_plain(v: &[ExactRat]) -> String {
    let items: Vec<String> = v.iter().map(ToString::to_string).collect();
    format!("[{}]", items.join(", "))
}

pub fn format_vec_latex(v: &[ExactRat]) -> String {
    let items: Vec<String> = v.iter().map(format_rat_latex).collect();
    format!("\\begin{{bmatrix}} {} \\end{{bmatrix}}", items.join(" \\\\ "))
}

fn format_row_op(op: &RowOp) -> String {
    match op {
        RowOp::Swap { r1, r2 } => format!("R{} <-> R{}", r1 + 1, r2 + 1),
        RowOp::Scale { row, factor } => format!("R{} <- ({factor}) * R{}", row + 1, row + 1),
        RowOp::AddScaled { dst, src, factor } => {
            format!("R{} <- R{} + ({factor}) * R{}", dst + 1, dst + 1, src + 1)
        }
    }
}

fn exact_matrix_to_f64(m: &ExactMatrix) -> Vec<Vec<f64>> {
    (0..m.rows)
        .map(|r| {
            (0..m.cols)
                .map(|c| m.get(r, c).to_f64_approx())
                .collect()
        })
        .collect()
}

fn fmt_f64_compact(v: f64) -> String {
    let clean = if v.abs() < 1e-11 { 0.0 } else { v };
    let rounded = qedx_core::float_math::round_f64(clean);
    if (clean - rounded).abs() < 1e-9 && rounded.abs() < 1e9 {
        format!("{}", rounded as i64)
    } else {
        let s = format!("{clean:.4}");
        let trimmed = s.trim_end_matches('0').trim_end_matches('.');
        if trimmed == "-0" { String::from("0") } else { trimmed.to_string() }
    }
}

fn format_f64_matrix_plain(m: &[Vec<f64>]) -> String {
    let rows: Vec<String> = m
        .iter()
        .map(|row| {
            let cols: Vec<String> = row.iter().map(|&v| fmt_f64_compact(v)).collect();
            format!("[{}]", cols.join(", "))
        })
        .collect();
    format!("[{}]", rows.join(", "))
}

fn format_f64_matrix_latex(m: &[Vec<f64>]) -> String {
    let rows: Vec<String> = m
        .iter()
        .map(|row| {
            row.iter()
                .map(|&v| fmt_f64_compact(v))
                .collect::<Vec<_>>()
                .join(" & ")
        })
        .collect();
    format!("\\begin{{bmatrix}} {} \\end{{bmatrix}}", rows.join(" \\\\ "))
}

/// Execute an exact rational matrix operation and serialize structured JSON for browser / WASM callers.
pub fn matrix_op_json(op: &str, matrix_a: &str, extra_b: &str) -> String {
    let mut budget = Budget::default_wasm();
    let a = match parse_exact_matrix(matrix_a, &mut budget) {
        Ok(m) => m,
        Err(err) => {
            return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
        }
    };

    let kind = op.trim().to_ascii_lowercase();
    match kind.as_str() {
        "rref" => match a.rref(&mut budget) {
            Ok(res) => {
                let pivots: Vec<String> = res.pivots.iter().map(ToString::to_string).collect();
                let steps: Vec<String> = res
                    .ops
                    .iter()
                    .map(|op| json_str(&format_row_op(op)))
                    .collect();
                format!(
                    "{{\"ok\":true,\"op\":\"rref\",\"rows\":{},\"cols\":{},\"plain\":{},\"latex\":{},\"rank\":{},\"pivots\":[{}],\"steps\":[{}]}}",
                    res.matrix.rows,
                    res.matrix.cols,
                    json_str(&format_matrix_plain(&res.matrix)),
                    json_str(&format_matrix_latex(&res.matrix)),
                    res.pivots.len(),
                    pivots.join(","),
                    steps.join(",")
                )
            }
            Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
        },
        "det" => match a.det(&mut budget) {
            Ok(d) => format!(
                "{{\"ok\":true,\"op\":\"det\",\"plain\":{},\"latex\":{}}}",
                json_str(&d.to_string()),
                json_str(&format_rat_latex(&d))
            ),
            Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
        },
        "inv" => match a.inverse(&mut budget) {
            Ok(Some(inv)) => format!(
                "{{\"ok\":true,\"op\":\"inv\",\"invertible\":true,\"rows\":{},\"cols\":{},\"plain\":{},\"latex\":{}}}",
                inv.rows,
                inv.cols,
                json_str(&format_matrix_plain(&inv)),
                json_str(&format_matrix_latex(&inv))
            ),
            Ok(None) => String::from(
                "{\"ok\":true,\"op\":\"inv\",\"invertible\":false,\"plain\":\"singular (det = 0)\",\"latex\":\"\\\\text{singular } (\\\\det = 0)\"}",
            ),
            Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
        },
        "transpose" => {
            let t = a.transpose();
            format!(
                "{{\"ok\":true,\"op\":\"transpose\",\"rows\":{},\"cols\":{},\"plain\":{},\"latex\":{}}}",
                t.rows,
                t.cols,
                json_str(&format_matrix_plain(&t)),
                json_str(&format_matrix_latex(&t))
            )
        }
        "nullspace" => match a.nullspace(&mut budget) {
            Ok(basis) => {
                let basis_plain: Vec<String> =
                    basis.iter().map(|v| json_str(&format_vec_plain(v))).collect();
                let basis_latex: Vec<String> =
                    basis.iter().map(|v| json_str(&format_vec_latex(v))).collect();
                format!(
                    "{{\"ok\":true,\"op\":\"nullspace\",\"dim\":{},\"basis_plain\":[{}],\"basis_latex\":[{}]}}",
                    basis.len(),
                    basis_plain.join(","),
                    basis_latex.join(",")
                )
            }
            Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
        },
        "matmul" => {
            let mut b = match parse_exact_matrix(extra_b, &mut budget) {
                Ok(m) => m,
                Err(err) => {
                    return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
                }
            };
            if a.cols != b.rows && b.rows == 1 && b.cols == a.cols {
                b = b.transpose();
            }
            match a.matmul(&b, &mut budget) {
                Ok(prod) => format!(
                    "{{\"ok\":true,\"op\":\"matmul\",\"rows\":{},\"cols\":{},\"plain\":{},\"latex\":{}}}",
                    prod.rows,
                    prod.cols,
                    json_str(&format_matrix_plain(&prod)),
                    json_str(&format_matrix_latex(&prod))
                ),
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        "linsolve" => {
            let b = match parse_rat_vector(extra_b, &mut budget) {
                Ok(v) => v,
                Err(err) => {
                    return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
                }
            };
            match solve_linear_system(&a, &b, &mut budget) {
                Ok(LinearSolution::Unique(sol)) => format!(
                    "{{\"ok\":true,\"op\":\"linsolve\",\"status\":\"unique\",\"particular_plain\":{},\"particular_latex\":{},\"basis_plain\":[],\"basis_latex\":[]}}",
                    json_str(&format_vec_plain(&sol)),
                    json_str(&format_vec_latex(&sol))
                ),
                Ok(LinearSolution::Infinite { particular, basis }) => {
                    let bp: Vec<String> =
                        basis.iter().map(|v| json_str(&format_vec_plain(v))).collect();
                    let bl: Vec<String> =
                        basis.iter().map(|v| json_str(&format_vec_latex(v))).collect();
                    format!(
                        "{{\"ok\":true,\"op\":\"linsolve\",\"status\":\"infinite\",\"particular_plain\":{},\"particular_latex\":{},\"basis_plain\":[{}],\"basis_latex\":[{}]}}",
                        json_str(&format_vec_plain(&particular)),
                        json_str(&format_vec_latex(&particular)),
                        bp.join(","),
                        bl.join(",")
                    )
                }
                Ok(LinearSolution::NoSolution) => String::from(
                    "{\"ok\":true,\"op\":\"linsolve\",\"status\":\"none\",\"particular_plain\":null,\"particular_latex\":null,\"basis_plain\":[],\"basis_latex\":[]}",
                ),
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        "eig" => {
            let char_poly = match a.characteristic_poly(&mut budget) {
                Ok(p) => p,
                Err(err) => {
                    return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
                }
            };
            let mut arena = ExprArena::new();
            let lam = arena.intern_sym("lambda");
            let char_expr = match char_poly.to_expr(&mut arena, lam, &mut budget) {
                Ok(id) => id,
                Err(err) => {
                    return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
                }
            };
            let char_plain = format_expr(&arena, char_expr, FormatKind::Plain);
            let char_latex = format_expr(&arena, char_expr, FormatKind::LaTeX);

            let pairs_json: Vec<String> = match exact_eigenpairs(&a, &mut budget) {
                Ok(pairs) => pairs
                    .iter()
                    .map(|pair| {
                        let bp: Vec<String> = pair
                            .basis
                            .iter()
                            .map(|v| json_str(&format_vec_plain(v)))
                            .collect();
                        let bl: Vec<String> = pair
                            .basis
                            .iter()
                            .map(|v| json_str(&format_vec_latex(v)))
                            .collect();
                        format!(
                            "{{\"lambda_plain\":{},\"lambda_latex\":{},\"basis_plain\":[{}],\"basis_latex\":[{}]}}",
                            json_str(&pair.eigenvalue.to_string()),
                            json_str(&format_rat_latex(&pair.eigenvalue)),
                            bp.join(","),
                            bl.join(",")
                        )
                    })
                    .collect(),
                Err(_) => Vec::new(),
            };
            let num_eigs_json: Vec<String> = match qr_eigenvalues_real(&exact_matrix_to_f64(&a), &mut budget) {
                Ok(vals) => vals
                    .into_iter()
                    .map(|(re, im)| format!("[{re},{im}]"))
                    .collect(),
                Err(_) => Vec::new(),
            };

            match a.eigenvalues(&mut arena, &mut budget) {
                Ok(EquationSolution::Roots(roots)) => {
                    let rp: Vec<String> = roots
                        .iter()
                        .map(|&r| json_str(&format_expr(&arena, r, FormatKind::Plain)))
                        .collect();
                    let rl: Vec<String> = roots
                        .iter()
                        .map(|&r| json_str(&format_expr(&arena, r, FormatKind::LaTeX)))
                        .collect();
                    format!(
                        "{{\"ok\":true,\"op\":\"eig\",\"status\":\"roots\",\"char_poly_plain\":{},\"char_poly_latex\":{},\"eigenvalues_plain\":[{}],\"eigenvalues_latex\":[{}],\"eigenvectors\":[{}],\"numeric_eigenvalues\":[{}]}}",
                        json_str(&char_plain),
                        json_str(&char_latex),
                        rp.join(","),
                        rl.join(","),
                        pairs_json.join(","),
                        num_eigs_json.join(",")
                    )
                }
                Ok(EquationSolution::NoRealSolution) => format!(
                    "{{\"ok\":true,\"op\":\"eig\",\"status\":\"no_real\",\"char_poly_plain\":{},\"char_poly_latex\":{},\"eigenvalues_plain\":[],\"eigenvalues_latex\":[],\"eigenvectors\":[{}],\"numeric_eigenvalues\":[{}]}}",
                    json_str(&char_plain),
                    json_str(&char_latex),
                    pairs_json.join(","),
                    num_eigs_json.join(",")
                ),
                Ok(EquationSolution::AllReals) => format!(
                    "{{\"ok\":true,\"op\":\"eig\",\"status\":\"all_reals\",\"char_poly_plain\":{},\"char_poly_latex\":{},\"eigenvalues_plain\":[],\"eigenvalues_latex\":[],\"eigenvectors\":[{}],\"numeric_eigenvalues\":[{}]}}",
                    json_str(&char_plain),
                    json_str(&char_latex),
                    pairs_json.join(","),
                    num_eigs_json.join(",")
                ),
                Err(err) => {
                    if !num_eigs_json.is_empty() {
                        format!(
                            "{{\"ok\":true,\"op\":\"eig\",\"status\":\"numeric_only\",\"note\":{},\"char_poly_plain\":{},\"char_poly_latex\":{},\"eigenvalues_plain\":[],\"eigenvalues_latex\":[],\"eigenvectors\":[{}],\"numeric_eigenvalues\":[{}]}}",
                            json_str(&err.to_string()),
                            json_str(&char_plain),
                            json_str(&char_latex),
                            pairs_json.join(","),
                            num_eigs_json.join(",")
                        )
                    } else {
                        format!(
                            "{{\"ok\":false,\"error\":{},\"char_poly_plain\":{},\"char_poly_latex\":{}}}",
                            json_str(&err.to_string()),
                            json_opt_str(Some(&char_plain)),
                            json_opt_str(Some(&char_latex)),
                        )
                    }
                }
            }
        }
        "lu" => match lu_decompose(&exact_matrix_to_f64(&a), &mut budget) {
            Ok(lu) => {
                let p_str: Vec<String> = lu.p.iter().map(ToString::to_string).collect();
                format!(
                    "{{\"ok\":true,\"op\":\"lu\",\"p\":[{}],\"l_plain\":{},\"l_latex\":{},\"u_plain\":{},\"u_latex\":{},\"det_approx\":{}}}",
                    p_str.join(","),
                    json_str(&format_f64_matrix_plain(&lu.l)),
                    json_str(&format_f64_matrix_latex(&lu.l)),
                    json_str(&format_f64_matrix_plain(&lu.u)),
                    json_str(&format_f64_matrix_latex(&lu.u)),
                    lu.det_approx
                )
            }
            Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
        },
        "qr" => match qr_decompose(&exact_matrix_to_f64(&a), &mut budget) {
            Ok(qr) => format!(
                "{{\"ok\":true,\"op\":\"qr\",\"q_plain\":{},\"q_latex\":{},\"r_plain\":{},\"r_latex\":{}}}",
                json_str(&format_f64_matrix_plain(&qr.q)),
                json_str(&format_f64_matrix_latex(&qr.q)),
                json_str(&format_f64_matrix_plain(&qr.r)),
                json_str(&format_f64_matrix_latex(&qr.r))
            ),
            Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
        },
        "svd" => match svd_decompose(&exact_matrix_to_f64(&a), &mut budget) {
            Ok(svd) => {
                let s_vals: Vec<String> = svd.s.iter().map(ToString::to_string).collect();
                format!(
                    "{{\"ok\":true,\"op\":\"svd\",\"s\":[{}],\"u_plain\":{},\"u_latex\":{},\"vt_plain\":{},\"vt_latex\":{}}}",
                    s_vals.join(","),
                    json_str(&format_f64_matrix_plain(&svd.u)),
                    json_str(&format_f64_matrix_latex(&svd.u)),
                    json_str(&format_f64_matrix_plain(&svd.vt)),
                    json_str(&format_f64_matrix_latex(&svd.vt))
                )
            }
            Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
        },
        "lstsq" => {
            let b_rats = match parse_rat_vector(extra_b, &mut budget) {
                Ok(v) => v,
                Err(err) => {
                    return format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string()));
                }
            };
            let b_f64: Vec<f64> = b_rats.iter().map(ExactRat::to_f64_approx).collect();
            match least_squares_qr(&exact_matrix_to_f64(&a), &b_f64, &mut budget) {
                Ok(ls) => {
                    let xs: Vec<String> = ls.x.iter().map(ToString::to_string).collect();
                    format!(
                        "{{\"ok\":true,\"op\":\"lstsq\",\"x\":[{}],\"residual_norm\":{},\"rank\":{}}}",
                        xs.join(","),
                        ls.residual_norm,
                        ls.rank
                    )
                }
                Err(err) => format!("{{\"ok\":false,\"error\":{}}}", json_str(&err.to_string())),
            }
        }
        other => format!(
            "{{\"ok\":false,\"error\":{}}}",
            json_str(&format!("unknown matrix op '{other}'"))
        ),
    }
}
