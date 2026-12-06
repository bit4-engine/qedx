use qedx_core::linalg::{ExactMatrix, LinearSolution, RowOp, solve_linear_system};
use qedx_core::{
    Budget, EquationSolution, ExactInt, ExactRat, ExprArena, InequalityProof, PropProofResult,
    UniPoly, combinations, exact_eigenpairs, extended_gcd, mod_euclid, parse_prop, permutations,
    prime_factorize, prove_poly_nonneg, prove_prop, prove_sum_induction, solve_crt,
    solve_linear_congruence, solve_linear_diophantine,
};
use qedx_parse::{FormatKind, format_expr};

use crate::config::{DifficultyVec, SyntheticSample, TraceMode, TraceStyle};
use crate::format_helpers::{build_sample, fmt_quad, fmt_shift};
use crate::rng::SplitMix64;

pub fn gen_math_linalg_nt(
    id: u64,
    tier: u8,
    _diff: &DifficultyVec,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    match rng.next_u64() % 6 {
        0 => gen_matrix_rref_solve(id, tier, trace_mode, rng),
        1 => gen_matrix_det_inv(id, tier, rng),
        2 => gen_matrix_eig_matmul(id, tier, rng),
        3 => gen_nt_crt_xgcd_dioph(id, tier, trace_mode, rng),
        4 => gen_combinatorics_prob(id, tier, rng),
        _ => gen_formal_proof(id, tier, rng),
    }
}

fn fmt_matrix(m: &ExactMatrix) -> String {
    let mut rows = Vec::with_capacity(m.rows);
    for r in 0..m.rows {
        let cols: Vec<String> = (0..m.cols).map(|c| m.get(r, c).to_string()).collect();
        rows.push(format!("[{}]", cols.join(", ")));
    }
    format!("[{}]", rows.join(", "))
}

fn fmt_row_op(op: &RowOp) -> String {
    match op {
        RowOp::Swap { r1, r2 } => format!("R{} <-> R{}", r1 + 1, r2 + 1),
        RowOp::Scale { row, factor } => format!("R{} <- ({factor}) * R{}", row + 1, row + 1),
        RowOp::AddScaled { dst, src, factor } => {
            format!("R{} <- R{} + ({factor}) * R{}", dst + 1, dst + 1, src + 1)
        }
    }
}

fn apply_row_op(cur: &mut ExactMatrix, op: &RowOp, budget: &mut Budget) -> Option<()> {
    match op {
        RowOp::Swap { r1, r2 } => {
            for c in 0..cur.cols {
                let a = cur.get(*r1, c).clone();
                let b = cur.get(*r2, c).clone();
                cur.set(*r1, c, b);
                cur.set(*r2, c, a);
            }
        }
        RowOp::Scale { row, factor } => {
            for c in 0..cur.cols {
                let v = cur.get(*row, c).mul(factor, budget).ok()?;
                cur.set(*row, c, v);
            }
        }
        RowOp::AddScaled { dst, src, factor } => {
            for c in 0..cur.cols {
                let add = cur.get(*src, c).mul(factor, budget).ok()?;
                let v = cur.get(*dst, c).add(&add, budget).ok()?;
                cur.set(*dst, c, v);
            }
        }
    }
    Some(())
}

fn format_rref_with_checkpoints(
    init: &ExactMatrix,
    ops: &[RowOp],
    budget: &mut Budget,
) -> Option<String> {
    if ops.is_empty() {
        return Some(format!("Already in RREF: {}", fmt_matrix(init)));
    }
    let mut cur = init.clone();
    let mut lines = Vec::new();
    let mut active_pivot: Option<usize> = None;

    for (i, op) in ops.iter().enumerate() {
        let next_pivot = match op {
            RowOp::Swap { r1, .. } => Some(*r1),
            RowOp::Scale { row, .. } => Some(*row),
            RowOp::AddScaled { src, .. } => Some(*src),
        };
        if let (Some(prev), Some(next)) = (active_pivot, next_pivot)
            && prev != next
            && !matches!(op, RowOp::Scale { row, .. } if *row == prev)
        {
            lines.push(format!("  -> State after pivot R{}: {}", prev + 1, fmt_matrix(&cur)));
        }
        apply_row_op(&mut cur, op, budget)?;
        lines.push(format!("{}. {}", i + 1, fmt_row_op(op)));
        if let Some(p) = next_pivot {
            active_pivot = Some(p);
        }
    }
    lines.push(format!("Reduced echelon matrix: {}", fmt_matrix(&cur)));
    Some(lines.join("\n"))
}

pub fn gen_matrix_rref_solve(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    if rng.chance(50) {
        // 2x2 or 3x3 linear system A*x = b with known integer solution
        let dim = if tier >= 4 { 3 } else { 2 };
        let mut mat = ExactMatrix::zeros(dim, dim);
        for r in 0..dim {
            for c in 0..dim {
                mat.set(r, c, ExactRat::from_i64(rng.range_i64(-9, 10)));
            }
        }
        let d = mat.det(&mut budget).ok()?;
        if d.is_zero() {
            return None;
        }
        let x_true: Vec<ExactRat> = (0..dim)
            .map(|_| ExactRat::from_i64(rng.range_i64(-10, 10)))
            .collect();
        let mut b_vec = Vec::with_capacity(dim);
        for r in 0..dim {
            let mut sum = ExactRat::zero();
            for (c, xval) in x_true.iter().enumerate() {
                sum = sum.add(&mat.get(r, c).mul(xval, &mut budget).ok()?, &mut budget).ok()?;
            }
            b_vec.push(sum);
        }

        let mut aug = ExactMatrix::zeros(dim, dim + 1);
        for (r, rhs_val) in b_vec.iter().enumerate() {
            for c in 0..dim {
                aug.set(r, c, mat.get(r, c).clone());
            }
            aug.set(r, dim, rhs_val.clone());
        }
        let rref = aug.rref(&mut budget).ok()?;
        let LinearSolution::Unique(sol) = solve_linear_system(&mat, &b_vec, &mut budget).ok()? else {
            return None;
        };
        if sol != x_true {
            return None;
        }
        let ans = format!("[{}]", sol.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "));
        let ops_with_checkpoints = format_rref_with_checkpoints(&aug, &rref.ops, &mut budget)?;
        let b_str = format!("[{}]", b_vec.iter().map(ToString::to_string).collect::<Vec<_>>().join(", "));
        let steps = format!(
            "Form augmented matrix [A | b] = {}\n\
             {ops_with_checkpoints}\n\
             Read unique solution: {ans}",
            fmt_matrix(&aug),
        );
        Some(build_sample(
            id,
            "math",
            "matrix_rref_solve",
            tier.clamp(2, 4),
            TraceStyle::DirectCoT,
            if dim == 2 { 0 } else { 1 },
            vec![String::from("linalg"), String::from("rref"), String::from("linsolve")],
            format!("Solve the exact linear system A * x = b for A = {} and b = {b_str}.", fmt_matrix(&mat)),
            steps,
            ans,
            rng,
        ))
    } else {
        // Pure RREF on 2x3 or 3x3 matrix
        let rows = if tier >= 3 { 3 } else { 2 };
        let cols = 3;
        let mut mat = ExactMatrix::zeros(rows, cols);
        for r in 0..rows {
            for c in 0..cols {
                mat.set(r, c, ExactRat::from_i64(rng.range_i64(-9, 10)));
            }
        }
        let rref = mat.rref(&mut budget).ok()?;
        let ans = fmt_matrix(&rref.matrix);
        let ops_with_checkpoints = format_rref_with_checkpoints(&mat, &rref.ops, &mut budget)?;
        let use_tir = trace_mode == TraceMode::Tir && rng.chance(25);
        let (style, steps) = if use_tir {
            (
                TraceStyle::Tir,
                format!("<c>rref({})</c><r>{ans}</r>\nPivot cols: {:?}", fmt_matrix(&mat), rref.pivots),
            )
        } else {
            (
                TraceStyle::DirectCoT,
                format!(
                    "Gauss-Jordan elimination:\n{ops_with_checkpoints}\nRank = {}, pivots = {:?}",
                    rref.pivots.len(),
                    rref.pivots
                ),
            )
        };
        Some(build_sample(
            id,
            "math",
            "matrix_rref_solve",
            tier.clamp(2, 4),
            style,
            2,
            vec![String::from("linalg"), String::from("rref")],
            format!("Compute the Reduced Row Echelon Form (RREF) of A = {}.", fmt_matrix(&mat)),
            steps,
            ans,
            rng,
        ))
    }
}

pub fn gen_matrix_det_inv(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let mut mat = ExactMatrix::zeros(2, 2);
    let a = rng.range_i64(-10, 10);
    let b = rng.range_i64(-10, 10);
    let c = rng.range_i64(-10, 10);
    let d = rng.range_i64(-10, 10);
    mat.set(0, 0, ExactRat::from_i64(a));
    mat.set(0, 1, ExactRat::from_i64(b));
    mat.set(1, 0, ExactRat::from_i64(c));
    mat.set(1, 1, ExactRat::from_i64(d));

    let det = mat.det(&mut budget).ok()?;
    if det.is_zero() {
        return None;
    }
    let inv = mat.inverse(&mut budget).ok()??;
    let prod = mat.matmul(&inv, &mut budget).ok()?;
    if prod != ExactMatrix::identity(2) {
        return None;
    }

    let ans = fmt_matrix(&inv);
    let steps = format!(
        "det(A) = ({a})*({d}) - ({b})*({c}) = {} - {} = {det} != 0\n\
         A^-1 = (1 / ({det})) * [[{d}, {}], [{}, {a}]] = {ans}\n\
         Check: A * A^-1 = [[1, 0], [0, 1]]",
        a * d,
        b * c,
        -b,
        -c
    );
    Some(build_sample(
        id,
        "math",
        "matrix_det_inv",
        tier.clamp(2, 3),
        TraceStyle::DirectCoT,
        0,
        vec![String::from("linalg"), String::from("det"), String::from("inverse")],
        format!("Find the exact inverse A^-1 of the matrix A = {}.", fmt_matrix(&mat)),
        steps,
        ans,
        rng,
    ))
}

pub fn gen_matrix_eig_matmul(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let pick = rng.next_u64() % 100;
    if pick < 30 {
        // 3x3 upper-triangular integer matrix with distinct eigenvalues for exact eigenpair trace
        let l1 = rng.range_i64(-6, 6);
        let mut l2 = rng.range_i64(-6, 6);
        if l2 == l1 {
            l2 += 1;
        }
        let mut l3 = rng.range_i64(-6, 6);
        while l3 == l1 || l3 == l2 {
            l3 += 1;
        }
        let u12 = rng.range_i64(-5, 5);
        let u13 = rng.range_i64(-5, 5);
        let u23 = rng.range_i64(-5, 5);
        let mut mat = ExactMatrix::zeros(3, 3);
        mat.set(0, 0, ExactRat::from_i64(l1));
        mat.set(0, 1, ExactRat::from_i64(u12));
        mat.set(0, 2, ExactRat::from_i64(u13));
        mat.set(1, 1, ExactRat::from_i64(l2));
        mat.set(1, 2, ExactRat::from_i64(u23));
        mat.set(2, 2, ExactRat::from_i64(l3));

        let pairs = exact_eigenpairs(&mat, &mut budget).ok()?;
        if pairs.len() != 3 {
            return None;
        }
        let mut lines = Vec::new();
        lines.push(format!("Upper triangular 3x3 matrix has characteristic polynomial (lambda - ({l1}))(lambda - ({l2}))(lambda - ({l3})) = 0"));
        let mut ans_parts = Vec::new();
        for p in &pairs {
            let v = p.basis.first()?;
            // Independent check: A * v == lambda * v
            for (r, vr) in v.iter().enumerate() {
                let mut av = ExactRat::zero();
                for (c, vc) in v.iter().enumerate() {
                    av = av.add(&mat.get(r, c).mul(vc, &mut budget).ok()?, &mut budget).ok()?;
                }
                if av != p.eigenvalue.mul(vr, &mut budget).ok()? {
                    return None;
                }
            }
            let v_str = format!("[{}, {}, {}]", v[0], v[1], v[2]);
            lines.push(format!("For lambda = {}: solve (A - lambda*I)v = 0 -> v = {v_str}", p.eigenvalue));
            ans_parts.push(format!("lambda={}: v={v_str}", p.eigenvalue));
        }
        let ans = ans_parts.join("; ");
        Some(build_sample(
            id,
            "math",
            "matrix_eig_matmul",
            tier.max(4),
            TraceStyle::DirectCoT,
            2,
            vec![String::from("linalg"), String::from("eigenvalues"), String::from("eigenvectors")],
            format!("Find all exact eigenvalues and eigenvectors of the 3x3 matrix A = {}.", fmt_matrix(&mat)),
            lines.join("\n"),
            ans,
            rng,
        ))
    } else if pick < 65 {
        let a11 = rng.range_i64(-10, 10);
        let a12 = rng.range_i64(-10, 10);
        let a21 = rng.range_i64(-10, 10);
        let a22 = rng.range_i64(-10, 10);
        let mut mat = ExactMatrix::zeros(2, 2);
        mat.set(0, 0, ExactRat::from_i64(a11));
        mat.set(0, 1, ExactRat::from_i64(a12));
        mat.set(1, 0, ExactRat::from_i64(a21));
        mat.set(1, 1, ExactRat::from_i64(a22));

        let mut arena = ExprArena::new();
        let cp = mat.characteristic_poly(&mut budget).ok()?;
        let lam = arena.intern_sym("lambda");
        let cp_id = cp.to_expr(&mut arena, lam, &mut budget).ok()?;
        let EquationSolution::Roots(eigs) = mat.eigenvalues(&mut arena, &mut budget).ok()? else {
            return None;
        };
        let ans = eigs
            .iter()
            .map(|&e| format_expr(&arena, e, FormatKind::Plain))
            .collect::<Vec<_>>()
            .join(", ");
        let tr = a11 + a22;
        let d = a11 * a22 - a12 * a21;
        let steps = format!(
            "tr(A) = {a11} + ({a22}) = {tr}, det(A) = ({a11})({a22}) - ({a12})({a21}) = {d}\n\
             Characteristic equation: {} = lambda^2 - ({tr})*lambda + ({d}) = 0\n\
             Solve quadratic for lambda -> {ans}",
            format_expr(&arena, cp_id, FormatKind::Plain)
        );
        Some(build_sample(
            id,
            "math",
            "matrix_eig_matmul",
            tier.max(3),
            TraceStyle::DirectCoT,
            0,
            vec![String::from("linalg"), String::from("eigenvalues")],
            format!("Compute all exact real eigenvalues of A = {}.", fmt_matrix(&mat)),
            steps,
            ans,
            rng,
        ))
    } else {
        let mut a = ExactMatrix::zeros(2, 2);
        let mut b = ExactMatrix::zeros(2, 2);
        for r in 0..2 {
            for c in 0..2 {
                a.set(r, c, ExactRat::from_i64(rng.range_i64(-10, 10)));
                b.set(r, c, ExactRat::from_i64(rng.range_i64(-10, 10)));
            }
        }
        let prod = a.matmul(&b, &mut budget).ok()?;
        let ans = fmt_matrix(&prod);
        let steps = format!(
            "Entry (1,1): ({})({}) + ({})({}) = {}\n\
             Entry (1,2): ({})({}) + ({})({}) = {}\n\
             Entry (2,1): ({})({}) + ({})({}) = {}\n\
             Entry (2,2): ({})({}) + ({})({}) = {}",
            a.get(0, 0), b.get(0, 0), a.get(0, 1), b.get(1, 0), prod.get(0, 0),
            a.get(0, 0), b.get(0, 1), a.get(0, 1), b.get(1, 1), prod.get(0, 1),
            a.get(1, 0), b.get(0, 0), a.get(1, 1), b.get(1, 0), prod.get(1, 0),
            a.get(1, 0), b.get(0, 1), a.get(1, 1), b.get(1, 1), prod.get(1, 1),
        );
        Some(build_sample(
            id,
            "math",
            "matrix_eig_matmul",
            tier.clamp(1, 3),
            TraceStyle::DirectCoT,
            1,
            vec![String::from("linalg"), String::from("matmul")],
            format!("Multiply the matrices A * B for A = {} and B = {}.", fmt_matrix(&a), fmt_matrix(&b)),
            steps,
            ans,
            rng,
        ))
    }
}

pub fn gen_nt_crt_xgcd_dioph(
    id: u64,
    tier: u8,
    trace_mode: TraceMode,
    rng: &mut SplitMix64,
) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    let tpl = (rng.next_u64() % 3) as u16;
    match tpl {
        0 => {
            // CRT with explicit modular substitution and k-congruence step
            let m1 = *rng.choose(&[5i64, 7, 9, 11, 13, 17, 19, 23, 29, 31, 37]);
            let m2 = *rng.choose(&[4i64, 6, 8, 10, 12, 14, 15, 16, 18, 21, 25]);
            let m1_int = ExactInt::from_i64(m1);
            let m2_int = ExactInt::from_i64(m2);
            let x_true = rng.range_i64(1, m1 * m2);
            let a1 = mod_euclid(&ExactInt::from_i64(x_true), &m1_int, &mut budget).ok()?;
            let a2 = mod_euclid(&ExactInt::from_i64(x_true), &m2_int, &mut budget).ok()?;
            let sol = solve_crt(
                &[
                    (a1.clone(), m1_int.clone()),
                    (a2.clone(), m2_int.clone()),
                ],
                &mut budget,
            )
            .ok()??;
            let rhs_raw = a2.sub(&a1, &mut budget).ok()?;
            let rhs_mod = mod_euclid(&rhs_raw, &m2_int, &mut budget).ok()?;
            let m1_mod = mod_euclid(&m1_int, &m2_int, &mut budget).ok()?;
            let k_sol = solve_linear_congruence(&m1_int, &rhs_mod, &m2_int, &mut budget).ok()??;
            let x_from_k = a1.add(&m1_int.mul(&k_sol.remainder, &mut budget).ok()?, &mut budget).ok()?;
            if mod_euclid(&x_from_k, &sol.modulus, &mut budget).ok()? != sol.remainder {
                return None;
            }
            let ans = format!("{} (mod {})", sol.remainder, sol.modulus);
            let use_tir = trace_mode == TraceMode::Tir && rng.chance(20);
            let (style, steps) = if use_tir {
                (
                    TraceStyle::Tir,
                    format!("<c>crt({a1}, {m1}, {a2}, {m2})</c><r>{} mod {}</r>", sol.remainder, sol.modulus),
                )
            } else {
                (
                    TraceStyle::DirectCoT,
                    format!(
                        "Write x = {a1} + {m1}*k\n\
                         Substitute into 2nd congruence: {a1} + {m1}*k ≡ {a2} (mod {m2}) => {m1_mod}*k ≡ {rhs_mod} (mod {m2})\n\
                         Solve for k: k ≡ {} (mod {})\n\
                         Back-substitute: x = {a1} + {m1}*{} = {} (mod {})\n\
                         Check: {} mod {m1} = {a1}, {} mod {m2} = {a2}",
                        k_sol.remainder,
                        k_sol.modulus,
                        k_sol.remainder,
                        sol.remainder,
                        sol.modulus,
                        sol.remainder,
                        sol.remainder
                    ),
                )
            };
            Some(build_sample(
                id,
                "math",
                "nt_crt_xgcd_dioph",
                tier.max(3),
                style,
                0,
                vec![String::from("number_theory"), String::from("crt")],
                format!("Solve the Chinese Remainder system: x ≡ {a1} (mod {m1}), x ≡ {a2} (mod {m2})."),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            // Linear Diophantine + Euclidean steps
            let a = rng.range_i64(5, 89);
            let b = rng.range_i64(6, 97);
            let xt = rng.range_i64(-15, 15);
            let yt = rng.range_i64(-15, 15);
            let c = a * xt + b * yt;
            let eg = extended_gcd(&ExactInt::from_i64(a), &ExactInt::from_i64(b), &mut budget).ok()?;
            let dio = solve_linear_diophantine(
                &ExactInt::from_i64(a),
                &ExactInt::from_i64(b),
                &ExactInt::from_i64(c),
                &mut budget,
            )
            .ok()??;
            let ans = format!("({}, {})", dio.x0, dio.y0);
            let steps = format!(
                "gcd({a}, {b}) = {}, Bezout coefficients ({}, {})\n\
                 Scale by c / gcd = {c} / {} -> ({}, {}) with homogeneous step ({}, {})\n\
                 Check: {a}*({}) + {b}*({}) = {c}",
                eg.g, eg.x, eg.y, eg.g, dio.x0, dio.y0, dio.step_x, dio.step_y, dio.x0, dio.y0
            );
            Some(build_sample(
                id,
                "math",
                "nt_crt_xgcd_dioph",
                tier.clamp(3, 5),
                TraceStyle::DirectCoT,
                1,
                vec![String::from("number_theory"), String::from("diophantine")],
                format!("Find a particular integer solution (x, y) to {a}*x + {b}*y = {c}."),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            // Prime factorization of composite 4-digit integer
            let p1 = *rng.choose(&[2i64, 3, 5, 7, 11]);
            let p2 = *rng.choose(&[3i64, 5, 7, 11, 13, 17, 19]);
            let p3 = *rng.choose(&[7i64, 11, 13, 17, 19, 23, 29, 31, 37, 41]);
            let n = p1 * p1 * p2 * p3;
            let fs = prime_factorize(&ExactInt::from_i64(n), &mut budget).ok()?;
            let ans = fs
                .iter()
                .map(|(p, e)| if *e == 1 { p.to_string() } else { format!("{p}^{e}") })
                .collect::<Vec<_>>()
                .join(" * ");
            let steps = format!(
                "Divide out smallest primes sequentially: {n} -> {} * {} * {} = {ans}",
                p1 * p1,
                p2,
                p3
            );
            Some(build_sample(
                id,
                "math",
                "nt_crt_xgcd_dioph",
                2,
                TraceStyle::DirectCoT,
                2,
                vec![String::from("number_theory"), String::from("prime_factorize")],
                format!("Find the prime factorization of {n}."),
                steps,
                ans,
                rng,
            ))
        }
    }
}

pub fn gen_combinatorics_prob(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 3 {
        0 => {
            let n = rng.range_i64(6, 40) as u32;
            let k = rng.range_i64(2, 9) as u32;
            if k >= n {
                return None;
            }
            let comb = combinations(n, k, &mut budget).ok()?;
            let perm = permutations(n, k, &mut budget).ok()?;
            let kfact = permutations(k, k, &mut budget).ok()?;
            let ans = comb.to_string();
            let steps = format!(
                "Ordered selections P({n}, {k}) = {n}!/({}-{})! = {perm}\n\
                 Divide by {k}! = {kfact}: C({n}, {k}) = {perm} / {kfact} = {ans}",
                n, k
            );
            Some(build_sample(
                id,
                "math",
                "combinatorics_prob",
                tier.min(3),
                TraceStyle::DirectCoT,
                0,
                vec![String::from("combinatorics"), String::from("combinations")],
                format!("How many distinct {k}-element subsets can be chosen from {n} items?"),
                steps,
                ans,
                rng,
            ))
        }
        1 => {
            let n = rng.range_i64(6, 25) as u32;
            let k = rng.range_i64(2, 6) as u32;
            if k >= n {
                return None;
            }
            let perm = permutations(n, k, &mut budget).ok()?;
            let ans = perm.to_string();
            let factors: Vec<String> = ((n - k + 1)..=n).rev().map(|x| x.to_string()).collect();
            let steps = format!(
                "Ordered arrangements without repetition: P({n}, {k}) = {n}! / ({n} - {k})!\n\
                 Multiply {} = {ans}",
                factors.join(" * ")
            );
            Some(build_sample(
                id,
                "math",
                "combinatorics_prob",
                tier.min(3),
                TraceStyle::DirectCoT,
                1,
                vec![String::from("combinatorics"), String::from("permutations")],
                format!("How many ordered {k}-tuples of distinct elements can be formed from {n} items?"),
                steps,
                ans,
                rng,
            ))
        }
        _ => {
            let n = rng.range_i64(4, 12) as u32;
            let k = rng.range_i64(1, i64::from(n - 1)) as u32;
            let p_den = rng.range_i64(3, 18);
            let p_num = rng.range_i64(1, p_den - 1);
            let p = ExactRat::new(ExactInt::from_i64(p_num), ExactInt::from_i64(p_den), &mut budget).ok()?;
            let p_str = p.to_string();
            let (pn_s, pd_s) = p_str.split_once('/').unwrap_or((&p_str, "1"));
            let pn = pn_s.parse::<i64>().ok()?;
            let pd = pd_s.parse::<i64>().ok()?;
            let prob = qedx_core::binomial_prob(n, k, &p, &mut budget).ok()?;
            let comb = combinations(n, k, &mut budget).ok()?;
            let ans = prob.to_string();
            let steps = format!(
                "Ways = C({n}, {k}) = {comb}\n\
                 P(X = {k}) = {comb} * ({pn}/{pd})^{k} * ({}/{pd})^{} = {ans}",
                pd - pn,
                n - k
            );
            Some(build_sample(
                id,
                "math",
                "combinatorics_prob",
                tier.clamp(2, 4),
                TraceStyle::DirectCoT,
                2,
                vec![String::from("probability"), String::from("binomial")],
                format!("In {n} independent Bernoulli trials with p = {pn}/{pd}, find the exact probability of {k} successes."),
                steps,
                ans,
                rng,
            ))
        }
    }
}

pub fn gen_formal_proof(id: u64, tier: u8, rng: &mut SplitMix64) -> Option<SyntheticSample> {
    let mut budget = Budget::default_native();
    match rng.next_u64() % 3 {
        0 => {
            const ATOMS: [&str; 10] = ["P", "Q", "R", "S", "T", "U", "A", "B", "C", "D"];
            let p = *rng.choose(&ATOMS);
            let mut q = *rng.choose(&ATOMS);
            if q == p {
                q = if p == "A" { "B" } else { "A" };
            }
            let mut r = *rng.choose(&ATOMS);
            while r == p || r == q {
                r = ATOMS[(rng.next_u64() as usize) % ATOMS.len()];
            }
            let schema = rng.next_u64() % 7;
            let (stmt, is_valid) = match schema {
                0 => (format!("{p} -> {q}, {q} -> {r} |- {p} -> {r}"), true),
                1 => (format!("{p}, {p} -> {q} |- {q}"), true),
                2 => (format!("{p} -> {q}, !{q} |- !{p}"), true),
                3 => (format!("{p} -> {q} |- !{q} -> !{p}"), true),
                4 => (format!("{p} -> {q}, {q} |- {p}"), false),
                5 => (format!("{p} -> {q}, !{p} |- !{q}"), false),
                _ => (format!("{p} -> {q} |- {q} -> {p}"), false),
            };
            let (prem_s, goal_s) = stmt.split_once("|-")?;
            let mut prems = Vec::new();
            for p_str in prem_s.split(',').map(str::trim).filter(|s| !s.is_empty()) {
                prems.push(parse_prop(p_str).ok()?);
            }
            let goal = parse_prop(goal_s.trim()).ok()?;
            match prove_prop(&prems, &goal, &mut budget).ok()? {
                PropProofResult::Valid { steps, .. } if is_valid => Some(build_sample(
                    id,
                    "math",
                    "formal_proofs",
                    tier.clamp(3, 5),
                    TraceStyle::ProofAndRefutation,
                    0,
                    vec![String::from("logic"), String::from("proof")],
                    format!("Determine via truth-table/semantic tableau whether {stmt} is valid."),
                    steps.join("\n"),
                    String::from("Valid"),
                    rng,
                )),
                PropProofResult::Refuted { counterexample, .. } if !is_valid => {
                    let assign = counterexample
                        .iter()
                        .map(|(k, v)| format!("{k}={v}"))
                        .collect::<Vec<_>>()
                        .join(", ");
                    Some(build_sample(
                        id,
                        "math",
                        "formal_proofs",
                        tier.clamp(3, 5),
                        TraceStyle::ProofAndRefutation,
                        1,
                        vec![String::from("logic"), String::from("counterexample")],
                        format!("Check validity of the propositional inference: {stmt}"),
                        format!("All premises evaluate true while goal is false at {assign}."),
                        format!("Invalid ({assign})"),
                        rng,
                    ))
                }
                _ => None,
            }
        }
        1 => {
            let a = rng.range_i64(-25, 25);
            let b = rng.range_i64(1, 75);
            let poly_s = fmt_quad(1, -2 * a, a * a + b, "x");
            let shifted = fmt_shift("x", a);
            let upoly = UniPoly::from_coeffs(vec![
                ExactRat::from_i64(a * a + b),
                ExactRat::from_i64(-2 * a),
                ExactRat::one(),
            ]);
            let proof = prove_poly_nonneg(&upoly, &mut budget).ok()?;
            let InequalityProof::Proved { .. } = proof else {
                return None;
            };
            let steps = format!(
                "Complete the square: {poly_s} = ({shifted})^2 + {b}\n\
                 Since ({shifted})^2 >= 0 for all real x and {b} > 0, we have p(x) >= {b} > 0 everywhere."
            );
            Some(build_sample(
                id,
                "math",
                "formal_proofs",
                tier.max(3),
                TraceStyle::ProofAndRefutation,
                2,
                vec![String::from("sos"), String::from("inequality")],
                format!("Prove that p(x) = {poly_s} >= 0 for all real x."),
                steps,
                format!("({shifted})^2 + {b} >= {b} > 0 (non-negative for all real x)"),
                rng,
            ))
        }
        _ => {
            let a = rng.range_i64(1, 20) * 2;
            let b = rng.range_i64(1, 25);
            let term = qedx_core::UniPoly::from_coeffs(vec![
                ExactRat::from_i64(b),
                ExactRat::from_i64(a),
            ]);
            let closed = qedx_core::UniPoly::from_coeffs(vec![
                ExactRat::zero(),
                ExactRat::from_i64(a / 2 + b),
                ExactRat::from_i64(a / 2),
            ]);
            let proof = prove_sum_induction(&term, &closed, &mut budget).ok()?;
            if !proof.valid {
                return None;
            }
            let steps = format!(
                "Base case (n=1): {}\n\
                 Inductive step (n -> n+1): {}",
                proof.base_case_note, proof.inductive_step_note
            );
            Some(build_sample(
                id,
                "math",
                "formal_proofs",
                tier.max(4),
                TraceStyle::ProofAndRefutation,
                3,
                vec![String::from("induction"), String::from("proof")],
                format!(
                    "Prove by induction that sum_(k=1)^n ({a}*k + {b}) = {}",
                    fmt_quad(a / 2, a / 2 + b, 0, "n")
                ),
                steps,
                String::from("Valid for all n >= 1"),
                rng,
            ))
        }
    }
}
