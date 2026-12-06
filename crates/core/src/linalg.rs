use alloc::vec;
use alloc::vec::Vec;

use crate::ast::ExprArena;
use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::num::{ExactInt, ExactRat};
use crate::num_theory::lcm;
use crate::poly::UniPoly;
use crate::solve::{EquationSolution, QuadMethod, solve_equation};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RowOp {
    Swap { r1: usize, r2: usize },
    Scale { row: usize, factor: ExactRat },
    AddScaled { dst: usize, src: usize, factor: ExactRat },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExactMatrix {
    pub rows: usize,
    pub cols: usize,
    pub data: Vec<ExactRat>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RrefResult {
    pub matrix: ExactMatrix,
    pub pivots: Vec<usize>,
    pub ops: Vec<RowOp>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum LinearSolution {
    Unique(Vec<ExactRat>),
    Infinite {
        particular: Vec<ExactRat>,
        basis: Vec<Vec<ExactRat>>,
    },
    NoSolution,
}

impl ExactMatrix {
    pub fn new(rows: usize, cols: usize, data: Vec<ExactRat>) -> QedxResult<Self> {
        if rows.checked_mul(cols) != Some(data.len()) {
            return Err(QedxError::InvalidExpression("matrix dimensions mismatch data length"));
        }
        Ok(Self { rows, cols, data })
    }

    pub fn zeros(rows: usize, cols: usize) -> Self {
        Self {
            rows,
            cols,
            data: vec![ExactRat::zero(); rows * cols],
        }
    }

    pub fn identity(n: usize) -> Self {
        let mut m = Self::zeros(n, n);
        for i in 0..n {
            m.set(i, i, ExactRat::one());
        }
        m
    }

    #[inline]
    pub fn get(&self, r: usize, c: usize) -> &ExactRat {
        &self.data[r * self.cols + c]
    }

    #[inline]
    pub fn set(&mut self, r: usize, c: usize, val: ExactRat) {
        self.data[r * self.cols + c] = val;
    }

    /// Return the matrix transpose `self^T`.
    pub fn transpose(&self) -> Self {
        let mut out = Self::zeros(self.cols, self.rows);
        for r in 0..self.rows {
            for c in 0..self.cols {
                out.set(c, r, self.get(r, c).clone());
            }
        }
        out
    }

    /// Exact rational matrix product `self * rhs`.
    pub fn matmul(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        if self.cols != rhs.rows {
            return Err(QedxError::InvalidExpression(
                "matrix dimensions incompatible for multiplication",
            ));
        }
        let mut out = Self::zeros(self.rows, rhs.cols);
        for r in 0..self.rows {
            for c in 0..rhs.cols {
                let mut acc = ExactRat::zero();
                for k in 0..self.cols {
                    let prod = self.get(r, k).mul(rhs.get(k, c), budget)?;
                    acc = acc.add(&prod, budget)?;
                }
                out.set(r, c, acc);
            }
        }
        Ok(out)
    }

    /// Exact rational Gauss-Jordan Reduced Row Echelon Form (RREF) recording all row operations.
    pub fn rref(&self, budget: &mut Budget) -> QedxResult<RrefResult> {
        let mut m = self.clone();
        let mut pivots = Vec::new();
        let mut ops = Vec::new();

        let mut pivot_row = 0usize;
        for col in 0..m.cols {
            if pivot_row >= m.rows {
                break;
            }
            let Some(found_row) = (pivot_row..m.rows).find(|&r| !m.get(r, col).is_zero()) else {
                continue;
            };

            if found_row != pivot_row {
                m.swap_rows(pivot_row, found_row, budget)?;
                ops.push(RowOp::Swap {
                    r1: pivot_row,
                    r2: found_row,
                });
            }

            let pivot_val = m.get(pivot_row, col).clone();
            if !pivot_val.is_one() {
                let scale = pivot_val.inv(budget)?;
                m.scale_row(pivot_row, &scale, budget)?;
                ops.push(RowOp::Scale {
                    row: pivot_row,
                    factor: scale,
                });
            }

            for r in 0..m.rows {
                if r == pivot_row {
                    continue;
                }
                let entry = m.get(r, col).clone();
                if !entry.is_zero() {
                    let factor = entry.neg(budget)?;
                    m.add_scaled_row(r, pivot_row, &factor, budget)?;
                    ops.push(RowOp::AddScaled {
                        dst: r,
                        src: pivot_row,
                        factor,
                    });
                }
            }

            pivots.push(col);
            pivot_row += 1;
        }

        Ok(RrefResult {
            matrix: m,
            pivots,
            ops,
        })
    }

    /// Exact rational basis of the nullspace `ker(self)`.
    pub fn nullspace(&self, budget: &mut Budget) -> QedxResult<Vec<Vec<ExactRat>>> {
        let rref = self.rref(budget)?;
        let mut basis = Vec::new();

        for free_col in 0..self.cols {
            if rref.pivots.contains(&free_col) {
                continue;
            }
            let mut vec = vec![ExactRat::zero(); self.cols];
            vec[free_col] = ExactRat::one();
            for (row_idx, &piv_col) in rref.pivots.iter().enumerate() {
                let val = rref.matrix.get(row_idx, free_col);
                if !val.is_zero() {
                    vec[piv_col] = val.neg(budget)?;
                }
            }
            basis.push(vec);
        }

        Ok(basis)
    }

    /// Primitive integer nullspace basis vectors (denominators cleared via LCM,
    /// reduced by GCD, and oriented so the first non-zero entry is positive).
    pub fn nullspace_integer_basis(&self, budget: &mut Budget) -> QedxResult<Vec<Vec<ExactInt>>> {
        let rat_basis = self.nullspace(budget)?;
        let mut int_basis = Vec::with_capacity(rat_basis.len());

        for vec in rat_basis {
            let mut denom_lcm = ExactInt::one();
            for r in &vec {
                denom_lcm = lcm(&denom_lcm, &r.den(), budget)?;
            }

            let mut ints = Vec::with_capacity(vec.len());
            for r in &vec {
                let (scale, _) = denom_lcm.div_rem(&r.den(), budget)?;
                ints.push(r.num().mul(&scale, budget)?);
            }

            let mut common_g = ExactInt::zero();
            for v in &ints {
                if !v.is_zero() {
                    common_g = if common_g.is_zero() {
                        v.abs(budget)?
                    } else {
                        common_g.gcd(v, budget)?
                    };
                }
            }
            if !common_g.is_zero() && !common_g.is_one() {
                for v in &mut ints {
                    *v = v.div_rem(&common_g, budget)?.0;
                }
            }

            if let Some(first_nz) = ints.iter().find(|v| !v.is_zero())
                && first_nz.is_neg()
            {
                for v in &mut ints {
                    *v = v.neg(budget)?;
                }
            }

            int_basis.push(ints);
        }

        Ok(int_basis)
    }

    /// Exact determinant of a square matrix via Gaussian elimination.
    pub fn det(&self, budget: &mut Budget) -> QedxResult<ExactRat> {
        if self.rows != self.cols {
            return Err(QedxError::InvalidExpression("determinant requires square matrix"));
        }
        let n = self.rows;
        if n == 0 {
            budget.consume(1)?;
            return Ok(ExactRat::one());
        }

        let mut m = self.clone();
        let mut sign_neg = false;
        let mut det = ExactRat::one();

        for k in 0..n {
            let Some(piv) = (k..n).find(|&r| !m.get(r, k).is_zero()) else {
                budget.consume(1)?;
                return Ok(ExactRat::zero());
            };
            if piv != k {
                m.swap_rows(k, piv, budget)?;
                sign_neg = !sign_neg;
            }
            let piv_val = m.get(k, k).clone();
            det = det.mul(&piv_val, budget)?;

            for r in (k + 1)..n {
                let entry = m.get(r, k).clone();
                if !entry.is_zero() {
                    let ratio = entry.div(&piv_val, budget)?.neg(budget)?;
                    m.add_scaled_row(r, k, &ratio, budget)?;
                }
            }
        }

        if sign_neg {
            det = det.neg(budget)?;
        }
        Ok(det)
    }

    /// Exact inverse of a square matrix via Gauss-Jordan `[A | I] -> [I | A^-1]`, or `None` if singular.
    pub fn inverse(&self, budget: &mut Budget) -> QedxResult<Option<Self>> {
        if self.rows != self.cols {
            return Err(QedxError::InvalidExpression("inverse requires square matrix"));
        }
        let n = self.rows;
        let mut aug = Self::zeros(n, 2 * n);
        for r in 0..n {
            for c in 0..n {
                aug.set(r, c, self.get(r, c).clone());
            }
            aug.set(r, n + r, ExactRat::one());
        }

        let rref = aug.rref(budget)?;
        if rref.pivots.len() != n || rref.pivots.iter().enumerate().any(|(i, &p)| i != p) {
            return Ok(None);
        }

        let mut inv = Self::zeros(n, n);
        for r in 0..n {
            for c in 0..n {
                inv.set(r, c, rref.matrix.get(r, n + c).clone());
            }
        }
        Ok(Some(inv))
    }

    fn swap_rows(&mut self, r1: usize, r2: usize, budget: &mut Budget) -> QedxResult<()> {
        budget.consume(1 + self.cols as u32)?;
        for c in 0..self.cols {
            let a = r1 * self.cols + c;
            let b = r2 * self.cols + c;
            self.data.swap(a, b);
        }
        Ok(())
    }

    fn scale_row(&mut self, row: usize, factor: &ExactRat, budget: &mut Budget) -> QedxResult<()> {
        for c in 0..self.cols {
            let idx = row * self.cols + c;
            self.data[idx] = self.data[idx].mul(factor, budget)?;
        }
        Ok(())
    }

    fn add_scaled_row(
        &mut self,
        dst: usize,
        src: usize,
        factor: &ExactRat,
        budget: &mut Budget,
    ) -> QedxResult<()> {
        for c in 0..self.cols {
            let src_val = self.get(src, c).clone();
            if src_val.is_zero() {
                budget.consume(1)?;
                continue;
            }
            let delta = src_val.mul(factor, budget)?;
            let idx = dst * self.cols + c;
            self.data[idx] = self.data[idx].add(&delta, budget)?;
        }
        Ok(())
    }

    /// Monic characteristic polynomial `det(λI - self)` for 1x1, 2x2, and 3x3 square matrices.
    pub fn characteristic_poly(&self, budget: &mut Budget) -> QedxResult<UniPoly> {
        if self.rows != self.cols {
            return Err(QedxError::InvalidExpression(
                "characteristic polynomial requires square matrix",
            ));
        }
        match self.rows {
            1 => {
                let a = self.get(0, 0).neg(budget)?;
                Ok(UniPoly::from_coeffs(vec![a, ExactRat::one()]))
            }
            2 => {
                let tr = self.get(0, 0).add(self.get(1, 1), budget)?;
                let d = self.det(budget)?;
                Ok(UniPoly::from_coeffs(vec![
                    d,
                    tr.neg(budget)?,
                    ExactRat::one(),
                ]))
            }
            3 => {
                let tr = self
                    .get(0, 0)
                    .add(self.get(1, 1), budget)?
                    .add(self.get(2, 2), budget)?;
                let m01 = self
                    .get(0, 0)
                    .mul(self.get(1, 1), budget)?
                    .sub(&self.get(0, 1).mul(self.get(1, 0), budget)?, budget)?;
                let m02 = self
                    .get(0, 0)
                    .mul(self.get(2, 2), budget)?
                    .sub(&self.get(0, 2).mul(self.get(2, 0), budget)?, budget)?;
                let m12 = self
                    .get(1, 1)
                    .mul(self.get(2, 2), budget)?
                    .sub(&self.get(1, 2).mul(self.get(2, 1), budget)?, budget)?;
                let minors = m01.add(&m02, budget)?.add(&m12, budget)?;
                let d = self.det(budget)?;
                Ok(UniPoly::from_coeffs(vec![
                    d.neg(budget)?,
                    minors,
                    tr.neg(budget)?,
                    ExactRat::one(),
                ]))
            }
            _ => Err(QedxError::DomainError(
                "characteristic_poly supports 1x1, 2x2, and 3x3 matrices in v0.3",
            )),
        }
    }

    /// Real eigenvalues of a 1x1, 2x2, or 3x3 matrix.
    pub fn eigenvalues(
        &self,
        arena: &mut ExprArena,
        budget: &mut Budget,
    ) -> QedxResult<EquationSolution> {
        let char_p = self.characteristic_poly(budget)?;
        let lam = arena.intern_sym("lambda");
        let lhs = char_p.to_expr(arena, lam, budget)?;
        let zero = arena.int(0, budget)?;
        let res = solve_equation(arena, lhs, zero, lam, QuadMethod::QuadraticFormula, budget)?;
        Ok(res.solution)
    }
}

/// Solve exact linear system `A * x = b`.
pub fn solve_linear_system(
    a: &ExactMatrix,
    b: &[ExactRat],
    budget: &mut Budget,
) -> QedxResult<LinearSolution> {
    if a.rows != b.len() {
        return Err(QedxError::InvalidExpression(
            "right-hand vector length does not match matrix row count",
        ));
    }

    let mut aug = ExactMatrix::zeros(a.rows, a.cols + 1);
    for (r, rhs_val) in b.iter().enumerate() {
        for c in 0..a.cols {
            aug.set(r, c, a.get(r, c).clone());
        }
        aug.set(r, a.cols, rhs_val.clone());
    }

    let rref = aug.rref(budget)?;
    if rref.pivots.contains(&a.cols) {
        return Ok(LinearSolution::NoSolution);
    }

    let mut particular = vec![ExactRat::zero(); a.cols];
    for (row_idx, &piv_col) in rref.pivots.iter().enumerate() {
        particular[piv_col] = rref.matrix.get(row_idx, a.cols).clone();
    }

    if rref.pivots.len() == a.cols {
        return Ok(LinearSolution::Unique(particular));
    }

    let mut basis = Vec::new();
    for free_col in 0..a.cols {
        if rref.pivots.contains(&free_col) {
            continue;
        }
        let mut dir = vec![ExactRat::zero(); a.cols];
        dir[free_col] = ExactRat::one();
        for (row_idx, &piv_col) in rref.pivots.iter().enumerate() {
            let entry = rref.matrix.get(row_idx, free_col);
            if !entry.is_zero() {
                dir[piv_col] = entry.neg(budget)?;
            }
        }
        basis.push(dir);
    }

    Ok(LinearSolution::Infinite { particular, basis })
}
