use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use crate::ast::{ExprArena, ExprId, ExprNode, SymId, UnaryOp};
use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::linalg::{ExactMatrix, LinearSolution, solve_linear_system};
use crate::num::{ExactInt, ExactRat};
use crate::num_theory::lcm;

/// Univariate polynomial `c_0 + c_1*x + ... + c_d*x^d` over `ExactRat`.
/// Invariant: no trailing zero coefficients (`zero` has `coeffs = []`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct UniPoly {
    pub coeffs: Vec<ExactRat>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Factorization {
    pub content: ExactRat,
    pub factors: Vec<(UniPoly, u32)>,
}

/// Single partial-fraction term `numer / denom^power` where `deg(numer) < deg(denom)` and `denom` is monic irreducible.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartialFractionTerm {
    pub numer: UniPoly,
    pub denom: UniPoly,
    pub power: u32,
}

impl UniPoly {
    pub const fn zero() -> Self {
        Self { coeffs: Vec::new() }
    }

    pub fn constant(c: ExactRat) -> Self {
        if c.is_zero() {
            Self::zero()
        } else {
            Self { coeffs: vec![c] }
        }
    }

    pub fn var_x() -> Self {
        Self {
            coeffs: vec![ExactRat::zero(), ExactRat::one()],
        }
    }

    pub fn from_coeffs(mut coeffs: Vec<ExactRat>) -> Self {
        while coeffs.last().is_some_and(ExactRat::is_zero) {
            coeffs.pop();
        }
        Self { coeffs }
    }

    #[inline]
    pub fn is_zero(&self) -> bool {
        self.coeffs.is_empty()
    }

    #[inline]
    pub fn degree(&self) -> usize {
        self.coeffs.len().saturating_sub(1)
    }

    pub fn leading_coeff(&self) -> ExactRat {
        self.coeffs.last().cloned().unwrap_or_else(ExactRat::zero)
    }

    pub fn monic(&self, budget: &mut Budget) -> QedxResult<Self> {
        if self.is_zero() {
            return Ok(Self::zero());
        }
        let inv = self.leading_coeff().inv(budget)?;
        self.scale(&inv, budget)
    }

    /// Extract a univariate rational polynomial in `var` (up to degree 32) from an `ExprArena`.
    pub fn from_expr(
        arena: &ExprArena,
        expr: ExprId,
        var: SymId,
        budget: &mut Budget,
    ) -> QedxResult<Option<Self>> {
        budget.consume(1)?;
        match arena.node(expr) {
            ExprNode::Rat(r) => Ok(Some(Self::constant(r.clone()))),
            ExprNode::Var(s) => {
                if *s == var {
                    Ok(Some(Self::var_x()))
                } else {
                    Ok(None)
                }
            }
            ExprNode::Const(_) | ExprNode::Rel(_, _, _) => Ok(None),
            ExprNode::Unary(UnaryOp::Neg, x) => {
                let Some(p) = Self::from_expr(arena, *x, var, budget)? else {
                    return Ok(None);
                };
                Ok(Some(p.neg(budget)?))
            }
            ExprNode::Unary(_, _) => Ok(None),
            ExprNode::Add(terms) => {
                let mut acc = Self::zero();
                for &t in terms {
                    let Some(p) = Self::from_expr(arena, t, var, budget)? else {
                        return Ok(None);
                    };
                    acc = acc.add(&p, budget)?;
                }
                Ok(Some(acc))
            }
            ExprNode::Mul(factors) => {
                let mut acc = Self::constant(ExactRat::one());
                for &f in factors {
                    let Some(p) = Self::from_expr(arena, f, var, budget)? else {
                        return Ok(None);
                    };
                    if acc.degree() + p.degree() > 32 {
                        return Ok(None);
                    }
                    acc = acc.mul(&p, budget)?;
                }
                Ok(Some(acc))
            }
            ExprNode::Pow(b, e) => {
                let ExprNode::Rat(er) = arena.node(*e) else {
                    return Ok(None);
                };
                if !er.is_int() {
                    return Ok(None);
                }
                let Some(ei) = er.num().to_i32() else {
                    return Ok(None);
                };
                let Some(bp) = Self::from_expr(arena, *b, var, budget)? else {
                    return Ok(None);
                };
                if bp.is_zero() || bp.degree() == 0 {
                    let c = bp.coeffs.first().cloned().unwrap_or_else(ExactRat::zero);
                    return Ok(Some(Self::constant(c.pow_i32(ei, budget)?)));
                }
                if !(0..=32).contains(&ei) || bp.degree() * (ei as usize) > 32 {
                    return Ok(None);
                }
                Ok(Some(bp.pow_u32(ei as u32, budget)?))
            }
        }
    }

    pub fn to_expr(
        &self,
        arena: &mut ExprArena,
        var: SymId,
        budget: &mut Budget,
    ) -> QedxResult<ExprId> {
        if self.is_zero() {
            return arena.int(0, budget);
        }
        let x = arena.sym_var(var, budget)?;
        let mut terms = Vec::new();
        for (deg, c) in self.coeffs.iter().enumerate().rev() {
            if c.is_zero() {
                continue;
            }
            if deg == 0 {
                terms.push(arena.rat(c.clone(), budget)?);
            } else {
                let x_pow = if deg == 1 {
                    x
                } else {
                    let exp = arena.int(deg as i64, budget)?;
                    arena.pow(x, exp, budget)?
                };
                if c.is_one() {
                    terms.push(x_pow);
                } else {
                    let ce = arena.rat(c.clone(), budget)?;
                    terms.push(arena.mul(vec![ce, x_pow], budget)?);
                }
            }
        }
        arena.add(terms, budget)
    }

    pub fn format_plain(&self, var_name: &str) -> String {
        if self.is_zero() {
            return String::from("0");
        }
        let mut out = String::new();
        let mut first = true;
        for (deg, c) in self.coeffs.iter().enumerate().rev() {
            if c.is_zero() {
                continue;
            }
            let neg = c.is_neg();
            let abs_c = if neg {
                let mut tmp = Budget::default_native();
                c.abs(&mut tmp).unwrap_or_else(|_| c.clone())
            } else {
                c.clone()
            };
            if first {
                if neg {
                    out.push('-');
                }
            } else if neg {
                out.push_str(" - ");
            } else {
                out.push_str(" + ");
            }
            first = false;
            match deg {
                0 => out.push_str(&format!("{abs_c}")),
                1 => {
                    if abs_c.is_one() {
                        out.push_str(var_name);
                    } else {
                        out.push_str(&format!("{abs_c}*{var_name}"));
                    }
                }
                _ => {
                    if abs_c.is_one() {
                        out.push_str(&format!("{var_name}^{deg}"));
                    } else {
                        out.push_str(&format!("{abs_c}*{var_name}^{deg}"));
                    }
                }
            }
        }
        out
    }

    pub fn neg(&self, budget: &mut Budget) -> QedxResult<Self> {
        let mut out = Vec::with_capacity(self.coeffs.len());
        for c in &self.coeffs {
            out.push(c.neg(budget)?);
        }
        Ok(Self::from_coeffs(out))
    }

    pub fn scale(&self, factor: &ExactRat, budget: &mut Budget) -> QedxResult<Self> {
        if factor.is_zero() || self.is_zero() {
            budget.consume(1)?;
            return Ok(Self::zero());
        }
        let mut out = Vec::with_capacity(self.coeffs.len());
        for c in &self.coeffs {
            out.push(c.mul(factor, budget)?);
        }
        Ok(Self::from_coeffs(out))
    }

    pub fn add(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        let len = self.coeffs.len().max(rhs.coeffs.len());
        let mut out = Vec::with_capacity(len);
        for i in 0..len {
            let a = self.coeffs.get(i).cloned().unwrap_or_else(ExactRat::zero);
            let b = rhs.coeffs.get(i).cloned().unwrap_or_else(ExactRat::zero);
            out.push(a.add(&b, budget)?);
        }
        Ok(Self::from_coeffs(out))
    }

    pub fn sub(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        let nr = rhs.neg(budget)?;
        self.add(&nr, budget)
    }

    pub fn mul(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        if self.is_zero() || rhs.is_zero() {
            budget.consume(1)?;
            return Ok(Self::zero());
        }
        let mut out = vec![ExactRat::zero(); self.coeffs.len() + rhs.coeffs.len() - 1];
        for (i, ai) in self.coeffs.iter().enumerate() {
            if ai.is_zero() {
                continue;
            }
            for (j, bj) in rhs.coeffs.iter().enumerate() {
                if bj.is_zero() {
                    continue;
                }
                let prod = ai.mul(bj, budget)?;
                out[i + j] = out[i + j].add(&prod, budget)?;
            }
        }
        Ok(Self::from_coeffs(out))
    }

    pub fn pow_u32(&self, mut exp: u32, budget: &mut Budget) -> QedxResult<Self> {
        let mut base = self.clone();
        let mut res = Self::constant(ExactRat::one());
        while exp > 0 {
            if exp & 1 == 1 {
                res = res.mul(&base, budget)?;
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base, budget)?;
            }
        }
        Ok(res)
    }

    pub fn eval(&self, x: &ExactRat, budget: &mut Budget) -> QedxResult<ExactRat> {
        let mut acc = ExactRat::zero();
        for c in self.coeffs.iter().rev() {
            acc = acc.mul(x, budget)?.add(c, budget)?;
        }
        Ok(acc)
    }

    pub fn derivative(&self, budget: &mut Budget) -> QedxResult<Self> {
        if self.coeffs.len() <= 1 {
            budget.consume(1)?;
            return Ok(Self::zero());
        }
        let mut out = Vec::with_capacity(self.coeffs.len() - 1);
        for (i, c) in self.coeffs.iter().enumerate().skip(1) {
            out.push(c.mul(&ExactRat::from_i64(i as i64), budget)?);
        }
        Ok(Self::from_coeffs(out))
    }

    /// Compute `P(x + 1)` exactly via Horner composition.
    pub fn shift_plus_one(&self, budget: &mut Budget) -> QedxResult<Self> {
        let x_plus_1 = Self::from_coeffs(vec![ExactRat::one(), ExactRat::one()]);
        let mut acc = Self::zero();
        for c in self.coeffs.iter().rev() {
            acc = acc.mul(&x_plus_1, budget)?.add(&Self::constant(c.clone()), budget)?;
        }
        Ok(acc)
    }

    /// Exact Euclidean division returning `(quotient, remainder)` with `self == q * divisor + r`
    /// and `r.is_zero() || r.degree() < divisor.degree()`.
    pub fn div_rem(&self, divisor: &Self, budget: &mut Budget) -> QedxResult<(Self, Self)> {
        if divisor.is_zero() {
            return Err(QedxError::DivisionByZero);
        }
        if self.is_zero() || self.degree() < divisor.degree() {
            budget.consume(1)?;
            return Ok((Self::zero(), self.clone()));
        }

        let d_deg = divisor.degree();
        let d_lead = divisor.leading_coeff();
        let mut rem = self.coeffs.clone();
        let mut q = vec![ExactRat::zero(); self.degree() - d_deg + 1];

        for k in (d_deg..rem.len()).rev() {
            budget.consume(1)?;
            let c = rem[k].clone();
            if c.is_zero() {
                continue;
            }
            let factor = c.div(&d_lead, budget)?;
            let shift = k - d_deg;
            q[shift] = q[shift].add(&factor, budget)?;
            for (j, dj) in divisor.coeffs.iter().enumerate() {
                if !dj.is_zero() {
                    let sub_val = factor.mul(dj, budget)?;
                    rem[shift + j] = rem[shift + j].sub(&sub_val, budget)?;
                }
            }
        }

        Ok((Self::from_coeffs(q), Self::from_coeffs(rem)))
    }

    /// Monic Euclidean polynomial GCD.
    pub fn gcd(&self, other: &Self, budget: &mut Budget) -> QedxResult<Self> {
        if self.is_zero() {
            return other.monic(budget);
        }
        if other.is_zero() {
            return self.monic(budget);
        }
        let mut a = self.monic(budget)?;
        let mut b = other.monic(budget)?;
        while !b.is_zero() {
            budget.consume(1)?;
            let (_, r) = a.div_rem(&b, budget)?;
            a = b;
            b = r.monic(budget)?;
        }
        Ok(a)
    }

    /// Factor `self` over `Q[x]` using square-free decomposition, Rational Root Theorem,
    /// and biquadratic/difference-of-squares splitting, verifying the product identity.
    pub fn factor_over_q(&self, budget: &mut Budget) -> QedxResult<Factorization> {
        if self.is_zero() {
            return Ok(Factorization {
                content: ExactRat::zero(),
                factors: Vec::new(),
            });
        }
        if self.degree() == 0 {
            return Ok(Factorization {
                content: self.coeffs[0].clone(),
                factors: Vec::new(),
            });
        }

        let content = self.leading_coeff();
        let monic = self.monic(budget)?;
        let sqf = square_free_decompose(&monic, budget)?;

        let mut raw_factors: Vec<(UniPoly, u32)> = Vec::new();
        for (sqf_poly, mult) in sqf {
            let mut cur = sqf_poly;
            while cur.degree() >= 1 {
                if let Some(root) = find_one_rational_root(&cur, budget)? {
                    let lin = Self::from_coeffs(vec![root.neg(budget)?, ExactRat::one()]);
                    let (q, rem) = cur.div_rem(&lin, budget)?;
                    if !rem.is_zero() {
                        return Err(QedxError::DomainError("linear deflation remainder non-zero"));
                    }
                    push_factor(&mut raw_factors, lin, mult);
                    cur = q.monic(budget)?;
                } else {
                    break;
                }
            }
            if cur.degree() >= 1 {
                // Split biquadratic x^4 + b*x^2 + c or general quartic over Q
                if cur.degree() == 4
                    && cur.coeffs[1].is_zero()
                    && cur.coeffs[3].is_zero()
                    && let Some((f1, f2)) =
                        split_biquadratic(&cur.coeffs[2], &cur.coeffs[0], budget)?
                {
                    push_factor(&mut raw_factors, f1, mult);
                    push_factor(&mut raw_factors, f2, mult);
                    continue;
                }
                if cur.degree() == 4
                    && let Some((f1, f2)) = split_quartic_over_q(&cur, budget)?
                {
                    push_factor(&mut raw_factors, f1, mult);
                    push_factor(&mut raw_factors, f2, mult);
                    continue;
                }
                push_factor(&mut raw_factors, cur, mult);
            }
        }

        // Sort factors by (degree, coeffs) for deterministic output
        raw_factors.sort_by(|(a, _), (b, _)| {
            a.degree().cmp(&b.degree()).then_with(|| a.coeffs.cmp(&b.coeffs))
        });

        // Independent product verification
        let mut check = Self::constant(content.clone());
        for (f, m) in &raw_factors {
            check = check.mul(&f.pow_u32(*m, budget)?, budget)?;
        }
        if check != *self {
            return Err(QedxError::ProofVerificationFailed {
                step_id: 0,
                reason: "polynomial factorization product check failed",
            });
        }

        Ok(Factorization {
            content,
            factors: raw_factors,
        })
    }
}

impl Factorization {
    pub fn format_plain(&self, var_name: &str) -> String {
        if self.factors.is_empty() {
            return format!("{}", self.content);
        }
        let mut parts = Vec::new();
        if !self.content.is_one() {
            if self.content == ExactRat::from_i32(-1) {
                parts.push(String::from("-1"));
            } else {
                parts.push(format!("{}", self.content));
            }
        }
        for (f, mult) in &self.factors {
            let s = f.format_plain(var_name);
            if *mult == 1 {
                parts.push(format!("({s})"));
            } else {
                parts.push(format!("({s})^{mult}"));
            }
        }
        parts.join("*")
    }
}

/// Exact rational partial-fraction decomposition of `numer(x) / denom(x)` over Q.
/// Returns `(quotient, terms)` such that `numer / denom = quotient + sum(t.numer / t.denom^t.power)`.
pub fn partial_fractions(
    numer: &UniPoly,
    denom: &UniPoly,
    budget: &mut Budget,
) -> QedxResult<(UniPoly, Vec<PartialFractionTerm>)> {
    if denom.is_zero() {
        return Err(QedxError::DivisionByZero);
    }
    let (quot, rem) = numer.div_rem(denom, budget)?;
    if rem.is_zero() || denom.degree() == 0 {
        if rem.is_zero() {
            return Ok((quot, Vec::new()));
        }
        let inv = denom.leading_coeff().inv(budget)?;
        let scaled = rem.scale(&inv, budget)?;
        let extra = quot.add(&scaled, budget)?;
        return Ok((extra, Vec::new()));
    }

    let fact = denom.factor_over_q(budget)?;
    let n_deg = denom.degree();
    if n_deg > 16 {
        return Err(QedxError::DomainError(
            "partial fraction degree exceeds bound (16)",
        ));
    }

    let mut basis_polys: Vec<UniPoly> = Vec::with_capacity(n_deg);
    for (f_irred, mult) in &fact.factors {
        let d_f = f_irred.degree();
        let mut f_pow = UniPoly::constant(ExactRat::one());
        for _pow_k in 1..=*mult {
            f_pow = f_pow.mul(f_irred, budget)?;
            let (cofactor, _) = denom.div_rem(&f_pow, budget)?;
            for j in 0..d_f {
                let mut shifted_coeffs = vec![ExactRat::zero(); j];
                shifted_coeffs.extend_from_slice(&cofactor.coeffs);
                basis_polys.push(UniPoly::from_coeffs(shifted_coeffs));
            }
        }
    }

    if basis_polys.len() != n_deg {
        return Ok((
            quot,
            vec![PartialFractionTerm {
                numer: rem,
                denom: denom.clone(),
                power: 1,
            }],
        ));
    }

    let mut mat = ExactMatrix::zeros(n_deg, n_deg);
    for (col_idx, bp) in basis_polys.iter().enumerate() {
        for row_idx in 0..n_deg {
            let val = bp.coeffs.get(row_idx).cloned().unwrap_or_else(ExactRat::zero);
            mat.set(row_idx, col_idx, val);
        }
    }
    let rhs: Vec<ExactRat> = (0..n_deg)
        .map(|row| rem.coeffs.get(row).cloned().unwrap_or_else(ExactRat::zero))
        .collect();

    let coeffs = match solve_linear_system(&mat, &rhs, budget)? {
        LinearSolution::Unique(sol) => sol,
        _ => {
            return Err(QedxError::DomainError(
                "partial fraction system failed uniqueness check",
            ));
        }
    };

    let mut out_terms = Vec::new();
    let mut cursor = 0usize;
    for (f_irred, mult) in &fact.factors {
        let d_f = f_irred.degree();
        for pow_k in 1..=*mult {
            let slice = &coeffs[cursor..cursor + d_f];
            cursor += d_f;
            let num_poly = UniPoly::from_coeffs(slice.to_vec());
            if !num_poly.is_zero() {
                out_terms.push(PartialFractionTerm {
                    numer: num_poly,
                    denom: f_irred.clone(),
                    power: pow_k,
                });
            }
        }
    }
    Ok((quot, out_terms))
}

fn push_factor(out: &mut Vec<(UniPoly, u32)>, poly: UniPoly, mult: u32) {
    if let Some(entry) = out.iter_mut().find(|(p, _)| *p == poly) {
        entry.1 += mult;
    } else {
        out.push((poly, mult));
    }
}

fn square_free_decompose(poly: &UniPoly, budget: &mut Budget) -> QedxResult<Vec<(UniPoly, u32)>> {
    let mut out = Vec::new();
    let f = poly.monic(budget)?;
    let df = f.derivative(budget)?;
    let mut g = f.gcd(&df, budget)?;
    let (mut w, _) = f.div_rem(&g, budget)?;
    let mut i = 1u32;

    while w.degree() > 0 {
        let y = w.gcd(&g, budget)?;
        let (z, _) = w.div_rem(&y, budget)?;
        if z.degree() > 0 {
            out.push((z.monic(budget)?, i));
        }
        w = y;
        let (next_g, _) = g.div_rem(&w, budget)?;
        g = next_g;
        i += 1;
    }
    Ok(out)
}

fn split_biquadratic(
    b: &ExactRat,
    c: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<Option<(UniPoly, UniPoly)>> {
    // u^2 + b*u + c = 0 -> disc = b^2 - 4c
    let disc = b.mul(b, budget)?.sub(&ExactRat::from_i32(4).mul(c, budget)?, budget)?;
    if disc.is_neg() {
        return Ok(None);
    }
    let p = disc.num();
    let q = disc.den();
    let sp = p.isqrt(budget)?;
    let sq = q.isqrt(budget)?;
    if sp.mul(&sp, budget)? != p || sq.mul(&sq, budget)? != q {
        return Ok(None);
    }
    let s = ExactRat::new(sp, sq, budget)?;
    let two = ExactRat::from_i32(2);
    let u1 = b.neg(budget)?.sub(&s, budget)?.div(&two, budget)?;
    let u2 = b.neg(budget)?.add(&s, budget)?.div(&two, budget)?;
    let f1 = UniPoly::from_coeffs(vec![u1.neg(budget)?, ExactRat::zero(), ExactRat::one()]);
    let f2 = UniPoly::from_coeffs(vec![u2.neg(budget)?, ExactRat::zero(), ExactRat::one()]);
    Ok(Some((f1, f2)))
}

fn find_one_rational_root(poly: &UniPoly, budget: &mut Budget) -> QedxResult<Option<ExactRat>> {
    if poly.degree() == 0 {
        return Ok(None);
    }
    if poly.coeffs[0].is_zero() {
        return Ok(Some(ExactRat::zero()));
    }

    let mut denom_lcm = ExactInt::one();
    for c in &poly.coeffs {
        denom_lcm = lcm(&denom_lcm, &c.den(), budget)?;
    }

    let mut int_coeffs = Vec::with_capacity(poly.coeffs.len());
    for c in &poly.coeffs {
        let (scale, _) = denom_lcm.div_rem(&c.den(), budget)?;
        int_coeffs.push(c.num().mul(&scale, budget)?);
    }

    let p_divs = small_divisors(&int_coeffs[0].abs(budget)?, budget)?;
    let q_divs = small_divisors(&int_coeffs.last().expect("deg >= 1").abs(budget)?, budget)?;

    for p_pos in &p_divs {
        for q_pos in &q_divs {
            if !p_pos.gcd(q_pos, budget)?.is_one() {
                continue;
            }
            for neg in [false, true] {
                let p = if neg { p_pos.neg(budget)? } else { p_pos.clone() };
                let cand = ExactRat::new(p, q_pos.clone(), budget)?;
                if poly.eval(&cand, budget)?.is_zero() {
                    return Ok(Some(cand));
                }
            }
        }
    }
    Ok(None)
}

fn small_divisors(n: &ExactInt, budget: &mut Budget) -> QedxResult<Vec<ExactInt>> {
    let Some(nu) = n.to_i64().and_then(|v| u64::try_from(v).ok()) else {
        return Err(QedxError::BitLimitExceeded);
    };
    if nu == 0 {
        return Ok(vec![ExactInt::one()]);
    }
    let mut small = Vec::new();
    let mut large = Vec::new();
    let mut d = 1u64;
    while d * d <= nu {
        budget.consume(1)?;
        if nu.is_multiple_of(d) {
            small.push(ExactInt::from_u64(d));
            let other = nu / d;
            if other != d {
                large.push(ExactInt::from_u64(other));
            }
        }
        d += 1;
    }
    small.extend(large.into_iter().rev());
    Ok(small)
}

fn split_quartic_over_q(
    poly: &UniPoly,
    budget: &mut Budget,
) -> QedxResult<Option<(UniPoly, UniPoly)>> {
    if poly.degree() != 4 {
        return Ok(None);
    }
    let mut denom_lcm = ExactInt::one();
    for c in &poly.coeffs {
        denom_lcm = lcm(&denom_lcm, &c.den(), budget)?;
    }
    let mut ic = [0i128; 5];
    for (idx, slot) in ic.iter_mut().enumerate() {
        let c = &poly.coeffs[idx];
        let (scale, _) = denom_lcm.div_rem(&c.den(), budget)?;
        let val = c.num().mul(&scale, budget)?;
        let Some(vi) = val.to_i64() else {
            return Ok(None);
        };
        *slot = i128::from(vi);
    }
    let [a0, a1, a2, a3, a4] = ic;
    if a4 <= 0 || a0 == 0 {
        return Ok(None);
    }

    let pos_p_divs = small_divisors(&ExactInt::from_i64(a4 as i64), budget)?;
    let pos_c_divs = small_divisors(&ExactInt::from_i64((a0.abs()) as i64), budget)?;

    for p1_e in &pos_p_divs {
        let p1 = i128::from(p1_e.to_i64().unwrap_or(0));
        if p1 <= 0 || a4 % p1 != 0 {
            continue;
        }
        let p2 = a4 / p1;
        if p1 > p2 {
            continue;
        }
        for c1_pos_e in &pos_c_divs {
            let c1_pos = i128::from(c1_pos_e.to_i64().unwrap_or(0));
            if c1_pos == 0 || a0 % c1_pos != 0 {
                continue;
            }
            for sgn in [-1i128, 1i128] {
                let c1 = sgn * c1_pos;
                let c2 = a0 / c1;
                let det = p2 * c1 - p1 * c2;
                let mut candidates: Vec<(i128, i128)> = Vec::new();
                if det != 0 {
                    let n1 = a3 * c1 - a1 * p1;
                    let n2 = p2 * a1 - a3 * c2;
                    if n1 % det == 0 && n2 % det == 0 {
                        candidates.push((n1 / det, n2 / det));
                    }
                } else if a1 * p1 == a3 * c1 {
                    // Rank-1 degenerate: p2*b1^2 - a3*b1 + p1*(a2 - p1*c2 - p2*c1) = 0
                    let rhs_const = p1 * (a2 - p1 * c2 - p2 * c1);
                    let disc = a3 * a3 - 4 * p2 * rhs_const;
                    if disc >= 0
                        && let Ok(disc_i64) = i64::try_from(disc)
                        && let Ok(s_big) = ExactInt::from_i64(disc_i64).isqrt(budget)
                        && let Some(si) = s_big.to_i64().map(i128::from)
                        && si * si == disc
                    {
                        for root_s in [-si, si] {
                            let num = a3 + root_s;
                            let den = 2 * p2;
                            if den != 0 && num % den == 0 {
                                let b1 = num / den;
                                let rem_b2 = a3 - p2 * b1;
                                if rem_b2 % p1 == 0 {
                                    candidates.push((b1, rem_b2 / p1));
                                }
                            }
                        }
                    }
                }

                for (b1, b2) in candidates {
                    if p1 * c2 + p2 * c1 + b1 * b2 == a2
                        && p2 * b1 + p1 * b2 == a3
                        && c2 * b1 + c1 * b2 == a1
                    {
                        let f1 = UniPoly::from_coeffs(vec![
                            ExactRat::new(ExactInt::from_i64(c1 as i64), ExactInt::from_i64(p1 as i64), budget)?,
                            ExactRat::new(ExactInt::from_i64(b1 as i64), ExactInt::from_i64(p1 as i64), budget)?,
                            ExactRat::one(),
                        ]);
                        let f2 = UniPoly::from_coeffs(vec![
                            ExactRat::new(ExactInt::from_i64(c2 as i64), ExactInt::from_i64(p2 as i64), budget)?,
                            ExactRat::new(ExactInt::from_i64(b2 as i64), ExactInt::from_i64(p2 as i64), budget)?,
                            ExactRat::one(),
                        ]);
                        let prod = f1.mul(&f2, budget)?;
                        if prod == poly.monic(budget)? {
                            return Ok(Some((f1, f2)));
                        }
                    }
                }
            }
        }
    }
    Ok(None)
}
