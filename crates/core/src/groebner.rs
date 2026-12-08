use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;
use core::cmp::Ordering;

use crate::ast::{ExprArena, ExprId, ExprNode, SymId, UnaryOp};
use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::num::ExactRat;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MonomialOrder {
    Lex,
    GrLex,
}

fn cmp_monomial(a: &[u32], b: &[u32], order: MonomialOrder) -> Ordering {
    match order {
        MonomialOrder::Lex => a.cmp(b),
        MonomialOrder::GrLex => {
            let da: u64 = a.iter().map(|&e| u64::from(e)).sum();
            let db: u64 = b.iter().map(|&e| u64::from(e)).sum();
            da.cmp(&db).then_with(|| a.cmp(b))
        }
    }
}

fn monomial_divides(div: &[u32], target: &[u32]) -> Option<Vec<u32>> {
    let mut q = Vec::with_capacity(div.len());
    for (&d, &t) in div.iter().zip(target.iter()) {
        if d > t {
            return None;
        }
        q.push(t - d);
    }
    Some(q)
}

fn monomial_mul(a: &[u32], b: &[u32]) -> Vec<u32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x + y).collect()
}

fn monomial_lcm(a: &[u32], b: &[u32]) -> Vec<u32> {
    a.iter().zip(b.iter()).map(|(&x, &y)| x.max(y)).collect()
}

fn monomials_coprime(a: &[u32], b: &[u32]) -> bool {
    a.iter().zip(b.iter()).all(|(&x, &y)| x == 0 || y == 0)
}

/// Sparse multivariate polynomial over `ExactRat` ordered descending by `MonomialOrder`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MultiPoly {
    pub vars: Vec<String>,
    pub order: MonomialOrder,
    pub terms: Vec<(Vec<u32>, ExactRat)>,
}

impl MultiPoly {
    pub fn zero(vars: Vec<String>, order: MonomialOrder) -> Self {
        Self {
            vars,
            order,
            terms: Vec::new(),
        }
    }

    pub fn constant(c: ExactRat, vars: Vec<String>, order: MonomialOrder) -> Self {
        if c.is_zero() {
            Self::zero(vars, order)
        } else {
            let zero_m = vec![0u32; vars.len()];
            Self {
                vars,
                order,
                terms: vec![(zero_m, c)],
            }
        }
    }

    pub fn var(idx: usize, vars: Vec<String>, order: MonomialOrder) -> Self {
        let mut m = vec![0u32; vars.len()];
        m[idx] = 1;
        Self {
            vars,
            order,
            terms: vec![(m, ExactRat::one())],
        }
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn lm(&self) -> Option<&[u32]> {
        self.terms.first().map(|(m, _)| m.as_slice())
    }

    pub fn lc(&self) -> Option<&ExactRat> {
        self.terms.first().map(|(_, c)| c)
    }

    fn normalize(&mut self, budget: &mut Budget) -> QedxResult<()> {
        let order = self.order;
        self.terms
            .sort_by(|(ma, _), (mb, _)| cmp_monomial(mb, ma, order));
        let mut merged: Vec<(Vec<u32>, ExactRat)> = Vec::with_capacity(self.terms.len());
        for (m, c) in self.terms.drain(..) {
            if c.is_zero() {
                continue;
            }
            if let Some((last_m, last_c)) = merged.last_mut()
                && *last_m == m
            {
                let sum = last_c.add(&c, budget)?;
                if sum.is_zero() {
                    merged.pop();
                } else {
                    *last_c = sum;
                }
                continue;
            }
            merged.push((m, c));
        }
        self.terms = merged;
        Ok(())
    }

    pub fn neg(&self, budget: &mut Budget) -> QedxResult<Self> {
        let mut terms = Vec::with_capacity(self.terms.len());
        for (m, c) in &self.terms {
            terms.push((m.clone(), c.neg(budget)?));
        }
        Ok(Self {
            vars: self.vars.clone(),
            order: self.order,
            terms,
        })
    }

    pub fn add(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        let mut terms = Vec::with_capacity(self.terms.len() + rhs.terms.len());
        terms.extend(self.terms.iter().cloned());
        terms.extend(rhs.terms.iter().cloned());
        let mut out = Self {
            vars: self.vars.clone(),
            order: self.order,
            terms,
        };
        out.normalize(budget)?;
        Ok(out)
    }

    pub fn sub(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        let nr = rhs.neg(budget)?;
        self.add(&nr, budget)
    }

    pub fn mul(&self, rhs: &Self, budget: &mut Budget) -> QedxResult<Self> {
        if self.is_zero() || rhs.is_zero() {
            return Ok(Self::zero(self.vars.clone(), self.order));
        }
        let mut terms = Vec::with_capacity(self.terms.len() * rhs.terms.len());
        for (ma, ca) in &self.terms {
            for (mb, cb) in &rhs.terms {
                budget.consume(1)?;
                terms.push((monomial_mul(ma, mb), ca.mul(cb, budget)?));
            }
        }
        let mut out = Self {
            vars: self.vars.clone(),
            order: self.order,
            terms,
        };
        out.normalize(budget)?;
        Ok(out)
    }

    pub fn mul_term(&self, m: &[u32], c: &ExactRat, budget: &mut Budget) -> QedxResult<Self> {
        if self.is_zero() || c.is_zero() {
            return Ok(Self::zero(self.vars.clone(), self.order));
        }
        let mut terms = Vec::with_capacity(self.terms.len());
        for (mi, ci) in &self.terms {
            terms.push((monomial_mul(mi, m), ci.mul(c, budget)?));
        }
        Ok(Self {
            vars: self.vars.clone(),
            order: self.order,
            terms,
        })
    }

    pub fn monic(&self, budget: &mut Budget) -> QedxResult<Self> {
        let Some(lc) = self.lc().cloned() else {
            return Ok(self.clone());
        };
        let inv = lc.inv(budget)?;
        let zero_m = vec![0u32; self.vars.len()];
        self.mul_term(&zero_m, &inv, budget)
    }

    pub fn pow_u32(&self, mut exp: u32, budget: &mut Budget) -> QedxResult<Self> {
        let mut base = self.clone();
        let mut acc = Self::constant(ExactRat::one(), self.vars.clone(), self.order);
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul(&base, budget)?;
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base, budget)?;
            }
        }
        Ok(acc)
    }

    pub fn from_expr(
        arena: &ExprArena,
        expr: ExprId,
        vars: &[SymId],
        order: MonomialOrder,
        budget: &mut Budget,
    ) -> QedxResult<Self> {
        let var_names: Vec<String> = vars.iter().map(|&s| arena.sym_name(s).to_string()).collect();
        from_expr_rec(arena, expr, vars, &var_names, order, budget)
    }

    pub fn to_expr(
        &self,
        arena: &mut ExprArena,
        vars: &[SymId],
        budget: &mut Budget,
    ) -> QedxResult<ExprId> {
        if self.is_zero() {
            return arena.int(0, budget);
        }
        let mut add_terms = Vec::with_capacity(self.terms.len());
        for (m, c) in &self.terms {
            let mut factors = Vec::new();
            let has_vars = m.iter().any(|&e| e > 0);
            if !c.is_one() || !has_vars {
                factors.push(arena.rat(c.clone(), budget)?);
            }
            for (idx, &e) in m.iter().enumerate() {
                if e == 0 {
                    continue;
                }
                let v = arena.sym_var(vars[idx], budget)?;
                if e == 1 {
                    factors.push(v);
                } else {
                    let e_id = arena.int(i64::from(e), budget)?;
                    factors.push(arena.pow(v, e_id, budget)?);
                }
            }
            add_terms.push(arena.mul(factors, budget)?);
        }
        arena.add(add_terms, budget)
    }
}

fn from_expr_rec(
    arena: &ExprArena,
    expr: ExprId,
    vars: &[SymId],
    names: &[String],
    order: MonomialOrder,
    budget: &mut Budget,
) -> QedxResult<MultiPoly> {
    budget.consume(1)?;
    match arena.node(expr) {
        ExprNode::Rat(r) => Ok(MultiPoly::constant(r.clone(), names.to_vec(), order)),
        ExprNode::Var(s) => {
            let Some(idx) = vars.iter().position(|v| v == s) else {
                return Err(QedxError::DomainError("unexpected variable in MultiPoly"));
            };
            Ok(MultiPoly::var(idx, names.to_vec(), order))
        }
        ExprNode::Unary(UnaryOp::Neg, inner) => {
            from_expr_rec(arena, *inner, vars, names, order, budget)?.neg(budget)
        }
        ExprNode::Add(terms) => {
            let mut acc = MultiPoly::zero(names.to_vec(), order);
            for &t in terms {
                let pt = from_expr_rec(arena, t, vars, names, order, budget)?;
                acc = acc.add(&pt, budget)?;
            }
            Ok(acc)
        }
        ExprNode::Mul(factors) => {
            let mut acc = MultiPoly::constant(ExactRat::one(), names.to_vec(), order);
            for &f in factors {
                let pf = from_expr_rec(arena, f, vars, names, order, budget)?;
                acc = acc.mul(&pf, budget)?;
            }
            Ok(acc)
        }
        ExprNode::Pow(base, exp) => {
            let ExprNode::Rat(r) = arena.node(*exp) else {
                return Err(QedxError::DomainError("non-integer exponent in MultiPoly"));
            };
            if !r.is_int() || r.is_neg() {
                return Err(QedxError::DomainError("exponent must be non-negative integer"));
            }
            let e = r
                .num()
                .to_u32()
                .ok_or(QedxError::DomainError("exponent too large"))?;
            if e > 24 {
                return Err(QedxError::DomainError("polynomial degree exceeds bound (24)"));
            }
            from_expr_rec(arena, *base, vars, names, order, budget)?.pow_u32(e, budget)
        }
        _ => Err(QedxError::DomainError("non-polynomial node in MultiPoly")),
    }
}

/// Multivariate polynomial division `f = sum(q_i * divisors[i]) + rem`.
pub fn div_rem_multi(
    f: &MultiPoly,
    divisors: &[MultiPoly],
    budget: &mut Budget,
) -> QedxResult<(Vec<MultiPoly>, MultiPoly)> {
    let vars = f.vars.clone();
    let order = f.order;
    let mut quots = vec![MultiPoly::zero(vars.clone(), order); divisors.len()];
    let mut rem = MultiPoly::zero(vars.clone(), order);
    let mut p = f.clone();

    let mut steps = 0usize;
    while !p.is_zero() {
        steps += 1;
        if steps > 4096 {
            return Err(QedxError::FuelExhausted);
        }
        let (lt_m, lt_c) = p.terms[0].clone();
        let mut divided = false;
        for (i, d) in divisors.iter().enumerate() {
            let (Some(dm), Some(dc)) = (d.lm(), d.lc()) else {
                continue;
            };
            if let Some(qm) = monomial_divides(dm, &lt_m) {
                let qc = lt_c.div(dc, budget)?;
                let mut q_term = MultiPoly::zero(vars.clone(), order);
                q_term.terms.push((qm.clone(), qc.clone()));
                quots[i] = quots[i].add(&q_term, budget)?;
                let sub_p = d.mul_term(&qm, &qc, budget)?;
                p = p.sub(&sub_p, budget)?;
                divided = true;
                break;
            }
        }
        if !divided {
            let mut lt_poly = MultiPoly::zero(vars.clone(), order);
            lt_poly.terms.push((lt_m, lt_c));
            rem = rem.add(&lt_poly, budget)?;
            p = p.sub(&lt_poly, budget)?;
        }
    }
    Ok((quots, rem))
}

fn spoly(f: &MultiPoly, g: &MultiPoly, budget: &mut Budget) -> QedxResult<MultiPoly> {
    let (Some(lm_f), Some(lc_f)) = (f.lm(), f.lc()) else {
        return Ok(MultiPoly::zero(f.vars.clone(), f.order));
    };
    let (Some(lm_g), Some(lc_g)) = (g.lm(), g.lc()) else {
        return Ok(MultiPoly::zero(f.vars.clone(), f.order));
    };
    let lcm_m = monomial_lcm(lm_f, lm_g);
    let mf = monomial_divides(lm_f, &lcm_m).expect("lm divides lcm");
    let mg = monomial_divides(lm_g, &lcm_m).expect("lm divides lcm");
    let inv_f = lc_f.inv(budget)?;
    let inv_g = lc_g.inv(budget)?;
    let left = f.mul_term(&mf, &inv_f, budget)?;
    let right = g.mul_term(&mg, &inv_g, budget)?;
    left.sub(&right, budget)
}

/// Reduced monic Gröbner basis via Buchberger's algorithm with coprime-LM criterion.
pub fn groebner_basis(
    gens: &[MultiPoly],
    budget: &mut Budget,
) -> QedxResult<Vec<MultiPoly>> {
    let non_zero: Vec<MultiPoly> = gens.iter().filter(|g| !g.is_zero()).cloned().collect();
    if non_zero.is_empty() {
        return Ok(Vec::new());
    }
    let vars = non_zero[0].vars.clone();
    let order = non_zero[0].order;
    let mut g: Vec<MultiPoly> = Vec::new();
    for p in non_zero {
        g.push(p.monic(budget)?);
    }

    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..g.len() {
        for j in (i + 1)..g.len() {
            pairs.push((i, j));
        }
    }

    let mut iters = 0usize;
    while let Some((i, j)) = pairs.pop() {
        iters += 1;
        if iters > 512 || g.len() > 32 {
            return Err(QedxError::FuelExhausted);
        }
        if let (Some(li), Some(lj)) = (g[i].lm(), g[j].lm())
            && monomials_coprime(li, lj)
        {
            continue;
        }
        let s = spoly(&g[i], &g[j], budget)?;
        let (_, r) = div_rem_multi(&s, &g, budget)?;
        if !r.is_zero() {
            let new_idx = g.len();
            let rm = r.monic(budget)?;
            // If unit ideal `1` appears, reduced GB is `[1]` immediately!
            if rm.terms.len() == 1 && rm.terms[0].0.iter().all(|&e| e == 0) {
                return Ok(vec![MultiPoly::constant(ExactRat::one(), vars, order)]);
            }
            for k in 0..new_idx {
                pairs.push((k, new_idx));
            }
            g.push(rm);
        }
    }

    // Minimal + inter-reduced monic basis
    let mut minimal = Vec::new();
    for i in 0..g.len() {
        let Some(li) = g[i].lm() else {
            continue;
        };
        let redundant = (0..g.len()).any(|j| {
            i != j
                && g[j].lm().is_some_and(|lj| monomial_divides(lj, li).is_some())
                && (g[j].lm() != Some(li) || j < i)
        });
        if !redundant {
            minimal.push(g[i].clone());
        }
    }

    let mut reduced = Vec::with_capacity(minimal.len());
    for i in 0..minimal.len() {
        let others: Vec<MultiPoly> = minimal
            .iter()
            .enumerate()
            .filter(|&(j, _)| j != i)
            .map(|(_, p)| p.clone())
            .collect();
        let (_, r) = div_rem_multi(&minimal[i], &others, budget)?;
        if !r.is_zero() {
            reduced.push(r.monic(budget)?);
        }
    }
    reduced.sort_by(|a, b| match (a.lm(), b.lm()) {
        (Some(ma), Some(mb)) => cmp_monomial(ma, mb, order),
        _ => Ordering::Equal,
    });
    Ok(reduced)
}

/// Ideal membership test with cofactor tracking: if `f ∈ <gens>`, returns `(true, cofactors)`
/// such that `f == sum(cofactors[i] * gens[i])` identically, ready for `qedx-tcb`.
pub fn ideal_membership_cert(
    f: &MultiPoly,
    gens: &[MultiPoly],
    budget: &mut Budget,
) -> QedxResult<(bool, Vec<MultiPoly>)> {
    if gens.is_empty() {
        return Ok((f.is_zero(), Vec::new()));
    }
    let vars = f.vars.clone();
    let order = f.order;
    let m = gens.len();

    // Build tracked basis elements `(poly, cofactors_wrt_gens)`
    let mut basis: Vec<(MultiPoly, Vec<MultiPoly>)> = Vec::with_capacity(m);
    for (idx, g) in gens.iter().enumerate() {
        let mut cofs = vec![MultiPoly::zero(vars.clone(), order); m];
        if !g.is_zero() {
            cofs[idx] = MultiPoly::constant(ExactRat::one(), vars.clone(), order);
            basis.push((g.clone(), cofs));
        }
    }
    if basis.is_empty() {
        return Ok((f.is_zero(), vec![MultiPoly::zero(vars, order); m]));
    }

    let mut pairs: Vec<(usize, usize)> = Vec::new();
    for i in 0..basis.len() {
        for j in (i + 1)..basis.len() {
            pairs.push((i, j));
        }
    }

    let mut iters = 0usize;
    while let Some((i, j)) = pairs.pop() {
        iters += 1;
        if iters > 256 || basis.len() > 24 {
            return Err(QedxError::FuelExhausted);
        }
        let Some(li) = basis[i].0.lm() else { continue };
        let Some(lj) = basis[j].0.lm() else { continue };
        if monomials_coprime(li, lj) {
            continue;
        }
        let lcm_m = monomial_lcm(li, lj);
        let mf = monomial_divides(li, &lcm_m).expect("div");
        let mg = monomial_divides(lj, &lcm_m).expect("div");
        let inv_i = basis[i].0.lc().unwrap().inv(budget)?;
        let inv_j = basis[j].0.lc().unwrap().inv(budget)?;

        let s = basis[i]
            .0
            .mul_term(&mf, &inv_i, budget)?
            .sub(&basis[j].0.mul_term(&mg, &inv_j, budget)?, budget)?;
        let mut s_cofs = Vec::with_capacity(m);
        for k in 0..m {
            let c1 = basis[i].1[k].mul_term(&mf, &inv_i, budget)?;
            let c2 = basis[j].1[k].mul_term(&mg, &inv_j, budget)?;
            s_cofs.push(c1.sub(&c2, budget)?);
        }

        let divs: Vec<MultiPoly> = basis.iter().map(|(p, _)| p.clone()).collect();
        let (quots, rem) = div_rem_multi(&s, &divs, budget)?;
        if !rem.is_zero() {
            let mut rem_cofs = s_cofs;
            for (d_idx, q) in quots.iter().enumerate() {
                if q.is_zero() {
                    continue;
                }
                for (k, rem_k) in rem_cofs.iter_mut().enumerate() {
                    let sub_term = q.mul(&basis[d_idx].1[k], budget)?;
                    *rem_k = rem_k.sub(&sub_term, budget)?;
                }
            }
            let new_idx = basis.len();
            for k in 0..new_idx {
                pairs.push((k, new_idx));
            }
            basis.push((rem, rem_cofs));
        }
    }

    let divs: Vec<MultiPoly> = basis.iter().map(|(p, _)| p.clone()).collect();
    let (quots, rem) = div_rem_multi(f, &divs, budget)?;
    if !rem.is_zero() {
        return Ok((false, Vec::new()));
    }
    let mut final_cofs = vec![MultiPoly::zero(vars, order); m];
    for (b_idx, q) in quots.iter().enumerate() {
        if q.is_zero() {
            continue;
        }
        for (k, fc_k) in final_cofs.iter_mut().enumerate() {
            let prod = q.mul(&basis[b_idx].1[k], budget)?;
            *fc_k = fc_k.add(&prod, budget)?;
        }
    }
    Ok((true, final_cofs))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::num::ExactRat;

    #[test]
    fn groebner_basis_solves_circle_line_and_proves_ideal_membership() {
        let mut budget = Budget::default_native();
        let vars = vec![String::from("x"), String::from("y")];
        let x = MultiPoly::var(0, vars.clone(), MonomialOrder::Lex);
        let y = MultiPoly::var(1, vars.clone(), MonomialOrder::Lex);
        let c4 = MultiPoly::constant(ExactRat::from_i64(4), vars.clone(), MonomialOrder::Lex);
        let c1 = MultiPoly::constant(ExactRat::from_i64(1), vars.clone(), MonomialOrder::Lex);

        // System: g1 = x^2 + y^2 - 4, g2 = x - y - 0 -> lex eliminates x: y^2 - 2 = 0, x - y = 0
        let x2 = x.pow_u32(2, &mut budget).unwrap();
        let y2 = y.pow_u32(2, &mut budget).unwrap();
        let g1 = x2.add(&y2, &mut budget).unwrap().sub(&c4, &mut budget).unwrap();
        let g2 = x.sub(&y, &mut budget).unwrap();
        let gb = groebner_basis(&[g1.clone(), g2.clone()], &mut budget).unwrap();
        assert_eq!(gb.len(), 2);

        // Ideal membership certificate for target = x^2 - y^2 - 0 = (x - y)(x + y)
        let target = x2.sub(&y2, &mut budget).unwrap();
        let (in_id, cofs) = ideal_membership_cert(&target, &[g1.clone(), g2.clone()], &mut budget).unwrap();
        assert!(in_id);
        let reconstructed = cofs[0]
            .mul(&g1, &mut budget)
            .unwrap()
            .add(&cofs[1].mul(&g2, &mut budget).unwrap(), &mut budget)
            .unwrap();
        assert_eq!(reconstructed, target);

        // Non-member: x^2 + y^2 - 1 is NOT in <x^2 + y^2 - 4, x - y>
        let non_member = x2.add(&y2, &mut budget).unwrap().sub(&c1, &mut budget).unwrap();
        let (not_in, _) = ideal_membership_cert(&non_member, &[g1, g2], &mut budget).unwrap();
        assert!(!not_in);
    }
}
