use alloc::vec;

use qedx_core::{
    Ball64, Budget, ExactMatrix, ExactRat, ExprArena, ExprId, ExprNode, SymId, diff, expand_expr,
    simplify, simplify_identities, substitute,
};

use crate::formula_graph::PhysError;

/// Exact symbolic Euler-Lagrange equation of motion:
/// `d/dt (∂L / ∂dq) - ∂L / ∂q = 0`
/// where total time derivative expands `(∂²L/∂dq∂q)*dq + (∂²L/∂dq²)*ddq + (∂²L/∂dq∂t)`.
pub fn euler_lagrange(
    arena: &mut ExprArena,
    lagrangian: ExprId,
    q: SymId,
    dq: SymId,
    ddq: SymId,
    t: SymId,
    budget: &mut Budget,
) -> Result<ExprId, PhysError> {
    let dl_dq = diff(arena, lagrangian, q, budget)?;
    let dl_ddq = diff(arena, lagrangian, dq, budget)?;

    let v_dq = arena.sym_var(dq, budget)?;
    let v_ddq = arena.sym_var(ddq, budget)?;

    let p_q = diff(arena, dl_ddq, q, budget)?;
    let p_dq = diff(arena, dl_ddq, dq, budget)?;
    let p_t = diff(arena, dl_ddq, t, budget)?;

    let term1 = arena.mul(vec![p_q, v_dq], budget)?;
    let term2 = arena.mul(vec![p_dq, v_ddq], budget)?;
    let ddt_p = arena.add(vec![term1, term2, p_t], budget)?;
    let raw = arena.sub(ddt_p, dl_dq, budget)?;
    let exp_r = expand_expr(arena, raw, budget)?;
    let s1 = simplify_identities(arena, exp_r, budget)?.final_expr;
    Ok(simplify(arena, s1, budget)?.final_expr)
}

/// Exact Legendre transformation from Lagrangian `L(q, dq)` to `(p_of_dq, H(q, p))`,
/// solving `p = ∂L/∂dq` linearly for `dq(q, p)` and computing `H = p*dq - L`.
pub fn legendre_hamiltonian(
    arena: &mut ExprArena,
    lagrangian: ExprId,
    dq: SymId,
    p: SymId,
    budget: &mut Budget,
) -> Result<(ExprId, ExprId), PhysError> {
    let p_of_dq = diff(arena, lagrangian, dq, budget)?;
    let mass_coeff = diff(arena, p_of_dq, dq, budget)?;
    let mass_s = simplify_identities(arena, mass_coeff, budget)?.final_expr;
    if arena.free_vars(mass_s).contains(&dq)
        || matches!(arena.node(mass_s), ExprNode::Rat(r) if r.is_zero())
    {
        return Err(PhysError::InvalidPhysicalDomain(alloc::string::String::from(
            "Legendre transform requires invertible quadratic/linear velocity dependence",
        )));
    }
    let zero = arena.int(0, budget)?;
    let p_shift = substitute(arena, p_of_dq, dq, zero, budget)?;
    let vp = arena.sym_var(p, budget)?;
    let p_net = arena.sub(vp, p_shift, budget)?;
    let dq_of_p = arena.div(p_net, mass_s, budget)?;
    let l_sub = substitute(arena, lagrangian, dq, dq_of_p, budget)?;
    let p_dq = arena.mul(vec![vp, dq_of_p], budget)?;
    let h_raw = arena.sub(p_dq, l_sub, budget)?;
    let h_exp = expand_expr(arena, h_raw, budget)?;

    let p_id_s = simplify_identities(arena, p_of_dq, budget)?.final_expr;
    let h_id_s = simplify_identities(arena, h_exp, budget)?.final_expr;
    let p_out = simplify(arena, p_id_s, budget)?.final_expr;
    let h_out = simplify(arena, h_id_s, budget)?.final_expr;
    Ok((p_out, h_out))
}

/// Canonical Poisson bracket `{f, g}_{q, p} = (∂f/∂q)(∂g/∂p) - (∂f/∂p)(∂g/∂q)`.
pub fn poisson_bracket(
    arena: &mut ExprArena,
    f: ExprId,
    g: ExprId,
    q: SymId,
    p: SymId,
    budget: &mut Budget,
) -> Result<ExprId, PhysError> {
    let fq = diff(arena, f, q, budget)?;
    let gp = diff(arena, g, p, budget)?;
    let fp = diff(arena, f, p, budget)?;
    let gq = diff(arena, g, q, budget)?;
    let t1 = arena.mul(vec![fq, gp], budget)?;
    let t2 = arena.mul(vec![fp, gq], budget)?;
    let raw = arena.sub(t1, t2, budget)?;
    let exp_r = expand_expr(arena, raw, budget)?;
    let s1 = simplify_identities(arena, exp_r, budget)?.final_expr;
    Ok(simplify(arena, s1, budget)?.final_expr)
}

/// Exact rational matrix commutator `[A, B] = A*B - B*A`.
pub fn matrix_commutator(
    a: &ExactMatrix,
    b: &ExactMatrix,
    budget: &mut Budget,
) -> Result<ExactMatrix, PhysError> {
    if a.rows != a.cols || b.rows != b.cols || a.rows != b.rows {
        return Err(PhysError::InvalidPhysicalDomain(alloc::string::String::from(
            "commutator requires matching square matrices",
        )));
    }
    let ab = a.matmul(b, budget)?;
    let ba = b.matmul(a, budget)?;
    let mut out = ExactMatrix::zeros(a.rows, a.cols);
    for r in 0..a.rows {
        for c in 0..a.cols {
            let diff = ab.get(r, c).sub(ba.get(r, c), budget)?;
            out.set(r, c, diff);
        }
    }
    Ok(out)
}

/// Exact rational matrix anticommutator `{A, B} = A*B + B*A`.
pub fn matrix_anticommutator(
    a: &ExactMatrix,
    b: &ExactMatrix,
    budget: &mut Budget,
) -> Result<ExactMatrix, PhysError> {
    if a.rows != a.cols || b.rows != b.cols || a.rows != b.rows {
        return Err(PhysError::InvalidPhysicalDomain(alloc::string::String::from(
            "anticommutator requires matching square matrices",
        )));
    }
    let ab = a.matmul(b, budget)?;
    let ba = b.matmul(a, budget)?;
    let mut out = ExactMatrix::zeros(a.rows, a.cols);
    for r in 0..a.rows {
        for c in 0..a.cols {
            let sum = ab.get(r, c).add(ba.get(r, c), budget)?;
            out.set(r, c, sum);
        }
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplexRat {
    pub re: ExactRat,
    pub im: ExactRat,
}

impl ComplexRat {
    pub fn new(re: ExactRat, im: ExactRat) -> Self {
        Self { re, im }
    }

    pub fn zero() -> Self {
        Self::new(ExactRat::zero(), ExactRat::zero())
    }

    pub fn add(&self, rhs: &Self, budget: &mut Budget) -> Result<Self, PhysError> {
        Ok(Self::new(
            self.re.add(&rhs.re, budget)?,
            self.im.add(&rhs.im, budget)?,
        ))
    }

    pub fn sub(&self, rhs: &Self, budget: &mut Budget) -> Result<Self, PhysError> {
        Ok(Self::new(
            self.re.sub(&rhs.re, budget)?,
            self.im.sub(&rhs.im, budget)?,
        ))
    }

    pub fn mul(&self, rhs: &Self, budget: &mut Budget) -> Result<Self, PhysError> {
        let re = self
            .re
            .mul(&rhs.re, budget)?
            .sub(&self.im.mul(&rhs.im, budget)?, budget)?;
        let im = self
            .re
            .mul(&rhs.im, budget)?
            .add(&self.im.mul(&rhs.re, budget)?, budget)?;
        Ok(Self::new(re, im))
    }
}

/// Exact 2×2 complex quantum spin-1/2 / qubit operator over `ℚ[i]`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ComplexMat2 {
    pub m: [[ComplexRat; 2]; 2],
}

impl ComplexMat2 {
    pub fn sigma_x() -> Self {
        let z = ComplexRat::zero();
        let one = ComplexRat::new(ExactRat::one(), ExactRat::zero());
        Self {
            m: [[z.clone(), one.clone()], [one, z]],
        }
    }

    pub fn sigma_y() -> Self {
        let z = ComplexRat::zero();
        let i_pos = ComplexRat::new(ExactRat::zero(), ExactRat::one());
        let i_neg = ComplexRat::new(ExactRat::zero(), ExactRat::from_i64(-1));
        Self {
            m: [[z.clone(), i_neg], [i_pos, z]],
        }
    }

    pub fn sigma_z() -> Self {
        let z = ComplexRat::zero();
        let one = ComplexRat::new(ExactRat::one(), ExactRat::zero());
        let neg_one = ComplexRat::new(ExactRat::from_i64(-1), ExactRat::zero());
        Self {
            m: [[one, z.clone()], [z, neg_one]],
        }
    }

    pub fn mul(&self, rhs: &Self, budget: &mut Budget) -> Result<Self, PhysError> {
        let z = ComplexRat::zero();
        let mut out = [[z.clone(), z.clone()], [z.clone(), z]];
        for (i, row) in out.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                let p0 = self.m[i][0].mul(&rhs.m[0][j], budget)?;
                let p1 = self.m[i][1].mul(&rhs.m[1][j], budget)?;
                *cell = p0.add(&p1, budget)?;
            }
        }
        Ok(Self { m: out })
    }

    pub fn commutator(&self, rhs: &Self, budget: &mut Budget) -> Result<Self, PhysError> {
        let ab = self.mul(rhs, budget)?;
        let ba = rhs.mul(self, budget)?;
        let z = ComplexRat::zero();
        let mut out = [[z.clone(), z.clone()], [z.clone(), z]];
        for (i, row) in out.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = ab.m[i][j].sub(&ba.m[i][j], budget)?;
            }
        }
        Ok(Self { m: out })
    }

    pub fn trace(&self, budget: &mut Budget) -> Result<ComplexRat, PhysError> {
        self.m[0][0].add(&self.m[1][1], budget)
    }

    pub fn purity(&self, budget: &mut Budget) -> Result<ExactRat, PhysError> {
        let sq = self.mul(self, budget)?;
        let tr = sq.trace(budget)?;
        Ok(tr.re)
    }
}

/// Exact quantum harmonic oscillator energy eigenvalue `E_n / (ħω) = (2n + 1)/2`.
pub fn qho_energy_level(n: u64) -> ExactRat {
    ExactRat::new(
        qedx_core::ExactInt::from_i64((2 * n + 1) as i64),
        qedx_core::ExactInt::from_i64(2),
        &mut Budget::default_native(),
    )
    .expect("2 != 0")
}

/// Infinite square well energy ratio `E_n / E_1 = n^2`.
pub fn infinite_well_energy_ratio(n: u64) -> u64 {
    n.saturating_mul(n)
}

/// Exact Minkowski spacetime inner product `a · b = a0*b0 - a1*b1 - a2*b2 - a3*b3` (`(+,-,-,-)` signature).
pub fn minkowski_dot(
    a: [ExactRat; 4],
    b: [ExactRat; 4],
    budget: &mut Budget,
) -> Result<ExactRat, PhysError> {
    let t = a[0].mul(&b[0], budget)?;
    let x = a[1].mul(&b[1], budget)?;
    let y = a[2].mul(&b[2], budget)?;
    let z = a[3].mul(&b[3], budget)?;
    let s1 = t.sub(&x, budget)?;
    let s2 = s1.sub(&y, budget)?;
    Ok(s2.sub(&z, budget)?)
}

/// Exact invariant mass squared `(p^0)^2 - |p|^2`.
pub fn invariant_mass_sq(p4: [ExactRat; 4], budget: &mut Budget) -> Result<ExactRat, PhysError> {
    minkowski_dot(p4.clone(), p4, budget)
}

#[derive(Debug, Clone, PartialEq)]
pub struct StatMechResult {
    pub z: Ball64,
    pub mean_e: Ball64,
    pub free_energy_f: Ball64,
    pub entropy_s_over_kb: Ball64,
    pub heat_capacity_cv_over_kb: Ball64,
}

/// Rigorous `Ball64` canonical ensemble thermodynamics for discrete degenerate levels `[(E_i, g_i)]` at inverse temperature `beta = 1/(k_B T) > 0`.
pub fn canonical_partition_discrete(
    levels: &[(f64, f64)],
    beta: f64,
) -> Result<StatMechResult, PhysError> {
    if levels.is_empty() || !beta.is_finite() || beta <= 0.0 {
        return Err(PhysError::InvalidPhysicalDomain(alloc::string::String::from(
            "canonical_partition_discrete requires non-empty levels and beta > 0",
        )));
    }
    let b_beta = Ball64::from_f64(beta)?;
    let mut z = Ball64::from_f64(0.0)?;
    let mut e_sum = Ball64::from_f64(0.0)?;
    let mut e2_sum = Ball64::from_f64(0.0)?;

    for &(ei, gi) in levels {
        if !ei.is_finite() || !gi.is_finite() || gi <= 0.0 {
            return Err(PhysError::InvalidPhysicalDomain(alloc::string::String::from(
                "invalid energy or degeneracy in canonical partition",
            )));
        }
        let b_e = Ball64::from_f64(ei)?;
        let b_g = Ball64::from_f64(gi)?;
        let w = (b_beta.mul(b_e)?.neg()).exp()?.mul(b_g)?;
        z = z.add(w)?;
        let we = w.mul(b_e)?;
        e_sum = e_sum.add(we)?;
        e2_sum = e2_sum.add(we.mul(b_e)?)?;
    }

    let mean_e = e_sum.div(z)?;
    let mean_e2 = e2_sum.div(z)?;
    let ln_z = z.ln()?;
    let free_energy_f = (ln_z.div(b_beta)?).neg();
    // S / k_B = ln Z + beta * <E>
    let entropy_s_over_kb = ln_z.add(b_beta.mul(mean_e)?)?;
    // C_V / k_B = beta^2 * (<E^2> - <E>^2)
    let var_e = mean_e2.sub(mean_e.mul(mean_e)?)?;
    let heat_capacity_cv_over_kb = b_beta.mul(b_beta)?.mul(var_e)?;

    Ok(StatMechResult {
        z,
        mean_e,
        free_energy_f,
        entropy_s_over_kb,
        heat_capacity_cv_over_kb,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn euler_lagrange_hamiltonian_and_poisson_sho() {
        let mut arena = ExprArena::new();
        let mut budget = Budget::default_native();
        let m = arena.var("m", &mut budget).unwrap();
        let k = arena.var("k", &mut budget).unwrap();
        let q = arena.intern_sym("q");
        let dq = arena.intern_sym("dq");
        let ddq = arena.intern_sym("ddq");
        let t = arena.intern_sym("t");
        let p = arena.intern_sym("p");
        let vq = arena.sym_var(q, &mut budget).unwrap();
        let vdq = arena.sym_var(dq, &mut budget).unwrap();
        let vddq = arena.sym_var(ddq, &mut budget).unwrap();
        let half = arena.rat(ExactRat::Small(1, 2), &mut budget).unwrap();
        let two = arena.int(2, &mut budget).unwrap();

        // L = (1/2)*m*dq^2 - (1/2)*k*q^2
        let dq2 = arena.pow(vdq, two, &mut budget).unwrap();
        let q2 = arena.pow(vq, two, &mut budget).unwrap();
        let ke = arena.mul(vec![half, m, dq2], &mut budget).unwrap();
        let pe = arena.mul(vec![half, k, q2], &mut budget).unwrap();
        let lag = arena.sub(ke, pe, &mut budget).unwrap();

        let el = euler_lagrange(&mut arena, lag, q, dq, ddq, t, &mut budget).unwrap();
        // Expect m*ddq + k*q
        let t1 = arena.mul(vec![m, vddq], &mut budget).unwrap();
        let t2 = arena.mul(vec![k, vq], &mut budget).unwrap();
        let expected_el = arena.add(vec![t1, t2], &mut budget).unwrap();
        let m_sym = arena.intern_sym("m");
        let k_sym = arena.intern_sym("k");
        let diff_el = arena.sub(el, expected_el, &mut budget).unwrap();
        let vm = qedx_core::MultiPoly::from_expr(
            &arena,
            diff_el,
            &[m_sym, k_sym, q, dq, ddq],
            qedx_core::MonomialOrder::Lex,
            &mut budget,
        )
        .unwrap();
        assert!(vm.is_zero());

        let (_p_expr, h_expr) = legendre_hamiltonian(&mut arena, lag, dq, p, &mut budget).unwrap();
        let vp = arena.sym_var(p, &mut budget).unwrap();
        // Check {q, p} = 1 and {q, H} = p/m
        let pb_qp = poisson_bracket(&mut arena, vq, vp, q, p, &mut budget).unwrap();
        assert_eq!(arena.node(pb_qp), &ExprNode::Rat(ExactRat::one()));
        let dq_dt = poisson_bracket(&mut arena, vq, h_expr, q, p, &mut budget).unwrap();
        let p_over_m = arena.div(vp, m, &mut budget).unwrap();
        let d_ham = arena.sub(dq_dt, p_over_m, &mut budget).unwrap();
        let d_ham_e = expand_expr(&mut arena, d_ham, &mut budget).unwrap();
        let d_ham_s = simplify(&mut arena, d_ham_e, &mut budget).unwrap().final_expr;
        assert_eq!(arena.node(d_ham_s), &ExprNode::Rat(ExactRat::zero()));
    }

    #[test]
    fn pauli_commutator_minkowski_and_partition_z() {
        let mut budget = Budget::default_native();
        let sx = ComplexMat2::sigma_x();
        let sy = ComplexMat2::sigma_y();
        let sz = ComplexMat2::sigma_z();
        let comm = sx.commutator(&sy, &mut budget).unwrap();
        // Expect [σx, σy] = 2i * σz -> diagonal [2i, -2i]
        let two_i = ComplexRat::new(ExactRat::zero(), ExactRat::from_i64(2));
        let neg_two_i = ComplexRat::new(ExactRat::zero(), ExactRat::from_i64(-2));
        assert_eq!(comm.m[0][0], two_i);
        assert_eq!(comm.m[1][1], neg_two_i);
        assert_eq!(sz.purity(&mut budget).unwrap(), ExactRat::from_i64(2));

        let p4 = [
            ExactRat::from_i64(5),
            ExactRat::from_i64(3),
            ExactRat::from_i64(4),
            ExactRat::zero(),
        ];
        assert_eq!(invariant_mass_sq(p4, &mut budget).unwrap(), ExactRat::zero());

        // Degenerate 2-level system E=0, E=1 at beta=1: Z = 1 + e^{-1}
        let stat = canonical_partition_discrete(&[(0.0, 1.0), (1.0, 1.0)], 1.0).unwrap();
        assert!(stat.z.contains(1.0 + (-1.0_f64).exp()));
    }
}
