use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::poly::{TcbPoly, diff_term, expand_to_poly, poly_eq};
use crate::rat::TcbRat;
use crate::term::TcbTerm;

/// Atomic axiom justifying one equational step inside an [`EquationalChain`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AxiomRule {
    Refl,
    PolyRingEq,
    DiffEq(String),
    AddSame(TcbTerm),
    MulNonZero(TcbRat),
}

/// Self-contained proof certificate checked independently by `qedx-tcb`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ProofCert {
    PolyIdentity {
        lhs: TcbTerm,
        rhs: TcbTerm,
    },
    SosNonNeg {
        poly: TcbTerm,
        terms: Vec<(TcbRat, TcbTerm)>,
    },
    DerivativeCheck {
        expr: TcbTerm,
        var: String,
        claimed: TcbTerm,
    },
    AntiderivativeCheck {
        integrand: TcbTerm,
        var: String,
        claimed: TcbTerm,
    },
    IdealMembership {
        target: TcbTerm,
        generators: Vec<TcbTerm>,
        cofactors: Vec<TcbTerm>,
    },
    LinearSystemWitness {
        a: Vec<Vec<TcbRat>>,
        b: Vec<TcbRat>,
        x: Vec<TcbRat>,
    },
    EigenpairWitness {
        a: Vec<Vec<TcbRat>>,
        lambda: TcbRat,
        v: Vec<TcbRat>,
    },
    /// Strict equality chain `t_0 = t_1 = ... = t_n`: enforces continuity `steps[i].0 == steps[i-1].1`
    /// and permits only equality-preserving axioms (`Refl`, `PolyRingEq`).
    EquationalChain {
        steps: Vec<(TcbTerm, TcbTerm, AxiomRule)>,
    },
    /// Continuous witnessed transformation chain (supports `Refl`, `PolyRingEq`, `DiffEq`, `AddSame`, `MulNonZero`)
    /// with strict continuity `steps[i].0 == steps[i-1].1`.
    DerivationChain {
        steps: Vec<(TcbTerm, TcbTerm, AxiomRule)>,
    },
    /// Independent check of full exactness at degree `k` over `TcbRat`:
    /// both `d_k * d_{k+1} == 0` (`im(d_{k+1}) <= ker(d_k)`) and
    /// `rank(d_k) + rank(d_{k+1}) == cols(d_k)` (`im(d_{k+1}) == ker(d_k)`, i.e., `H_k = 0`).
    ChainComplexExactness {
        d_k: Vec<Vec<TcbRat>>,
        d_k_plus_1: Vec<Vec<TcbRat>>,
    },
    /// Independent check of antisymmetry and Jacobi identity on structure constants `f[a][b][c]`.
    LieJacobiCheck {
        structure: Vec<Vec<Vec<TcbRat>>>,
    },
}

/// Proof receipt emitted only after every axiom check inside `check_certificate` succeeds.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProofReceipt {
    pub kind: &'static str,
    pub steps_checked: usize,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TcbError {
    IdentityMismatch { context: &'static str },
    NegativeSosWeight { index: usize },
    ArityMismatch { expected: usize, got: usize },
    ZeroEigenvector,
    ZeroMultiplier,
    EmptyChain,
    RuleFailure { step: usize, reason: String },
    DiffUnsupported { reason: String },
}

impl fmt::Display for TcbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::IdentityMismatch { context } => {
                write!(f, "TCB verification failed: {context} mismatch")
            }
            Self::NegativeSosWeight { index } => {
                write!(f, "TCB SOS verification failed: negative weight at term {index}")
            }
            Self::ArityMismatch { expected, got } => {
                write!(f, "TCB arity mismatch: expected {expected}, got {got}")
            }
            Self::ZeroEigenvector => write!(f, "TCB eigenpair failed: eigenvector cannot be zero"),
            Self::ZeroMultiplier => write!(f, "TCB rule failed: multiplier cannot be zero"),
            Self::EmptyChain => write!(f, "TCB equational chain cannot be empty"),
            Self::RuleFailure { step, reason } => {
                write!(f, "TCB chain failed at step {step}: {reason}")
            }
            Self::DiffUnsupported { reason } => write!(f, "TCB diff error: {reason}"),
        }
    }
}

/// Independently verify a [`ProofCert`] against `qedx-tcb`'s minimal axioms.
pub fn check_certificate(cert: &ProofCert) -> Result<ProofReceipt, TcbError> {
    match cert {
        ProofCert::PolyIdentity { lhs, rhs } => {
            if poly_eq(lhs, rhs) {
                Ok(ProofReceipt {
                    kind: "PolyIdentity",
                    steps_checked: 1,
                })
            } else {
                Err(TcbError::IdentityMismatch {
                    context: "polynomial ring equality",
                })
            }
        }
        ProofCert::SosNonNeg { poly, terms } => {
            let mut sum = TcbPoly::zero();
            for (idx, (w, q)) in terms.iter().enumerate() {
                if !w.is_nonneg() {
                    return Err(TcbError::NegativeSosWeight { index: idx });
                }
                let q_poly = expand_to_poly(q);
                let w_poly = TcbPoly::from_rat(w.clone());
                sum = sum.add(&w_poly.mul(&q_poly.mul(&q_poly)));
            }
            if sum == expand_to_poly(poly) {
                Ok(ProofReceipt {
                    kind: "SosNonNeg",
                    steps_checked: terms.len(),
                })
            } else {
                Err(TcbError::IdentityMismatch {
                    context: "sum-of-squares reconstruction",
                })
            }
        }
        ProofCert::DerivativeCheck { expr, var, claimed } => {
            let exact_deriv =
                diff_term(expr, var).map_err(|reason| TcbError::DiffUnsupported { reason })?;
            if poly_eq(&exact_deriv, claimed) {
                Ok(ProofReceipt {
                    kind: "DerivativeCheck",
                    steps_checked: 1,
                })
            } else {
                Err(TcbError::IdentityMismatch {
                    context: "formal derivative",
                })
            }
        }
        ProofCert::AntiderivativeCheck {
            integrand,
            var,
            claimed,
        } => {
            let exact_deriv =
                diff_term(claimed, var).map_err(|reason| TcbError::DiffUnsupported { reason })?;
            if poly_eq(&exact_deriv, integrand) {
                Ok(ProofReceipt {
                    kind: "AntiderivativeCheck",
                    steps_checked: 1,
                })
            } else {
                Err(TcbError::IdentityMismatch {
                    context: "antiderivative differentiation check",
                })
            }
        }
        ProofCert::IdealMembership {
            target,
            generators,
            cofactors,
        } => {
            if generators.len() != cofactors.len() {
                return Err(TcbError::ArityMismatch {
                    expected: generators.len(),
                    got: cofactors.len(),
                });
            }
            let mut acc = TcbPoly::zero();
            for (g, q) in generators.iter().zip(cofactors.iter()) {
                acc = acc.add(&expand_to_poly(q).mul(&expand_to_poly(g)));
            }
            if acc == expand_to_poly(target) {
                Ok(ProofReceipt {
                    kind: "IdealMembership",
                    steps_checked: generators.len(),
                })
            } else {
                Err(TcbError::IdentityMismatch {
                    context: "ideal cofactor combination",
                })
            }
        }
        ProofCert::LinearSystemWitness { a, b, x } => {
            if a.len() != b.len() {
                return Err(TcbError::ArityMismatch {
                    expected: b.len(),
                    got: a.len(),
                });
            }
            for (row_idx, row) in a.iter().enumerate() {
                if row.len() != x.len() {
                    return Err(TcbError::ArityMismatch {
                        expected: x.len(),
                        got: row.len(),
                    });
                }
                let mut dot = TcbRat::zero();
                for (a_ij, x_j) in row.iter().zip(x.iter()) {
                    dot = dot.add(&a_ij.mul(x_j));
                }
                if dot != b[row_idx] {
                    return Err(TcbError::IdentityMismatch {
                        context: "linear system row verification",
                    });
                }
            }
            Ok(ProofReceipt {
                kind: "LinearSystemWitness",
                steps_checked: a.len(),
            })
        }
        ProofCert::EigenpairWitness { a, lambda, v } => {
            let n = v.len();
            if n == 0 || v.iter().all(TcbRat::is_zero) {
                return Err(TcbError::ZeroEigenvector);
            }
            if a.len() != n {
                return Err(TcbError::ArityMismatch {
                    expected: n,
                    got: a.len(),
                });
            }
            for (i, row) in a.iter().enumerate() {
                if row.len() != n {
                    return Err(TcbError::ArityMismatch {
                        expected: n,
                        got: row.len(),
                    });
                }
                let mut dot = TcbRat::zero();
                for (a_ij, v_j) in row.iter().zip(v.iter()) {
                    dot = dot.add(&a_ij.mul(v_j));
                }
                let rhs = lambda.mul(&v[i]);
                if dot != rhs {
                    return Err(TcbError::IdentityMismatch {
                        context: "eigenpair A*v == lambda*v",
                    });
                }
            }
            Ok(ProofReceipt {
                kind: "EigenpairWitness",
                steps_checked: n,
            })
        }
        ProofCert::EquationalChain { steps } => {
            verify_chain_steps(steps, true)?;
            Ok(ProofReceipt {
                kind: "EquationalChain",
                steps_checked: steps.len(),
            })
        }
        ProofCert::DerivationChain { steps } => {
            verify_chain_steps(steps, false)?;
            Ok(ProofReceipt {
                kind: "DerivationChain",
                steps_checked: steps.len(),
            })
        }
        ProofCert::ChainComplexExactness { d_k, d_k_plus_1 } => {
            if d_k.is_empty() || d_k_plus_1.is_empty() {
                return Err(TcbError::EmptyChain);
            }
            let mid = d_k[0].len();
            if d_k.len() > 128 || mid > 128 {
                return Err(TcbError::RuleFailure {
                    step: 0,
                    reason: String::from("ChainComplexExactness matrix dimension exceeds cap (128)"),
                });
            }
            if mid == 0 || d_k_plus_1.len() != mid {
                return Err(TcbError::ArityMismatch {
                    expected: mid,
                    got: d_k_plus_1.len(),
                });
            }
            let cols = d_k_plus_1[0].len();
            if cols == 0 {
                return Err(TcbError::EmptyChain);
            }
            if cols > 128 {
                return Err(TcbError::RuleFailure {
                    step: 0,
                    reason: String::from("ChainComplexExactness matrix dimension exceeds cap (128)"),
                });
            }
            for row in d_k {
                if row.len() != mid {
                    return Err(TcbError::ArityMismatch {
                        expected: mid,
                        got: row.len(),
                    });
                }
            }
            for row in d_k_plus_1 {
                if row.len() != cols {
                    return Err(TcbError::ArityMismatch {
                        expected: cols,
                        got: row.len(),
                    });
                }
            }
            let mut checks = 0usize;
            for row in d_k {
                for c in 0..cols {
                    let mut sum = TcbRat::zero();
                    for (entry, drow) in row.iter().zip(d_k_plus_1.iter()) {
                        sum = sum.add(&entry.mul(&drow[c]));
                    }
                    if !sum.is_zero() {
                        return Err(TcbError::IdentityMismatch {
                            context: "chain complex boundary composition d_k * d_{k+1} = 0",
                        });
                    }
                    checks += 1;
                }
            }
            let r_k = tcb_matrix_rank(d_k);
            let r_kp1 = tcb_matrix_rank(d_k_plus_1);
            if r_k + r_kp1 != mid {
                return Err(TcbError::IdentityMismatch {
                    context: "chain complex exactness im(d_{k+1}) = ker(d_k)",
                });
            }
            Ok(ProofReceipt {
                kind: "ChainComplexExactness",
                steps_checked: checks + 2,
            })
        }
        ProofCert::LieJacobiCheck { structure } => {
            let n = structure.len();
            if n == 0 {
                return Err(TcbError::EmptyChain);
            }
            if n > 16 {
                return Err(TcbError::RuleFailure {
                    step: 0,
                    reason: String::from("LieJacobiCheck dimension exceeds cap (16)"),
                });
            }
            for plane in structure {
                if plane.len() != n {
                    return Err(TcbError::ArityMismatch {
                        expected: n,
                        got: plane.len(),
                    });
                }
                for row in plane {
                    if row.len() != n {
                        return Err(TcbError::ArityMismatch {
                            expected: n,
                            got: row.len(),
                        });
                    }
                }
            }
            // Antisymmetry: f^c_{ab} + f^c_{ba} == 0
            for (a, plane_a) in structure.iter().enumerate() {
                for (b, row_ab) in plane_a.iter().enumerate() {
                    for (c, fab) in row_ab.iter().enumerate() {
                        if !fab.add(&structure[b][a][c]).is_zero() {
                            return Err(TcbError::IdentityMismatch {
                                context: "Lie bracket antisymmetry",
                            });
                        }
                    }
                }
            }
            // Jacobi: sum_d (f^d_{ab} f^e_{dc} + f^d_{bc} f^e_{da} + f^d_{ca} f^e_{db}) == 0
            let mut checks = 0usize;
            for (a, plane_a) in structure.iter().enumerate() {
                for (b, row_ab) in plane_a.iter().enumerate() {
                    for (c, plane_c) in structure.iter().enumerate() {
                        for e in 0..n {
                            let mut acc = TcbRat::zero();
                            for (d, plane_d) in structure.iter().enumerate() {
                                let t1 = row_ab[d].mul(&plane_d[c][e]);
                                let t2 = structure[b][c][d].mul(&plane_d[a][e]);
                                let t3 = plane_c[a][d].mul(&plane_d[b][e]);
                                acc = acc.add(&t1).add(&t2).add(&t3);
                            }
                            if !acc.is_zero() {
                                return Err(TcbError::IdentityMismatch {
                                    context: "Lie algebra Jacobi identity",
                                });
                            }
                            checks += 1;
                        }
                    }
                }
            }
            Ok(ProofReceipt {
                kind: "LieJacobiCheck",
                steps_checked: checks,
            })
        }
    }
}

/// Shared continuous chain verifier for `EquationalChain` (strict equality-preserving rules)
/// and `DerivationChain` (witnessed transformation steps).
fn verify_chain_steps(
    steps: &[(TcbTerm, TcbTerm, AxiomRule)],
    equality_only: bool,
) -> Result<(), TcbError> {
    if steps.is_empty() {
        return Err(TcbError::EmptyChain);
    }
    for (idx, (lhs, rhs, rule)) in steps.iter().enumerate() {
        if idx > 0 && *lhs != steps[idx - 1].1 {
            return Err(TcbError::RuleFailure {
                step: idx,
                reason: String::from("chain discontinuity: lhs does not match previous rhs"),
            });
        }
        if equality_only && !matches!(rule, AxiomRule::Refl | AxiomRule::PolyRingEq) {
            return Err(TcbError::RuleFailure {
                step: idx,
                reason: String::from(
                    "EquationalChain allows only equality-preserving rules (Refl, PolyRingEq); use DerivationChain for transformations",
                ),
            });
        }
        match rule {
            AxiomRule::Refl => {
                if lhs != rhs {
                    return Err(TcbError::RuleFailure {
                        step: idx,
                        reason: String::from("Refl requires identical AST terms"),
                    });
                }
            }
            AxiomRule::PolyRingEq => {
                if !poly_eq(lhs, rhs) {
                    return Err(TcbError::RuleFailure {
                        step: idx,
                        reason: String::from("polynomial ring mismatch"),
                    });
                }
            }
            AxiomRule::DiffEq(var) => {
                let d = diff_term(lhs, var)
                    .map_err(|r| TcbError::RuleFailure { step: idx, reason: r })?;
                if !poly_eq(&d, rhs) {
                    return Err(TcbError::RuleFailure {
                        step: idx,
                        reason: format!("derivative w.r.t. {var} does not match RHS"),
                    });
                }
            }
            AxiomRule::AddSame(delta) => {
                let shifted = TcbTerm::add(lhs.clone(), delta.clone());
                if !poly_eq(&shifted, rhs) {
                    return Err(TcbError::RuleFailure {
                        step: idx,
                        reason: String::from("AddSame witness mismatch"),
                    });
                }
            }
            AxiomRule::MulNonZero(k) => {
                if k.is_zero() {
                    return Err(TcbError::ZeroMultiplier);
                }
                let scaled = TcbTerm::mul(lhs.clone(), TcbTerm::Rat(k.clone()));
                if !poly_eq(&scaled, rhs) {
                    return Err(TcbError::RuleFailure {
                        step: idx,
                        reason: String::from("MulNonZero witness mismatch"),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Self-contained `#![no_std]` exact rational Gaussian elimination rank over `TcbRat`.
fn tcb_matrix_rank(mat: &[Vec<TcbRat>]) -> usize {
    let rows = mat.len();
    if rows == 0 {
        return 0;
    }
    let cols = mat[0].len();
    let mut work: Vec<Vec<TcbRat>> = mat.to_vec();
    let mut rank = 0usize;
    for col in 0..cols {
        if rank == rows {
            break;
        }
        let Some(piv_row) = (rank..rows).find(|&r| !work[r][col].is_zero()) else {
            continue;
        };
        work.swap(rank, piv_row);
        let pivot = work[rank][col].clone();
        let pivot_row = work[rank].clone();
        for row in work.iter_mut().skip(rank + 1) {
            if row[col].is_zero() {
                continue;
            }
            let Some(factor) = row[col].div(&pivot) else {
                continue;
            };
            for (entry, pval) in row.iter_mut().zip(pivot_row.iter()).skip(col) {
                let sub = factor.mul(pval);
                *entry = entry.sub(&sub);
            }
        }
        rank += 1;
    }
    rank
}
