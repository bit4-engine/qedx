use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::num::ExactRat;
use crate::poly::UniPoly;

/// Propositional logic AST.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Prop {
    Atom(String),
    Not(Box<Prop>),
    And(Box<Prop>, Box<Prop>),
    Or(Box<Prop>, Box<Prop>),
    Implies(Box<Prop>, Box<Prop>),
    Iff(Box<Prop>, Box<Prop>),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PropProofResult {
    Valid {
        steps: Vec<String>,
        atoms: Vec<String>,
    },
    Refuted {
        counterexample: Vec<(String, bool)>,
        note: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SosTerm {
    pub coeff: ExactRat,
    pub poly: UniPoly,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum InequalityProof {
    Proved {
        certificate: Vec<SosTerm>,
        explanation: String,
    },
    Refuted {
        counterexample: ExactRat,
        value: ExactRat,
        explanation: String,
    },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InductionProof {
    pub valid: bool,
    pub base_case_note: String,
    pub inductive_step_note: String,
    pub counterexample_n: Option<i64>,
}

/// Parse a propositional logic formula supporting `!`/`~`, `&`/`&&`/`/\`,
/// `|`/`||`/`\/`, `->`, `<->`, and parentheses.
pub fn parse_prop(input: &str) -> QedxResult<Prop> {
    let tokens = tokenize_prop(input)?;
    if tokens.is_empty() {
        return Err(QedxError::InvalidExpression("empty propositional formula"));
    }
    let mut pos = 0usize;
    let out = parse_iff(&tokens, &mut pos)?;
    if pos < tokens.len() {
        return Err(QedxError::InvalidExpression(
            "unexpected trailing token in propositional formula",
        ));
    }
    Ok(out)
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum PropTok {
    Atom(String),
    Not,
    And,
    Or,
    Implies,
    Iff,
    LParen,
    RParen,
}

fn tokenize_prop(s: &str) -> QedxResult<Vec<PropTok>> {
    let bytes = s.as_bytes();
    let mut out = Vec::new();
    let mut i = 0usize;
    while i < bytes.len() {
        if bytes[i].is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if s[i..].starts_with("<->") {
            out.push(PropTok::Iff);
            i += 3;
        } else if s[i..].starts_with("->") {
            out.push(PropTok::Implies);
            i += 2;
        } else if s[i..].starts_with("&&") || s[i..].starts_with("/\\") {
            out.push(PropTok::And);
            i += 2;
        } else if s[i..].starts_with("||") || s[i..].starts_with("\\/") {
            out.push(PropTok::Or);
            i += 2;
        } else {
            match bytes[i] {
                b'!' | b'~' => {
                    out.push(PropTok::Not);
                    i += 1;
                }
                b'&' => {
                    out.push(PropTok::And);
                    i += 1;
                }
                b'|' => {
                    out.push(PropTok::Or);
                    i += 1;
                }
                b'(' => {
                    out.push(PropTok::LParen);
                    i += 1;
                }
                b')' => {
                    out.push(PropTok::RParen);
                    i += 1;
                }
                b'A'..=b'Z' | b'a'..=b'z' | b'_' => {
                    let start = i;
                    i += 1;
                    while i < bytes.len()
                        && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                    {
                        i += 1;
                    }
                    out.push(PropTok::Atom(s[start..i].to_string()));
                }
                _ => {
                    return Err(QedxError::InvalidExpression(
                        "unexpected character in propositional formula",
                    ));
                }
            }
        }
    }
    Ok(out)
}

fn parse_iff(toks: &[PropTok], pos: &mut usize) -> QedxResult<Prop> {
    let mut lhs = parse_implies(toks, pos)?;
    while matches!(toks.get(*pos), Some(PropTok::Iff)) {
        *pos += 1;
        let rhs = parse_implies(toks, pos)?;
        lhs = Prop::Iff(Box::new(lhs), Box::new(rhs));
    }
    Ok(lhs)
}

fn parse_implies(toks: &[PropTok], pos: &mut usize) -> QedxResult<Prop> {
    let lhs = parse_or(toks, pos)?;
    if matches!(toks.get(*pos), Some(PropTok::Implies)) {
        *pos += 1;
        let rhs = parse_implies(toks, pos)?;
        return Ok(Prop::Implies(Box::new(lhs), Box::new(rhs)));
    }
    Ok(lhs)
}

fn parse_or(toks: &[PropTok], pos: &mut usize) -> QedxResult<Prop> {
    let mut lhs = parse_and(toks, pos)?;
    while matches!(toks.get(*pos), Some(PropTok::Or)) {
        *pos += 1;
        let rhs = parse_and(toks, pos)?;
        lhs = Prop::Or(Box::new(lhs), Box::new(rhs));
    }
    Ok(lhs)
}

fn parse_and(toks: &[PropTok], pos: &mut usize) -> QedxResult<Prop> {
    let mut lhs = parse_not(toks, pos)?;
    while matches!(toks.get(*pos), Some(PropTok::And)) {
        *pos += 1;
        let rhs = parse_not(toks, pos)?;
        lhs = Prop::And(Box::new(lhs), Box::new(rhs));
    }
    Ok(lhs)
}

fn parse_not(toks: &[PropTok], pos: &mut usize) -> QedxResult<Prop> {
    if matches!(toks.get(*pos), Some(PropTok::Not)) {
        *pos += 1;
        let inner = parse_not(toks, pos)?;
        return Ok(Prop::Not(Box::new(inner)));
    }
    parse_prop_atom(toks, pos)
}

fn parse_prop_atom(toks: &[PropTok], pos: &mut usize) -> QedxResult<Prop> {
    let Some(tok) = toks.get(*pos).cloned() else {
        return Err(QedxError::InvalidExpression("unexpected end of propositional formula"));
    };
    *pos += 1;
    match tok {
        PropTok::Atom(name) => Ok(Prop::Atom(name)),
        PropTok::LParen => {
            let inner = parse_iff(toks, pos)?;
            if !matches!(toks.get(*pos), Some(PropTok::RParen)) {
                return Err(QedxError::InvalidExpression("unclosed '(' in propositional formula"));
            }
            *pos += 1;
            Ok(inner)
        }
        _ => Err(QedxError::InvalidExpression("expected atom or '(' in propositional formula")),
    }
}

/// Prove or refute `premises |- goal` over propositional logic.
pub fn prove_prop(
    premises: &[Prop],
    goal: &Prop,
    budget: &mut Budget,
) -> QedxResult<PropProofResult> {
    let mut atoms = Vec::new();
    for p in premises {
        collect_atoms(p, &mut atoms);
    }
    collect_atoms(goal, &mut atoms);
    atoms.sort();
    atoms.dedup();

    if atoms.len() > 12 {
        return Err(QedxError::DomainError(
            "propositional formula exceeds 12-atom truth-table limit",
        ));
    }

    let rows = 1usize << atoms.len();
    for mask in 0..rows {
        budget.consume(1)?;
        let val_map: Vec<(&str, bool)> = atoms
            .iter()
            .enumerate()
            .map(|(i, a)| (a.as_str(), ((mask >> i) & 1) == 1))
            .collect();

        if premises.iter().all(|p| eval_prop(p, &val_map)) && !eval_prop(goal, &val_map) {
            let ce = val_map
                .into_iter()
                .map(|(k, v)| (k.to_string(), v))
                .collect();
            return Ok(PropProofResult::Refuted {
                counterexample: ce,
                note: String::from("found valuation satisfying all premises while falsifying goal"),
            });
        }
    }

    let mut steps = recognize_natural_deduction(premises, goal);
    steps.push(format!(
        "Exhaustive semantic check over 2^{} = {rows} valuations: 0 counterexamples.",
        atoms.len()
    ));

    Ok(PropProofResult::Valid { steps, atoms })
}

fn collect_atoms(p: &Prop, out: &mut Vec<String>) {
    match p {
        Prop::Atom(a) => out.push(a.clone()),
        Prop::Not(x) => collect_atoms(x, out),
        Prop::And(l, r) | Prop::Or(l, r) | Prop::Implies(l, r) | Prop::Iff(l, r) => {
            collect_atoms(l, out);
            collect_atoms(r, out);
        }
    }
}

fn eval_prop(p: &Prop, env: &[(&str, bool)]) -> bool {
    match p {
        Prop::Atom(a) => env.iter().find(|(k, _)| *k == a).is_some_and(|(_, v)| *v),
        Prop::Not(x) => !eval_prop(x, env),
        Prop::And(l, r) => eval_prop(l, env) && eval_prop(r, env),
        Prop::Or(l, r) => eval_prop(l, env) || eval_prop(r, env),
        Prop::Implies(l, r) => !eval_prop(l, env) || eval_prop(r, env),
        Prop::Iff(l, r) => eval_prop(l, env) == eval_prop(r, env),
    }
}

fn recognize_natural_deduction(premises: &[Prop], goal: &Prop) -> Vec<String> {
    let mut steps = Vec::new();
    // Modus Ponens: P, P -> Q |- Q
    for p in premises {
        if let Prop::Implies(ante, cons) = p
            && premises.contains(ante.as_ref())
            && cons.as_ref() == goal
        {
            steps.push(String::from("Apply Modus Ponens (A, A -> B |- B)."));
            return steps;
        }
    }
    // Modus Tollens: P -> Q, !Q |- !P
    if let Prop::Not(inner_goal) = goal {
        for p in premises {
            if let Prop::Implies(ante, cons) = p
                && ante == inner_goal
                && premises.contains(&Prop::Not(cons.clone()))
            {
                steps.push(String::from("Apply Modus Tollens (A -> B, !B |- !A)."));
                return steps;
            }
        }
    }
    // Hypothetical Syllogism: A -> B, B -> C |- A -> C
    if let Prop::Implies(ga, gc) = goal {
        for p1 in premises {
            if let Prop::Implies(a1, b1) = p1
                && a1 == ga
            {
                for p2 in premises {
                    if let Prop::Implies(a2, c2) = p2
                        && a2 == b1
                        && c2 == gc
                    {
                        steps.push(String::from(
                            "Apply Hypothetical Syllogism (A -> B, B -> C |- A -> C).",
                        ));
                        return steps;
                    }
                }
            }
        }
    }
    // Contraposition: A -> B |- !B -> !A
    if let Prop::Implies(ga, gc) = goal
        && let (Prop::Not(b), Prop::Not(a)) = (ga.as_ref(), gc.as_ref())
        && premises.contains(&Prop::Implies(a.clone(), b.clone()))
    {
        steps.push(String::from("Apply Contraposition (A -> B |- !B -> !A)."));
        return steps;
    }
    steps
}

/// Prove `p(x) >= 0` for all real `x` via Sum-of-Squares (SOS) decomposition,
/// or return a concrete rational counterexample `x0` where `p(x0) < 0`.
pub fn prove_poly_nonneg(p: &UniPoly, budget: &mut Budget) -> QedxResult<InequalityProof> {
    if p.is_zero() {
        return Ok(InequalityProof::Proved {
            certificate: Vec::new(),
            explanation: String::from("0 >= 0 trivially holds"),
        });
    }
    let deg = p.degree();
    if deg == 0 {
        let c = &p.coeffs[0];
        return if !c.is_neg() {
            Ok(InequalityProof::Proved {
                certificate: vec![SosTerm {
                    coeff: c.clone(),
                    poly: UniPoly::constant(ExactRat::one()),
                }],
                explanation: format!("constant {c} >= 0"),
            })
        } else {
            Ok(InequalityProof::Refuted {
                counterexample: ExactRat::zero(),
                value: c.clone(),
                explanation: format!("constant {c} < 0 at x = 0"),
            })
        };
    }

    if deg % 2 == 1 {
        let ce = find_negative_probe(p, budget)?;
        let val = p.eval(&ce, budget)?;
        return Ok(InequalityProof::Refuted {
            counterexample: ce.clone(),
            value: val.clone(),
            explanation: format!("odd-degree polynomial takes negative value {val} at x = {ce}"),
        });
    }

    if deg == 2 {
        let a = &p.coeffs[2];
        let b = &p.coeffs[1];
        let two_a = ExactRat::from_i32(2).mul(a, budget)?;
        let h = b.div(&two_a, budget)?;
        let vertex = h.neg(budget)?;
        let rem = p.eval(&vertex, budget)?;
        if !a.is_neg() && !rem.is_neg() {
            let mut cert = vec![SosTerm {
                coeff: a.clone(),
                poly: UniPoly::from_coeffs(vec![h.clone(), ExactRat::one()]),
            }];
            if !rem.is_zero() {
                cert.push(SosTerm {
                    coeff: rem.clone(),
                    poly: UniPoly::constant(ExactRat::one()),
                });
            }
            return Ok(InequalityProof::Proved {
                certificate: cert,
                explanation: format!("SOS completion: {a}*(x + {h})^2 + {rem} >= 0"),
            });
        }
        let ce = if a.is_neg() {
            find_negative_probe(p, budget)?
        } else {
            vertex
        };
        let val = p.eval(&ce, budget)?;
        return Ok(InequalityProof::Refuted {
            counterexample: ce.clone(),
            value: val.clone(),
            explanation: format!("quadratic is negative at x = {ce}: p({ce}) = {val}"),
        });
    }

    // Even degree >= 4
    if p.leading_coeff().is_neg() {
        let ce = find_negative_probe(p, budget)?;
        let val = p.eval(&ce, budget)?;
        return Ok(InequalityProof::Refuted {
            counterexample: ce.clone(),
            value: val.clone(),
            explanation: format!("negative leading coefficient: p({ce}) = {val} < 0"),
        });
    }

    // Check exact square via factorization: all factor multiplicities even
    let fact = p.factor_over_q(budget)?;
    if !fact.factors.is_empty() && fact.factors.iter().all(|(_, m)| m % 2 == 0) {
        let mut root_poly = UniPoly::constant(ExactRat::one());
        for (f, m) in &fact.factors {
            root_poly = root_poly.mul(&f.pow_u32(m / 2, budget)?, budget)?;
        }
        return Ok(InequalityProof::Proved {
            certificate: vec![SosTerm {
                coeff: fact.content.clone(),
                poly: root_poly.clone(),
            }],
            explanation: format!(
                "perfect square: {}*({})^2 >= 0",
                fact.content,
                root_poly.format_plain("x")
            ),
        });
    }

    // Biquadratic SOS completion: a*x^4 + b*x^2 + c
    if deg == 4 && p.coeffs[1].is_zero() && p.coeffs[3].is_zero() {
        let a = &p.coeffs[4];
        let b = &p.coeffs[2];
        let c = &p.coeffs[0];
        let h = b.div(&ExactRat::from_i32(2).mul(a, budget)?, budget)?;
        let rem = c.sub(&a.mul(&h, budget)?.mul(&h, budget)?, budget)?;
        if !rem.is_neg() {
            let mut cert = vec![SosTerm {
                coeff: a.clone(),
                poly: UniPoly::from_coeffs(vec![h.clone(), ExactRat::zero(), ExactRat::one()]),
            }];
            if !rem.is_zero() {
                cert.push(SosTerm {
                    coeff: rem.clone(),
                    poly: UniPoly::constant(ExactRat::one()),
                });
            }
            return Ok(InequalityProof::Proved {
                certificate: cert,
                explanation: format!("biquadratic SOS: {a}*(x^2 + {h})^2 + {rem} >= 0"),
            });
        }
    }

    // Try finding a concrete negative point via probes
    if let Ok(ce) = find_negative_probe_opt(p, budget)
        && let Some(x0) = ce
    {
        let val = p.eval(&x0, budget)?;
        return Ok(InequalityProof::Refuted {
            counterexample: x0.clone(),
            value: val.clone(),
            explanation: format!("counterexample x = {x0} gives p({x0}) = {val} < 0"),
        });
    }

    Err(QedxError::DomainError(
        "higher-degree polynomial could not be certified via elementary SOS in v0.2",
    ))
}

/// Verify Cauchy-Schwarz inequality `(u · v)^2 <= |u|^2 * |v|^2` and return
/// `(lhs, rhs, lagrange_gap)` where `rhs - lhs == lagrange_gap >= 0`.
pub fn prove_cauchy_schwarz(
    u: &[ExactRat],
    v: &[ExactRat],
    budget: &mut Budget,
) -> QedxResult<(ExactRat, ExactRat, ExactRat)> {
    if u.len() != v.len() {
        return Err(QedxError::InvalidExpression(
            "Cauchy-Schwarz vectors must have equal length",
        ));
    }
    let mut dot = ExactRat::zero();
    let mut u2 = ExactRat::zero();
    let mut v2 = ExactRat::zero();
    for (ui, vi) in u.iter().zip(v.iter()) {
        dot = dot.add(&ui.mul(vi, budget)?, budget)?;
        u2 = u2.add(&ui.mul(ui, budget)?, budget)?;
        v2 = v2.add(&vi.mul(vi, budget)?, budget)?;
    }
    let lhs = dot.mul(&dot, budget)?;
    let rhs = u2.mul(&v2, budget)?;

    let mut lagrange = ExactRat::zero();
    for i in 0..u.len() {
        for j in (i + 1)..u.len() {
            let det = u[i].mul(&v[j], budget)?.sub(&u[j].mul(&v[i], budget)?, budget)?;
            lagrange = lagrange.add(&det.mul(&det, budget)?, budget)?;
        }
    }
    if rhs.sub(&lhs, budget)? != lagrange {
        return Err(QedxError::ProofVerificationFailed {
            step_id: 0,
            reason: "Lagrange identity verification failed",
        });
    }
    Ok((lhs, rhs, lagrange))
}

/// Prove by mathematical induction that `sum_{k=1}^n term_f(k) == closed_f(n)` for all integers `n >= 1`.
pub fn prove_sum_induction(
    term_f: &UniPoly,
    closed_f: &UniPoly,
    budget: &mut Budget,
) -> QedxResult<InductionProof> {
    let one = ExactRat::one();
    let lhs_base = term_f.eval(&one, budget)?;
    let rhs_base = closed_f.eval(&one, budget)?;
    if lhs_base != rhs_base {
        return Ok(InductionProof {
            valid: false,
            base_case_note: format!("Base case n=1 FAILED: LHS={lhs_base} != RHS={rhs_base}"),
            inductive_step_note: String::from("Skipped due to base case failure"),
            counterexample_n: Some(1),
        });
    }

    let step_rhs = closed_f.shift_plus_one(budget)?.sub(closed_f, budget)?;
    let step_lhs = term_f.shift_plus_one(budget)?;
    if step_rhs != step_lhs {
        // Find concrete n >= 2 where F(n) - F(n-1) != f(n)
        let mut ce = 2i64;
        for cand in 2..=10 {
            let r = ExactRat::from_i64(cand);
            let prev = ExactRat::from_i64(cand - 1);
            let diff = closed_f.eval(&r, budget)?.sub(&closed_f.eval(&prev, budget)?, budget)?;
            if diff != term_f.eval(&r, budget)? {
                ce = cand;
                break;
            }
        }
        return Ok(InductionProof {
            valid: false,
            base_case_note: format!("Base case n=1 holds: {lhs_base} == {rhs_base}"),
            inductive_step_note: format!(
                "Inductive step FAILED: F(n+1)-F(n) = {} != f(n+1) = {}",
                step_rhs.format_plain("n"),
                step_lhs.format_plain("n")
            ),
            counterexample_n: Some(ce),
        });
    }

    Ok(InductionProof {
        valid: true,
        base_case_note: format!("Base case n=1 holds: {lhs_base} == {rhs_base}"),
        inductive_step_note: format!(
            "Inductive step holds identically: F(n+1) - F(n) == f(n+1) == {}",
            step_lhs.format_plain("n")
        ),
        counterexample_n: None,
    })
}

fn find_negative_probe(p: &UniPoly, budget: &mut Budget) -> QedxResult<ExactRat> {
    if let Some(x) = find_negative_probe_opt(p, budget)? {
        return Ok(x);
    }
    Err(QedxError::DomainError("failed to find negative probe"))
}

fn find_negative_probe_opt(p: &UniPoly, budget: &mut Budget) -> QedxResult<Option<ExactRat>> {
    let probes = [0i64, 1, -1, 2, -2, 3, -3, 10, -10, 100, -100, 1000, -1000, 100_000, -100_000];
    for x in probes {
        let r = ExactRat::from_i64(x);
        if p.eval(&r, budget)?.is_neg() {
            return Ok(Some(r));
        }
    }
    for n in [-5i32, -3, -1, 1, 3, 5] {
        for d in [2u32, 4] {
            let r = ExactRat::Small(n, d);
            if p.eval(&r, budget)?.is_neg() {
                return Ok(Some(r));
            }
        }
    }
    Ok(None)
}
