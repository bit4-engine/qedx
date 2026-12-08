use alloc::boxed::Box;
use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::rat::TcbRat;
use crate::term::TcbTerm;

/// Atomic indeterminate inside a canonical TCB polynomial.
/// Function applications (`sqrt(x^2)`, `sin(x)`, etc.) stay opaque and are
/// NEVER algebraically conflated with bare variables.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum Atom {
    Var(String),
    App(String, Vec<TcbPoly>),
}

/// Canonical sparse multivariate polynomial / Laurent ring over `TcbRat`.
/// Each key is a sorted monomial `(Atom, exponent >= 1)`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub struct TcbPoly {
    pub terms: BTreeMap<BTreeMap<Atom, u32>, TcbRat>,
}

impl TcbPoly {
    pub fn zero() -> Self {
        Self {
            terms: BTreeMap::new(),
        }
    }

    pub fn from_rat(r: TcbRat) -> Self {
        let mut terms = BTreeMap::new();
        if !r.is_zero() {
            terms.insert(BTreeMap::new(), r);
        }
        Self { terms }
    }

    pub fn from_atom(atom: Atom) -> Self {
        let mut mono = BTreeMap::new();
        mono.insert(atom, 1);
        let mut terms = BTreeMap::new();
        terms.insert(mono, TcbRat::one());
        Self { terms }
    }

    pub fn is_zero(&self) -> bool {
        self.terms.is_empty()
    }

    pub fn neg(&self) -> Self {
        let mut terms = BTreeMap::new();
        for (m, c) in &self.terms {
            terms.insert(m.clone(), c.neg());
        }
        Self { terms }
    }

    pub fn add(&self, rhs: &Self) -> Self {
        let mut out = self.terms.clone();
        for (m, c) in &rhs.terms {
            if let Some(prev) = out.get(m).cloned() {
                let sum = prev.add(c);
                if sum.is_zero() {
                    out.remove(m);
                } else {
                    out.insert(m.clone(), sum);
                }
            } else if !c.is_zero() {
                out.insert(m.clone(), c.clone());
            }
        }
        Self { terms: out }
    }

    pub fn sub(&self, rhs: &Self) -> Self {
        self.add(&rhs.neg())
    }

    pub fn mul(&self, rhs: &Self) -> Self {
        if self.is_zero() || rhs.is_zero() {
            return Self::zero();
        }
        let mut out: BTreeMap<BTreeMap<Atom, u32>, TcbRat> = BTreeMap::new();
        for (m1, c1) in &self.terms {
            for (m2, c2) in &rhs.terms {
                let c = c1.mul(c2);
                if c.is_zero() {
                    continue;
                }
                let mut m = m1.clone();
                for (atom, &exp) in m2 {
                    *m.entry(atom.clone()).or_insert(0) += exp;
                }
                if let Some(prev) = out.get(&m).cloned() {
                    let sum = prev.add(&c);
                    if sum.is_zero() {
                        out.remove(&m);
                    } else {
                        out.insert(m, sum);
                    }
                } else {
                    out.insert(m, c);
                }
            }
        }
        Self { terms: out }
    }

    pub fn pow_u32(&self, mut exp: u32) -> Self {
        let mut base = self.clone();
        let mut acc = Self::from_rat(TcbRat::one());
        while exp > 0 {
            if exp & 1 == 1 {
                acc = acc.mul(&base);
            }
            exp >>= 1;
            if exp > 0 {
                base = base.mul(&base);
            }
        }
        acc
    }
}

/// Expand a `TcbTerm` strictly using ring axioms (associativity, commutativity, distributivity).
pub fn expand_to_poly(term: &TcbTerm) -> TcbPoly {
    match term {
        TcbTerm::Rat(r) => TcbPoly::from_rat(r.clone()),
        TcbTerm::Var(name) => TcbPoly::from_atom(Atom::Var(name.clone())),
        TcbTerm::Neg(inner) => expand_to_poly(inner).neg(),
        TcbTerm::Add(items) => {
            let mut acc = TcbPoly::zero();
            for it in items {
                acc = acc.add(&expand_to_poly(it));
            }
            acc
        }
        TcbTerm::Mul(items) => {
            let mut acc = TcbPoly::from_rat(TcbRat::one());
            for it in items {
                acc = acc.mul(&expand_to_poly(it));
            }
            acc
        }
        TcbTerm::Pow(base, exp) => expand_to_poly(base).pow_u32(*exp),
        TcbTerm::App(name, args) => {
            let norm_args = args.iter().map(expand_to_poly).collect();
            TcbPoly::from_atom(Atom::App(name.clone(), norm_args))
        }
    }
}

pub fn poly_eq(lhs: &TcbTerm, rhs: &TcbTerm) -> bool {
    expand_to_poly(lhs) == expand_to_poly(rhs)
}

/// Independent, axiom-checked formal derivative `d(term)/d(var)`.
/// Supports polynomial terms and elementary functions `sin`, `cos`, `exp`, `ln`, `sqrt`, `recip`.
pub fn diff_term(term: &TcbTerm, var: &str) -> Result<TcbTerm, String> {
    match term {
        TcbTerm::Rat(_) => Ok(TcbTerm::rat_i64(0)),
        TcbTerm::Var(name) => {
            if name == var {
                Ok(TcbTerm::rat_i64(1))
            } else {
                Ok(TcbTerm::rat_i64(0))
            }
        }
        TcbTerm::Neg(inner) => Ok(TcbTerm::Neg(Box::new(diff_term(inner, var)?))),
        TcbTerm::Add(items) => {
            let mut derivs = Vec::with_capacity(items.len());
            for it in items {
                derivs.push(diff_term(it, var)?);
            }
            Ok(TcbTerm::Add(derivs))
        }
        TcbTerm::Mul(items) => {
            if items.is_empty() {
                return Ok(TcbTerm::rat_i64(0));
            }
            let mut sum_terms = Vec::with_capacity(items.len());
            for (i, item) in items.iter().enumerate() {
                let di = diff_term(item, var)?;
                let mut prod = Vec::with_capacity(items.len());
                for (j, other) in items.iter().enumerate() {
                    if i == j {
                        prod.push(di.clone());
                    } else {
                        prod.push(other.clone());
                    }
                }
                sum_terms.push(TcbTerm::Mul(prod));
            }
            Ok(TcbTerm::Add(sum_terms))
        }
        TcbTerm::Pow(base, exp) => {
            if *exp == 0 {
                return Ok(TcbTerm::rat_i64(0));
            }
            let dbase = diff_term(base, var)?;
            if *exp == 1 {
                return Ok(dbase);
            }
            Ok(TcbTerm::Mul(vec![
                TcbTerm::rat_i64(*exp as i64),
                TcbTerm::pow((**base).clone(), exp - 1),
                dbase,
            ]))
        }
        TcbTerm::App(name, args) => {
            if args.len() != 1 {
                return Err(format!("TCB differentiation unsupported for {name} with {} args", args.len()));
            }
            let u = &args[0];
            let du = diff_term(u, var)?;
            let outer = match name.as_str() {
                "sin" => TcbTerm::app("cos", vec![u.clone()]),
                "cos" => TcbTerm::Neg(Box::new(TcbTerm::app("sin", vec![u.clone()]))),
                "exp" => TcbTerm::app("exp", vec![u.clone()]),
                "ln" => TcbTerm::app("recip", vec![u.clone()]),
                "sqrt" => TcbTerm::Mul(vec![
                    TcbTerm::Rat(TcbRat::new(
                        crate::rat::TcbInt::from_i64(1),
                        crate::rat::TcbInt::from_i64(2),
                    ).expect("2 != 0")),
                    TcbTerm::app("recip", vec![TcbTerm::app("sqrt", vec![u.clone()])]),
                ]),
                "recip" => {
                    // d(1/u) = -du * (1/u)^2
                    return Ok(TcbTerm::Neg(Box::new(TcbTerm::Mul(vec![
                        du,
                        TcbTerm::pow(TcbTerm::app("recip", vec![u.clone()]), 2),
                    ]))));
                }
                _ => {
                    // If independent of `var`, derivative of any opaque constant expression is 0.
                    if expand_to_poly(u) == expand_to_poly(u) && !term_mentions_var(u, var) {
                        return Ok(TcbTerm::rat_i64(0));
                    }
                    return Err(format!("TCB differentiation unsupported for '{name}'"));
                }
            };
            Ok(TcbTerm::mul(outer, du).to_owned())
        }
    }
}

fn term_mentions_var(term: &TcbTerm, var: &str) -> bool {
    match term {
        TcbTerm::Rat(_) => false,
        TcbTerm::Var(name) => name == var,
        TcbTerm::Neg(inner) | TcbTerm::Pow(inner, _) => term_mentions_var(inner, var),
        TcbTerm::Add(items) | TcbTerm::Mul(items) | TcbTerm::App(_, items) => {
            items.iter().any(|it| term_mentions_var(it, var))
        }
    }
}

trait ToOwnedTerm {
    fn to_owned(self) -> TcbTerm;
}

impl ToOwnedTerm for TcbTerm {
    fn to_owned(self) -> TcbTerm {
        self
    }
}

/// Format a `TcbPoly` cleanly for diagnostic errors.
pub fn format_tcb_poly(poly: &TcbPoly) -> String {
    if poly.is_zero() {
        return String::from("0");
    }
    let mut parts = Vec::new();
    for (mono, coeff) in &poly.terms {
        if mono.is_empty() {
            parts.push(coeff.to_string());
        } else {
            let mut factors = Vec::new();
            if !coeff.is_one() {
                factors.push(coeff.to_string());
            }
            for (atom, exp) in mono {
                let base = match atom {
                    Atom::Var(v) => v.clone(),
                    Atom::App(name, args) => {
                        let s_args: Vec<String> = args.iter().map(format_tcb_poly).collect();
                        format!("{name}({})", s_args.join(", "))
                    }
                };
                if *exp == 1 {
                    factors.push(base);
                } else {
                    factors.push(format!("{base}^{exp}"));
                }
            }
            parts.push(factors.join("*"));
        }
    }
    parts.join(" + ")
}
