use alloc::boxed::Box;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec;
use alloc::vec::Vec;

use crate::rat::{TcbRat, parse_decimal_or_int};

/// Minimal, isolated AST for `qedx-tcb`. Completely independent from `qedx-core::ExprNode`.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
pub enum TcbTerm {
    Rat(TcbRat),
    Var(String),
    Neg(Box<TcbTerm>),
    Add(Vec<TcbTerm>),
    Mul(Vec<TcbTerm>),
    Pow(Box<TcbTerm>, u32),
    App(String, Vec<TcbTerm>),
}

impl TcbTerm {
    pub fn rat_i64(n: i64) -> Self {
        Self::Rat(TcbRat::from_i64(n))
    }

    pub fn var(name: &str) -> Self {
        Self::Var(name.to_string())
    }

    #[allow(clippy::should_implement_trait)]
    pub fn add(lhs: Self, rhs: Self) -> Self {
        Self::Add(vec![lhs, rhs])
    }

    #[allow(clippy::should_implement_trait)]
    pub fn sub(lhs: Self, rhs: Self) -> Self {
        Self::Add(vec![lhs, Self::Neg(Box::new(rhs))])
    }

    #[allow(clippy::should_implement_trait)]
    pub fn mul(lhs: Self, rhs: Self) -> Self {
        Self::Mul(vec![lhs, rhs])
    }

    pub fn pow(base: Self, exp: u32) -> Self {
        Self::Pow(Box::new(base), exp)
    }

    pub fn app(name: &str, args: Vec<Self>) -> Self {
        Self::App(name.to_string(), args)
    }

    /// Evaluate pure rational sub-terms where possible without algebraic identities.
    pub fn as_const_rat(&self) -> Option<TcbRat> {
        match self {
            Self::Rat(r) => Some(r.clone()),
            Self::Neg(inner) => Some(inner.as_const_rat()?.neg()),
            Self::Add(items) => {
                let mut acc = TcbRat::zero();
                for it in items {
                    acc = acc.add(&it.as_const_rat()?);
                }
                Some(acc)
            }
            Self::Mul(items) => {
                let mut acc = TcbRat::one();
                for it in items {
                    acc = acc.mul(&it.as_const_rat()?);
                }
                Some(acc)
            }
            Self::Pow(base, exp) => Some(base.as_const_rat()?.pow_u32(*exp)),
            Self::Var(_) | Self::App(_, _) => None,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
enum Tok {
    Num(String),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    LParen,
    RParen,
    Comma,
}

fn tokenize(input: &str) -> Result<Vec<Tok>, String> {
    let bytes = input.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        match b {
            b'+' => {
                out.push(Tok::Plus);
                i += 1;
            }
            b'-' => {
                out.push(Tok::Minus);
                i += 1;
            }
            b'*' => {
                out.push(Tok::Star);
                i += 1;
            }
            b'/' => {
                out.push(Tok::Slash);
                i += 1;
            }
            b'^' => {
                out.push(Tok::Caret);
                i += 1;
            }
            b'(' => {
                out.push(Tok::LParen);
                i += 1;
            }
            b')' => {
                out.push(Tok::RParen);
                i += 1;
            }
            b',' => {
                out.push(Tok::Comma);
                i += 1;
            }
            b'0'..=b'9' => {
                let start = i;
                let mut seen_dot = false;
                while i < bytes.len() {
                    if bytes[i].is_ascii_digit() {
                        i += 1;
                    } else if bytes[i] == b'.' && !seen_dot {
                        seen_dot = true;
                        i += 1;
                    } else {
                        break;
                    }
                }
                out.push(Tok::Num(input[start..i].to_string()));
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                while i < bytes.len()
                    && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_')
                {
                    i += 1;
                }
                out.push(Tok::Ident(input[start..i].to_string()));
            }
            _ => {
                return Err(format!("unexpected character '{}' at byte {i}", b as char));
            }
        }
    }
    Ok(out)
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn parse_add(&mut self) -> Result<TcbTerm, String> {
        let mut lhs = self.parse_mul()?;
        while let Some(tok) = self.peek() {
            match tok {
                Tok::Plus => {
                    self.next();
                    let rhs = self.parse_mul()?;
                    lhs = TcbTerm::add(lhs, rhs);
                }
                Tok::Minus => {
                    self.next();
                    let rhs = self.parse_mul()?;
                    lhs = TcbTerm::sub(lhs, rhs);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<TcbTerm, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            match self.peek() {
                Some(Tok::Star) => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    lhs = TcbTerm::mul(lhs, rhs);
                }
                Some(Tok::Slash) => {
                    self.next();
                    let rhs = self.parse_unary()?;
                    if let Some(r) = rhs.as_const_rat() {
                        if r.is_zero() {
                            return Err(String::from("division by zero"));
                        }
                        let inv = TcbRat::one()
                            .div(&r)
                            .ok_or_else(|| String::from("division by zero"))?;
                        lhs = TcbTerm::mul(lhs, TcbTerm::Rat(inv));
                    } else {
                        lhs = TcbTerm::mul(lhs, TcbTerm::app("recip", vec![rhs]));
                    }
                }
                // Support benign implicit multiplication before '(' or identifier, e.g. `2x`, `3(x+1)`
                Some(Tok::Ident(_)) | Some(Tok::LParen) => {
                    let rhs = self.parse_unary()?;
                    lhs = TcbTerm::mul(lhs, rhs);
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<TcbTerm, String> {
        match self.peek() {
            Some(Tok::Minus) => {
                self.next();
                Ok(TcbTerm::Neg(Box::new(self.parse_unary()?)))
            }
            Some(Tok::Plus) => {
                self.next();
                self.parse_unary()
            }
            _ => self.parse_pow(),
        }
    }

    fn parse_pow(&mut self) -> Result<TcbTerm, String> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(Tok::Caret)) {
            self.next();
            let exp_term = self.parse_unary()?;
            let Some(r) = exp_term.as_const_rat() else {
                return Err(String::from("exponent must be a non-negative integer constant"));
            };
            if !r.den.is_one() || r.num.is_negative() {
                // Allow negative integer exponent `-k` by rewriting to `recip(base)^k`.
                if r.den.is_one() && r.num.is_negative() {
                    let abs_s = r.num.abs().to_string();
                    let e: u32 = abs_s
                        .parse()
                        .map_err(|_| String::from("exponent overflow"))?;
                    return Ok(TcbTerm::pow(TcbTerm::app("recip", vec![base]), e));
                }
                return Err(String::from("exponent must be an integer constant"));
            }
            let e: u32 = r
                .num
                .to_string()
                .parse()
                .map_err(|_| String::from("exponent overflow"))?;
            if e > 256 {
                return Err(String::from("exponent exceeds TCB degree bound 256"));
            }
            return Ok(TcbTerm::pow(base, e));
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<TcbTerm, String> {
        match self.next() {
            Some(Tok::Num(n)) => {
                let r = parse_decimal_or_int(&n)
                    .ok_or_else(|| format!("invalid numeric literal '{n}'"))?;
                Ok(TcbTerm::Rat(r))
            }
            Some(Tok::Ident(name)) => {
                if matches!(self.peek(), Some(Tok::LParen)) {
                    self.next();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        loop {
                            args.push(self.parse_add()?);
                            match self.peek() {
                                Some(Tok::Comma) => {
                                    self.next();
                                }
                                Some(Tok::RParen) => break,
                                _ => return Err(String::from("expected ',' or ')' in function call")),
                            }
                        }
                    }
                    if !matches!(self.next(), Some(Tok::RParen)) {
                        return Err(String::from("unclosed '('"));
                    }
                    Ok(TcbTerm::App(name, args))
                } else {
                    Ok(TcbTerm::Var(name))
                }
            }
            Some(Tok::LParen) => {
                let inner = self.parse_add()?;
                if !matches!(self.next(), Some(Tok::RParen)) {
                    return Err(String::from("missing closing ')'"));
                }
                Ok(inner)
            }
            Some(other) => Err(format!("unexpected token {other:?}")),
            None => Err(String::from("unexpected end of expression")),
        }
    }
}

/// Parse an ASCII mathematical expression into a `TcbTerm`.
pub fn parse_tcb_term(input: &str) -> Result<TcbTerm, String> {
    let toks = tokenize(input)?;
    if toks.is_empty() {
        return Err(String::from("empty expression"));
    }
    let mut parser = Parser { toks, pos: 0 };
    let term = parser.parse_add()?;
    if parser.pos != parser.toks.len() {
        return Err(format!(
            "trailing unparsed token at index {}",
            parser.pos
        ));
    }
    Ok(term)
}
