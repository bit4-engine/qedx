use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use qedx_core::{Budget, ConstKind, ExactRat, ExprArena, ExprId, QedxError, UnaryOp};

use crate::lexer::{ParseError, ParseMode, Token, TokenKind, tokenize};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ParseExprError {
    Syntax(ParseError),
    Core(QedxError),
}

impl From<ParseError> for ParseExprError {
    fn from(e: ParseError) -> Self {
        Self::Syntax(e)
    }
}

impl From<QedxError> for ParseExprError {
    fn from(e: QedxError) -> Self {
        Self::Core(e)
    }
}

impl core::fmt::Display for ParseExprError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Syntax(e) => write!(f, "{e}"),
            Self::Core(e) => write!(f, "{e}"),
        }
    }
}

pub fn parse_expr(
    input: &str,
    mode: ParseMode,
    arena: &mut ExprArena,
    budget: &mut Budget,
) -> Result<ExprId, ParseExprError> {
    let tokens = tokenize(input, mode)?;
    if tokens.is_empty() {
        return Err(ParseExprError::Syntax(ParseError {
            pos: 0,
            message: String::from("empty expression"),
        }));
    }
    let mut parser = Parser {
        tokens,
        pos: 0,
        arena,
        budget,
    };
    let expr = parser.parse_rel()?;
    if let Some(extra) = parser.peek() {
        return Err(ParseExprError::Syntax(ParseError {
            pos: extra.pos,
            message: String::from("unexpected trailing tokens"),
        }));
    }
    Ok(expr)
}

struct Parser<'a> {
    tokens: Vec<Token>,
    pos: usize,
    arena: &'a mut ExprArena,
    budget: &'a mut Budget,
}

impl<'a> Parser<'a> {
    #[inline]
    fn peek(&self) -> Option<&Token> {
        self.tokens.get(self.pos)
    }

    #[inline]
    fn next_tok(&mut self) -> Option<Token> {
        let tok = self.tokens.get(self.pos).cloned();
        if tok.is_some() {
            self.pos += 1;
        }
        tok
    }

    #[inline]
    fn eof_pos(&self) -> usize {
        self.tokens.last().map_or(0, |t| t.pos + 1)
    }

    fn parse_rel(&mut self) -> Result<ExprId, ParseExprError> {
        let lhs = self.parse_add()?;
        if let Some(tok) = self.peek()
            && let TokenKind::Rel(op) = tok.kind {
                self.pos += 1;
                let rhs = self.parse_add()?;
                return Ok(self.arena.rel(op, lhs, rhs, self.budget)?);
            }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<ExprId, ParseExprError> {
        let mut terms = vec![self.parse_mul()?];
        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Plus => {
                    self.pos += 1;
                    terms.push(self.parse_mul()?);
                }
                TokenKind::Minus => {
                    self.pos += 1;
                    let rhs = self.parse_mul()?;
                    let neg_rhs = self.arena.neg(rhs, self.budget)?;
                    terms.push(neg_rhs);
                }
                _ => break,
            }
        }
        Ok(self.arena.add(terms, self.budget)?)
    }

    fn parse_mul(&mut self) -> Result<ExprId, ParseExprError> {
        let mut factors = vec![self.parse_unary()?];
        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Star => {
                    self.pos += 1;
                    factors.push(self.parse_unary()?);
                }
                TokenKind::Slash => {
                    self.pos += 1;
                    let rhs = self.parse_unary()?;
                    let minus_one = self.arena.int(-1, self.budget)?;
                    let inv = self.arena.pow(rhs, minus_one, self.budget)?;
                    factors.push(inv);
                }
                _ => break,
            }
        }
        Ok(self.arena.mul(factors, self.budget)?)
    }

    fn parse_unary(&mut self) -> Result<ExprId, ParseExprError> {
        if let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Minus => {
                    self.pos += 1;
                    let inner = self.parse_unary()?;
                    return Ok(self.arena.neg(inner, self.budget)?);
                }
                TokenKind::Plus => {
                    self.pos += 1;
                    return self.parse_unary();
                }
                _ => {}
            }
        }
        self.parse_power()
    }

    fn parse_power(&mut self) -> Result<ExprId, ParseExprError> {
        let base = self.parse_primary()?;
        if let Some(tok) = self.peek()
            && matches!(tok.kind, TokenKind::Caret) {
                self.pos += 1;
                let exp = self.parse_unary()?;
                return Ok(self.arena.pow(base, exp, self.budget)?);
            }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<ExprId, ParseExprError> {
        let Some(tok) = self.next_tok() else {
            return Err(ParseExprError::Syntax(ParseError {
                pos: self.eof_pos(),
                message: String::from("unexpected end of input"),
            }));
        };
        match tok.kind {
            TokenKind::Number(lit) => {
                let r = ExactRat::from_decimal_str(&lit, self.budget)?;
                Ok(self.arena.rat(r, self.budget)?)
            }
            TokenKind::LParen => {
                let inner = self.parse_rel()?;
                match self.next_tok() {
                    Some(Token {
                        kind: TokenKind::RParen,
                        ..
                    }) => Ok(inner),
                    Some(other) => Err(ParseExprError::Syntax(ParseError {
                        pos: other.pos,
                        message: String::from("expected closing ')'"),
                    })),
                    None => Err(ParseExprError::Syntax(ParseError {
                        pos: self.eof_pos(),
                        message: String::from("unclosed '('"),
                    })),
                }
            }
            TokenKind::Ident(name) => {
                if let Some(op) = unary_func_by_name(&name)
                    && matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
                        self.pos += 1;
                        let arg = self.parse_rel()?;
                        match self.next_tok() {
                            Some(Token {
                                kind: TokenKind::RParen,
                                ..
                            }) => return Ok(self.arena.unary(op, arg, self.budget)?),
                            Some(other) => {
                                return Err(ParseExprError::Syntax(ParseError {
                                    pos: other.pos,
                                    message: format!("expected ')' after {name}(...)"),
                                }));
                            }
                            None => {
                                return Err(ParseExprError::Syntax(ParseError {
                                    pos: self.eof_pos(),
                                    message: format!("unclosed '{name}('"),
                                }));
                            }
                        }
                    }
                    // Function name without '(' falls back to variable unless unambiguous
                match name.as_str() {
                    "pi" => Ok(self.arena.sym_const(ConstKind::Pi, self.budget)?),
                    "e" => Ok(self.arena.sym_const(ConstKind::E, self.budget)?),
                    "i" => Ok(self.arena.sym_const(ConstKind::ImagI, self.budget)?),
                    _ => Ok(self.arena.var(&name, self.budget)?),
                }
            }
            other => Err(ParseExprError::Syntax(ParseError {
                pos: tok.pos,
                message: format!("unexpected token '{other:?}'"),
            })),
        }
    }
}

fn unary_func_by_name(name: &str) -> Option<UnaryOp> {
    match name {
        "sqrt" => Some(UnaryOp::Sqrt),
        "abs" => Some(UnaryOp::Abs),
        "sin" => Some(UnaryOp::Sin),
        "cos" => Some(UnaryOp::Cos),
        "tan" => Some(UnaryOp::Tan),
        "asin" | "arcsin" => Some(UnaryOp::Asin),
        "acos" | "arccos" => Some(UnaryOp::Acos),
        "atan" | "arctan" => Some(UnaryOp::Atan),
        "sinh" => Some(UnaryOp::Sinh),
        "cosh" => Some(UnaryOp::Cosh),
        "tanh" => Some(UnaryOp::Tanh),
        "ln" => Some(UnaryOp::Ln),
        "exp" => Some(UnaryOp::Exp),
        _ => None,
    }
}
