use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use qedx_core::{
    Budget, ConstKind, ExactRat, ExprArena, ExprId, ExprNode, QedxError, UnaryOp, catalan,
    combinations, mod_euclid, permutations,
};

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
        mode,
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
    mode: ParseMode,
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
        let base = self.parse_postfix()?;
        if let Some(tok) = self.peek()
            && matches!(tok.kind, TokenKind::Caret)
        {
            self.pos += 1;
            let exp = self.parse_unary()?;
            return Ok(self.arena.pow(base, exp, self.budget)?);
        }
        Ok(base)
    }

    fn parse_postfix(&mut self) -> Result<ExprId, ParseExprError> {
        let mut node = self.parse_primary()?;
        while let Some(tok) = self.peek()
            && matches!(tok.kind, TokenKind::Bang)
        {
            self.pos += 1;
            node = self.arena.unary(UnaryOp::Factorial, node, self.budget)?;
        }
        Ok(node)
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
            TokenKind::Pipe => {
                let inner = self.parse_add()?;
                match self.next_tok() {
                    Some(Token {
                        kind: TokenKind::Pipe,
                        ..
                    }) => Ok(self.arena.unary(UnaryOp::Abs, inner, self.budget)?),
                    Some(other) => Err(ParseExprError::Syntax(ParseError {
                        pos: other.pos,
                        message: String::from("expected closing '|'"),
                    })),
                    None => Err(ParseExprError::Syntax(ParseError {
                        pos: self.eof_pos(),
                        message: String::from("unclosed '|'"),
                    })),
                }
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
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
                    if name == "log" {
                        self.pos += 1;
                        let first = self.parse_rel()?;
                        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Comma)) {
                            self.pos += 1;
                            let second = self.parse_rel()?;
                            self.expect_rparen(&name)?;
                            return self.build_log_base(first, second);
                        }
                        self.expect_rparen(&name)?;
                        return Ok(self.arena.unary(UnaryOp::Log10, first, self.budget)?);
                    }
                    if matches!(name.as_str(), "comb" | "perm" | "mod") {
                        self.pos += 1;
                        let a = self.parse_rel()?;
                        match self.next_tok() {
                            Some(Token {
                                kind: TokenKind::Comma,
                                ..
                            }) => {}
                            Some(other) => {
                                return Err(ParseExprError::Syntax(ParseError {
                                    pos: other.pos,
                                    message: format!("expected ',' in {name}(a, b)"),
                                }));
                            }
                            None => {
                                return Err(ParseExprError::Syntax(ParseError {
                                    pos: self.eof_pos(),
                                    message: format!("unclosed '{name}('"),
                                }));
                            }
                        }
                        let b = self.parse_rel()?;
                        self.expect_rparen(&name)?;
                        return match name.as_str() {
                            "comb" => self.build_comb(a, b),
                            "perm" => self.build_perm(a, b),
                            "mod" => self.build_mod(a, b),
                            _ => unreachable!(),
                        };
                    }
                    if name == "catalan" {
                        self.pos += 1;
                        let n = self.parse_rel()?;
                        self.expect_rparen(&name)?;
                        return self.build_catalan(n);
                    }
                    if let Some(op) = unary_func_by_name(&name) {
                        self.pos += 1;
                        let arg = self.parse_rel()?;
                        self.expect_rparen(&name)?;
                        return Ok(self.arena.unary(op, arg, self.budget)?);
                    }
                    if self.mode == ParseMode::Strict {
                        return Err(ParseExprError::Syntax(ParseError {
                            pos: tok.pos,
                            message: format!("unknown function '{name}(...)'"),
                        }));
                    }
                }
                // Handle `sin^2(x)` notation for known unary functions + `log`
                let unary_opt = if name == "log" {
                    Some(UnaryOp::Log10)
                } else {
                    unary_func_by_name(&name)
                };
                if let Some(op) = unary_opt
                    && matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Caret))
                {
                    self.pos += 1;
                    let exp = self.parse_unary()?;
                    if self.mode == ParseMode::Lenient
                        && matches!(self.peek().map(|t| &t.kind), Some(TokenKind::Star))
                        && matches!(
                            self.tokens.get(self.pos + 1).map(|t| &t.kind),
                            Some(TokenKind::LParen)
                        )
                    {
                        self.pos += 1;
                    }
                    if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
                        self.pos += 1;
                        let arg = self.parse_rel()?;
                        self.expect_rparen(&name)?;
                        let call = self.arena.unary(op, arg, self.budget)?;
                        return Ok(self.arena.pow(call, exp, self.budget)?);
                    }
                    return Err(ParseExprError::Syntax(ParseError {
                        pos: tok.pos,
                        message: format!("expected '({name})' argument after '{name}^...'"),
                    }));
                }
                // Handle bare function identifier without `(` (e.g. `sin x` in Lenient vs error in Strict)
                if unary_opt.is_some()
                    || matches!(name.as_str(), "comb" | "perm" | "mod" | "catalan")
                {
                    if self.mode == ParseMode::Lenient
                        && let Some(op) = unary_opt
                        && matches!(
                            self.peek().map(|t| &t.kind),
                            Some(
                                TokenKind::Ident(_)
                                    | TokenKind::Number(_)
                                    | TokenKind::LParen
                                    | TokenKind::Pipe
                                    | TokenKind::Plus
                                    | TokenKind::Minus
                            )
                        )
                    {
                        let arg = self.parse_unary()?;
                        return Ok(self.arena.unary(op, arg, self.budget)?);
                    }
                    return Err(ParseExprError::Syntax(ParseError {
                        pos: tok.pos,
                        message: format!("function '{name}' requires parentheses"),
                    }));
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

    fn expect_rparen(&mut self, name: &str) -> Result<(), ParseExprError> {
        match self.next_tok() {
            Some(Token {
                kind: TokenKind::RParen,
                ..
            }) => Ok(()),
            Some(other) => Err(ParseExprError::Syntax(ParseError {
                pos: other.pos,
                message: format!("expected ')' after {name}(...)"),
            })),
            None => Err(ParseExprError::Syntax(ParseError {
                pos: self.eof_pos(),
                message: format!("unclosed '{name}('"),
            })),
        }
    }

    fn build_log_base(&mut self, base: ExprId, arg: ExprId) -> Result<ExprId, ParseExprError> {
        if let ExprNode::Rat(r) = self.arena.node(base).clone() {
            if r == ExactRat::from_i32(10) {
                return Ok(self.arena.unary(UnaryOp::Log10, arg, self.budget)?);
            }
            if r == ExactRat::from_i32(2) {
                return Ok(self.arena.unary(UnaryOp::Log2, arg, self.budget)?);
            }
        }
        let ln_arg = self.arena.unary(UnaryOp::Ln, arg, self.budget)?;
        let ln_base = self.arena.unary(UnaryOp::Ln, base, self.budget)?;
        Ok(self.arena.div(ln_arg, ln_base, self.budget)?)
    }

    fn extract_u32_rat(&self, id: ExprId) -> Option<u32> {
        if let ExprNode::Rat(r) = self.arena.node(id)
            && r.is_int()
            && !r.is_neg()
        {
            return r.num().to_i64().and_then(|v| u32::try_from(v).ok());
        }
        None
    }

    fn build_comb(&mut self, n: ExprId, k: ExprId) -> Result<ExprId, ParseExprError> {
        if let (Some(nv), Some(kv)) = (self.extract_u32_rat(n), self.extract_u32_rat(k))
            && nv <= 5000
            && kv <= 5000
        {
            let val = combinations(nv, kv, self.budget)?;
            return Ok(self.arena.exact_int(val, self.budget)?);
        }
        let n_fac = self.arena.unary(UnaryOp::Factorial, n, self.budget)?;
        let k_fac = self.arena.unary(UnaryOp::Factorial, k, self.budget)?;
        let n_minus_k = self.arena.sub(n, k, self.budget)?;
        let nmk_fac = self.arena.unary(UnaryOp::Factorial, n_minus_k, self.budget)?;
        let den = self.arena.mul(vec![k_fac, nmk_fac], self.budget)?;
        Ok(self.arena.div(n_fac, den, self.budget)?)
    }

    fn build_perm(&mut self, n: ExprId, k: ExprId) -> Result<ExprId, ParseExprError> {
        if let (Some(nv), Some(kv)) = (self.extract_u32_rat(n), self.extract_u32_rat(k))
            && nv <= 5000
            && kv <= 5000
        {
            let val = permutations(nv, kv, self.budget)?;
            return Ok(self.arena.exact_int(val, self.budget)?);
        }
        let n_fac = self.arena.unary(UnaryOp::Factorial, n, self.budget)?;
        let n_minus_k = self.arena.sub(n, k, self.budget)?;
        let nmk_fac = self.arena.unary(UnaryOp::Factorial, n_minus_k, self.budget)?;
        Ok(self.arena.div(n_fac, nmk_fac, self.budget)?)
    }

    fn build_catalan(&mut self, n: ExprId) -> Result<ExprId, ParseExprError> {
        if let Some(nv) = self.extract_u32_rat(n)
            && nv <= 1000
        {
            let val = catalan(nv, self.budget)?;
            return Ok(self.arena.exact_int(val, self.budget)?);
        }
        let two = self.arena.int(2, self.budget)?;
        let one = self.arena.int(1, self.budget)?;
        let two_n = self.arena.mul(vec![two, n], self.budget)?;
        let num = self.arena.unary(UnaryOp::Factorial, two_n, self.budget)?;
        let n_plus_1 = self.arena.add(vec![n, one], self.budget)?;
        let f1 = self.arena.unary(UnaryOp::Factorial, n_plus_1, self.budget)?;
        let f2 = self.arena.unary(UnaryOp::Factorial, n, self.budget)?;
        let den = self.arena.mul(vec![f1, f2], self.budget)?;
        Ok(self.arena.div(num, den, self.budget)?)
    }

    fn build_mod(&mut self, a: ExprId, m: ExprId) -> Result<ExprId, ParseExprError> {
        if let (ExprNode::Rat(ar), ExprNode::Rat(mr)) =
            (self.arena.node(a).clone(), self.arena.node(m).clone())
            && ar.is_int()
            && mr.is_int()
        {
            if mr.is_zero() {
                return Err(ParseExprError::Core(QedxError::DivisionByZero));
            }
            let val = mod_euclid(&ar.num(), &mr.num(), self.budget)?;
            return Ok(self.arena.exact_int(val, self.budget)?);
        }
        let quot = self.arena.div(a, m, self.budget)?;
        let fl = self.arena.unary(UnaryOp::Floor, quot, self.budget)?;
        let prod = self.arena.mul(vec![m, fl], self.budget)?;
        Ok(self.arena.sub(a, prod, self.budget)?)
    }
}

fn unary_func_by_name(name: &str) -> Option<UnaryOp> {
    match name {
        "sqrt" => Some(UnaryOp::Sqrt),
        "abs" => Some(UnaryOp::Abs),
        "factorial" => Some(UnaryOp::Factorial),
        "sin" => Some(UnaryOp::Sin),
        "cos" => Some(UnaryOp::Cos),
        "tan" => Some(UnaryOp::Tan),
        "sec" => Some(UnaryOp::Sec),
        "csc" => Some(UnaryOp::Csc),
        "cot" => Some(UnaryOp::Cot),
        "asin" | "arcsin" => Some(UnaryOp::Asin),
        "acos" | "arccos" => Some(UnaryOp::Acos),
        "atan" | "arctan" => Some(UnaryOp::Atan),
        "sinh" => Some(UnaryOp::Sinh),
        "cosh" => Some(UnaryOp::Cosh),
        "tanh" => Some(UnaryOp::Tanh),
        "asinh" | "arcsinh" => Some(UnaryOp::Asinh),
        "acosh" | "arccosh" => Some(UnaryOp::Acosh),
        "atanh" | "arctanh" => Some(UnaryOp::Atanh),
        "ln" => Some(UnaryOp::Ln),
        "log10" => Some(UnaryOp::Log10),
        "log2" => Some(UnaryOp::Log2),
        "exp" => Some(UnaryOp::Exp),
        "floor" => Some(UnaryOp::Floor),
        "ceil" => Some(UnaryOp::Ceil),
        "round" => Some(UnaryOp::Round),
        "sign" | "sgn" => Some(UnaryOp::Sign),
        _ => None,
    }
}
