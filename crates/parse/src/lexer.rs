use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;
use core::fmt;

use qedx_core::RelOp;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ParseMode {
    Strict,
    Lenient,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ParseError {
    pub pos: usize,
    pub message: String,
}

impl fmt::Display for ParseError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "ParseError at byte {}: {}", self.pos, self.message)
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TokenKind {
    Number(String),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    Caret,
    Bang,
    Pipe,
    Comma,
    LParen,
    RParen,
    Rel(RelOp),
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Token {
    pub kind: TokenKind,
    pub pos: usize,
}

pub fn tokenize(input: &str, mode: ParseMode) -> Result<Vec<Token>, ParseError> {
    let mut raw_tokens = Vec::new();
    tokenize_slice(input, 0, mode, &mut raw_tokens)?;

    if mode == ParseMode::Strict {
        return Ok(raw_tokens);
    }

    // Insert implicit multiplication tokens in Lenient mode.
    let mut out: Vec<Token> = Vec::with_capacity(raw_tokens.len() * 2);
    for tok in raw_tokens {
        if let Some(prev) = out.last()
            && needs_implicit_mul(&prev.kind, &tok.kind) {
                out.push(Token {
                    kind: TokenKind::Star,
                    pos: tok.pos,
                });
            }
        out.push(tok);
    }
    Ok(out)
}

fn is_func_name(name: &str) -> bool {
    matches!(
        name,
        "sqrt"
            | "abs"
            | "factorial"
            | "sin"
            | "cos"
            | "tan"
            | "sec"
            | "csc"
            | "cot"
            | "asin"
            | "acos"
            | "atan"
            | "arcsin"
            | "arccos"
            | "arctan"
            | "sinh"
            | "cosh"
            | "tanh"
            | "asinh"
            | "acosh"
            | "atanh"
            | "arcsinh"
            | "arccosh"
            | "arctanh"
            | "ln"
            | "log"
            | "log10"
            | "log2"
            | "exp"
            | "floor"
            | "ceil"
            | "round"
            | "sign"
            | "sgn"
            | "comb"
            | "perm"
            | "catalan"
            | "mod"
    )
}

fn needs_implicit_mul(prev: &TokenKind, next: &TokenKind) -> bool {
    let prev_ends_operand = matches!(
        prev,
        TokenKind::Number(_) | TokenKind::Ident(_) | TokenKind::RParen | TokenKind::Bang
    );
    if !prev_ends_operand {
        return false;
    }
    match (prev, next) {
        // `sqrt(x)` is a function call, not `sqrt * (x)`, and `sin x` is handled by the parser directly
        (TokenKind::Ident(name), TokenKind::LParen) if is_func_name(name) => false,
        (TokenKind::Ident(name), TokenKind::Ident(_) | TokenKind::Number(_))
            if is_func_name(name) =>
        {
            false
        }
        (_, TokenKind::Ident(_)) | (_, TokenKind::LParen) => true,
        (TokenKind::RParen, TokenKind::Number(_)) => true,
        _ => false,
    }
}

fn tokenize_slice(
    input: &str,
    base_offset: usize,
    mode: ParseMode,
    out: &mut Vec<Token>,
) -> Result<(), ParseError> {
    let bytes = input.as_bytes();
    let mut i = 0;

    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        let pos = base_offset + i;
        match b {
            b'+' => {
                out.push(Token {
                    kind: TokenKind::Plus,
                    pos,
                });
                i += 1;
            }
            b'-' => {
                out.push(Token {
                    kind: TokenKind::Minus,
                    pos,
                });
                i += 1;
            }
            b'*' => {
                out.push(Token {
                    kind: TokenKind::Star,
                    pos,
                });
                i += 1;
            }
            b'/' => {
                out.push(Token {
                    kind: TokenKind::Slash,
                    pos,
                });
                i += 1;
            }
            b'^' => {
                out.push(Token {
                    kind: TokenKind::Caret,
                    pos,
                });
                i += 1;
            }
            b'(' => {
                out.push(Token {
                    kind: TokenKind::LParen,
                    pos,
                });
                i += 1;
            }
            b')' => {
                out.push(Token {
                    kind: TokenKind::RParen,
                    pos,
                });
                i += 1;
            }
            b'{' if mode == ParseMode::Lenient => {
                out.push(Token {
                    kind: TokenKind::LParen,
                    pos,
                });
                i += 1;
            }
            b'}' if mode == ParseMode::Lenient => {
                out.push(Token {
                    kind: TokenKind::RParen,
                    pos,
                });
                i += 1;
            }
            b'=' => {
                out.push(Token {
                    kind: TokenKind::Rel(RelOp::Eq),
                    pos,
                });
                i += 1;
            }
            b'!' if i + 1 < bytes.len() && bytes[i + 1] == b'=' => {
                out.push(Token {
                    kind: TokenKind::Rel(RelOp::Ne),
                    pos,
                });
                i += 2;
            }
            b'!' => {
                out.push(Token {
                    kind: TokenKind::Bang,
                    pos,
                });
                i += 1;
            }
            b'|' => {
                out.push(Token {
                    kind: TokenKind::Pipe,
                    pos,
                });
                i += 1;
            }
            b',' => {
                out.push(Token {
                    kind: TokenKind::Comma,
                    pos,
                });
                i += 1;
            }
            b'<' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Token {
                        kind: TokenKind::Rel(RelOp::Le),
                        pos,
                    });
                    i += 2;
                } else {
                    out.push(Token {
                        kind: TokenKind::Rel(RelOp::Lt),
                        pos,
                    });
                    i += 1;
                }
            }
            b'>' => {
                if i + 1 < bytes.len() && bytes[i + 1] == b'=' {
                    out.push(Token {
                        kind: TokenKind::Rel(RelOp::Ge),
                        pos,
                    });
                    i += 2;
                } else {
                    out.push(Token {
                        kind: TokenKind::Rel(RelOp::Gt),
                        pos,
                    });
                    i += 1;
                }
            }
            b'\\' if mode == ParseMode::Lenient => {
                i += 1;
                let cmd_start = i;
                while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
                    i += 1;
                }
                let cmd = &input[cmd_start..i];
                match cmd {
                    "left" | "right" => {
                        // Skip sizing keyword; delimiter follows immediately
                    }
                    "cdot" | "times" => out.push(Token {
                        kind: TokenKind::Star,
                        pos,
                    }),
                    "div" => out.push(Token {
                        kind: TokenKind::Slash,
                        pos,
                    }),
                    "pi" => out.push(Token {
                        kind: TokenKind::Ident(String::from("pi")),
                        pos,
                    }),
                    "neq" => out.push(Token {
                        kind: TokenKind::Rel(RelOp::Ne),
                        pos,
                    }),
                    "le" | "leq" => out.push(Token {
                        kind: TokenKind::Rel(RelOp::Le),
                        pos,
                    }),
                    "ge" | "geq" => out.push(Token {
                        kind: TokenKind::Rel(RelOp::Ge),
                        pos,
                    }),
                    "boxed" | "operatorname" => {
                        let (inner, inner_off, next_i) = read_latex_arg(input, i, base_offset)?;
                        i = next_i;
                        if cmd == "boxed" {
                            out.push(Token {
                                kind: TokenKind::LParen,
                                pos,
                            });
                        }
                        tokenize_slice(inner, inner_off, mode, out)?;
                        if cmd == "boxed" {
                            out.push(Token {
                                kind: TokenKind::RParen,
                                pos: base_offset + i,
                            });
                        }
                    }
                    "lvert" | "rvert" => {
                        out.push(Token {
                            kind: TokenKind::Pipe,
                            pos,
                        });
                    }
                    "lfloor" => {
                        out.push(Token {
                            kind: TokenKind::Ident(String::from("floor")),
                            pos,
                        });
                        out.push(Token {
                            kind: TokenKind::LParen,
                            pos,
                        });
                    }
                    "rfloor" | "rceil" => {
                        out.push(Token {
                            kind: TokenKind::RParen,
                            pos,
                        });
                    }
                    "lceil" => {
                        out.push(Token {
                            kind: TokenKind::Ident(String::from("ceil")),
                            pos,
                        });
                        out.push(Token {
                            kind: TokenKind::LParen,
                            pos,
                        });
                    }
                    "binom" => {
                        let (n_str, n_off, i1) = read_latex_arg(input, i, base_offset)?;
                        let (k_str, k_off, i2) = read_latex_arg(input, i1, base_offset)?;
                        i = i2;
                        out.push(Token {
                            kind: TokenKind::Ident(String::from("comb")),
                            pos,
                        });
                        out.push(Token {
                            kind: TokenKind::LParen,
                            pos,
                        });
                        tokenize_slice(n_str, n_off, mode, out)?;
                        out.push(Token {
                            kind: TokenKind::Comma,
                            pos: k_off,
                        });
                        tokenize_slice(k_str, k_off, mode, out)?;
                        out.push(Token {
                            kind: TokenKind::RParen,
                            pos: base_offset + i,
                        });
                    }
                    "log" => {
                        let mut j = i;
                        while j < bytes.len() && bytes[j].is_ascii_whitespace() {
                            j += 1;
                        }
                        if j < bytes.len() && bytes[j] == b'_' {
                            let (base_str, base_off, i1) =
                                read_latex_arg(input, j + 1, base_offset)?;
                            i = i1;
                            let trimmed = base_str.trim();
                            if trimmed == "10" {
                                out.push(Token {
                                    kind: TokenKind::Ident(String::from("log10")),
                                    pos,
                                });
                            } else if trimmed == "2" {
                                out.push(Token {
                                    kind: TokenKind::Ident(String::from("log2")),
                                    pos,
                                });
                            } else {
                                let (arg_str, arg_off, i2) =
                                    read_latex_log_arg(input, i, base_offset)?;
                                i = i2;
                                out.push(Token {
                                    kind: TokenKind::Ident(String::from("log")),
                                    pos,
                                });
                                out.push(Token {
                                    kind: TokenKind::LParen,
                                    pos: base_off,
                                });
                                tokenize_slice(base_str, base_off, mode, out)?;
                                out.push(Token {
                                    kind: TokenKind::Comma,
                                    pos: arg_off,
                                });
                                tokenize_slice(arg_str, arg_off, mode, out)?;
                                out.push(Token {
                                    kind: TokenKind::RParen,
                                    pos: base_offset + i,
                                });
                            }
                        } else {
                            out.push(Token {
                                kind: TokenKind::Ident(String::from("log")),
                                pos,
                            });
                        }
                    }
                    "frac" | "dfrac" | "tfrac" => {
                        let (num, num_off, i1) = read_latex_arg(input, i, base_offset)?;
                        let (den, den_off, i2) = read_latex_arg(input, i1, base_offset)?;
                        i = i2;
                        out.push(Token {
                            kind: TokenKind::LParen,
                            pos,
                        });
                        out.push(Token {
                            kind: TokenKind::LParen,
                            pos: num_off,
                        });
                        tokenize_slice(num, num_off, mode, out)?;
                        out.push(Token {
                            kind: TokenKind::RParen,
                            pos: num_off,
                        });
                        out.push(Token {
                            kind: TokenKind::Slash,
                            pos: den_off,
                        });
                        out.push(Token {
                            kind: TokenKind::LParen,
                            pos: den_off,
                        });
                        tokenize_slice(den, den_off, mode, out)?;
                        out.push(Token {
                            kind: TokenKind::RParen,
                            pos: base_offset + i,
                        });
                        out.push(Token {
                            kind: TokenKind::RParen,
                            pos: base_offset + i,
                        });
                    }
                    "sqrt" => {
                        let (arg, arg_off, i1) = read_latex_arg(input, i, base_offset)?;
                        i = i1;
                        out.push(Token {
                            kind: TokenKind::Ident(String::from("sqrt")),
                            pos,
                        });
                        out.push(Token {
                            kind: TokenKind::LParen,
                            pos: arg_off,
                        });
                        tokenize_slice(arg, arg_off, mode, out)?;
                        out.push(Token {
                            kind: TokenKind::RParen,
                            pos: base_offset + i,
                        });
                    }
                    "sin"
                    | "cos"
                    | "tan"
                    | "sec"
                    | "csc"
                    | "cot"
                    | "asin"
                    | "acos"
                    | "atan"
                    | "arcsin"
                    | "arccos"
                    | "arctan"
                    | "sinh"
                    | "cosh"
                    | "tanh"
                    | "asinh"
                    | "acosh"
                    | "atanh"
                    | "arcsinh"
                    | "arccosh"
                    | "arctanh"
                    | "ln"
                    | "log10"
                    | "log2"
                    | "exp"
                    | "floor"
                    | "ceil"
                    | "round"
                    | "sign"
                    | "factorial" => {
                        out.push(Token {
                            kind: TokenKind::Ident(cmd.to_string()),
                            pos,
                        });
                    }
                    "sgn" => {
                        out.push(Token {
                            kind: TokenKind::Ident(String::from("sign")),
                            pos,
                        });
                    }
                    "" => {
                        // Escaped delimiter like `\{` or `\,`
                        if i < bytes.len() {
                            if bytes[i] == b',' || bytes[i] == b';' || bytes[i] == b' ' {
                                i += 1;
                            } else {
                                return Err(ParseError {
                                    pos,
                                    message: format!("unsupported escape '\\{}'", bytes[i] as char),
                                });
                            }
                        } else {
                            return Err(ParseError {
                                pos,
                                message: String::from("trailing backslash"),
                            });
                        }
                    }
                    other => {
                        return Err(ParseError {
                            pos,
                            message: format!("unknown LaTeX command '\\{other}'"),
                        });
                    }
                }
            }
            b'0'..=b'9' | b'.' => {
                let start = i;
                let mut seen_dot = b == b'.';
                i += 1;
                while i < bytes.len() {
                    let c = bytes[i];
                    if c.is_ascii_digit() {
                        i += 1;
                    } else if c == b'.' && !seen_dot {
                        seen_dot = true;
                        i += 1;
                    } else if (c == b'e' || c == b'E')
                        && i + 1 < bytes.len()
                        && (bytes[i + 1].is_ascii_digit()
                            || ((bytes[i + 1] == b'+' || bytes[i + 1] == b'-')
                                && i + 2 < bytes.len()
                                && bytes[i + 2].is_ascii_digit()))
                    {
                        i += 1;
                        if bytes[i] == b'+' || bytes[i] == b'-' {
                            i += 1;
                        }
                        while i < bytes.len() && bytes[i].is_ascii_digit() {
                            i += 1;
                        }
                        break;
                    } else {
                        break;
                    }
                }
                let lit = &input[start..i];
                if lit == "." {
                    return Err(ParseError {
                        pos,
                        message: String::from("stray decimal point"),
                    });
                }
                out.push(Token {
                    kind: TokenKind::Number(lit.to_string()),
                    pos,
                });
            }
            b'a'..=b'z' | b'A'..=b'Z' | b'_' => {
                let start = i;
                i += 1;
                while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                    i += 1;
                }
                out.push(Token {
                    kind: TokenKind::Ident(input[start..i].to_string()),
                    pos,
                });
            }
            _ => {
                let ch = input[i..].chars().next().unwrap_or('?');
                return Err(ParseError {
                    pos,
                    message: format!("unexpected character '{ch}'"),
                });
            }
        }
    }

    Ok(())
}

/// Read either a braced LaTeX argument `{ ... }` (balancing nested braces) or
/// a single LaTeX atom (1 digit, 1 letter, or `\command`) when unbraced (e.g. `\frac12`).
fn read_latex_arg(
    input: &str,
    mut i: usize,
    base_offset: usize,
) -> Result<(&str, usize, usize), ParseError> {
    let bytes = input.as_bytes();
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i >= bytes.len() {
        return Err(ParseError {
            pos: base_offset + i,
            message: String::from("expected LaTeX argument"),
        });
    }
    if bytes[i] == b'{' {
        let start = i + 1;
        let mut depth = 1usize;
        i += 1;
        while i < bytes.len() {
            if bytes[i] == b'{' {
                depth += 1;
            } else if bytes[i] == b'}' {
                depth -= 1;
                if depth == 0 {
                    return Ok((&input[start..i], base_offset + start, i + 1));
                }
            }
            i += 1;
        }
        return Err(ParseError {
            pos: base_offset + start - 1,
            message: String::from("unclosed '{' in LaTeX command"),
        });
    }
    if bytes[i] == b'\\' {
        let start = i;
        i += 1;
        while i < bytes.len() && bytes[i].is_ascii_alphabetic() {
            i += 1;
        }
        return Ok((&input[start..i], base_offset + start, i));
    }
    if bytes[i].is_ascii_alphanumeric() {
        let start = i;
        return Ok((&input[start..start + 1], base_offset + start, start + 1));
    }
    Err(ParseError {
        pos: base_offset + i,
        message: String::from("invalid LaTeX argument"),
    })
}

fn read_latex_log_arg(
    input: &str,
    mut i: usize,
    base_offset: usize,
) -> Result<(&str, usize, usize), ParseError> {
    let bytes = input.as_bytes();
    while i < bytes.len() && bytes[i].is_ascii_whitespace() {
        i += 1;
    }
    if i < bytes.len() && bytes[i] == b'(' {
        let start = i + 1;
        let mut depth = 1usize;
        i += 1;
        while i < bytes.len() {
            if bytes[i] == b'(' {
                depth += 1;
            } else if bytes[i] == b')' {
                depth -= 1;
                if depth == 0 {
                    return Ok((&input[start..i], base_offset + start, i + 1));
                }
            }
            i += 1;
        }
        return Err(ParseError {
            pos: base_offset + start - 1,
            message: String::from("unclosed '(' after \\log_{...}"),
        });
    }
    read_latex_arg(input, i, base_offset)
}
