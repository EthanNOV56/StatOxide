//! Zero-dependency lexer, recursive-descent parser, and Wilkinson–Rogers algebraic expander.

use indexmap::{IndexMap, IndexSet};
use so_core::{SoError, SoResult};

use crate::ast::{
    ArithExpr, ArithOp, ContrastRef, ContrastSpec, Factor, FixedEffectTerm, Formula, FormulaExpr,
    IndicatorSpec, IvSpec, MultiFormula, MultiFormulaSpec, RandomEffectTerm, SunAbSpec, Term,
    UnaryArithOp,
};

#[derive(Debug, Clone, PartialEq)]
enum TokenKind {
    Ident(String),
    Number(f64),
    StringLit(String),
    Tilde,
    Plus,
    Minus,
    Star,
    Slash,
    Colon,
    Caret,
    Pipe,
    DoublePipe,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Comma,
    Eq,
    Dot,
}

#[derive(Debug, Clone)]
struct Token {
    kind: TokenKind,
    /// 1-based column position in the formula string.
    col: usize,
    /// Inclusive start byte offset in the source formula string.
    start_byte: usize,
    /// Exclusive end byte offset in the source formula string.
    end_byte: usize,
}

fn slice_source<'a>(input: &'a str, tokens: &[Token]) -> &'a str {
    match (tokens.first(), tokens.last()) {
        (Some(first), Some(last)) => input[first.start_byte..last.end_byte].trim(),
        _ => "",
    }
}

fn formula_err(col: usize, msg: impl Into<String>) -> SoError {
    SoError::FormulaError(format!("{} (at column {col})", msg.into()))
}

fn tokenize(input: &str) -> SoResult<Vec<Token>> {
    let chars: Vec<(usize, char)> = input.char_indices().collect();
    let n = chars.len();
    let mut i = 0usize;
    let mut tokens = Vec::new();

    while i < n {
        let (byte_pos, ch) = chars[i];
        let col = i + 1;

        if ch.is_ascii_whitespace() {
            i += 1;
            continue;
        }

        let single_end = byte_pos + ch.len_utf8();
        match ch {
            '~' => {
                tokens.push(Token {
                    kind: TokenKind::Tilde,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            '+' => {
                tokens.push(Token {
                    kind: TokenKind::Plus,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            '-' => {
                tokens.push(Token {
                    kind: TokenKind::Minus,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            '*' => {
                tokens.push(Token {
                    kind: TokenKind::Star,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            '/' => {
                tokens.push(Token {
                    kind: TokenKind::Slash,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            ':' => {
                tokens.push(Token {
                    kind: TokenKind::Colon,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            '^' => {
                tokens.push(Token {
                    kind: TokenKind::Caret,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            '|' => {
                if i + 1 < n && chars[i + 1].1 == '|' {
                    let end_b = chars[i + 1].0 + 1;
                    tokens.push(Token {
                        kind: TokenKind::DoublePipe,
                        col,
                        start_byte: byte_pos,
                        end_byte: end_b,
                    });
                    i += 2;
                } else {
                    tokens.push(Token {
                        kind: TokenKind::Pipe,
                        col,
                        start_byte: byte_pos,
                        end_byte: single_end,
                    });
                    i += 1;
                }
            }
            '(' => {
                tokens.push(Token {
                    kind: TokenKind::LParen,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            ')' => {
                tokens.push(Token {
                    kind: TokenKind::RParen,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            '[' => {
                tokens.push(Token {
                    kind: TokenKind::LBracket,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            ']' => {
                tokens.push(Token {
                    kind: TokenKind::RBracket,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            ',' => {
                tokens.push(Token {
                    kind: TokenKind::Comma,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            '=' => {
                tokens.push(Token {
                    kind: TokenKind::Eq,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            '`' => {
                let start_byte = byte_pos;
                i += 1;
                let mut name = String::new();
                let mut closed = false;
                while i < n {
                    let c = chars[i].1;
                    i += 1;
                    if c == '`' {
                        closed = true;
                        break;
                    }
                    name.push(c);
                }
                if !closed {
                    return Err(formula_err(col, "unterminated backtick-quoted identifier"));
                }
                if name.is_empty() {
                    return Err(formula_err(col, "empty backtick-quoted identifier"));
                }
                let end_byte = if i < n { chars[i].0 } else { input.len() };
                tokens.push(Token {
                    kind: TokenKind::Ident(name),
                    col,
                    start_byte,
                    end_byte,
                });
            }
            '"' | '\'' => {
                let start_byte = byte_pos;
                let quote = ch;
                i += 1;
                let mut lit = String::new();
                let mut closed = false;
                while i < n {
                    let c = chars[i].1;
                    i += 1;
                    if c == '\\' {
                        if i >= n {
                            return Err(formula_err(col, "unterminated escape in string literal"));
                        }
                        lit.push(chars[i].1);
                        i += 1;
                        continue;
                    }
                    if c == quote {
                        closed = true;
                        break;
                    }
                    lit.push(c);
                }
                if !closed {
                    return Err(formula_err(col, "unterminated string literal"));
                }
                let end_byte = if i < n { chars[i].0 } else { input.len() };
                tokens.push(Token {
                    kind: TokenKind::StringLit(lit),
                    col,
                    start_byte,
                    end_byte,
                });
            }
            '.' if !(i + 1 < n && chars[i + 1].1.is_ascii_digit()) => {
                tokens.push(Token {
                    kind: TokenKind::Dot,
                    col,
                    start_byte: byte_pos,
                    end_byte: single_end,
                });
                i += 1;
            }
            c if c.is_ascii_digit() || c == '.' => {
                let start_byte = chars[i].0;
                let mut saw_dot = c == '.';
                i += 1;
                while i < n {
                    let nc = chars[i].1;
                    if nc.is_ascii_digit() {
                        i += 1;
                    } else if nc == '.' && !saw_dot {
                        saw_dot = true;
                        i += 1;
                    } else {
                        break;
                    }
                }
                if i < n && matches!(chars[i].1, 'e' | 'E') {
                    i += 1;
                    if i < n && matches!(chars[i].1, '+' | '-') {
                        i += 1;
                    }
                    let exp_start = i;
                    while i < n && chars[i].1.is_ascii_digit() {
                        i += 1;
                    }
                    if i == exp_start {
                        return Err(formula_err(col, "incomplete exponent in numeric literal"));
                    }
                }
                let end_byte = if i < n { chars[i].0 } else { input.len() };
                let slice = &input[start_byte..end_byte];
                let val: f64 = slice
                    .parse()
                    .map_err(|_| formula_err(col, format!("invalid numeric literal `{slice}`")))?;
                if !val.is_finite() {
                    return Err(formula_err(
                        col,
                        format!("non-finite numeric literal `{slice}`"),
                    ));
                }
                tokens.push(Token {
                    kind: TokenKind::Number(val),
                    col,
                    start_byte,
                    end_byte,
                });
            }
            c if c.is_ascii_alphabetic() || c == '_' => {
                let start_byte = chars[i].0;
                i += 1;
                while i < n {
                    let nc = chars[i].1;
                    if nc.is_ascii_alphanumeric() || nc == '_' || nc == '.' {
                        i += 1;
                    } else {
                        break;
                    }
                }
                let end_byte = if i < n { chars[i].0 } else { input.len() };
                tokens.push(Token {
                    kind: TokenKind::Ident(input[start_byte..end_byte].to_owned()),
                    col,
                    start_byte,
                    end_byte,
                });
            }
            _ => {
                return Err(formula_err(col, format!("unexpected character `{ch}`")));
            }
        }
    }

    Ok(tokens)
}

/// Strip one layer of matching outer `(...)` if token 0 opens the paren closed at `len - 1`.
fn unwrap_outer_parens(tokens: &[Token]) -> &[Token] {
    if tokens.len() < 2
        || tokens[0].kind != TokenKind::LParen
        || tokens[tokens.len() - 1].kind != TokenKind::RParen
    {
        return tokens;
    }
    let mut depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate() {
        match tok.kind {
            TokenKind::LParen => depth += 1,
            TokenKind::RParen => {
                depth = depth.saturating_sub(1);
                if depth == 0 && idx + 1 < tokens.len() {
                    return tokens;
                }
            }
            _ => {}
        }
    }
    if depth == 0 {
        &tokens[1..tokens.len() - 1]
    } else {
        tokens
    }
}

/// Find the first token index matching `pred` at parenthesis/bracket depth 0.
fn find_top_level(
    tokens: &[Token],
    mut pred: impl FnMut(&TokenKind) -> bool,
) -> SoResult<Option<usize>> {
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    for (idx, tok) in tokens.iter().enumerate() {
        match tok.kind {
            TokenKind::LParen => paren_depth += 1,
            TokenKind::RParen => {
                if paren_depth == 0 {
                    return Err(formula_err(tok.col, "unmatched closing parenthesis `)`"));
                }
                paren_depth -= 1;
            }
            TokenKind::LBracket => bracket_depth += 1,
            TokenKind::RBracket => {
                if bracket_depth == 0 {
                    return Err(formula_err(tok.col, "unmatched closing bracket `]`"));
                }
                bracket_depth -= 1;
            }
            _ if paren_depth == 0 && bracket_depth == 0 && pred(&tok.kind) => return Ok(Some(idx)),
            _ => {}
        }
    }
    if paren_depth != 0 {
        let col = tokens.last().map_or(1, |t| t.col);
        return Err(formula_err(col, "unclosed opening parenthesis `(`"));
    }
    if bracket_depth != 0 {
        let col = tokens.last().map_or(1, |t| t.col);
        return Err(formula_err(col, "unclosed opening bracket `[`"));
    }
    Ok(None)
}

/// Split a token slice on depth-0 single `|` tokens (rejecting depth-0 `||`).
fn split_top_level_pipes(tokens: &[Token]) -> SoResult<Vec<&[Token]>> {
    let mut parts = Vec::new();
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut start = 0usize;

    for (idx, tok) in tokens.iter().enumerate() {
        match tok.kind {
            TokenKind::LParen => paren_depth += 1,
            TokenKind::RParen => {
                if paren_depth == 0 {
                    return Err(formula_err(tok.col, "unmatched closing parenthesis `)`"));
                }
                paren_depth -= 1;
            }
            TokenKind::LBracket => bracket_depth += 1,
            TokenKind::RBracket => {
                if bracket_depth == 0 {
                    return Err(formula_err(tok.col, "unmatched closing bracket `]`"));
                }
                bracket_depth -= 1;
            }
            TokenKind::DoublePipe if paren_depth == 0 && bracket_depth == 0 => {
                return Err(formula_err(
                    tok.col,
                    "`||` is only valid inside a random-effects term such as `(1 + x || group)`",
                ));
            }
            TokenKind::Pipe if paren_depth == 0 && bracket_depth == 0 => {
                if idx == start {
                    return Err(formula_err(tok.col, "empty formula section before `|`"));
                }
                parts.push(&tokens[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }

    if paren_depth != 0 {
        let col = tokens.last().map_or(1, |t| t.col);
        return Err(formula_err(col, "unclosed opening parenthesis `(`"));
    }
    if bracket_depth != 0 {
        let col = tokens.last().map_or(1, |t| t.col);
        return Err(formula_err(col, "unclosed opening bracket `[`"));
    }
    if start >= tokens.len() {
        let col = tokens.last().map_or(1, |t| t.col);
        return Err(formula_err(col, "empty formula section after `|`"));
    }
    parts.push(&tokens[start..]);
    Ok(parts)
}

struct Parser<'a> {
    tokens: &'a [Token],
    pos: usize,
    eof_col: usize,
}

impl<'a> Parser<'a> {
    fn new(tokens: &'a [Token]) -> Self {
        let eof_col = tokens.last().map_or(1, |t| t.col + 1);
        Self {
            tokens,
            pos: 0,
            eof_col,
        }
    }

    fn peek(&self) -> Option<&'a Token> {
        self.tokens.get(self.pos)
    }

    fn peek_offset(&self, offset: usize) -> Option<&'a Token> {
        self.tokens.get(self.pos + offset)
    }

    fn current_col(&self) -> usize {
        self.peek().map_or(self.eof_col, |t| t.col)
    }

    fn advance(&mut self) -> Option<&'a Token> {
        let tok = self.tokens.get(self.pos)?;
        self.pos += 1;
        Some(tok)
    }

    fn expect_kind(&mut self, expected: &TokenKind, label: &str) -> SoResult<usize> {
        match self.peek() {
            Some(tok) if &tok.kind == expected => {
                let col = tok.col;
                self.pos += 1;
                Ok(col)
            }
            Some(tok) => Err(formula_err(
                tok.col,
                format!("expected {label}, found `{}`", token_label(&tok.kind)),
            )),
            None => Err(formula_err(
                self.eof_col,
                format!("expected {label}, reached end of formula"),
            )),
        }
    }

    fn expect_eof(&self) -> SoResult<()> {
        if let Some(tok) = self.peek() {
            return Err(formula_err(
                tok.col,
                format!("unexpected token `{}`", token_label(&tok.kind)),
            ));
        }
        Ok(())
    }

    fn parse_formula_expr(&mut self, allow_re: bool, allow_offset: bool) -> SoResult<FormulaExpr> {
        self.parse_additive(allow_re, allow_offset)
    }

    fn parse_additive(&mut self, allow_re: bool, allow_offset: bool) -> SoResult<FormulaExpr> {
        let mut lhs = if let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Plus => {
                    self.pos += 1;
                    self.parse_mult_nest(allow_re, allow_offset)?
                }
                TokenKind::Minus => {
                    self.pos += 1;
                    let term = self.parse_mult_nest(allow_re, allow_offset)?;
                    FormulaExpr::UnaryMinus(Box::new(term))
                }
                _ => self.parse_mult_nest(allow_re, allow_offset)?,
            }
        } else {
            return Err(formula_err(self.eof_col, "expected formula expression"));
        };

        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Plus => {
                    self.pos += 1;
                    let rhs = self.parse_mult_nest(allow_re, allow_offset)?;
                    lhs = FormulaExpr::Add(Box::new(lhs), Box::new(rhs));
                }
                TokenKind::Minus => {
                    self.pos += 1;
                    let rhs = self.parse_mult_nest(allow_re, allow_offset)?;
                    lhs = FormulaExpr::Sub(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_mult_nest(&mut self, allow_re: bool, allow_offset: bool) -> SoResult<FormulaExpr> {
        let mut lhs = self.parse_interaction(allow_re, allow_offset)?;
        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Star => {
                    self.pos += 1;
                    let rhs = self.parse_interaction(allow_re, allow_offset)?;
                    lhs = FormulaExpr::Cross(Box::new(lhs), Box::new(rhs));
                }
                TokenKind::Slash => {
                    self.pos += 1;
                    let rhs = self.parse_interaction(allow_re, allow_offset)?;
                    lhs = FormulaExpr::Nest(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_interaction(&mut self, allow_re: bool, allow_offset: bool) -> SoResult<FormulaExpr> {
        let mut lhs = self.parse_power(allow_re, allow_offset)?;
        while let Some(tok) = self.peek() {
            if tok.kind == TokenKind::Colon {
                self.pos += 1;
                let rhs = self.parse_power(allow_re, allow_offset)?;
                lhs = FormulaExpr::Interact(Box::new(lhs), Box::new(rhs));
            } else {
                break;
            }
        }
        Ok(lhs)
    }

    fn parse_power(&mut self, allow_re: bool, allow_offset: bool) -> SoResult<FormulaExpr> {
        let base = self.parse_primary(allow_re, allow_offset)?;
        if let Some(tok) = self.peek()
            && tok.kind == TokenKind::Caret
        {
            let caret_col = tok.col;
            self.pos += 1;
            let deg = self.parse_positive_usize("crossing degree after `^`", caret_col)?;
            return Ok(FormulaExpr::Power(Box::new(base), deg));
        }
        Ok(base)
    }

    fn parse_primary(&mut self, allow_re: bool, allow_offset: bool) -> SoResult<FormulaExpr> {
        let tok = self
            .peek()
            .ok_or_else(|| formula_err(self.eof_col, "unexpected end of formula expression"))?;
        let col = tok.col;

        match &tok.kind {
            TokenKind::Number(val) => {
                let v = *val;
                self.pos += 1;
                if v == 1.0 {
                    Ok(FormulaExpr::Intercept(true))
                } else if v == 0.0 {
                    Ok(FormulaExpr::Intercept(false))
                } else {
                    Err(formula_err(
                        col,
                        format!(
                            "unexpected numeric literal `{v}` in formula; only `0` and `1` control intercepts (wrap arithmetic in `I(...)`)"
                        ),
                    ))
                }
            }
            TokenKind::Dot => {
                self.pos += 1;
                Ok(FormulaExpr::Atom(Factor::Dot))
            }
            TokenKind::LParen => self.parse_parenthesized(allow_re, allow_offset),
            TokenKind::Ident(name) => {
                let name = name.clone();
                if matches!(
                    self.peek_offset(1).map(|t| &t.kind),
                    Some(TokenKind::LParen)
                ) {
                    self.pos += 1;
                    self.parse_function_call(&name, col, allow_offset)
                } else {
                    self.pos += 1;
                    Ok(FormulaExpr::Atom(Factor::Var(name)))
                }
            }
            _ => Err(formula_err(
                col,
                format!("unexpected token `{}` in formula", token_label(&tok.kind)),
            )),
        }
    }

    fn parse_parenthesized(&mut self, allow_re: bool, allow_offset: bool) -> SoResult<FormulaExpr> {
        let open_col = self.expect_kind(&TokenKind::LParen, "`(`")?;
        let start = self.pos;

        // Locate the matching `)` and inspect whether a top-level `|` or `||` sits inside.
        let mut depth = 1usize;
        let mut end = None;
        let mut pipe_pos: Option<(usize, bool, usize)> = None;

        let mut scan = start;
        while scan < self.tokens.len() {
            match self.tokens[scan].kind {
                TokenKind::LParen => depth += 1,
                TokenKind::RParen => {
                    depth -= 1;
                    if depth == 0 {
                        end = Some(scan);
                        break;
                    }
                }
                TokenKind::Pipe if depth == 1 => {
                    if pipe_pos.is_some() {
                        return Err(formula_err(
                            self.tokens[scan].col,
                            "multiple `|` separators inside a single random-effects term",
                        ));
                    }
                    pipe_pos = Some((scan, true, self.tokens[scan].col));
                }
                TokenKind::DoublePipe if depth == 1 => {
                    if pipe_pos.is_some() {
                        return Err(formula_err(
                            self.tokens[scan].col,
                            "multiple `|`/`||` separators inside a single random-effects term",
                        ));
                    }
                    pipe_pos = Some((scan, false, self.tokens[scan].col));
                }
                _ => {}
            }
            scan += 1;
        }

        let close_idx =
            end.ok_or_else(|| formula_err(open_col, "unclosed opening parenthesis `(`"))?;
        self.pos = close_idx + 1;

        if close_idx == start {
            return Err(formula_err(open_col, "empty parentheses `()` in formula"));
        }

        if let Some((p_idx, correlated, p_col)) = pipe_pos {
            if !allow_re {
                return Err(formula_err(
                    p_col,
                    "random-effects term `(... | ...)` is only valid on the main right-hand side",
                ));
            }
            let lhs_slice = &self.tokens[start..p_idx];
            let grp_slice = &self.tokens[(p_idx + 1)..close_idx];
            if lhs_slice.is_empty() {
                return Err(formula_err(
                    p_col,
                    "missing random-effects slope/intercept specification before `|`",
                ));
            }
            if grp_slice.is_empty() {
                return Err(formula_err(
                    p_col,
                    "missing grouping variable after `|` in random-effects term",
                ));
            }
            let mut lp = Parser::new(lhs_slice);
            let lhs = lp.parse_formula_expr(false, false)?;
            lp.expect_eof()?;

            let mut gp = Parser::new(grp_slice);
            let group = gp.parse_formula_expr(false, false)?;
            gp.expect_eof()?;

            Ok(FormulaExpr::RandomEffect {
                lhs: Box::new(lhs),
                group: Box::new(group),
                correlated,
            })
        } else {
            let inner_slice = &self.tokens[start..close_idx];
            let mut inner = Parser::new(inner_slice);
            let expr = inner.parse_formula_expr(allow_re, allow_offset)?;
            inner.expect_eof()?;
            Ok(expr)
        }
    }

    fn parse_function_call(
        &mut self,
        name: &str,
        name_col: usize,
        allow_offset: bool,
    ) -> SoResult<FormulaExpr> {
        self.expect_kind(&TokenKind::LParen, "`(`")?;
        let arg_slices = self.collect_call_arg_slices(name_col)?;

        match name {
            "I" => {
                let expr = parse_single_arith_arg("I", &arg_slices, name_col)?;
                Ok(FormulaExpr::Atom(Factor::Identity(expr)))
            }
            "log" | "ln" => {
                let expr = parse_single_arith_arg(name, &arg_slices, name_col)?;
                Ok(FormulaExpr::Atom(Factor::Log(expr)))
            }
            "exp" => {
                let expr = parse_single_arith_arg("exp", &arg_slices, name_col)?;
                Ok(FormulaExpr::Atom(Factor::Exp(expr)))
            }
            "sqrt" => {
                let expr = parse_single_arith_arg("sqrt", &arg_slices, name_col)?;
                Ok(FormulaExpr::Atom(Factor::Sqrt(expr)))
            }
            "abs" => {
                let expr = parse_single_arith_arg("abs", &arg_slices, name_col)?;
                Ok(FormulaExpr::Atom(Factor::Abs(expr)))
            }
            "center" => {
                let expr = parse_single_arith_arg("center", &arg_slices, name_col)?;
                Ok(FormulaExpr::Atom(Factor::Center(expr)))
            }
            "scale" => {
                let expr = parse_single_arith_arg("scale", &arg_slices, name_col)?;
                Ok(FormulaExpr::Atom(Factor::Scale(expr)))
            }
            "offset" => {
                if !allow_offset {
                    return Err(formula_err(
                        name_col,
                        "`offset(...)` is only allowed on the main right-hand side",
                    ));
                }
                let expr = parse_single_arith_arg("offset", &arg_slices, name_col)?;
                Ok(FormulaExpr::Offset(expr))
            }
            "poly" => Ok(FormulaExpr::Atom(parse_poly_args(&arg_slices, name_col)?)),
            "C" => Ok(FormulaExpr::Atom(parse_categorical_args(
                &arg_slices,
                name_col,
            )?)),
            "bs" => Ok(FormulaExpr::Atom(parse_bs_args(&arg_slices, name_col)?)),
            "ns" => Ok(FormulaExpr::Atom(parse_ns_args(&arg_slices, name_col)?)),
            "L" => Ok(FormulaExpr::Atom(parse_lag_or_diff_args(
                "L",
                &arg_slices,
                name_col,
                true,
            )?)),
            "D" => Ok(FormulaExpr::Atom(parse_lag_or_diff_args(
                "D",
                &arg_slices,
                name_col,
                false,
            )?)),
            "i" => Ok(FormulaExpr::Atom(Factor::Indicator(parse_indicator_args(
                &arg_slices,
                name_col,
            )?))),
            "sunab" => Ok(FormulaExpr::Atom(Factor::SunAb(parse_sunab_args(
                &arg_slices,
                name_col,
            )?))),
            "sw" | "sw0" | "csw" | "csw0" => Err(formula_err(
                name_col,
                format!(
                    "stepwise macro `{name}(...)` is only valid in `Formula::parse_multi` main RHS or fixed-effects parts"
                ),
            )),
            _ => Err(formula_err(
                name_col,
                format!("unknown formula function `{name}`"),
            )),
        }
    }

    fn collect_call_arg_slices(&mut self, open_col: usize) -> SoResult<Vec<&'a [Token]>> {
        let mut args = Vec::new();
        let mut paren_depth = 1usize;
        let mut bracket_depth = 0usize;
        let mut arg_start = self.pos;

        while self.pos < self.tokens.len() {
            match self.tokens[self.pos].kind {
                TokenKind::LParen => paren_depth += 1,
                TokenKind::RParen => {
                    paren_depth -= 1;
                    if paren_depth == 0 {
                        if bracket_depth != 0 {
                            return Err(formula_err(
                                self.tokens[self.pos].col,
                                "unclosed opening bracket `[` before `)`",
                            ));
                        }
                        let end = self.pos;
                        self.pos += 1;
                        if end > arg_start || !args.is_empty() {
                            if end == arg_start {
                                return Err(formula_err(
                                    self.tokens[end].col,
                                    "empty argument before `)`",
                                ));
                            }
                            args.push(&self.tokens[arg_start..end]);
                        }
                        return Ok(args);
                    }
                }
                TokenKind::LBracket => bracket_depth += 1,
                TokenKind::RBracket => {
                    if bracket_depth == 0 {
                        return Err(formula_err(
                            self.tokens[self.pos].col,
                            "unmatched closing bracket `]` inside function call",
                        ));
                    }
                    bracket_depth -= 1;
                }
                TokenKind::Comma if paren_depth == 1 && bracket_depth == 0 => {
                    if self.pos == arg_start {
                        return Err(formula_err(
                            self.tokens[self.pos].col,
                            "empty argument before `,`",
                        ));
                    }
                    args.push(&self.tokens[arg_start..self.pos]);
                    arg_start = self.pos + 1;
                }
                _ => {}
            }
            self.pos += 1;
        }

        Err(formula_err(
            open_col,
            "unclosed parenthesis `(` in function call",
        ))
    }

    fn parse_positive_usize(&mut self, context: &str, err_col: usize) -> SoResult<usize> {
        let tok = self.advance().ok_or_else(|| {
            formula_err(err_col, format!("expected positive integer for {context}"))
        })?;
        parse_usize_token(tok, context, true)
    }

    fn parse_arith_expr(&mut self) -> SoResult<ArithExpr> {
        self.parse_arith_add()
    }

    fn parse_arith_add(&mut self) -> SoResult<ArithExpr> {
        let mut lhs = self.parse_arith_mul()?;
        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Plus => {
                    self.pos += 1;
                    let rhs = self.parse_arith_mul()?;
                    lhs = ArithExpr::Binary {
                        op: ArithOp::Add,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                }
                TokenKind::Minus => {
                    self.pos += 1;
                    let rhs = self.parse_arith_mul()?;
                    lhs = ArithExpr::Binary {
                        op: ArithOp::Sub,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_arith_mul(&mut self) -> SoResult<ArithExpr> {
        let mut lhs = self.parse_arith_unary()?;
        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Star => {
                    self.pos += 1;
                    let rhs = self.parse_arith_unary()?;
                    lhs = ArithExpr::Binary {
                        op: ArithOp::Mul,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                }
                TokenKind::Slash => {
                    self.pos += 1;
                    let rhs = self.parse_arith_unary()?;
                    lhs = ArithExpr::Binary {
                        op: ArithOp::Div,
                        lhs: Box::new(lhs),
                        rhs: Box::new(rhs),
                    };
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_arith_unary(&mut self) -> SoResult<ArithExpr> {
        if let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Plus => {
                    self.pos += 1;
                    return self.parse_arith_unary();
                }
                TokenKind::Minus => {
                    self.pos += 1;
                    let inner = self.parse_arith_unary()?;
                    return Ok(ArithExpr::Unary {
                        op: UnaryArithOp::Neg,
                        expr: Box::new(inner),
                    });
                }
                _ => {}
            }
        }
        self.parse_arith_pow()
    }

    fn parse_arith_pow(&mut self) -> SoResult<ArithExpr> {
        let base = self.parse_arith_primary()?;
        if let Some(tok) = self.peek()
            && tok.kind == TokenKind::Caret
        {
            self.pos += 1;
            let exp = self.parse_arith_unary()?;
            return Ok(ArithExpr::Binary {
                op: ArithOp::Pow,
                lhs: Box::new(base),
                rhs: Box::new(exp),
            });
        }
        Ok(base)
    }

    fn parse_arith_primary(&mut self) -> SoResult<ArithExpr> {
        let col = self.current_col();
        let tok = self
            .advance()
            .ok_or_else(|| formula_err(col, "expected arithmetic operand"))?;

        match &tok.kind {
            TokenKind::Number(val) => Ok(ArithExpr::Literal(*val)),
            TokenKind::LParen => {
                let expr = self.parse_arith_expr()?;
                self.expect_kind(&TokenKind::RParen, "`)`")?;
                Ok(expr)
            }
            TokenKind::Ident(name) => {
                if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LParen)) {
                    self.pos += 1;
                    let op = match name.as_str() {
                        "log" | "ln" => UnaryArithOp::Log,
                        "exp" => UnaryArithOp::Exp,
                        "sqrt" => UnaryArithOp::Sqrt,
                        "abs" => UnaryArithOp::Abs,
                        _ => {
                            return Err(formula_err(
                                tok.col,
                                format!("unsupported arithmetic function `{name}`"),
                            ));
                        }
                    };
                    let inner = self.parse_arith_expr()?;
                    self.expect_kind(&TokenKind::RParen, "`)`")?;
                    Ok(ArithExpr::Unary {
                        op,
                        expr: Box::new(inner),
                    })
                } else {
                    Ok(ArithExpr::Var(name.clone()))
                }
            }
            _ => Err(formula_err(
                tok.col,
                format!(
                    "unexpected token `{}` inside arithmetic expression",
                    token_label(&tok.kind)
                ),
            )),
        }
    }
}

fn token_label(kind: &TokenKind) -> String {
    match kind {
        TokenKind::Ident(s) => s.clone(),
        TokenKind::Number(n) => format!("{n}"),
        TokenKind::StringLit(s) => format!("\"{s}\""),
        TokenKind::Tilde => "~".to_owned(),
        TokenKind::Plus => "+".to_owned(),
        TokenKind::Minus => "-".to_owned(),
        TokenKind::Star => "*".to_owned(),
        TokenKind::Slash => "/".to_owned(),
        TokenKind::Colon => ":".to_owned(),
        TokenKind::Caret => "^".to_owned(),
        TokenKind::Pipe => "|".to_owned(),
        TokenKind::DoublePipe => "||".to_owned(),
        TokenKind::LParen => "(".to_owned(),
        TokenKind::RParen => ")".to_owned(),
        TokenKind::LBracket => "[".to_owned(),
        TokenKind::RBracket => "]".to_owned(),
        TokenKind::Comma => ",".to_owned(),
        TokenKind::Eq => "=".to_owned(),
        TokenKind::Dot => ".".to_owned(),
    }
}

fn parse_usize_token(tok: &Token, context: &str, strictly_positive: bool) -> SoResult<usize> {
    let TokenKind::Number(val) = tok.kind else {
        return Err(formula_err(
            tok.col,
            format!(
                "expected integer for {context}, found `{}`",
                token_label(&tok.kind)
            ),
        ));
    };
    if val.fract() != 0.0 || !(0.0..=(usize::MAX as f64)).contains(&val) {
        return Err(formula_err(
            tok.col,
            format!("expected non-negative integer for {context}, got `{val}`"),
        ));
    }
    let out = val as usize;
    if strictly_positive && out == 0 {
        return Err(formula_err(
            tok.col,
            format!("{context} must be a positive integer (>= 1)"),
        ));
    }
    Ok(out)
}

fn parse_bool_slice(slice: &[Token], context: &str, col: usize) -> SoResult<bool> {
    if slice.len() != 1 {
        return Err(formula_err(
            col,
            format!("expected boolean (`true` or `false`) for {context}"),
        ));
    }
    match &slice[0].kind {
        TokenKind::Ident(s) if s.eq_ignore_ascii_case("true") || s == "T" => Ok(true),
        TokenKind::Ident(s) if s.eq_ignore_ascii_case("false") || s == "F" => Ok(false),
        other => Err(formula_err(
            slice[0].col,
            format!(
                "expected boolean (`true`/`false`) for {context}, found `{}`",
                token_label(other)
            ),
        )),
    }
}

/// Split a function argument slice into `(Some(keyword), value_slice)` if it starts with `ident = ...`.
fn split_named_arg(slice: &[Token]) -> (Option<(&str, usize)>, &[Token]) {
    if slice.len() >= 3
        && let TokenKind::Ident(key) = &slice[0].kind
        && slice[1].kind == TokenKind::Eq
    {
        return (Some((key.as_str(), slice[0].col)), &slice[2..]);
    }
    (None, slice)
}

fn parse_arith_slice(slice: &[Token]) -> SoResult<ArithExpr> {
    let mut p = Parser::new(slice);
    let expr = p.parse_arith_expr()?;
    p.expect_eof()?;
    Ok(expr)
}

fn parse_single_arith_arg(func: &str, args: &[&[Token]], col: usize) -> SoResult<ArithExpr> {
    if args.len() != 1 {
        return Err(formula_err(
            col,
            format!(
                "`{func}(...)` expects exactly 1 argument, got {}",
                args.len()
            ),
        ));
    }
    parse_arith_slice(args[0])
}

fn parse_poly_args(args: &[&[Token]], col: usize) -> SoResult<Factor> {
    if !(2..=3).contains(&args.len()) {
        return Err(formula_err(
            col,
            format!(
                "`poly(x, degree, [raw=false])` expects 2 or 3 arguments, got {}",
                args.len()
            ),
        ));
    }
    let expr = parse_arith_slice(args[0])?;
    let mut degree: Option<usize> = None;
    let mut raw = false;

    for (idx, arg) in args[1..].iter().enumerate() {
        let (kw, val_slice) = split_named_arg(arg);
        match kw {
            Some(("degree" | "deg", kcol)) => {
                if val_slice.len() != 1 {
                    return Err(formula_err(
                        kcol,
                        "`poly` degree must be a positive integer",
                    ));
                }
                degree = Some(parse_usize_token(&val_slice[0], "poly degree", true)?);
            }
            Some(("raw", kcol)) => {
                raw = parse_bool_slice(val_slice, "poly `raw`", kcol)?;
            }
            Some((other, kcol)) => {
                return Err(formula_err(
                    kcol,
                    format!("unknown named argument `{other}` in `poly(...)`"),
                ));
            }
            None => {
                if idx == 0 {
                    if val_slice.len() != 1 {
                        return Err(formula_err(col, "`poly` degree must be a positive integer"));
                    }
                    degree = Some(parse_usize_token(&val_slice[0], "poly degree", true)?);
                } else {
                    raw = parse_bool_slice(val_slice, "poly `raw`", col)?;
                }
            }
        }
    }

    let degree =
        degree.ok_or_else(|| formula_err(col, "`poly(...)` requires a degree argument"))?;
    Ok(Factor::Poly { expr, degree, raw })
}

fn parse_categorical_args(args: &[&[Token]], col: usize) -> SoResult<Factor> {
    if !(1..=3).contains(&args.len()) {
        return Err(formula_err(
            col,
            format!(
                "`C(var, [contrast], [ref=...])` expects 1 to 3 arguments, got {}",
                args.len()
            ),
        ));
    }
    if args[0].len() != 1 {
        return Err(formula_err(
            col,
            "first argument of `C(...)` must be a variable name",
        ));
    }
    let TokenKind::Ident(var) = &args[0][0].kind else {
        return Err(formula_err(
            args[0][0].col,
            "first argument of `C(...)` must be a variable name",
        ));
    };

    if args.len() == 1 {
        return Ok(Factor::Categorical {
            var: var.clone(),
            contrast: ContrastSpec::default(),
        });
    }

    let mut contrast_kind = "treatment".to_owned();
    let mut reference = ContrastRef::Index(0);
    let mut has_ref = false;

    for (idx, arg) in args[1..].iter().enumerate() {
        let (kw, val_slice) = split_named_arg(arg);
        match kw {
            Some(("ref" | "reference" | "base", kcol)) => {
                reference = parse_contrast_ref(val_slice, kcol)?;
                has_ref = true;
            }
            Some((other, kcol)) => {
                return Err(formula_err(
                    kcol,
                    format!("unknown named argument `{other}` in `C(...)`"),
                ));
            }
            None => {
                if idx == 0 {
                    if val_slice.len() != 1 {
                        return Err(formula_err(
                            col,
                            "contrast scheme in `C(...)` must be Treatment, Sum, Helmert, or Poly",
                        ));
                    }
                    let TokenKind::Ident(scheme) = &val_slice[0].kind else {
                        return Err(formula_err(
                            val_slice[0].col,
                            "contrast scheme in `C(...)` must be Treatment, Sum, Helmert, or Poly",
                        ));
                    };
                    contrast_kind = scheme.to_ascii_lowercase();
                } else {
                    reference = parse_contrast_ref(val_slice, col)?;
                    has_ref = true;
                }
            }
        }
    }

    let contrast = match contrast_kind.as_str() {
        "treatment" => ContrastSpec::Treatment { reference },
        "sum" => {
            if has_ref {
                return Err(formula_err(
                    col,
                    "`ref` argument is only supported for Treatment contrasts",
                ));
            }
            ContrastSpec::Sum
        }
        "helmert" => {
            if has_ref {
                return Err(formula_err(
                    col,
                    "`ref` argument is only supported for Treatment contrasts",
                ));
            }
            ContrastSpec::Helmert
        }
        "poly" => {
            if has_ref {
                return Err(formula_err(
                    col,
                    "`ref` argument is only supported for Treatment contrasts",
                ));
            }
            ContrastSpec::Poly
        }
        other => {
            return Err(formula_err(
                col,
                format!(
                    "unknown contrast `{other}` in `C(...)`; expected Treatment, Sum, Helmert, or Poly"
                ),
            ));
        }
    };

    Ok(Factor::Categorical {
        var: var.clone(),
        contrast,
    })
}

fn parse_contrast_ref(slice: &[Token], col: usize) -> SoResult<ContrastRef> {
    if slice.len() != 1 {
        return Err(formula_err(
            col,
            "`ref` must be a non-negative integer index or string level label",
        ));
    }
    match &slice[0].kind {
        TokenKind::Number(_) => Ok(ContrastRef::Index(parse_usize_token(
            &slice[0],
            "contrast reference index",
            false,
        )?)),
        TokenKind::StringLit(s) | TokenKind::Ident(s) => Ok(ContrastRef::Level(s.clone())),
        other => Err(formula_err(
            slice[0].col,
            format!(
                "invalid contrast reference `{}`; expected integer index or level name",
                token_label(other)
            ),
        )),
    }
}

fn parse_bs_args(args: &[&[Token]], col: usize) -> SoResult<Factor> {
    if !(2..=4).contains(&args.len()) {
        return Err(formula_err(
            col,
            format!(
                "`bs(x, df, [degree=3], [intercept=false])` expects 2 to 4 arguments, got {}",
                args.len()
            ),
        ));
    }
    let expr = parse_arith_slice(args[0])?;
    let mut df: Option<usize> = None;
    let mut degree = 3usize;
    let mut include_intercept = false;

    for (idx, arg) in args[1..].iter().enumerate() {
        let (kw, val_slice) = split_named_arg(arg);
        match kw {
            Some(("df", kcol)) => {
                if val_slice.len() != 1 {
                    return Err(formula_err(kcol, "`bs` df must be a positive integer"));
                }
                df = Some(parse_usize_token(&val_slice[0], "bs df", true)?);
            }
            Some(("degree" | "deg", kcol)) => {
                if val_slice.len() != 1 {
                    return Err(formula_err(kcol, "`bs` degree must be a positive integer"));
                }
                degree = parse_usize_token(&val_slice[0], "bs degree", true)?;
            }
            Some(("intercept" | "include_intercept", kcol)) => {
                include_intercept = parse_bool_slice(val_slice, "bs `intercept`", kcol)?;
            }
            Some((other, kcol)) => {
                return Err(formula_err(
                    kcol,
                    format!("unknown named argument `{other}` in `bs(...)`"),
                ));
            }
            None => match idx {
                0 => {
                    if val_slice.len() != 1 {
                        return Err(formula_err(col, "`bs` df must be a positive integer"));
                    }
                    df = Some(parse_usize_token(&val_slice[0], "bs df", true)?);
                }
                1 => {
                    if val_slice.len() != 1 {
                        return Err(formula_err(col, "`bs` degree must be a positive integer"));
                    }
                    degree = parse_usize_token(&val_slice[0], "bs degree", true)?;
                }
                2 => {
                    include_intercept = parse_bool_slice(val_slice, "bs `intercept`", col)?;
                }
                _ => {
                    return Err(formula_err(
                        col,
                        "too many positional arguments to `bs(...)`",
                    ));
                }
            },
        }
    }

    let df = df.ok_or_else(|| formula_err(col, "`bs(...)` requires a `df` argument"))?;
    let min_df = degree + usize::from(include_intercept);
    if df < min_df {
        return Err(formula_err(
            col,
            format!(
                "`bs(...)` requires df >= {min_df} for degree={degree}, intercept={include_intercept}; got {df}"
            ),
        ));
    }
    Ok(Factor::BSpline {
        expr,
        df,
        degree,
        include_intercept,
    })
}

fn parse_ns_args(args: &[&[Token]], col: usize) -> SoResult<Factor> {
    if !(2..=3).contains(&args.len()) {
        return Err(formula_err(
            col,
            format!(
                "`ns(x, df, [intercept=false])` expects 2 or 3 arguments, got {}",
                args.len()
            ),
        ));
    }
    let expr = parse_arith_slice(args[0])?;
    let mut df: Option<usize> = None;
    let mut include_intercept = false;

    for (idx, arg) in args[1..].iter().enumerate() {
        let (kw, val_slice) = split_named_arg(arg);
        match kw {
            Some(("df", kcol)) => {
                if val_slice.len() != 1 {
                    return Err(formula_err(kcol, "`ns` df must be a positive integer"));
                }
                df = Some(parse_usize_token(&val_slice[0], "ns df", true)?);
            }
            Some(("intercept" | "include_intercept", kcol)) => {
                include_intercept = parse_bool_slice(val_slice, "ns `intercept`", kcol)?;
            }
            Some((other, kcol)) => {
                return Err(formula_err(
                    kcol,
                    format!("unknown named argument `{other}` in `ns(...)`"),
                ));
            }
            None => {
                if idx == 0 {
                    if val_slice.len() != 1 {
                        return Err(formula_err(col, "`ns` df must be a positive integer"));
                    }
                    df = Some(parse_usize_token(&val_slice[0], "ns df", true)?);
                } else {
                    include_intercept = parse_bool_slice(val_slice, "ns `intercept`", col)?;
                }
            }
        }
    }

    let df = df.ok_or_else(|| formula_err(col, "`ns(...)` requires a `df` argument"))?;
    let min_df = 1 + usize::from(include_intercept);
    if df < min_df {
        return Err(formula_err(
            col,
            format!(
                "`ns(...)` requires df >= {min_df} for intercept={include_intercept}; got {df}"
            ),
        ));
    }
    Ok(Factor::NaturalSpline {
        expr,
        df,
        include_intercept,
    })
}

fn parse_signed_i64_slice(slice: &[Token], context: &str, col: usize) -> SoResult<i64> {
    let (sign, num_tok) = match slice {
        [tok] => (1.0_f64, tok),
        [
            Token {
                kind: TokenKind::Minus,
                ..
            },
            tok,
        ] => (-1.0_f64, tok),
        [
            Token {
                kind: TokenKind::Plus,
                ..
            },
            tok,
        ] => (1.0_f64, tok),
        _ => {
            return Err(formula_err(
                col,
                format!("expected signed integer for {context}"),
            ));
        }
    };
    let TokenKind::Number(raw) = num_tok.kind else {
        return Err(formula_err(
            num_tok.col,
            format!(
                "expected integer for {context}, found `{}`",
                token_label(&num_tok.kind)
            ),
        ));
    };
    let val = sign * raw;
    const MAX_EXACT_INT: f64 = 9_007_199_254_740_992.0; // 2^53
    if !val.is_finite() || val.fract() != 0.0 || val.abs() > MAX_EXACT_INT {
        return Err(formula_err(
            num_tok.col,
            format!("expected exact integer for {context}, got `{val}`"),
        ));
    }
    Ok(val as i64)
}

fn format_canonical_num_level(val: f64) -> String {
    let norm = if val == 0.0 { 0.0 } else { val };
    norm.to_string()
}

fn parse_level_value_slice(slice: &[Token], context: &str, col: usize) -> SoResult<String> {
    match slice {
        [
            Token {
                kind: TokenKind::StringLit(s) | TokenKind::Ident(s),
                ..
            },
        ] => Ok(s.clone()),
        [
            Token {
                kind: TokenKind::Number(v),
                ..
            },
        ] => Ok(format_canonical_num_level(*v)),
        [
            Token {
                kind: TokenKind::Minus,
                ..
            },
            Token {
                kind: TokenKind::Number(v),
                ..
            },
        ] => Ok(format_canonical_num_level(-*v)),
        [
            Token {
                kind: TokenKind::Plus,
                ..
            },
            Token {
                kind: TokenKind::Number(v),
                ..
            },
        ] => Ok(format_canonical_num_level(*v)),
        _ => Err(formula_err(
            col,
            format!("expected a level value (string, identifier, or number) for {context}"),
        )),
    }
}

/// Extract elements from either a single value or a `c(v1, v2, ...)` list.
fn unwrap_c_list<'a>(slice: &'a [Token], context: &str, col: usize) -> SoResult<Vec<&'a [Token]>> {
    if slice.is_empty() {
        return Err(formula_err(col, format!("empty argument for {context}")));
    }
    if slice.len() >= 3
        && let TokenKind::Ident(name) = &slice[0].kind
        && name == "c"
        && slice[1].kind == TokenKind::LParen
    {
        let mut p = Parser::new(&slice[2..]);
        let items = p.collect_call_arg_slices(slice[1].col)?;
        p.expect_eof()?;
        if items.is_empty() {
            return Err(formula_err(
                slice[0].col,
                format!("empty `c()` list is not valid for {context}"),
            ));
        }
        return Ok(items);
    }
    Ok(vec![slice])
}

fn parse_level_list_slice(slice: &[Token], context: &str, col: usize) -> SoResult<Vec<String>> {
    let items = unwrap_c_list(slice, context, col)?;
    let mut out = Vec::with_capacity(items.len());
    let mut seen: IndexSet<String> = IndexSet::new();
    for item in items {
        let item_col = item.first().map_or(col, |t| t.col);
        let lv = parse_level_value_slice(item, context, item_col)?;
        if seen.insert(lv.clone()) {
            out.push(lv);
        }
    }
    Ok(out)
}

fn parse_i64_list_slice(slice: &[Token], context: &str, col: usize) -> SoResult<Vec<i64>> {
    let items = unwrap_c_list(slice, context, col)?;
    let mut out = Vec::with_capacity(items.len());
    let mut seen: IndexSet<i64> = IndexSet::new();
    for item in items {
        let item_col = item.first().map_or(col, |t| t.col);
        let v = parse_signed_i64_slice(item, context, item_col)?;
        if seen.insert(v) {
            out.push(v);
        }
    }
    Ok(out)
}

fn parse_indicator_args(args: &[&[Token]], col: usize) -> SoResult<IndicatorSpec> {
    if args.is_empty() {
        return Err(formula_err(
            col,
            "`i(factor_var, [var], [ref=...], [keep=...], [drop=...])` requires at least 1 argument",
        ));
    }

    let (first_kw, _) = split_named_arg(args[0]);
    if first_kw.is_some() || args[0].len() != 1 {
        return Err(formula_err(
            args[0].first().map_or(col, |t| t.col),
            "first argument of `i(...)` must be a variable name",
        ));
    }
    let TokenKind::Ident(factor_var) = &args[0][0].kind else {
        return Err(formula_err(
            args[0][0].col,
            "first argument of `i(...)` must be a variable name",
        ));
    };

    let mut interact_var: Option<String> = None;
    let mut ref_levels: Option<Vec<String>> = None;
    let mut keep_levels: Option<Vec<String>> = None;
    let mut drop_levels: Option<Vec<String>> = None;
    let mut seen_named = false;

    for (idx, arg) in args[1..].iter().enumerate() {
        let (kw, val_slice) = split_named_arg(arg);
        match kw {
            Some(("ref", kcol)) => {
                seen_named = true;
                if ref_levels.is_some() {
                    return Err(formula_err(kcol, "duplicate `ref` argument in `i(...)`"));
                }
                ref_levels = Some(parse_level_list_slice(
                    val_slice,
                    "`i(..., ref=...)`",
                    kcol,
                )?);
            }
            Some(("keep", kcol)) => {
                seen_named = true;
                if keep_levels.is_some() {
                    return Err(formula_err(kcol, "duplicate `keep` argument in `i(...)`"));
                }
                keep_levels = Some(parse_level_list_slice(
                    val_slice,
                    "`i(..., keep=...)`",
                    kcol,
                )?);
            }
            Some(("drop", kcol)) => {
                seen_named = true;
                if drop_levels.is_some() {
                    return Err(formula_err(kcol, "duplicate `drop` argument in `i(...)`"));
                }
                drop_levels = Some(parse_level_list_slice(
                    val_slice,
                    "`i(..., drop=...)`",
                    kcol,
                )?);
            }
            Some((other, kcol)) => {
                return Err(formula_err(
                    kcol,
                    format!(
                        "unknown named argument `{other}` in `i(...)`; expected `ref`, `keep`, or `drop`"
                    ),
                ));
            }
            None => {
                let acol = val_slice.first().map_or(col, |t| t.col);
                if seen_named {
                    return Err(formula_err(
                        acol,
                        "positional argument cannot follow named arguments in `i(...)`",
                    ));
                }
                if idx > 0 || interact_var.is_some() {
                    return Err(formula_err(
                        acol,
                        "too many positional arguments in `i(factor_var, [var], ...)`",
                    ));
                }
                if val_slice.len() != 1 {
                    return Err(formula_err(
                        acol,
                        "second positional argument of `i(factor_var, var)` must be a variable name",
                    ));
                }
                let TokenKind::Ident(v) = &val_slice[0].kind else {
                    return Err(formula_err(
                        val_slice[0].col,
                        "second positional argument of `i(factor_var, var)` must be a variable name",
                    ));
                };
                interact_var = Some(v.clone());
            }
        }
    }

    Ok(IndicatorSpec {
        factor_var: factor_var.clone(),
        interact_var,
        ref_levels: ref_levels.unwrap_or_default(),
        keep_levels: keep_levels.unwrap_or_default(),
        drop_levels: drop_levels.unwrap_or_default(),
    })
}

fn parse_sunab_args(args: &[&[Token]], col: usize) -> SoResult<SunAbSpec> {
    if !(2..=5).contains(&args.len()) {
        return Err(formula_err(
            col,
            format!(
                "`sunab(cohort, period, [ref_p=-1], [ref_c=...], [att=false])` expects 2 to 5 arguments, got {}",
                args.len()
            ),
        ));
    }

    let parse_var_arg = |arg: &[Token], label: &str| -> SoResult<String> {
        let (kw, _) = split_named_arg(arg);
        if kw.is_some() || arg.len() != 1 {
            return Err(formula_err(
                arg.first().map_or(col, |t| t.col),
                format!("{label} argument of `sunab(...)` must be a variable name"),
            ));
        }
        let TokenKind::Ident(var) = &arg[0].kind else {
            return Err(formula_err(
                arg[0].col,
                format!("{label} argument of `sunab(...)` must be a variable name"),
            ));
        };
        Ok(var.clone())
    };

    let cohort_var = parse_var_arg(args[0], "first (`cohort`)")?;
    let period_var = parse_var_arg(args[1], "second (`period`)")?;

    let mut ref_p: Option<Vec<i64>> = None;
    let mut ref_c: Option<Vec<i64>> = None;
    let mut att: Option<bool> = None;
    let mut seen_named = false;

    for (idx, arg) in args[2..].iter().enumerate() {
        let (kw, val_slice) = split_named_arg(arg);
        match kw {
            Some(("ref_p" | "ref.p", kcol)) => {
                seen_named = true;
                if ref_p.is_some() {
                    return Err(formula_err(
                        kcol,
                        "duplicate `ref_p` argument in `sunab(...)`",
                    ));
                }
                ref_p = Some(parse_i64_list_slice(
                    val_slice,
                    "`sunab(..., ref_p=...)`",
                    kcol,
                )?);
            }
            Some(("ref_c" | "ref.c", kcol)) => {
                seen_named = true;
                if ref_c.is_some() {
                    return Err(formula_err(
                        kcol,
                        "duplicate `ref_c` argument in `sunab(...)`",
                    ));
                }
                ref_c = Some(parse_i64_list_slice(
                    val_slice,
                    "`sunab(..., ref_c=...)`",
                    kcol,
                )?);
            }
            Some(("att", kcol)) => {
                seen_named = true;
                if att.is_some() {
                    return Err(formula_err(
                        kcol,
                        "duplicate `att` argument in `sunab(...)`",
                    ));
                }
                att = Some(parse_bool_slice(val_slice, "`sunab(..., att=...)`", kcol)?);
            }
            Some((other, kcol)) => {
                return Err(formula_err(
                    kcol,
                    format!(
                        "unknown named argument `{other}` in `sunab(...)`; expected `ref_p`, `ref_c`, or `att`"
                    ),
                ));
            }
            None => {
                let acol = val_slice.first().map_or(col, |t| t.col);
                if seen_named {
                    return Err(formula_err(
                        acol,
                        "positional argument cannot follow named arguments in `sunab(...)`",
                    ));
                }
                match idx {
                    0 => {
                        ref_p = Some(parse_i64_list_slice(
                            val_slice,
                            "`sunab(..., ref_p)`",
                            acol,
                        )?);
                    }
                    1 => {
                        ref_c = Some(parse_i64_list_slice(
                            val_slice,
                            "`sunab(..., ref_c)`",
                            acol,
                        )?);
                    }
                    2 => {
                        att = Some(parse_bool_slice(val_slice, "`sunab(..., att)`", acol)?);
                    }
                    _ => {
                        return Err(formula_err(
                            acol,
                            "too many positional arguments in `sunab(...)`",
                        ));
                    }
                }
            }
        }
    }

    Ok(SunAbSpec {
        cohort_var,
        period_var,
        ref_p: ref_p.unwrap_or_else(|| vec![-1]),
        ref_c: ref_c.unwrap_or_default(),
        att: att.unwrap_or(false),
    })
}

fn validate_sunab_terms(terms: &[Term]) -> SoResult<()> {
    let mut sunab_count = 0usize;
    for term in terms {
        let has_sunab = term.factors.iter().any(|f| matches!(f, Factor::SunAb(_)));
        if has_sunab {
            if term.factors.len() > 1 {
                return Err(SoError::FormulaError(format!(
                    "`sunab(...)` cannot be interacted with other terms in `{}`",
                    term.name()
                )));
            }
            sunab_count += 1;
        }
    }
    if sunab_count > 1 {
        return Err(SoError::FormulaError(
            "at most one `sunab(...)` term is allowed per formula".to_owned(),
        ));
    }
    Ok(())
}

fn parse_lag_or_diff_args(
    func: &str,
    args: &[&[Token]],
    col: usize,
    is_lag: bool,
) -> SoResult<Factor> {
    if !(1..=2).contains(&args.len()) {
        return Err(formula_err(
            col,
            format!(
                "`{func}(var, [k=1])` expects 1 or 2 arguments, got {}",
                args.len()
            ),
        ));
    }
    if args[0].len() != 1 {
        return Err(formula_err(
            col,
            format!("first argument of `{func}(...)` must be a variable name"),
        ));
    }
    let TokenKind::Ident(var) = &args[0][0].kind else {
        return Err(formula_err(
            args[0][0].col,
            format!("first argument of `{func}(...)` must be a variable name"),
        ));
    };
    let k = if args.len() == 2 {
        if args[1].len() != 1 {
            return Err(formula_err(
                col,
                format!("order argument of `{func}(...)` must be a positive integer"),
            ));
        }
        parse_usize_token(&args[1][0], func, true)?
    } else {
        1
    };
    if is_lag {
        Ok(Factor::Lag {
            var: var.clone(),
            k,
        })
    } else {
        Ok(Factor::Diff {
            var: var.clone(),
            k,
        })
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InterceptDelta {
    Unset,
    Include,
    Exclude,
}

#[derive(Debug, Clone)]
struct ExprValue {
    intercept: InterceptDelta,
    terms: IndexMap<Vec<String>, Term>,
    random_effects: Vec<RandomEffectTerm>,
    offsets: Vec<ArithExpr>,
}

impl ExprValue {
    fn empty() -> Self {
        Self {
            intercept: InterceptDelta::Unset,
            terms: IndexMap::new(),
            random_effects: Vec::new(),
            offsets: Vec::new(),
        }
    }

    fn ensure_pure_terms(&self, op_name: &str) -> SoResult<()> {
        if !self.random_effects.is_empty() {
            return Err(SoError::FormulaError(format!(
                "random-effects terms cannot appear inside `{op_name}`"
            )));
        }
        if !self.offsets.is_empty() {
            return Err(SoError::FormulaError(format!(
                "`offset(...)` cannot appear inside `{op_name}`"
            )));
        }
        Ok(())
    }
}

/// Expanded RHS components produced by Wilkinson–Rogers algebra.
pub(crate) struct ExpandedExpr {
    pub has_intercept: bool,
    pub terms: Vec<Term>,
    pub random_effects: Vec<RandomEffectTerm>,
    pub offsets: Vec<ArithExpr>,
}

fn eval_expr(expr: &FormulaExpr) -> SoResult<ExprValue> {
    match expr {
        FormulaExpr::Empty => Ok(ExprValue::empty()),
        FormulaExpr::Intercept(include) => {
            let mut val = ExprValue::empty();
            val.intercept = if *include {
                InterceptDelta::Include
            } else {
                InterceptDelta::Exclude
            };
            Ok(val)
        }
        FormulaExpr::Atom(factor) => {
            let mut val = ExprValue::empty();
            let term = Term::single(factor.clone());
            val.terms.insert(term.canonical_set_key(), term);
            Ok(val)
        }
        FormulaExpr::Offset(arith) => {
            let mut val = ExprValue::empty();
            val.offsets.push(arith.clone());
            Ok(val)
        }
        FormulaExpr::RandomEffect {
            lhs,
            group,
            correlated,
        } => {
            let lhs_val = eval_expr(lhs)?;
            lhs_val.ensure_pure_terms("random-effects left-hand side")?;
            let re_has_intercept = lhs_val.intercept != InterceptDelta::Exclude;
            let mut re_terms: Vec<Term> = lhs_val.terms.into_values().collect();
            re_terms.sort_by_key(Term::order);
            if !re_has_intercept && re_terms.is_empty() {
                return Err(SoError::FormulaError(
                    "random-effects term has neither intercept nor slope predictors".to_owned(),
                ));
            }

            let group_val = eval_expr(group)?;
            group_val.ensure_pure_terms("random-effects grouping expression")?;
            if group_val.intercept != InterceptDelta::Unset {
                return Err(SoError::FormulaError(
                    "intercept literal `0`/`1` is not valid in random-effects grouping factor"
                        .to_owned(),
                ));
            }
            let mut group_terms: Vec<Term> = group_val.terms.into_values().collect();
            group_terms.sort_by_key(Term::order);
            if group_terms.is_empty() {
                return Err(SoError::FormulaError(
                    "random-effects grouping expression produced zero grouping terms".to_owned(),
                ));
            }

            let mut out = ExprValue::empty();
            for gterm in group_terms {
                let g_vars = extract_group_vars(&gterm, "random-effects grouping factor")?;
                if *correlated {
                    out.random_effects.push(RandomEffectTerm {
                        has_intercept: re_has_intercept,
                        terms: re_terms.clone(),
                        group_vars: g_vars,
                        correlated: true,
                    });
                } else {
                    if re_has_intercept {
                        out.random_effects.push(RandomEffectTerm {
                            has_intercept: true,
                            terms: Vec::new(),
                            group_vars: g_vars.clone(),
                            correlated: false,
                        });
                    }
                    for slope in &re_terms {
                        out.random_effects.push(RandomEffectTerm {
                            has_intercept: false,
                            terms: vec![slope.clone()],
                            group_vars: g_vars.clone(),
                            correlated: false,
                        });
                    }
                }
            }
            Ok(out)
        }
        FormulaExpr::UnaryMinus(sub) => {
            let sub_val = eval_expr(sub)?;
            sub_val.ensure_pure_terms("unary `-`")?;
            let mut out = ExprValue::empty();
            out.intercept = match sub_val.intercept {
                InterceptDelta::Include => InterceptDelta::Exclude,
                InterceptDelta::Exclude => InterceptDelta::Include,
                InterceptDelta::Unset => InterceptDelta::Unset,
            };
            Ok(out)
        }
        FormulaExpr::Add(a, b) => {
            let mut va = eval_expr(a)?;
            let vb = eval_expr(b)?;
            if vb.intercept != InterceptDelta::Unset {
                va.intercept = vb.intercept;
            }
            for (k, t) in vb.terms {
                va.terms.entry(k).or_insert(t);
            }
            va.random_effects.extend(vb.random_effects);
            va.offsets.extend(vb.offsets);
            Ok(va)
        }
        FormulaExpr::Sub(a, b) => {
            let mut va = eval_expr(a)?;
            let vb = eval_expr(b)?;
            vb.ensure_pure_terms("subtraction `-`")?;
            match vb.intercept {
                InterceptDelta::Include => va.intercept = InterceptDelta::Exclude,
                InterceptDelta::Exclude => va.intercept = InterceptDelta::Include,
                InterceptDelta::Unset => {}
            }
            for k in vb.terms.keys() {
                va.terms.shift_remove(k);
            }
            Ok(va)
        }
        FormulaExpr::Interact(a, b) => {
            let va = eval_expr(a)?;
            let vb = eval_expr(b)?;
            va.ensure_pure_terms("interaction `:`")?;
            vb.ensure_pure_terms("interaction `:`")?;
            let mut out = ExprValue::empty();
            for ta in va.terms.values() {
                for tb in vb.terms.values() {
                    let inter = ta.interact(tb);
                    out.terms.entry(inter.canonical_set_key()).or_insert(inter);
                }
            }
            Ok(out)
        }
        FormulaExpr::Cross(a, b) => {
            let va = eval_expr(a)?;
            let vb = eval_expr(b)?;
            cross_values(&va, &vb)
        }
        FormulaExpr::Nest(a, b) => {
            let va = eval_expr(a)?;
            let vb = eval_expr(b)?;
            va.ensure_pure_terms("nesting `/`")?;
            vb.ensure_pure_terms("nesting `/`")?;
            let mut out = ExprValue::empty();
            out.intercept = va.intercept;
            let mut lhs_union: Option<Term> = None;
            for (k, ta) in &va.terms {
                out.terms.entry(k.clone()).or_insert_with(|| ta.clone());
                lhs_union = Some(match lhs_union {
                    None => ta.clone(),
                    Some(acc) => acc.interact(ta),
                });
            }
            if let Some(prefix) = lhs_union {
                for tb in vb.terms.values() {
                    let nested = prefix.interact(tb);
                    out.terms
                        .entry(nested.canonical_set_key())
                        .or_insert(nested);
                }
            }
            Ok(out)
        }
        FormulaExpr::Power(base, deg) => {
            let vb = eval_expr(base)?;
            vb.ensure_pure_terms("crossing power `^`")?;
            let mut acc = vb.clone();
            for _ in 1..*deg {
                let next = cross_values(&acc, &vb)?;
                let unchanged = next.terms.len() == acc.terms.len();
                acc = next;
                if unchanged {
                    break;
                }
            }
            Ok(acc)
        }
    }
}

fn cross_values(va: &ExprValue, vb: &ExprValue) -> SoResult<ExprValue> {
    va.ensure_pure_terms("crossing `*`")?;
    vb.ensure_pure_terms("crossing `*`")?;
    let mut out = ExprValue::empty();
    out.intercept = if va.intercept == InterceptDelta::Exclude
        || vb.intercept == InterceptDelta::Exclude
    {
        InterceptDelta::Exclude
    } else if va.intercept == InterceptDelta::Include || vb.intercept == InterceptDelta::Include {
        InterceptDelta::Include
    } else {
        InterceptDelta::Unset
    };

    for (k, t) in &va.terms {
        out.terms.entry(k.clone()).or_insert_with(|| t.clone());
    }
    for (k, t) in &vb.terms {
        out.terms.entry(k.clone()).or_insert_with(|| t.clone());
    }
    for ta in va.terms.values() {
        for tb in vb.terms.values() {
            let inter = ta.interact(tb);
            out.terms.entry(inter.canonical_set_key()).or_insert(inter);
        }
    }
    Ok(out)
}

fn extract_group_vars(term: &Term, context: &str) -> SoResult<Vec<String>> {
    let mut vars = Vec::with_capacity(term.factors.len());
    for f in &term.factors {
        match f {
            Factor::Var(v) => vars.push(v.clone()),
            _ => {
                return Err(SoError::FormulaError(format!(
                    "{context} must consist of plain variable names or interactions, got `{}`",
                    f.canonical_name()
                )));
            }
        }
    }
    Ok(vars)
}

pub(crate) fn expand_formula_expr(
    expr: &FormulaExpr,
    default_intercept: bool,
) -> SoResult<ExpandedExpr> {
    let val = eval_expr(expr)?;
    let has_intercept = match val.intercept {
        InterceptDelta::Include => true,
        InterceptDelta::Exclude => false,
        InterceptDelta::Unset => default_intercept,
    };
    let mut terms: Vec<Term> = val.terms.into_values().collect();
    terms.sort_by_key(Term::order);
    Ok(ExpandedExpr {
        has_intercept,
        terms,
        random_effects: val.random_effects,
        offsets: val.offsets,
    })
}

fn parse_lhs(tokens: &[Token]) -> SoResult<Option<Factor>> {
    if tokens.is_empty() {
        return Ok(None);
    }
    let mut p = Parser::new(tokens);
    let expr = p.parse_primary(false, false)?;
    p.expect_eof()?;
    match expr {
        FormulaExpr::Atom(factor) => match &factor {
            Factor::Var(_)
            | Factor::Identity(_)
            | Factor::Log(_)
            | Factor::Exp(_)
            | Factor::Sqrt(_)
            | Factor::Abs(_)
            | Factor::Center(_)
            | Factor::Scale(_)
            | Factor::Lag { .. }
            | Factor::Diff { .. } => Ok(Some(factor)),
            _ => Err(SoError::FormulaError(format!(
                "unsupported multi-column or wildcard expression `{}` on formula left-hand side",
                factor.canonical_name()
            ))),
        },
        _ => Err(SoError::FormulaError(
            "left-hand side of formula must be a single scalar response expression".to_owned(),
        )),
    }
}

fn parse_fe_part(tokens: &[Token]) -> SoResult<Vec<FixedEffectTerm>> {
    let mut p = FeParser::new(tokens);
    let ast = p.parse_fe_expr()?;
    p.expect_eof()?;
    let fe_terms = eval_fe_expr(&ast)?;
    if fe_terms.is_empty() {
        return Err(SoError::FormulaError(
            "fixed-effects part after `|` produced zero fixed-effect terms".to_owned(),
        ));
    }
    Ok(fe_terms)
}

/// AST for high-dimensional fixed-effects specifications (`| fe1 + firm^year + firm[z1, z2] + firm[[z]]`).
#[derive(Debug, Clone)]
enum FeExpr {
    Var(String),
    Add(Box<FeExpr>, Box<FeExpr>),
    Sub(Box<FeExpr>, Box<FeExpr>),
    Cross(Box<FeExpr>, Box<FeExpr>),
    Nest(Box<FeExpr>, Box<FeExpr>),
    Interact(Box<FeExpr>, Box<FeExpr>),
    Power(Box<FeExpr>, usize),
    WithSlopes {
        base: Box<FeExpr>,
        include_intercept: bool,
        slope_vars: Vec<String>,
    },
}

struct FeParser<'a> {
    tokens: &'a [Token],
    pos: usize,
    eof_col: usize,
}

impl<'a> FeParser<'a> {
    fn new(tokens: &'a [Token]) -> Self {
        let eof_col = tokens.last().map_or(1, |t| t.col + 1);
        Self {
            tokens,
            pos: 0,
            eof_col,
        }
    }

    fn peek(&self) -> Option<&'a Token> {
        self.tokens.get(self.pos)
    }

    fn peek_offset(&self, offset: usize) -> Option<&'a Token> {
        self.tokens.get(self.pos + offset)
    }

    fn expect_kind(&mut self, expected: &TokenKind, label: &str) -> SoResult<usize> {
        match self.peek() {
            Some(tok) if &tok.kind == expected => {
                let col = tok.col;
                self.pos += 1;
                Ok(col)
            }
            Some(tok) => Err(formula_err(
                tok.col,
                format!("expected {label}, found `{}`", token_label(&tok.kind)),
            )),
            None => Err(formula_err(
                self.eof_col,
                format!("expected {label}, reached end of fixed-effects section"),
            )),
        }
    }

    fn expect_eof(&self) -> SoResult<()> {
        if let Some(tok) = self.peek() {
            return Err(formula_err(
                tok.col,
                format!(
                    "unexpected token `{}` in fixed-effects section",
                    token_label(&tok.kind)
                ),
            ));
        }
        Ok(())
    }

    fn parse_fe_expr(&mut self) -> SoResult<FeExpr> {
        self.parse_fe_additive()
    }

    fn parse_fe_additive(&mut self) -> SoResult<FeExpr> {
        let mut lhs = if let Some(tok) = self.peek()
            && tok.kind == TokenKind::Plus
        {
            self.pos += 1;
            self.parse_fe_mult_nest()?
        } else {
            self.parse_fe_mult_nest()?
        };

        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Plus => {
                    self.pos += 1;
                    let rhs = self.parse_fe_mult_nest()?;
                    lhs = FeExpr::Add(Box::new(lhs), Box::new(rhs));
                }
                TokenKind::Minus => {
                    self.pos += 1;
                    let rhs = self.parse_fe_mult_nest()?;
                    lhs = FeExpr::Sub(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_fe_mult_nest(&mut self) -> SoResult<FeExpr> {
        let mut lhs = self.parse_fe_sloped()?;
        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Star => {
                    self.pos += 1;
                    let rhs = self.parse_fe_sloped()?;
                    lhs = FeExpr::Cross(Box::new(lhs), Box::new(rhs));
                }
                TokenKind::Slash => {
                    self.pos += 1;
                    let rhs = self.parse_fe_sloped()?;
                    lhs = FeExpr::Nest(Box::new(lhs), Box::new(rhs));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    /// Parse interaction chain (`firm:year`, `firm^year`) optionally followed by `[z1, z2]` or `[[z1, z2]]`.
    fn parse_fe_sloped(&mut self) -> SoResult<FeExpr> {
        let base = self.parse_fe_interaction()?;
        if let Some(tok) = self.peek()
            && tok.kind == TokenKind::LBracket
        {
            let open_col = tok.col;
            let (include_intercept, slope_vars) = self.parse_slope_brackets(open_col)?;
            if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LBracket)) {
                return Err(formula_err(
                    self.peek().map_or(open_col, |t| t.col),
                    "duplicate varying-slope brackets on the same fixed-effect term",
                ));
            }
            return Ok(FeExpr::WithSlopes {
                base: Box::new(base),
                include_intercept,
                slope_vars,
            });
        }
        Ok(base)
    }

    fn parse_fe_interaction(&mut self) -> SoResult<FeExpr> {
        let mut lhs = self.parse_fe_primary()?;
        while let Some(tok) = self.peek() {
            match tok.kind {
                TokenKind::Colon => {
                    self.pos += 1;
                    let rhs = self.parse_fe_primary()?;
                    lhs = FeExpr::Interact(Box::new(lhs), Box::new(rhs));
                }
                TokenKind::Caret => {
                    let caret_col = tok.col;
                    self.pos += 1;
                    // In `fixest`, `firm^year` is an alias for interaction `firm:year`,
                    // whereas `(a + b)^2` with a numeric literal is crossing power.
                    if let Some(next_tok) = self.peek()
                        && matches!(next_tok.kind, TokenKind::Number(_))
                    {
                        let deg = parse_usize_token(next_tok, "crossing degree after `^`", true)?;
                        self.pos += 1;
                        lhs = FeExpr::Power(Box::new(lhs), deg);
                    } else {
                        let rhs = self.parse_fe_primary().map_err(|_| {
                            formula_err(
                                caret_col,
                                "expected fixed-effect variable or crossing degree after `^`",
                            )
                        })?;
                        lhs = FeExpr::Interact(Box::new(lhs), Box::new(rhs));
                    }
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn parse_fe_primary(&mut self) -> SoResult<FeExpr> {
        let tok = self
            .peek()
            .ok_or_else(|| formula_err(self.eof_col, "expected fixed-effect term after `|`"))?;
        let col = tok.col;
        match &tok.kind {
            TokenKind::LParen => {
                self.pos += 1;
                let inner = self.parse_fe_expr()?;
                self.expect_kind(&TokenKind::RParen, "`)`")?;
                Ok(inner)
            }
            TokenKind::Ident(name) => {
                let name = name.clone();
                if matches!(
                    self.peek_offset(1).map(|t| &t.kind),
                    Some(TokenKind::LParen)
                ) {
                    if matches!(name.as_str(), "sw" | "sw0" | "csw" | "csw0") {
                        return Err(formula_err(
                            col,
                            format!(
                                "stepwise macro `{name}(...)` in fixed effects requires `Formula::parse_multi`"
                            ),
                        ));
                    }
                    return Err(formula_err(
                        col,
                        format!(
                            "function `{name}(...)` is not valid inside fixed-effects specification"
                        ),
                    ));
                }
                self.pos += 1;
                Ok(FeExpr::Var(name))
            }
            _ => Err(formula_err(
                col,
                format!(
                    "fixed-effects term must consist of variable names, interactions (`:`/`^`), or varying slopes (`fe[z]`/`fe[[z]]`), found `{}`",
                    token_label(&tok.kind)
                ),
            )),
        }
    }

    fn parse_slope_brackets(&mut self, open_col: usize) -> SoResult<(bool, Vec<String>)> {
        self.expect_kind(&TokenKind::LBracket, "`[`")?;
        let double_bracket = matches!(self.peek().map(|t| &t.kind), Some(TokenKind::LBracket));
        if double_bracket {
            self.pos += 1;
        }

        if matches!(self.peek().map(|t| &t.kind), Some(TokenKind::RBracket)) {
            return Err(formula_err(
                open_col,
                "varying-slope fixed-effect brackets cannot be empty; specify at least one slope variable",
            ));
        }

        let mut slope_vars = Vec::new();
        let mut seen: IndexSet<String> = IndexSet::new();

        loop {
            let tok = self.peek().ok_or_else(|| {
                formula_err(
                    open_col,
                    "unclosed varying-slope bracket `[` in fixed-effects specification",
                )
            })?;
            match &tok.kind {
                TokenKind::Ident(var) => {
                    if matches!(
                        self.peek_offset(1).map(|t| &t.kind),
                        Some(TokenKind::LParen)
                    ) {
                        return Err(formula_err(
                            tok.col,
                            format!(
                                "varying-slope variable inside `[...]` must be a plain column name, not function `{var}(...)`"
                            ),
                        ));
                    }
                    let v = var.clone();
                    if seen.insert(v.clone()) {
                        slope_vars.push(v);
                    }
                    self.pos += 1;
                }
                _ => {
                    return Err(formula_err(
                        tok.col,
                        format!(
                            "expected slope variable name inside varying-slope brackets, found `{}`",
                            token_label(&tok.kind)
                        ),
                    ));
                }
            }

            if let Some(next) = self.peek()
                && next.kind == TokenKind::Comma
            {
                self.pos += 1;
                continue;
            }
            break;
        }

        self.expect_kind(&TokenKind::RBracket, "`]`")?;
        if double_bracket {
            self.expect_kind(&TokenKind::RBracket, "`]]`")?;
        }

        Ok((!double_bracket, slope_vars))
    }
}

type FeTermKey = (Vec<String>, bool, Vec<String>);
type FeTermMap = IndexMap<FeTermKey, FixedEffectTerm>;

fn fe_term_dedup_key(fe: &FixedEffectTerm) -> FeTermKey {
    let mut vars = fe.vars.clone();
    vars.sort();
    vars.dedup();
    (vars, fe.include_intercept, fe.slope_vars.clone())
}

fn fe_interact_terms(a: &FixedEffectTerm, b: &FixedEffectTerm) -> SoResult<FixedEffectTerm> {
    if a.has_slopes() || b.has_slopes() || !a.include_intercept || !b.include_intercept {
        return Err(SoError::FormulaError(
            "varying-slope brackets `[...]` / `[[...]]` must follow the full fixed-effect interaction (e.g., `firm^year[z]`)"
                .to_owned(),
        ));
    }
    let mut seen: IndexSet<String> = IndexSet::new();
    let mut vars = Vec::with_capacity(a.vars.len() + b.vars.len());
    for v in a.vars.iter().chain(b.vars.iter()) {
        if seen.insert(v.clone()) {
            vars.push(v.clone());
        }
    }
    Ok(FixedEffectTerm::intercept_only(vars))
}

fn eval_fe_expr_map(expr: &FeExpr) -> SoResult<FeTermMap> {
    match expr {
        FeExpr::Var(v) => {
            let mut out = IndexMap::new();
            let term = FixedEffectTerm::intercept_only(vec![v.clone()]);
            out.insert(fe_term_dedup_key(&term), term);
            Ok(out)
        }
        FeExpr::Add(a, b) => {
            let mut va = eval_fe_expr_map(a)?;
            let vb = eval_fe_expr_map(b)?;
            for (k, t) in vb {
                va.entry(k).or_insert(t);
            }
            Ok(va)
        }
        FeExpr::Sub(a, b) => {
            let mut va = eval_fe_expr_map(a)?;
            let vb = eval_fe_expr_map(b)?;
            for k in vb.keys() {
                va.shift_remove(k);
            }
            Ok(va)
        }
        FeExpr::Interact(a, b) => {
            let va = eval_fe_expr_map(a)?;
            let vb = eval_fe_expr_map(b)?;
            let mut out = IndexMap::new();
            for ta in va.values() {
                for tb in vb.values() {
                    let inter = fe_interact_terms(ta, tb)?;
                    out.entry(fe_term_dedup_key(&inter)).or_insert(inter);
                }
            }
            Ok(out)
        }
        FeExpr::Cross(a, b) => {
            let va = eval_fe_expr_map(a)?;
            let vb = eval_fe_expr_map(b)?;
            cross_fe_maps(&va, &vb)
        }
        FeExpr::Nest(a, b) => {
            let va = eval_fe_expr_map(a)?;
            let vb = eval_fe_expr_map(b)?;
            let mut out = IndexMap::new();
            let mut lhs_union: Option<FixedEffectTerm> = None;
            for (k, ta) in &va {
                out.entry(k.clone()).or_insert_with(|| ta.clone());
                lhs_union = Some(match lhs_union {
                    None => ta.clone(),
                    Some(acc) => fe_interact_terms(&acc, ta)?,
                });
            }
            if let Some(prefix) = lhs_union {
                for tb in vb.values() {
                    let nested = fe_interact_terms(&prefix, tb)?;
                    out.entry(fe_term_dedup_key(&nested)).or_insert(nested);
                }
            }
            Ok(out)
        }
        FeExpr::Power(base, deg) => {
            let vb = eval_fe_expr_map(base)?;
            let mut acc = vb.clone();
            for _ in 1..*deg {
                let next = cross_fe_maps(&acc, &vb)?;
                let unchanged = next.len() == acc.len();
                acc = next;
                if unchanged {
                    break;
                }
            }
            Ok(acc)
        }
        FeExpr::WithSlopes {
            base,
            include_intercept,
            slope_vars,
        } => {
            let vb = eval_fe_expr_map(base)?;
            let mut out = IndexMap::new();
            for fe in vb.into_values() {
                if fe.has_slopes() || !fe.include_intercept {
                    return Err(SoError::FormulaError(
                        "cannot nest varying-slope brackets on an already sloped fixed-effect term"
                            .to_owned(),
                    ));
                }
                let sloped =
                    FixedEffectTerm::with_slopes(fe.vars, *include_intercept, slope_vars.clone());
                out.entry(fe_term_dedup_key(&sloped)).or_insert(sloped);
            }
            Ok(out)
        }
    }
}

fn cross_fe_maps(va: &FeTermMap, vb: &FeTermMap) -> SoResult<FeTermMap> {
    let mut out = IndexMap::new();
    for (k, t) in va {
        out.entry(k.clone()).or_insert_with(|| t.clone());
    }
    for (k, t) in vb {
        out.entry(k.clone()).or_insert_with(|| t.clone());
    }
    for ta in va.values() {
        for tb in vb.values() {
            let inter = fe_interact_terms(ta, tb)?;
            out.entry(fe_term_dedup_key(&inter)).or_insert(inter);
        }
    }
    Ok(out)
}

fn eval_fe_expr(expr: &FeExpr) -> SoResult<Vec<FixedEffectTerm>> {
    let raw_terms = eval_fe_expr_map(expr)?;
    // Consolidate fixed-effect terms sharing the same sorted grouping key (`vars`) into a
    // single `FixedEffectTerm` so specs like `firm + firm[z]`, `csw(firm, firm[z], year)`,
    // `firm + firm[[z]]`, and `firm[z1] + firm[z2]` produce a single canonical HDFE dimension
    // with exact 1-pass MGS DoF and connected-component accounting.
    let mut consolidated: IndexMap<Vec<String>, FixedEffectTerm> = IndexMap::new();
    for fe in raw_terms.into_values() {
        let mut group_key = fe.vars.clone();
        group_key.sort();
        group_key.dedup();
        if let Some(existing) = consolidated.get_mut(&group_key) {
            existing.include_intercept = existing.include_intercept || fe.include_intercept;
            for slope in fe.slope_vars {
                if !existing.slope_vars.contains(&slope) {
                    existing.slope_vars.push(slope);
                }
            }
        } else {
            consolidated.insert(group_key, fe);
        }
    }
    Ok(consolidated.into_values().collect())
}

fn parse_iv_part(tokens: &[Token]) -> SoResult<IvSpec> {
    let inner = unwrap_outer_parens(tokens);
    let tilde_idx = find_top_level(inner, |k| *k == TokenKind::Tilde)?.ok_or_else(|| {
        let col = inner.first().map_or(1, |t| t.col);
        formula_err(
            col,
            "expected `~` inside instrumental-variables specification `(endog ~ instruments)`",
        )
    })?;
    let endog_slice = &inner[..tilde_idx];
    let instr_slice = &inner[tilde_idx + 1..];
    if endog_slice.is_empty() {
        return Err(formula_err(
            inner[tilde_idx].col,
            "missing endogenous variable(s) before `~` in IV block",
        ));
    }
    if instr_slice.is_empty() {
        return Err(formula_err(
            inner[tilde_idx].col,
            "missing instrument(s) after `~` in IV block",
        ));
    }

    let mut ep = Parser::new(endog_slice);
    let endog_ast = ep.parse_formula_expr(false, false)?;
    ep.expect_eof()?;
    let endog_exp = expand_formula_expr(&endog_ast, false)?;
    if endog_exp.terms.is_empty() {
        return Err(SoError::FormulaError(
            "IV specification contains zero endogenous terms".to_owned(),
        ));
    }

    let mut ip = Parser::new(instr_slice);
    let instr_ast = ip.parse_formula_expr(false, false)?;
    ip.expect_eof()?;
    let instr_exp = expand_formula_expr(&instr_ast, false)?;
    if instr_exp.terms.is_empty() {
        return Err(SoError::FormulaError(
            "IV specification contains zero excluded instrument terms".to_owned(),
        ));
    }

    Ok(IvSpec {
        endog: endog_exp.terms,
        instruments: instr_exp.terms,
    })
}

/// Top-level entry point called by [`Formula::parse`].
pub(crate) fn parse_formula(input: &str) -> SoResult<Formula> {
    let tokens = tokenize(input)?;
    if tokens.is_empty() {
        return Err(SoError::FormulaError("formula cannot be empty".to_owned()));
    }

    let tilde_idx = find_top_level(&tokens, |k| *k == TokenKind::Tilde)?.ok_or_else(|| {
        formula_err(
            tokens[0].col,
            "formula must contain `~` separating response and predictors",
        )
    })?;

    let lhs_slice = &tokens[..tilde_idx];
    let rhs_slice = &tokens[tilde_idx + 1..];
    if rhs_slice.is_empty() {
        return Err(formula_err(
            tokens[tilde_idx].col,
            "expected right-hand side predictors after `~`",
        ));
    }

    let lhs = parse_lhs(lhs_slice)?;
    let parts = split_top_level_pipes(rhs_slice)?;
    if parts.len() > 3 {
        let col = parts[3].first().map_or(1, |t| t.col);
        return Err(formula_err(
            col,
            "formula supports at most 3 `|`-separated parts (`rhs | fe | (endog ~ instruments)`)",
        ));
    }

    let mut main_parser = Parser::new(parts[0]);
    let main_rhs_ast = main_parser.parse_formula_expr(true, true)?;
    main_parser.expect_eof()?;

    let mut fe_terms = Vec::new();
    let mut iv = None;

    if parts.len() >= 2 {
        let p1_inner = unwrap_outer_parens(parts[1]);
        let p1_is_iv = find_top_level(p1_inner, |k| *k == TokenKind::Tilde)?.is_some();
        if p1_is_iv {
            if parts.len() == 3 {
                let col = parts[2].first().map_or(1, |t| t.col);
                return Err(formula_err(
                    col,
                    "instrumental-variables block must be the final `|`-separated part",
                ));
            }
            iv = Some(parse_iv_part(parts[1])?);
        } else {
            fe_terms = parse_fe_part(parts[1])?;
            if parts.len() == 3 {
                let p2_inner = unwrap_outer_parens(parts[2]);
                if find_top_level(p2_inner, |k| *k == TokenKind::Tilde)?.is_none() {
                    let col = parts[2].first().map_or(1, |t| t.col);
                    return Err(formula_err(
                        col,
                        "third `|`-separated formula part must be an IV block `(endog ~ instruments)`",
                    ));
                }
                iv = Some(parse_iv_part(parts[2])?);
            }
        }
    }

    // Absorbed fixed effects with an intercept (`include_intercept == true`) span the constant;
    // slope-only fixed effects (`fe[[z]]`) do NOT span the constant intercept.
    let any_fe_intercept = fe_terms.iter().any(|fe| fe.include_intercept);
    let expanded = expand_formula_expr(&main_rhs_ast, !any_fe_intercept)?;
    validate_sunab_terms(&expanded.terms)?;
    let has_intercept = if any_fe_intercept {
        false
    } else {
        expanded.has_intercept
    };

    Ok(Formula {
        raw: input.to_owned(),
        lhs,
        has_intercept,
        terms: expanded.terms,
        fe_terms,
        iv,
        random_effects: expanded.random_effects,
        offsets: expanded.offsets,
        main_rhs_ast,
    })
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StepwiseKind {
    Sw,
    Sw0,
    Csw,
    Csw0,
}

impl StepwiseKind {
    fn from_name(name: &str) -> Option<Self> {
        match name {
            "sw" => Some(Self::Sw),
            "sw0" => Some(Self::Sw0),
            "csw" => Some(Self::Csw),
            "csw0" => Some(Self::Csw0),
            _ => None,
        }
    }

    fn includes_empty(self) -> bool {
        matches!(self, Self::Sw0 | Self::Csw0)
    }

    fn is_cumulative(self) -> bool {
        matches!(self, Self::Csw | Self::Csw0)
    }
}

/// Locate the unique stepwise macro call (`sw`, `sw0`, `csw`, `csw0`) inside a section token slice.
///
/// Rejects nested stepwise macros (`sw(a, sw(b, c))`), multiple stepwise macros in the same
/// section (`sw(a, b) + csw(c, d)`), stepwise macros inside other function calls or random
/// effects, and empty argument lists (`sw()`).
struct FoundStepwise<'a> {
    kind: StepwiseKind,
    call_start: usize,
    call_end: usize,
    args: Vec<&'a [Token]>,
}

fn find_unique_stepwise<'a>(
    tokens: &'a [Token],
    section_name: &str,
) -> SoResult<Option<FoundStepwise<'a>>> {
    let mut found: Option<FoundStepwise<'a>> = None;
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut i = 0usize;

    while i < tokens.len() {
        match &tokens[i].kind {
            TokenKind::LParen => {
                paren_depth += 1;
                i += 1;
            }
            TokenKind::RParen => {
                if paren_depth == 0 {
                    return Err(formula_err(
                        tokens[i].col,
                        "unmatched closing parenthesis `)`",
                    ));
                }
                paren_depth -= 1;
                i += 1;
            }
            TokenKind::LBracket => {
                bracket_depth += 1;
                i += 1;
            }
            TokenKind::RBracket => {
                if bracket_depth == 0 {
                    return Err(formula_err(tokens[i].col, "unmatched closing bracket `]`"));
                }
                bracket_depth -= 1;
                i += 1;
            }
            TokenKind::Ident(name)
                if i + 1 < tokens.len() && tokens[i + 1].kind == TokenKind::LParen =>
            {
                if let Some(kind) = StepwiseKind::from_name(name) {
                    let call_col = tokens[i].col;
                    if paren_depth > 0 || bracket_depth > 0 {
                        return Err(formula_err(
                            call_col,
                            format!(
                                "stepwise macro `{name}(...)` cannot be nested inside parentheses, brackets, or another function call in {section_name}"
                            ),
                        ));
                    }
                    if found.is_some() {
                        return Err(formula_err(
                            call_col,
                            format!(
                                "at most one stepwise macro (`sw`, `sw0`, `csw`, `csw0`) is allowed in {section_name}"
                            ),
                        ));
                    }
                    let mut p = Parser::new(&tokens[i + 2..]);
                    let args = p.collect_call_arg_slices(tokens[i + 1].col)?;
                    if args.is_empty() {
                        return Err(formula_err(
                            call_col,
                            format!("stepwise macro `{name}()` requires at least one argument"),
                        ));
                    }
                    // Reject any nested stepwise call anywhere inside any argument slice.
                    for arg in &args {
                        reject_any_stepwise(arg, &format!("nested inside `{name}(...)`"))?;
                    }
                    let call_end = i + 2 + p.pos;
                    found = Some(FoundStepwise {
                        kind,
                        call_start: i,
                        call_end,
                        args,
                    });
                    i = call_end;
                } else {
                    i += 1;
                }
            }
            _ => {
                i += 1;
            }
        }
    }

    Ok(found)
}

fn reject_any_stepwise(tokens: &[Token], context: &str) -> SoResult<()> {
    for i in 0..tokens.len() {
        if let TokenKind::Ident(name) = &tokens[i].kind
            && i + 1 < tokens.len()
            && tokens[i + 1].kind == TokenKind::LParen
            && StepwiseKind::from_name(name).is_some()
        {
            return Err(formula_err(
                tokens[i].col,
                format!("stepwise macro `{name}(...)` is not allowed {context}"),
            ));
        }
    }
    Ok(())
}

/// Build the expanded token slices and labels for a section with an optional stepwise macro.
///
/// For `∅` (empty branch of `sw0`/`csw0`), cleanly splices out an adjacent `+` separator so
/// `x1 + sw0(x2, x3)` -> `x1`, `sw0(x2, x3) + x1` -> `x1`, and standalone `sw0(x2, x3)` -> `[]`.
fn expand_stepwise_section(
    input: &str,
    tokens: &[Token],
    section_name: &str,
) -> SoResult<Vec<(String, Vec<Token>)>> {
    let Some(sw) = find_unique_stepwise(tokens, section_name)? else {
        return Ok(vec![(String::new(), tokens.to_vec())]);
    };

    // Validate stepwise placement: when `includes_empty`, ensure it is not glued to `*`, `/`, `:`, `^`.
    let before = &tokens[..sw.call_start];
    let after = &tokens[sw.call_end..];
    if sw.kind.includes_empty() {
        if let Some(prev) = before.last()
            && matches!(
                prev.kind,
                TokenKind::Star | TokenKind::Slash | TokenKind::Colon | TokenKind::Caret
            )
        {
            return Err(formula_err(
                prev.col,
                format!(
                    "empty-branch stepwise macro cannot follow `{}` in {section_name}",
                    token_label(&prev.kind)
                ),
            ));
        }
        if let Some(next) = after.first()
            && matches!(
                next.kind,
                TokenKind::Star
                    | TokenKind::Slash
                    | TokenKind::Colon
                    | TokenKind::Caret
                    | TokenKind::LBracket
            )
        {
            return Err(formula_err(
                next.col,
                format!(
                    "empty-branch stepwise macro cannot precede `{}` in {section_name}",
                    token_label(&next.kind)
                ),
            ));
        }
    }

    let mut branches: Vec<(String, Vec<Token>)> = Vec::new();

    if sw.kind.includes_empty() {
        let mut empty_tokens = Vec::with_capacity(before.len() + after.len());
        match (
            before.last().map(|t| &t.kind),
            after.first().map(|t| &t.kind),
        ) {
            (Some(TokenKind::Plus | TokenKind::Minus), _) => {
                empty_tokens.extend_from_slice(&before[..before.len() - 1]);
                empty_tokens.extend_from_slice(after);
            }
            (None, Some(TokenKind::Plus)) => {
                empty_tokens.extend_from_slice(&after[1..]);
            }
            _ => {
                empty_tokens.extend_from_slice(before);
                empty_tokens.extend_from_slice(after);
            }
        }
        branches.push(("∅".to_owned(), empty_tokens));
    }

    let synthetic_plus = Token {
        kind: TokenKind::Plus,
        col: tokens[sw.call_start].col,
        start_byte: tokens[sw.call_start].start_byte,
        end_byte: tokens[sw.call_start].start_byte,
    };

    let mut cum_tokens: Vec<Token> = Vec::new();
    let mut cum_labels: Vec<String> = Vec::new();

    for arg in &sw.args {
        let arg_label = slice_source(input, arg).to_owned();
        let (step_label, step_tokens) = if sw.kind.is_cumulative() {
            if !cum_tokens.is_empty() {
                cum_tokens.push(synthetic_plus.clone());
            }
            cum_tokens.extend_from_slice(arg);
            cum_labels.push(arg_label);
            (cum_labels.join(" + "), cum_tokens.clone())
        } else {
            (arg_label, arg.to_vec())
        };

        let needs_parens = matches!(
            before.last().map(|t| &t.kind),
            Some(
                TokenKind::Minus
                    | TokenKind::Star
                    | TokenKind::Slash
                    | TokenKind::Colon
                    | TokenKind::Caret
            )
        ) || matches!(
            after.first().map(|t| &t.kind),
            Some(
                TokenKind::Star
                    | TokenKind::Slash
                    | TokenKind::Colon
                    | TokenKind::Caret
                    | TokenKind::LBracket
            )
        );

        let mut combined = Vec::with_capacity(before.len() + step_tokens.len() + after.len() + 2);
        combined.extend_from_slice(before);
        if needs_parens {
            combined.push(Token {
                kind: TokenKind::LParen,
                col: tokens[sw.call_start].col,
                start_byte: tokens[sw.call_start].start_byte,
                end_byte: tokens[sw.call_start].start_byte,
            });
            combined.extend_from_slice(&step_tokens);
            combined.push(Token {
                kind: TokenKind::RParen,
                col: tokens[sw.call_start].col,
                start_byte: tokens[sw.call_start].start_byte,
                end_byte: tokens[sw.call_start].start_byte,
            });
        } else {
            combined.extend_from_slice(&step_tokens);
        }
        combined.extend_from_slice(after);
        branches.push((step_label, combined));
    }

    Ok(branches)
}

/// Parse multi-LHS (`y1 + y2`, `c(y1, y2)`, `sw(y1, y2)`, or single scalar including `I(y1 + y2)`).
fn parse_multi_lhs(tokens: &[Token]) -> SoResult<Vec<(String, Option<Factor>)>> {
    if tokens.is_empty() {
        return Ok(vec![(String::new(), None)]);
    }

    // Check for `c(y1, y2, ...)` or `sw(y1, y2, ...)` wrapping the entire LHS.
    if tokens.len() >= 3
        && let TokenKind::Ident(name) = &tokens[0].kind
        && tokens[1].kind == TokenKind::LParen
    {
        if matches!(name.as_str(), "sw0" | "csw" | "csw0") {
            return Err(formula_err(
                tokens[0].col,
                format!(
                    "`{name}(...)` is not valid on the left-hand side; use `y1 + y2`, `c(y1, y2)`, or `sw(y1, y2)`"
                ),
            ));
        }
        if matches!(name.as_str(), "c" | "sw") {
            let mut p = Parser::new(&tokens[2..]);
            let arg_slices = p.collect_call_arg_slices(tokens[1].col)?;
            if p.peek().is_none() {
                if arg_slices.is_empty() {
                    return Err(formula_err(
                        tokens[0].col,
                        format!("empty `{name}()` on formula left-hand side"),
                    ));
                }
                let mut out = Vec::with_capacity(arg_slices.len());
                for arg in arg_slices {
                    let Some(factor) = parse_lhs(arg)? else {
                        return Err(formula_err(
                            tokens[0].col,
                            "empty response expression inside multi-LHS",
                        ));
                    };
                    out.push((factor.canonical_name(), Some(factor)));
                }
                return Ok(out);
            }
            return Err(formula_err(
                p.current_col(),
                format!(
                    "cannot combine `{name}(...)` with additional operators on formula left-hand side"
                ),
            ));
        }
    }

    // Otherwise split on depth-0 `+` tokens (`I(y1 + y2)` has `+` at depth 1 and stays intact!).
    let mut parts: Vec<&[Token]> = Vec::new();
    let mut paren_depth = 0usize;
    let mut bracket_depth = 0usize;
    let mut start = 0usize;

    for (idx, tok) in tokens.iter().enumerate() {
        match tok.kind {
            TokenKind::LParen => paren_depth += 1,
            TokenKind::RParen => {
                if paren_depth == 0 {
                    return Err(formula_err(tok.col, "unmatched closing parenthesis `)`"));
                }
                paren_depth -= 1;
            }
            TokenKind::LBracket => bracket_depth += 1,
            TokenKind::RBracket => {
                if bracket_depth == 0 {
                    return Err(formula_err(tok.col, "unmatched closing bracket `]`"));
                }
                bracket_depth -= 1;
            }
            TokenKind::Plus if paren_depth == 0 && bracket_depth == 0 => {
                if idx == start {
                    return Err(formula_err(
                        tok.col,
                        "empty response expression before `+` on left-hand side",
                    ));
                }
                parts.push(&tokens[start..idx]);
                start = idx + 1;
            }
            _ => {}
        }
    }
    if start >= tokens.len() {
        return Err(formula_err(
            tokens.last().map_or(1, |t| t.col),
            "empty response expression after `+` on left-hand side",
        ));
    }
    parts.push(&tokens[start..]);

    let mut out = Vec::with_capacity(parts.len());
    for part in parts {
        let Some(factor) = parse_lhs(part)? else {
            return Err(formula_err(
                part.first().map_or(1, |t| t.col),
                "empty response expression on formula left-hand side",
            ));
        };
        out.push((factor.canonical_name(), Some(factor)));
    }
    Ok(out)
}

fn format_expanded_formula_raw(
    lhs_label: &str,
    has_intercept: bool,
    terms: &[Term],
    offsets: &[ArithExpr],
    random_effects: &[RandomEffectTerm],
    fe_terms: &[FixedEffectTerm],
    iv_source: Option<&str>,
) -> String {
    let mut rhs_parts: Vec<String> = Vec::new();
    let any_fe_intercept = fe_terms.iter().any(|fe| fe.include_intercept);
    if !has_intercept && !any_fe_intercept {
        rhs_parts.push("0".to_owned());
    }
    if terms.is_empty() && has_intercept {
        rhs_parts.push("1".to_owned());
    } else {
        for t in terms {
            rhs_parts.push(t.name());
        }
    }
    for off in offsets {
        rhs_parts.push(format!("offset({})", off.canonical_name()));
    }
    for re in random_effects {
        let mut re_lhs_parts: Vec<String> = Vec::new();
        if !re.has_intercept {
            re_lhs_parts.push("0".to_owned());
        }
        if re.terms.is_empty() && re.has_intercept {
            re_lhs_parts.push("1".to_owned());
        } else {
            for t in &re.terms {
                re_lhs_parts.push(t.name());
            }
        }
        let re_lhs = if re_lhs_parts.is_empty() {
            "0".to_owned()
        } else {
            re_lhs_parts.join(" + ")
        };
        let sep = if re.correlated { "|" } else { "||" };
        rhs_parts.push(format!("({re_lhs} {sep} {})", re.group_name()));
    }
    let rhs_str = if rhs_parts.is_empty() {
        "0".to_owned()
    } else {
        rhs_parts.join(" + ")
    };

    let mut s = if lhs_label.is_empty() {
        format!("~ {rhs_str}")
    } else {
        format!("{lhs_label} ~ {rhs_str}")
    };
    if !fe_terms.is_empty() {
        let fe_str = fe_terms
            .iter()
            .map(FixedEffectTerm::name)
            .collect::<Vec<_>>()
            .join(" + ");
        s.push_str(" | ");
        s.push_str(&fe_str);
    }
    if let Some(iv_s) = iv_source {
        s.push_str(" | ");
        s.push_str(iv_s);
    }
    s
}

/// Top-level entry point called by [`Formula::parse_multi`].
pub(crate) fn parse_multi_formula(input: &str) -> SoResult<MultiFormula> {
    let tokens = tokenize(input)?;
    if tokens.is_empty() {
        return Err(SoError::FormulaError("formula cannot be empty".to_owned()));
    }

    let tilde_idx = find_top_level(&tokens, |k| *k == TokenKind::Tilde)?.ok_or_else(|| {
        formula_err(
            tokens[0].col,
            "formula must contain `~` separating response and predictors",
        )
    })?;

    let lhs_slice = &tokens[..tilde_idx];
    let rhs_slice = &tokens[tilde_idx + 1..];
    if rhs_slice.is_empty() {
        return Err(formula_err(
            tokens[tilde_idx].col,
            "expected right-hand side predictors after `~`",
        ));
    }

    let lhs_items = parse_multi_lhs(lhs_slice)?;
    let parts = split_top_level_pipes(rhs_slice)?;
    if parts.len() > 3 {
        let col = parts[3].first().map_or(1, |t| t.col);
        return Err(formula_err(
            col,
            "formula supports at most 3 `|`-separated parts (`rhs | fe | (endog ~ instruments)`)",
        ));
    }

    // Expand main RHS stepwise macro (at most 1).
    let rhs_token_branches = expand_stepwise_section(input, parts[0], "the main right-hand side")?;
    let mut rhs_branches: Vec<(String, FormulaExpr)> = Vec::with_capacity(rhs_token_branches.len());
    for (label, tok_vec) in rhs_token_branches {
        if tok_vec.is_empty() {
            rhs_branches.push((label, FormulaExpr::Empty));
        } else {
            let mut mp = Parser::new(&tok_vec);
            let ast = mp.parse_formula_expr(true, true)?;
            mp.expect_eof()?;
            rhs_branches.push((label, ast));
        }
    }

    // Parse optional FE (with at most 1 stepwise macro) and optional IV part.
    let mut fe_branches: Vec<(String, Vec<FixedEffectTerm>)> = vec![(String::new(), Vec::new())];
    let mut iv: Option<IvSpec> = None;
    let mut iv_source: Option<&str> = None;

    if parts.len() >= 2 {
        let p1_inner = unwrap_outer_parens(parts[1]);
        let p1_is_iv = find_top_level(p1_inner, |k| *k == TokenKind::Tilde)?.is_some();
        if p1_is_iv {
            if parts.len() == 3 {
                let col = parts[2].first().map_or(1, |t| t.col);
                return Err(formula_err(
                    col,
                    "instrumental-variables block must be the final `|`-separated part",
                ));
            }
            reject_any_stepwise(parts[1], "in instrumental-variables specification")?;
            iv = Some(parse_iv_part(parts[1])?);
            iv_source = Some(slice_source(input, parts[1]));
        } else {
            let fe_token_branches =
                expand_stepwise_section(input, parts[1], "the fixed-effects section")?;
            fe_branches.clear();
            for (label, tok_vec) in fe_token_branches {
                if tok_vec.is_empty() {
                    fe_branches.push((label, Vec::new()));
                } else {
                    let fe_terms = parse_fe_part(&tok_vec)?;
                    fe_branches.push((label, fe_terms));
                }
            }
            if parts.len() == 3 {
                let p2_inner = unwrap_outer_parens(parts[2]);
                if find_top_level(p2_inner, |k| *k == TokenKind::Tilde)?.is_none() {
                    let col = parts[2].first().map_or(1, |t| t.col);
                    return Err(formula_err(
                        col,
                        "third `|`-separated formula part must be an IV block `(endog ~ instruments)`",
                    ));
                }
                reject_any_stepwise(parts[2], "in instrumental-variables specification")?;
                iv = Some(parse_iv_part(parts[2])?);
                iv_source = Some(slice_source(input, parts[2]));
            }
        }
    }

    let lhs_labels: Vec<String> = lhs_items.iter().map(|(l, _)| l.clone()).collect();
    let rhs_step_labels: Vec<String> = rhs_branches.iter().map(|(l, _)| l.clone()).collect();
    let fe_step_labels: Vec<String> = fe_branches.iter().map(|(l, _)| l.clone()).collect();

    let total = fe_branches.len() * lhs_items.len() * rhs_branches.len();
    let mut specs = Vec::with_capacity(total);

    // Deterministic Cartesian expansion: (fe_branch) × (lhs) × (rhs_branch).
    for (fe_branch_idx, (fe_step_label, fe_terms)) in fe_branches.iter().enumerate() {
        let any_fe_intercept = fe_terms.iter().any(|fe| fe.include_intercept);
        for (lhs_idx, (lhs_label, lhs_factor)) in lhs_items.iter().enumerate() {
            for (rhs_branch_idx, (rhs_step_label, rhs_ast)) in rhs_branches.iter().enumerate() {
                let expanded = expand_formula_expr(rhs_ast, !any_fe_intercept)?;
                validate_sunab_terms(&expanded.terms)?;
                let has_intercept = if any_fe_intercept {
                    false
                } else {
                    expanded.has_intercept
                };
                let raw = format_expanded_formula_raw(
                    lhs_label,
                    has_intercept,
                    &expanded.terms,
                    &expanded.offsets,
                    &expanded.random_effects,
                    fe_terms,
                    iv_source,
                );
                let formula = Formula {
                    raw,
                    lhs: lhs_factor.clone(),
                    has_intercept,
                    terms: expanded.terms,
                    fe_terms: fe_terms.clone(),
                    iv: iv.clone(),
                    random_effects: expanded.random_effects,
                    offsets: expanded.offsets,
                    main_rhs_ast: rhs_ast.clone(),
                };
                specs.push(MultiFormulaSpec {
                    formula,
                    lhs_label: lhs_label.clone(),
                    rhs_step_label: rhs_step_label.clone(),
                    fe_step_label: fe_step_label.clone(),
                    fe_branch_idx,
                    lhs_idx,
                    rhs_branch_idx,
                });
            }
        }
    }

    Ok(MultiFormula {
        raw: input.to_owned(),
        lhs_labels,
        rhs_step_labels,
        fe_step_labels,
        specs,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wilkinson_algebraic_expansion_matches_r() {
        let f1 = Formula::parse("y ~ (a + b + c)^2").unwrap();
        assert!(f1.has_intercept);
        assert_eq!(f1.lhs, Some(Factor::Var("y".to_owned())));
        assert_eq!(f1.term_names(), vec!["a", "b", "c", "a:b", "a:c", "b:c"]);

        let f2 = Formula::parse("y ~ a * b - a:b").unwrap();
        assert!(f2.has_intercept);
        assert_eq!(f2.term_names(), vec!["a", "b"]);

        let f2_comm = Formula::parse("y ~ a * b - b:a").unwrap();
        assert_eq!(f2_comm.term_names(), vec!["a", "b"]);

        let f3 = Formula::parse("y ~ a / b").unwrap();
        assert_eq!(f3.term_names(), vec!["a", "a:b"]);

        let f3_chain = Formula::parse("y ~ a / b / c").unwrap();
        assert_eq!(f3_chain.term_names(), vec!["a", "a:b", "a:b:c"]);

        let f4 = Formula::parse("y ~ 0 + x1 + x2").unwrap();
        assert!(!f4.has_intercept);
        assert_eq!(f4.term_names(), vec!["x1", "x2"]);

        let f5 = Formula::parse("y ~ x1 - 1").unwrap();
        assert!(!f5.has_intercept);
        assert_eq!(f5.term_names(), vec!["x1"]);

        let f6 = Formula::parse("~ x1 + x2").unwrap();
        assert_eq!(f6.lhs, None);
        assert!(f6.has_intercept);
        assert_eq!(f6.term_names(), vec!["x1", "x2"]);

        let f_dot = Formula::parse("y ~ .").unwrap();
        assert!(f_dot.contains_dot());
        assert_eq!(f_dot.term_names(), vec!["."]);
    }

    #[test]
    fn fixest_fe_and_iv_three_part_syntax_parses() {
        let fe_only = Formula::parse("y ~ x1 + x2 | fe1 + fe2").unwrap();
        assert!(!fe_only.has_intercept);
        assert_eq!(fe_only.term_names(), vec!["x1", "x2"]);
        let fe_names: Vec<String> = fe_only.fe_terms.iter().map(FixedEffectTerm::name).collect();
        assert_eq!(fe_names, vec!["fe1", "fe2"]);
        assert!(fe_only.iv.is_none());

        let iv_only = Formula::parse("y ~ x_exog | (x_endog ~ z1 + z2)").unwrap();
        assert!(iv_only.has_intercept);
        assert_eq!(iv_only.term_names(), vec!["x_exog"]);
        assert!(iv_only.fe_terms.is_empty());
        let iv = iv_only.iv.as_ref().unwrap();
        assert_eq!(
            iv.endog.iter().map(Term::name).collect::<Vec<_>>(),
            vec!["x_endog"]
        );
        assert_eq!(
            iv.instruments.iter().map(Term::name).collect::<Vec<_>>(),
            vec!["z1", "z2"]
        );

        let three = Formula::parse("y ~ x_exog | fe1 + fe2 | (x_endog ~ z1 + z2)").unwrap();
        assert!(!three.has_intercept);
        assert_eq!(three.term_names(), vec!["x_exog"]);
        assert_eq!(three.fe_terms.len(), 2);
        assert!(three.iv.is_some());
    }

    #[test]
    fn lme4_random_effects_nesting_and_uncorrelated_expand() {
        let corr = Formula::parse("y ~ x + (1 + x | group)").unwrap();
        assert!(corr.has_intercept);
        assert_eq!(corr.term_names(), vec!["x"]);
        assert_eq!(corr.random_effects.len(), 1);
        assert!(corr.random_effects[0].has_intercept);
        assert!(corr.random_effects[0].correlated);
        assert_eq!(corr.random_effects[0].group_name(), "group");
        assert_eq!(corr.random_effects[0].terms.len(), 1);

        let no_int = Formula::parse("y ~ x + (0 + x | group)").unwrap();
        assert_eq!(no_int.random_effects.len(), 1);
        assert!(!no_int.random_effects[0].has_intercept);
        assert_eq!(no_int.random_effects[0].terms[0].name(), "x");

        let uncorr = Formula::parse("y ~ x + (1 + x || group)").unwrap();
        assert_eq!(uncorr.random_effects.len(), 2);
        assert!(uncorr.random_effects[0].has_intercept);
        assert!(uncorr.random_effects[0].terms.is_empty());
        assert!(!uncorr.random_effects[0].correlated);
        assert!(!uncorr.random_effects[1].has_intercept);
        assert_eq!(uncorr.random_effects[1].terms[0].name(), "x");
        assert!(!uncorr.random_effects[1].correlated);

        let nested = Formula::parse("y ~ x + (1 | g1/g2)").unwrap();
        assert_eq!(nested.random_effects.len(), 2);
        assert_eq!(nested.random_effects[0].group_name(), "g1");
        assert_eq!(nested.random_effects[1].group_name(), "g1:g2");
    }

    #[test]
    fn transforms_and_syntax_error_positions_work() {
        let f = Formula::parse(
            "log(y) ~ I(x^2 + 2*z) + poly(x, 3) + C(reg, Treatment, ref=1) + bs(t, 5, 2) + ns(u, 4) + L(x, 1) + D(z, 2) + offset(log(pop))",
        )
        .unwrap();
        assert!(matches!(f.lhs, Some(Factor::Log(_))));
        assert_eq!(f.offsets.len(), 1);
        assert_eq!(f.terms.len(), 7);

        let err = Formula::parse("y ~ x + ").unwrap_err();
        assert!(matches!(err, SoError::FormulaError(ref s) if s.contains("column")));

        let err2 = Formula::parse("y ~ x + @bad").unwrap_err();
        assert!(matches!(err2, SoError::FormulaError(ref s) if s.contains("column 9")));
    }
}
