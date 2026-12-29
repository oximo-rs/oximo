//! CPLEX LP file format import and export.
//!
//! CPLEX LP is a widely supported text format for linear and quadratic
//! optimization problems. It supports a single objective, assumes variables
//! are non-negative by default, and uses an explicit `Bounds` section for free
//! variables. Bounds are read strictly: each side of a variable may be declared
//! once (`x = v` and `lo <= x <= hi` declare both), `free` only removes the
//! implicit lower bound of 0, and inconsistent bounds are rejected on import.
//! This module imports the LP/QP subset represented by `oximo-core`
//! and exports linear and quadratic LP/MILP/QP/QCP models.
//!
//! [`write_lp`] writes an oximo [`Model`] to any `std::io::Write`.
//! [`read_lp`] and [`read_lp_file`] import streams and files, respectively.
//!
//! References:
//! - "CPLEX lp files," lp_solve. <https://lpsolve.sourceforge.net/5.5/CPLEX-format.htm> (accessed May 11, 2026).
//! - IBM, "Quadratic terms in LP file format." <https://www.ibm.com/docs/en/icos/22.1.2?topic=representation-quadratic-terms-in-lp-file-format>
//! - IBM, "Constraints in LP file format." <https://www.ibm.com/docs/en/icos/22.1.0?topic=representation-constraints-in-lp-file-format>

use oximo_core::ModelCore;
use std::fs::File;
use std::io::{BufRead, BufReader, Read, Write};
use std::path::Path;

use oximo_core::{Domain, Model, ObjectiveSense, Relate, Sense, SosType, var_name};
use oximo_expr::{Expr, QuadraticTerms, describe_nonlinear_term, extract_quadratic};
use rustc_hash::{FxHashMap, FxHashSet};

use crate::error::IoError;

/// Read a CPLEX LP stream.
///
/// # Errors
///
/// Returns [`IoError`] for I/O failures, malformed syntax, or unsupported sections.
pub fn read_lp<R: Read>(input: R) -> Result<Model, IoError> {
    parse_lp(BufReader::new(input), "lp_model")
}

/// Read a CPLEX LP file. The file stem is used as the model name.
///
/// # Errors
///
/// Returns [`IoError`] for I/O failures, malformed syntax, or unsupported sections.
pub fn read_lp_file(path: impl AsRef<Path>) -> Result<Model, IoError> {
    let path = path.as_ref();
    let name = path.file_stem().and_then(|x| x.to_str()).unwrap_or("lp_model");
    parse_lp(BufReader::new(File::open(path)?), name)
}

#[derive(Clone, Debug)]
enum Ast {
    Const(f64),
    Var(String),
    Sum(Vec<(bool, Ast)>),
    Mul(Box<Ast>, Box<Ast>),
    Div(Box<Ast>, Box<Ast>),
    Neg(Box<Ast>),
    Pow(Box<Ast>, u32),
    Bracket(Box<Ast>),
}

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Word(String),
    Number(f64),
    Plus,
    Minus,
    Star,
    Caret,
    Slash,
    LParen,
    RParen,
    LBracket,
    RBracket,
    Colon,
    Le,
    Ge,
    Eq,
}

#[derive(Clone, Debug, PartialEq)]
struct Token {
    kind: Tok,
    column: usize,
}

fn invalid_lp(line: usize, column: usize, message: impl Into<String>) -> IoError {
    IoError::InvalidLp { line, column, message: message.into() }
}

#[expect(clippy::too_many_lines, reason = "tokenization")]
fn lex(line: &str, line_no: usize) -> Result<Vec<Token>, IoError> {
    let chars: Vec<char> = line.chars().collect();
    let mut out = Vec::new();
    let mut i = 0;
    while i < chars.len() {
        let c = chars[i];
        if c.is_whitespace() {
            i += 1;
            continue;
        }
        let col = i + 1;
        let tok = match c {
            '+' => {
                i += 1;
                Tok::Plus
            }
            '-' => {
                i += 1;
                Tok::Minus
            }
            '*' => {
                i += 1;
                Tok::Star
            }
            '^' => {
                i += 1;
                Tok::Caret
            }
            '/' => {
                i += 1;
                Tok::Slash
            }
            '(' => {
                i += 1;
                Tok::LParen
            }
            ')' => {
                i += 1;
                Tok::RParen
            }
            '[' => {
                i += 1;
                Tok::LBracket
            }
            ']' => {
                i += 1;
                Tok::RBracket
            }
            ':' => {
                i += 1;
                Tok::Colon
            }
            '=' if chars.get(i + 1) == Some(&'<') => {
                i += 2;
                Tok::Le
            }
            '=' if chars.get(i + 1) == Some(&'>') => {
                i += 2;
                Tok::Ge
            }
            '=' if chars.get(i + 1) == Some(&'=') => {
                i += 2;
                Tok::Eq
            }
            '=' => {
                i += 1;
                Tok::Eq
            }
            '<' if chars.get(i + 1) == Some(&'=') => {
                i += 2;
                Tok::Le
            }
            '>' if chars.get(i + 1) == Some(&'=') => {
                i += 2;
                Tok::Ge
            }
            '<' => {
                i += 1;
                Tok::Le
            }
            '>' => {
                i += 1;
                Tok::Ge
            }
            _ if c.is_ascii_digit() || c == '.' => {
                let start = i;
                i += 1;
                while i < chars.len()
                    && (chars[i].is_ascii_digit()
                        || matches!(chars[i], '.' | 'e' | 'E' | '+' | '-'))
                {
                    if (chars[i] == '+' || chars[i] == '-')
                        && !matches!(chars.get(i.wrapping_sub(1)), Some('e' | 'E'))
                    {
                        break;
                    }
                    i += 1;
                }
                let s: String = chars[start..i].iter().collect();
                let n = s
                    .parse::<f64>()
                    .map_err(|_| invalid_lp(line_no, col, format!("invalid number {s}")))?;
                if !n.is_finite() {
                    return Err(invalid_lp(line_no, col, "non-finite number"));
                }
                Tok::Number(n)
            }
            _ => {
                let start = i;
                i += 1;
                while i < chars.len()
                    && !chars[i].is_whitespace()
                    && !matches!(
                        chars[i],
                        '+' | '-' | '*' | '^' | '/' | '(' | ')' | '[' | ']' | ':' | '<' | '>' | '='
                    )
                {
                    i += 1;
                }
                Tok::Word(chars[start..i].iter().collect())
            }
        };
        out.push(Token { kind: tok, column: col });
    }
    Ok(out)
}

struct ExprParser {
    toks: Vec<Token>,
    pos: usize,
    line: usize,
}

impl ExprParser {
    fn new(toks: Vec<Token>, line: usize) -> Self {
        Self { toks, pos: 0, line }
    }

    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos).map(|token| &token.kind)
    }

    fn take(&mut self) -> Option<Token> {
        let t = self.toks.get_mut(self.pos).map(|token| {
            let column = token.column;
            std::mem::replace(token, Token { kind: Tok::Number(0.0), column })
        });
        self.pos += usize::from(t.is_some());
        t
    }

    fn parse(mut self) -> Result<Ast, IoError> {
        let e = self.sum()?;
        if self.pos != self.toks.len() {
            let column = self.toks.get(self.pos).map_or(self.pos + 1, |token| token.column);
            return Err(invalid_lp(self.line, column, "unexpected token"));
        }
        Ok(e)
    }

    fn sum(&mut self) -> Result<Ast, IoError> {
        let first = self.product()?;
        if !matches!(self.peek(), Some(Tok::Plus | Tok::Minus)) {
            return Ok(first);
        }
        let mut terms = vec![(false, first)];
        while matches!(self.peek(), Some(Tok::Plus | Tok::Minus)) {
            let negative = matches!(self.take().map(|t| t.kind), Some(Tok::Minus));
            terms.push((negative, self.product()?));
        }
        Ok(Ast::Sum(terms))
    }

    fn product(&mut self) -> Result<Ast, IoError> {
        let mut lhs = self.unary()?;
        loop {
            match self.peek() {
                Some(Tok::Star) => {
                    self.take();
                    lhs = Ast::Mul(Box::new(lhs), Box::new(self.unary()?));
                }
                Some(Tok::Slash) => {
                    self.take();
                    lhs = Ast::Div(Box::new(lhs), Box::new(self.unary()?));
                }
                Some(Tok::Number(_) | Tok::Word(_))
                    if matches!(&lhs, Ast::Const(_))
                        || matches!(&lhs, Ast::Neg(inner) if matches!(inner.as_ref(), Ast::Const(_))) =>
                {
                    lhs = Ast::Mul(Box::new(lhs), Box::new(self.unary()?));
                }
                _ => break,
            }
        }
        Ok(lhs)
    }

    fn unary(&mut self) -> Result<Ast, IoError> {
        match self.peek() {
            Some(Tok::Plus) => {
                self.take();
                self.unary()
            }
            Some(Tok::Minus) => {
                self.take();
                Ok(Ast::Neg(Box::new(self.unary()?)))
            }
            _ => self.power(),
        }
    }

    fn power(&mut self) -> Result<Ast, IoError> {
        let mut a = self.atom()?;
        if matches!(self.peek(), Some(Tok::Caret)) {
            self.take();
            let n = match self.take() {
                Some(Token { kind: Tok::Number(x), column }) if x >= 0.0 && x.fract() == 0.0 => x
                    .to_string()
                    .parse::<u32>()
                    .map_err(|_| invalid_lp(self.line, column, "power is too large"))?,
                Some(Token { column, .. }) => {
                    return Err(invalid_lp(
                        self.line,
                        column,
                        "power must be a nonnegative integer",
                    ));
                }
                None => {
                    return Err(invalid_lp(
                        self.line,
                        self.pos + 1,
                        "power must be a nonnegative integer",
                    ));
                }
            };
            a = Ast::Pow(Box::new(a), n);
        }
        Ok(a)
    }

    fn atom(&mut self) -> Result<Ast, IoError> {
        match self.take() {
            Some(Token { kind: Tok::Number(x), .. }) => Ok(Ast::Const(x)),
            Some(Token { kind: Tok::Word(s), column }) => {
                if s.eq_ignore_ascii_case("inf") || s.eq_ignore_ascii_case("infinity") {
                    return Err(invalid_lp(self.line, column, "infinity is valid only in bounds"));
                }
                Ok(Ast::Var(s))
            }
            Some(Token { kind: Tok::LParen, .. }) => {
                let e = self.sum()?;
                if let Some(token) = self.take() {
                    if !matches!(token.kind, Tok::RParen) {
                        return Err(invalid_lp(self.line, token.column, "missing ')'"));
                    }
                } else {
                    return Err(invalid_lp(self.line, self.pos, "missing ')'"));
                }
                Ok(e)
            }
            Some(Token { kind: Tok::LBracket, .. }) => {
                let e = self.sum()?;
                if let Some(token) = self.take() {
                    if !matches!(token.kind, Tok::RBracket) {
                        return Err(invalid_lp(self.line, token.column, "missing ']'"));
                    }
                } else {
                    return Err(invalid_lp(self.line, self.pos, "missing ']'"));
                }
                Ok(Ast::Bracket(Box::new(e)))
            }
            Some(Token { column, .. }) => Err(invalid_lp(self.line, column, "expected expression")),
            None => Err(invalid_lp(self.line, self.pos, "expected expression")),
        }
    }
}

fn degree(a: &Ast) -> u32 {
    match a {
        Ast::Const(_) => 0,
        Ast::Var(_) => 1,
        Ast::Sum(terms) => terms.iter().map(|(_, a)| degree(a)).max().unwrap_or(0),
        Ast::Mul(a, b) => degree(a).saturating_add(degree(b)),
        Ast::Div(a, b) => {
            if degree(b) == 0 {
                degree(a)
            } else {
                3
            }
        }
        Ast::Neg(a) | Ast::Bracket(a) => degree(a),
        Ast::Pow(a, n) => degree(a).saturating_mul(*n),
    }
}

fn lower<'a>(
    m: &'a ModelCore,
    vars: &FxHashMap<String, Expr<'a>>,
    a: Ast,
) -> Result<Expr<'a>, IoError> {
    match a {
        Ast::Const(x) => Ok(m.__constant(x).as_dynamic()),
        Ast::Var(v) => {
            vars.get(&v).cloned().ok_or_else(|| invalid_lp(1, 1, format!("unknown variable {v}")))
        }
        Ast::Sum(terms) => {
            let terms = terms
                .into_iter()
                .map(|(negative, term)| {
                    lower(m, vars, term).map(|expr| if negative { -expr } else { expr })
                })
                .collect::<Result<Vec<_>, _>>()?;
            Ok(terms.into_iter().sum())
        }
        Ast::Mul(a, b) => Ok(lower(m, vars, *a)? * lower(m, vars, *b)?),
        Ast::Div(a, b) => Ok(lower(m, vars, *a)? / lower(m, vars, *b)?),
        Ast::Neg(a) => Ok(-lower(m, vars, *a)?),
        Ast::Pow(a, n) => Ok(lower(m, vars, *a)?.powi(i32::try_from(n).unwrap_or(i32::MAX))),
        Ast::Bracket(a) => lower(m, vars, *a),
    }
}

#[derive(Default)]
struct ParsedLp {
    sense: Option<ObjectiveSense>,
    rows: Vec<(String, Ast, Sense, f64)>,
    bounds: FxHashMap<String, DeclaredBounds>,
    general: Vec<String>,
    binary: Vec<String>,
    semi: Vec<String>,
    vars: Vec<String>,
    var_set: FxHashSet<String>,
    sos: Vec<ParsedLpSos>,
    indicators: Vec<ParsedLpIndicator>,
}

/// Bound sides explicitly declared in the `Bounds` section, with the line of
/// each declaration for diagnostics.
#[derive(Default)]
struct DeclaredBounds {
    lower: Option<(f64, usize)>,
    upper: Option<(f64, usize)>,
    free: Option<usize>,
}

impl DeclaredBounds {
    fn resolve(&self) -> (f64, f64) {
        let lb = match (self.lower, self.free) {
            (Some((v, _)), _) => v,
            (None, Some(_)) => f64::NEG_INFINITY,
            (None, None) => 0.0,
        };
        (lb, self.upper.map_or(f64::INFINITY, |(v, _)| v))
    }

    /// Line of the declaration that made the bounds what they are.
    fn last_line(&self) -> usize {
        [self.lower.map(|(_, l)| l), self.upper.map(|(_, l)| l), self.free]
            .into_iter()
            .flatten()
            .max()
            .unwrap_or(1)
    }
}

struct ParsedLpIndicator {
    name: String,
    trigger: String,
    active_value: bool,
    expr: Ast,
    sense: Sense,
    rhs: f64,
}

struct ParsedLpSos {
    name: String,
    sos_type: SosType,
    members: Vec<(String, f64)>,
}

fn strip_comment(line: &str) -> &str {
    line.split_once('\\').map_or(line, |(x, _)| x)
}

fn has_comparison(text: &str) -> bool {
    text.contains("<=")
        || text.contains(">=")
        || text.contains("=<")
        || text.contains("=>")
        || text.contains("==")
        || text.contains('<')
        || text.contains('>')
        || text.contains('=')
}

fn has_rhs(text: &str) -> bool {
    let normalized = text.replace("=<", "<=").replace("=>", ">=").replace("==", "=");
    ["<=", ">=", "<", ">", "="]
        .iter()
        .find_map(|operator| normalized.find(operator).map(|pos| pos + operator.len()))
        .is_some_and(|end| !normalized[end..].trim().is_empty())
}

fn section(line: &str) -> Option<&'static str> {
    let s = line.trim().to_ascii_lowercase();
    match s.as_str() {
        "minimize" | "minimise" | "minimum" | "min" => Some("objective_min"),
        "maximize" | "maximise" | "maximum" | "max" => Some("objective_max"),
        "subject to" | "such that" | "st" | "s.t." | "st." => Some("rows"),
        "bounds" | "bound" => Some("bounds"),
        "general" | "generals" | "gen" | "integer" | "integers" => Some("general"),
        "binary" | "binaries" | "bin" => Some("binary"),
        "semi-continuous" | "semis" | "semi" => Some("semi"),
        "end" => Some("end"),
        "indicators" | "lazy constraints" | "user cuts" | "pwl" | "multi-objective" => {
            Some("unsupported")
        }
        "sos" => Some("sos"),
        _ => None,
    }
}

fn parse_sos_line(line: &str, line_no: usize, p: &mut ParsedLp) -> Result<(), IoError> {
    let (name, body) = line
        .split_once(':')
        .ok_or_else(|| invalid_lp(line_no, 1, "SOS row needs a name and colon"))?;
    let name = name.trim().to_owned();
    validate_lp_row_name(&name)?;
    let (ty, members) = body
        .split_once("::")
        .ok_or_else(|| invalid_lp(line_no, 1, "SOS row needs `S1 ::` or `S2 ::`"))?;
    if ty.contains(':') {
        return Err(invalid_lp(line_no, 1, "SOS row names cannot contain `:`"));
    }
    let sos_type = match ty.trim().to_ascii_uppercase().as_str() {
        "S1" => SosType::Sos1,
        "S2" => SosType::Sos2,
        _ => return Err(invalid_lp(line_no, 1, "SOS type must be S1 or S2")),
    };
    let toks = lex(members, line_no)?;
    let mut parsed = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        let Some(Token { kind: Tok::Word(var), .. }) = toks.get(i) else {
            return Err(invalid_lp(line_no, 1, "SOS member needs a variable name"));
        };
        i += 1;
        if !matches!(toks.get(i).map(|t| &t.kind), Some(Tok::Colon)) {
            return Err(invalid_lp(line_no, 1, "SOS member needs `variable: weight`"));
        }
        i += 1;
        let mut weight_pos = i;
        let Some(weight) = bound_value(&toks, &mut weight_pos) else {
            return Err(invalid_lp(line_no, 1, "SOS member needs a numeric weight"));
        };
        if !weight.is_finite() {
            return Err(invalid_lp(line_no, 1, "SOS weight must be finite"));
        }
        parsed.push((var.clone(), weight));
        i = weight_pos;
    }
    if parsed.is_empty() {
        return Err(invalid_lp(line_no, 1, "SOS row has no members"));
    }
    p.sos.push(ParsedLpSos { name, sos_type, members: parsed });
    Ok(())
}

fn parse_constraint_line(
    line: &str,
    line_no: usize,
    pending: &mut String,
    pending_line: &mut usize,
    p: &mut ParsedLp,
) -> Result<(), IoError> {
    if pending.is_empty() && line.contains("::") {
        return Err(IoError::UnsupportedLp {
            section: "Subject To".into(),
            feature: "SOS or indicator constraints are not represented by oximo-core".into(),
        });
    }
    if !pending.is_empty() && line.contains(':') && !has_comparison(pending) {
        return Err(invalid_lp(
            line_no,
            1,
            "new constraint begins before the previous constraint is complete",
        ));
    }
    if pending.is_empty() {
        *pending_line = line_no;
    }
    pending.push(' ');
    pending.push_str(line);

    let (name, body) = pending
        .split_once(':')
        .map_or((String::new(), pending.as_str()), |(n, b)| (n.trim().to_owned(), b));
    if let Some((trigger_text, indicator_body)) = body.split_once("->") {
        if indicator_body.contains("->") {
            return Err(invalid_lp(line_no, 1, "indicator constraint needs exactly one `->`"));
        }
        if !has_comparison(indicator_body) || !has_rhs(indicator_body) {
            return Ok(());
        }
        let trigger_tokens = lex(trigger_text.trim(), line_no)?;
        if trigger_tokens.len() != 3 {
            return Err(invalid_lp(
                line_no,
                1,
                "indicator trigger must be `binary = 0` or `binary = 1`",
            ));
        }
        let trigger = match &trigger_tokens[0].kind {
            Tok::Word(name) => name.clone(),
            _ => return Err(invalid_lp(line_no, 1, "indicator trigger must be a variable")),
        };
        if !matches!(trigger_tokens[1].kind, Tok::Eq) {
            return Err(invalid_lp(line_no, 1, "indicator trigger needs `=`"));
        }
        let active_value = match trigger_tokens[2].kind {
            Tok::Number(v) if v.to_bits() == 0.0f64.to_bits() => false,
            Tok::Number(v) if v.to_bits() == 1.0f64.to_bits() => true,
            _ => return Err(invalid_lp(line_no, 1, "indicator trigger value must be 0 or 1")),
        };
        let (expr, sense, rhs) = parse_row(indicator_body, *pending_line)?;
        collect_vars(&expr, &mut p.vars, &mut p.var_set);
        if p.var_set.insert(trigger.clone()) {
            p.vars.push(trigger.clone());
        }
        p.indicators.push(ParsedLpIndicator { name, trigger, active_value, expr, sense, rhs });
        pending.clear();
    } else if has_comparison(body) && has_rhs(body) {
        let (expr, sense, rhs) = parse_row(body, *pending_line)?;
        collect_vars(&expr, &mut p.vars, &mut p.var_set);
        p.rows.push((name, expr, sense, rhs));
        pending.clear();
    }
    Ok(())
}

fn parse_lp<R: BufRead>(mut input: R, model_name: &str) -> Result<Model, IoError> {
    let mut p = ParsedLp::default();
    let mut current = "";
    let mut objective_lines = Vec::new();
    let mut pending = String::new();
    let mut pending_line = 1;
    let mut ended = false;
    let mut line_buffer = String::new();
    let mut line_count = 0;
    loop {
        line_buffer.clear();
        if input.read_line(&mut line_buffer)? == 0 {
            break;
        }
        line_count += 1;
        let line = strip_comment(line_buffer.trim_end_matches(['\r', '\n'])).trim();
        if line.is_empty() {
            continue;
        }
        if ended {
            return Err(invalid_lp(line_count, 1, "content after End section"));
        }
        let lower_line = line.to_ascii_lowercase();
        let inline_objective = if ["minimize ", "minimise ", "minimum ", "min "]
            .iter()
            .any(|prefix| lower_line.starts_with(prefix))
        {
            Some((ObjectiveSense::Minimize, "objective_min"))
        } else if ["maximize ", "maximise ", "maximum ", "max "]
            .iter()
            .any(|prefix| lower_line.starts_with(prefix))
        {
            Some((ObjectiveSense::Maximize, "objective_max"))
        } else {
            None
        };
        if let Some((sense, section_name)) = inline_objective {
            p.sense = Some(sense);
            current = section_name;
            objective_lines.push(line[lower_line.find(' ').unwrap_or(0)..].trim().to_string());
            continue;
        }
        if let Some(s) = section(line) {
            if s == "end" {
                ended = true;
                continue;
            }
            if s == "unsupported" {
                // TODO: Add native indicator, PWL, and MO
                // representations before importing these sections.
                return Err(IoError::UnsupportedLp {
                    section: line.to_owned(),
                    feature: "not represented by oximo-core".into(),
                });
            }
            current = s;
            if s == "objective_min" {
                p.sense = Some(ObjectiveSense::Minimize);
                continue;
            }
            if s == "objective_max" {
                p.sense = Some(ObjectiveSense::Maximize);
                continue;
            }
            continue;
        }
        match current {
            "objective_min" | "objective_max" => objective_lines.push(line.to_owned()),
            "rows" => {
                parse_constraint_line(line, line_count, &mut pending, &mut pending_line, &mut p)?;
            }
            "sos" => parse_sos_line(line, line_count, &mut p)?,
            "bounds" => parse_bound(line, line_count, &mut p)?,
            "general" => p.general.extend(line.split_whitespace().map(str::to_owned)),
            "binary" => p.binary.extend(line.split_whitespace().map(str::to_owned)),
            "semi" => p.semi.extend(line.split_whitespace().map(str::to_owned)),
            _ => return Err(invalid_lp(line_count, 1, "content before an objective or after End")),
        }
    }
    if !ended {
        return Err(invalid_lp(line_count.max(1), 1, "missing End section"));
    }
    if !pending.is_empty() {
        return Err(invalid_lp(
            pending_line,
            1,
            "constraint is missing a comparison and right-hand side",
        ));
    }
    build_model(p, objective_lines, model_name)
}

#[expect(clippy::too_many_lines)]
fn build_model(
    mut p: ParsedLp,
    objective_lines: Vec<String>,
    model_name: &str,
) -> Result<Model, IoError> {
    let Some(objective_sense) = p.sense else {
        return Err(invalid_lp(1, 1, "missing Minimize or Maximize section"));
    };
    let obj_text = objective_lines.join(" ");
    let obj_text = obj_text.split_once(':').map_or(obj_text.as_str(), |(_, x)| x);
    let obj_toks = lex(obj_text, 1)?;
    let obj = ExprParser::new(obj_toks, 1).parse()?;
    let obj_degree = degree(&obj);
    let feasibility = obj_degree == 0;
    if obj_degree > 2 {
        return Err(invalid_lp(1, 1, "higher-degree expressions are not valid CPLEX LP syntax"));
    }
    collect_vars(&obj, &mut p.vars, &mut p.var_set);
    let general_names: FxHashSet<String> = p.general.iter().cloned().collect();
    let binary_names: FxHashSet<String> = p.binary.iter().cloned().collect();
    let semi_names: FxHashSet<String> = p.semi.iter().cloned().collect();
    let mut sos_names = FxHashSet::default();
    for sos in &p.sos {
        let name = &sos.name;
        let members = &sos.members;
        if !sos_names.insert(name.clone()) {
            return Err(invalid_lp(1, 1, format!("duplicate SOS name {name:?}")));
        }
        let mut vars_seen = FxHashSet::default();
        let mut weights_seen = Vec::new();
        for (var, weight) in members {
            if !vars_seen.insert(var) || weights_seen.contains(weight) {
                return Err(invalid_lp(
                    1,
                    1,
                    format!("duplicate SOS member or weight in {name:?}"),
                ));
            }
            weights_seen.push(*weight);
        }
    }
    for n in p
        .bounds
        .keys()
        .chain(p.general.iter())
        .chain(p.binary.iter())
        .chain(p.semi.iter())
        .chain(p.sos.iter().flat_map(|sos| sos.members.iter().map(|(n, _)| n)))
        .chain(p.indicators.iter().map(|indicator| &indicator.trigger))
    {
        if p.var_set.insert(n.clone()) {
            p.vars.push(n.clone());
        }
    }
    for name in &p.vars {
        validate_lp_variable_name(name)?;
    }
    let m = Model::untyped(model_name);
    let mut vars = FxHashMap::default();
    for var_name in &p.vars {
        let declared = p.bounds.get(var_name);
        let (lb, mut ub) = declared.map_or((0.0, f64::INFINITY), DeclaredBounds::resolve);
        if binary_names.contains(var_name) && declared.is_none() {
            ub = 1.0;
        }
        if lb > ub {
            let line = declared.map_or(1, DeclaredBounds::last_line);
            return Err(invalid_lp(
                line,
                1,
                format!("inconsistent bounds for variable {var_name}: {lb} > {ub}"),
            ));
        }
        let domain = if semi_names.contains(var_name) && general_names.contains(var_name) {
            Domain::SemiInteger { threshold: lb }
        } else if semi_names.contains(var_name) {
            Domain::SemiContinuous { threshold: lb }
        } else if binary_names.contains(var_name) {
            Domain::Binary
        } else if general_names.contains(var_name) {
            Domain::Integer
        } else {
            Domain::Real
        };
        vars.insert(
            var_name.clone(),
            m.__var(var_name.clone()).bounds(lb, ub).domain(domain).build().as_dynamic(),
        );
    }
    let mut used_names = FxHashSet::default();
    for (name, _, _, _) in &p.rows {
        if name.is_empty() {
            continue;
        }
        validate_lp_row_name(name)?;
        if !used_names.insert(name.clone()) {
            return Err(invalid_lp(1, 1, format!("duplicate constraint name {name:?}")));
        }
    }
    for indicator in &p.indicators {
        if indicator.name.is_empty() {
            continue;
        }
        validate_lp_row_name(&indicator.name)?;
        if !used_names.insert(indicator.name.clone()) {
            return Err(invalid_lp(
                1,
                1,
                format!("duplicate constraint name {:?}", indicator.name),
            ));
        }
    }
    let mut next_generated_name = 0;
    for (mut name, expr, sense, rhs) in p.rows {
        if name.is_empty() {
            loop {
                let candidate = format!("c{next_generated_name}");
                next_generated_name += 1;
                if used_names.insert(candidate.clone()) {
                    name = candidate;
                    break;
                }
            }
        }
        if degree(&expr) > 2 {
            return Err(invalid_lp(
                1,
                1,
                format!(
                    "higher-degree expression in constraint {name:?} is not valid CPLEX LP syntax"
                ),
            ));
        }
        validate_lp_rhs(sense, rhs)?;
        let e = lower(&m, &vars, expr)?;
        m.__add_constraint(
            name,
            match sense {
                Sense::Le => e.le(rhs).into_ir(),
                Sense::Ge => e.ge(rhs).into_ir(),
                Sense::Eq => e.eq(rhs).into_ir(),
            },
        );
    }
    for ParsedLpSos { name, sos_type, members } in p.sos {
        let members = members
            .into_iter()
            .map(|(var, weight)| {
                vars.get(&var)
                    .cloned()
                    .ok_or_else(|| invalid_lp(1, 1, format!("unknown SOS variable {var:?}")))
                    .map(|v| (v, weight))
            })
            .collect::<Result<Vec<_>, _>>()?;
        m.add_sos_constraint(name, sos_type, members);
    }
    for indicator in p.indicators {
        let mut name = indicator.name;
        if name.is_empty() {
            loop {
                let candidate = format!("c{next_generated_name}");
                next_generated_name += 1;
                if used_names.insert(candidate.clone()) {
                    name = candidate;
                    break;
                }
            }
        }
        if degree(&indicator.expr) > 1 {
            return Err(invalid_lp(1, 1, "indicator consequent must be affine"));
        }
        let trigger = vars.get(&indicator.trigger).cloned().ok_or_else(|| {
            invalid_lp(1, 1, format!("unknown indicator trigger {:?}", indicator.trigger))
        })?;
        if !binary_names.contains(&indicator.trigger) {
            return Err(invalid_lp(
                1,
                1,
                format!("indicator trigger {:?} is not binary", indicator.trigger),
            ));
        }
        validate_lp_rhs(indicator.sense, indicator.rhs)?;
        let e = lower(&m, &vars, indicator.expr)?;
        let affine =
            e.as_affine().map_err(|_| invalid_lp(1, 1, "indicator consequent must be affine"))?;
        let consequent = match indicator.sense {
            Sense::Le => affine.le(indicator.rhs).into_ir(),
            Sense::Ge => affine.ge(indicator.rhs).into_ir(),
            Sense::Eq => affine.eq(indicator.rhs).into_ir(),
        };
        m.add_indicator_constraint(name, trigger, indicator.active_value, consequent.into_affine());
    }

    // A constant-only objective (e.g. the writer's `obj: 0`) has nothing to
    // optimize, so the model is read as a feasibility problem.
    if feasibility {
        m.__feasibility();
    } else {
        let e = lower(&m, &vars, obj)?;
        match objective_sense {
            ObjectiveSense::Minimize => m.__minimize(e),
            ObjectiveSense::Maximize => m.__maximize(e),
        }
    }
    Ok(m)
}

fn validate_lp_rhs(sense: Sense, rhs: f64) -> Result<(), IoError> {
    let invalid = rhs.is_nan()
        || match sense {
            Sense::Le => rhs == f64::NEG_INFINITY,
            Sense::Ge => rhs == f64::INFINITY,
            Sense::Eq => !rhs.is_finite(),
        };
    if invalid {
        return Err(invalid_lp(1, 1, "constraint has invalid numeric bound"));
    }
    Ok(())
}

fn validate_lp_variable_name(name: &str) -> Result<(), IoError> {
    if name.is_empty() || name.chars().any(char::is_control) || name.contains('\\') {
        return Err(invalid_lp(
            1,
            1,
            format!("variable name {name:?} contains characters not representable in LP syntax"),
        ));
    }
    if name.eq_ignore_ascii_case("inf") || name.eq_ignore_ascii_case("infinity") {
        return Err(invalid_lp(
            1,
            1,
            format!("variable name {name:?} is reserved for an LP bound"),
        ));
    }
    let tokens = lex(name, 1)?;
    if !matches!(tokens.as_slice(), [Token { kind: Tok::Word(word), .. }] if word == name) {
        return Err(invalid_lp(
            1,
            1,
            format!("variable name {name:?} cannot be represented as one LP identifier"),
        ));
    }
    Ok(())
}

fn validate_lp_row_name(name: &str) -> Result<(), IoError> {
    if name.chars().any(char::is_control) || name.contains('\\') || name.contains(':') {
        return Err(invalid_lp(
            1,
            1,
            format!("constraint name {name:?} contains characters not representable in LP syntax"),
        ));
    }
    Ok(())
}

fn collect_vars(a: &Ast, vars: &mut Vec<String>, seen: &mut FxHashSet<String>) {
    match a {
        Ast::Var(v) if seen.insert(v.clone()) => vars.push(v.clone()),
        Ast::Sum(terms) => {
            for (_, term) in terms {
                collect_vars(term, vars, seen);
            }
        }
        Ast::Mul(a, b) | Ast::Div(a, b) => {
            collect_vars(a, vars, seen);
            collect_vars(b, vars, seen);
        }
        Ast::Neg(a) | Ast::Pow(a, _) | Ast::Bracket(a) => collect_vars(a, vars, seen),
        Ast::Const(_) | Ast::Var(_) => {}
    }
}

fn parse_row(body: &str, line: usize) -> Result<(Ast, Sense, f64), IoError> {
    let normalized = body.replace("=<", "<=").replace("=>", ">=").replace("==", "=");
    let (pos, sense, width) = if let Some(x) = normalized.find("<=") {
        (x, Sense::Le, 2)
    } else if let Some(x) = normalized.find(">=") {
        (x, Sense::Ge, 2)
    } else if let Some(x) = normalized.find('<') {
        (x, Sense::Le, 1)
    } else if let Some(x) = normalized.find('>') {
        (x, Sense::Ge, 1)
    } else if let Some(x) = normalized.find('=') {
        (x, Sense::Eq, 1)
    } else {
        return Err(invalid_lp(line, 1, "constraint has no comparison"));
    };
    let lhs = ExprParser::new(lex(normalized[..pos].trim(), line)?, line).parse()?;
    let rhs_toks = lex(normalized[pos + width..].trim(), line)?;
    let mut rhs_pos = 0;
    let rhs = bound_value(&rhs_toks, &mut rhs_pos)
        .ok_or_else(|| invalid_lp(line, pos + width + 1, "right-hand side must be numeric"))?;
    if rhs_pos != rhs_toks.len() {
        return Err(invalid_lp(
            line,
            pos + width + rhs_pos + 1,
            "right-hand side must be one number",
        ));
    }
    Ok((lhs, sense, rhs))
}

fn bound_value(toks: &[Token], pos: &mut usize) -> Option<f64> {
    let mut sign = 1.0;
    if matches!(toks.get(*pos).map(|token| &token.kind), Some(Tok::Minus)) {
        sign = -1.0;
        *pos += 1;
    } else if matches!(toks.get(*pos).map(|token| &token.kind), Some(Tok::Plus)) {
        *pos += 1;
    }
    let value = match &toks.get(*pos)?.kind {
        Tok::Word(x) if x.eq_ignore_ascii_case("inf") || x.eq_ignore_ascii_case("infinity") => {
            f64::INFINITY
        }
        Tok::Number(x) => *x,
        _ => return None,
    };
    *pos += 1;
    Some(sign * value)
}

/// Record explicit bound sides for `name`. Bounds are strict: a side may be
/// declared once, `=` and `lo <= x <= hi` declare both sides, and `free` only
/// drops the implicit lower bound of 0.
fn declare_bound(
    p: &mut ParsedLp,
    name: &str,
    lower: Option<f64>,
    upper: Option<f64>,
    line: usize,
    column: usize,
) -> Result<(), IoError> {
    let declared = p.bounds.entry(name.to_owned()).or_default();
    for (side, value, slot) in
        [("lower", lower, &mut declared.lower), ("upper", upper, &mut declared.upper)]
    {
        let Some(value) = value else { continue };
        if let Some((_, first)) = slot {
            return Err(invalid_lp(
                line,
                column,
                format!(
                    "repeated {side} bound for variable {name} (first declared on line {first})"
                ),
            ));
        }
        *slot = Some((value, line));
    }
    Ok(())
}

fn parse_bound(line: &str, line_no: usize, p: &mut ParsedLp) -> Result<(), IoError> {
    let toks = lex(line, line_no)?;
    if toks.len() == 2
        && matches!(&toks[1].kind, Tok::Word(x) if x.eq_ignore_ascii_case("free"))
        && let Tok::Word(n) = &toks[0].kind
    {
        let declared = p.bounds.entry(n.clone()).or_default();
        if let Some(first) = declared.free {
            return Err(invalid_lp(
                line_no,
                toks[0].column,
                format!(
                    "repeated free declaration for variable {n} (first declared on line {first})"
                ),
            ));
        }
        declared.free = Some(line_no);
        return Ok(());
    }
    if let Tok::Word(n) = &toks[0].kind {
        if matches!(toks.get(1).map(|token| &token.kind), Some(Tok::Eq)) {
            let mut i = 2;
            if let Some(v) = bound_value(&toks, &mut i)
                && i == toks.len()
            {
                return declare_bound(p, n, Some(v), Some(v), line_no, toks[0].column);
            }
        }
        if matches!(toks.get(1).map(|token| &token.kind), Some(Tok::Le | Tok::Ge)) {
            let mut i = 2;
            if let Some(v) = bound_value(&toks, &mut i)
                && i == toks.len()
            {
                let column = toks[0].column;
                return if matches!(&toks[1].kind, Tok::Le) {
                    declare_bound(p, n, None, Some(v), line_no, column)
                } else {
                    declare_bound(p, n, Some(v), None, line_no, column)
                };
            }
        }
    }
    let mut i = 0;
    if let Some(lo) = bound_value(&toks, &mut i)
        && matches!(toks.get(i).map(|token| &token.kind), Some(Tok::Le))
    {
        i += 1;
        if let Some(Token { kind: Tok::Word(n), column }) = toks.get(i) {
            i += 1;
            if i == toks.len() {
                return declare_bound(p, n, Some(lo), None, line_no, *column);
            }
            if matches!(toks.get(i).map(|token| &token.kind), Some(Tok::Le)) {
                i += 1;
                if let Some(hi) = bound_value(&toks, &mut i)
                    && i == toks.len()
                {
                    return declare_bound(p, n, Some(lo), Some(hi), line_no, *column);
                }
            }
        }
    }
    Err(invalid_lp(line_no, 1, "invalid bound declaration"))
}

/// Write `model` to `out` in LP format.
///
/// Sections emitted:
/// - `\* ... *\` header comment with model name and original sense
/// - `Minimize` / `Maximize` with `obj:` row (`obj: 0` for a feasibility model)
/// - `Subject To` with each constraint
/// - `Bounds` (only non-default bounds)
/// - `General` (non-binary integer vars)
/// - `Binaries` (binary vars)
/// - `End`
///
/// LP export supports linear and quadratic LP/MILP/QP/QCP expressions using
/// CPLEX bracket notation. Higher-degree or otherwise nonlinear nodes raise
/// [`IoError::Nonlinear`]; second-order cone constraints raise
/// [`IoError::Conic`].
///
/// A nonzero objective constant is written as the coefficient of an extra
/// variable, `Constant`, fixed to 1 in `Bounds`.
///
/// A feasibility model (`objective!(m, Feasibility)`) is written as
/// `Minimize` with a zero objective row, which [`read_lp`] reads back as a
/// feasibility model.
///
/// # Errors
///
/// Returns [`IoError`] on I/O failure, nonlinear/conic constructs, or
/// [`IoError::NoObjective`] when the model declares no objective at all
#[expect(clippy::too_many_lines)]
pub fn write_lp<W: Write>(model: &ModelCore, out: &mut W) -> Result<(), IoError> {
    model.ensure_gdp_reformulated().map_err(|_| IoError::UnreformulatedGdp)?;

    if model.has_active_psd_constraints() {
        return Err(IoError::Conic);
    }

    if model.has_active_soc_constraints() {
        return Err(IoError::soc(model));
    }
    let arena = model.arena();
    let vars = model.resolved_variables();
    let model_constraints = model.constraints();
    let constraints = model_constraints.algebraic();
    let (obj_sense, obj_terms) = crate::objective::export_terms(model, &arena, &vars)?;

    writeln!(out, "\\* OXIMO LP export - model: {} *\\", model.name)?;

    let sense_kw = match obj_sense {
        ObjectiveSense::Minimize => "Minimize",
        ObjectiveSense::Maximize => "Maximize",
    };
    writeln!(out, "{sense_kw}")?;
    write!(out, " obj:")?;
    let constant_var = (obj_terms.constant() != 0.0).then(|| {
        let mut names = vars.iter().map(|v| v.name.to_string()).collect();
        unique_label(&mut names, "Constant")
    });
    let mut first = obj_terms.linear().is_empty() && obj_terms.quadratic().is_empty();
    if !first || constant_var.is_none() {
        write_quadratic(out, &obj_terms, &vars, false)?;
    }

    if let Some(name) = &constant_var {
        write_signed_term(out, &mut first, obj_terms.constant(), name)?;
    }

    writeln!(out)?;

    // A collapsed range row is split into `{name}_lo` / `{name}_hi` labels at
    // export time. Those derived labels can clash with another constraint named
    // literally `{name}_lo`, so disambiguate against every registered name.
    let indicators = model.indicator_constraints();
    let mut used_labels: FxHashSet<String> =
        if constraints.iter().any(oximo_core::AlgebraicConstraint::is_range)
            || indicators.iter().any(|c| c.active && c.is_range())
        {
            constraints
                .iter()
                .map(|c| c.name.to_string())
                .chain(indicators.iter().map(|c| c.name.to_string()))
                .collect()
        } else {
            FxHashSet::default()
        };

    writeln!(out, "Subject To")?;

    for c in constraints {
        let t = extract_quadratic(&arena, c.lhs).ok_or_else(|| IoError::Nonlinear {
            location: format!("constraint {:?}", c.name),
            term: describe_nonlinear_term(&arena, c.lhs, &|v| var_name(&vars, v))
                .unwrap_or_else(|| "<nonlinear>".into()),
        })?;
        if let Some((sense, rhs)) = c.as_single() {
            let op = match sense {
                Sense::Le => "<=",
                Sense::Ge => ">=",
                Sense::Eq => "=",
            };
            let adjusted_rhs = rhs - t.constant();
            write!(out, " {}:", c.name)?;
            write_quadratic(out, &t, &vars, true)?;
            writeln!(out, " {op} {adjusted_rhs}")?;
        } else if c.is_range() {
            let lo = c.lower - t.constant();
            let hi = c.upper - t.constant();
            let lo_label = unique_label(&mut used_labels, &format!("{}_lo", c.name));
            write!(out, " {lo_label}:")?;
            write_quadratic(out, &t, &vars, true)?;
            writeln!(out, " >= {lo}")?;
            let hi_label = unique_label(&mut used_labels, &format!("{}_hi", c.name));
            write!(out, " {hi_label}:")?;
            write_quadratic(out, &t, &vars, true)?;
            writeln!(out, " <= {hi}")?;
        } else {
            // Free `[-inf, +inf]` row: imposes no constraint and has no valid LP
            // representation (`>= -inf` / `<= +inf` are illegal).
            // Leave a comment so the omission is traceable in the output.
            writeln!(out, "\\* skipped free row: {} *\\", c.name)?;
        }
    }
    for c in indicators.iter().filter(|c| c.active) {
        validate_lp_row_name(&c.name)?;
        let t = extract_quadratic(&arena, c.lhs).ok_or_else(|| IoError::Nonlinear {
            location: format!("indicator constraint {:?}", c.name),
            term: describe_nonlinear_term(&arena, c.lhs, &|v| var_name(&vars, v))
                .unwrap_or_else(|| "<nonlinear>".into()),
        })?;
        if !t.quadratic().is_empty() {
            return Err(IoError::Nonlinear {
                location: format!("indicator constraint {:?}", c.name),
                term: "quadratic indicator consequent".into(),
            });
        }
        let trigger = var_name(&vars, c.trigger);
        let prefix = format!("{trigger} = {} ->", u8::from(c.active_value));
        if let Some((sense, rhs)) = c.as_single() {
            let op = match sense {
                Sense::Le => "<=",
                Sense::Ge => ">=",
                Sense::Eq => "=",
            };
            write!(out, " {}: {prefix}", c.name)?;
            write_quadratic(out, &t, &vars, true)?;
            writeln!(out, " {op} {}", rhs - t.constant())?;
        } else if c.is_range() {
            let lo_label = unique_label(&mut used_labels, &format!("{}_lo", c.name));
            write!(out, " {lo_label}: {prefix}")?;
            write_quadratic(out, &t, &vars, true)?;
            writeln!(out, " >= {}", c.lower - t.constant())?;
            let hi_label = unique_label(&mut used_labels, &format!("{}_hi", c.name));
            write!(out, " {hi_label}: {prefix}")?;
            write_quadratic(out, &t, &vars, true)?;
            writeln!(out, " <= {}", c.upper - t.constant())?;
        }
    }

    let mut wrote_bounds_header = false;
    if let Some(name) = &constant_var {
        writeln!(out, "Bounds")?;
        writeln!(out, " {name} = 1")?;
        wrote_bounds_header = true;
    }
    for v in &vars {
        if matches!(v.domain, Domain::Binary) {
            continue;
        }
        // Semicont/semiint: the gap floor (`threshold`) is the LP lower bound.
        // The `Semi-Continuous` section below marks the gap.
        if let Some(thr) = v.domain.semi_threshold() {
            if !wrote_bounds_header {
                writeln!(out, "Bounds")?;
                wrote_bounds_header = true;
            }
            if v.ub == f64::INFINITY {
                writeln!(out, " {} >= {}", v.name, thr)?;
            } else {
                writeln!(out, " {} <= {} <= {}", thr, v.name, v.ub)?;
            }
            continue;
        }
        if v.lb.is_finite() && (v.lb - v.ub).abs() < f64::EPSILON {
            if !wrote_bounds_header {
                writeln!(out, "Bounds")?;
                wrote_bounds_header = true;
            }
            writeln!(out, " {} <= {} <= {}", v.lb, v.name, v.ub)?;
            continue;
        }
        let lb_default = v.lb == 0.0;
        let ub_default = v.ub == f64::INFINITY;
        if lb_default && ub_default {
            continue;
        }
        if !wrote_bounds_header {
            writeln!(out, "Bounds")?;
            wrote_bounds_header = true;
        }
        if v.lb == f64::NEG_INFINITY && ub_default {
            writeln!(out, " {} free", v.name)?;
        } else if v.lb == f64::NEG_INFINITY {
            writeln!(out, " -inf <= {} <= {}", v.name, v.ub)?;
        } else if ub_default {
            writeln!(out, " {} >= {}", v.name, v.lb)?;
        } else {
            writeln!(out, " {} <= {} <= {}", v.lb, v.name, v.ub)?;
        }
    }

    let general_vars: Vec<&str> = vars
        .iter()
        .filter(|v| matches!(v.domain, Domain::Integer | Domain::SemiInteger { .. }))
        .map(|v| v.name.as_str())
        .collect();
    if !general_vars.is_empty() {
        writeln!(out, "General")?;
        writeln!(out, " {}", general_vars.join(" "))?;
    }

    let binary_vars: Vec<&str> = vars
        .iter()
        .filter(|v| matches!(v.domain, Domain::Binary))
        .map(|v| v.name.as_str())
        .collect();
    if !binary_vars.is_empty() {
        writeln!(out, "Binaries")?;
        writeln!(out, " {}", binary_vars.join(" "))?;
    }

    // Semicontinuous and semi-integer vars. A var that is also in `General`
    // (the SemiInteger filter above) is read back as semi-integer.
    let semi_vars: Vec<&str> = vars
        .iter()
        .filter(|v| v.domain.semi_threshold().is_some())
        .map(|v| v.name.as_str())
        .collect();
    if !semi_vars.is_empty() {
        writeln!(out, "Semi-Continuous")?;
        writeln!(out, " {}", semi_vars.join(" "))?;
    }

    let sos = model.sos_constraints();
    if sos.iter().any(|constraint| constraint.active) {
        writeln!(out, "SOS")?;
        for s in sos.iter().filter(|constraint| constraint.active) {
            validate_lp_row_name(&s.name)?;
            write!(
                out,
                " {}: {} ::",
                s.name,
                match s.sos_type {
                    SosType::Sos1 => "S1",
                    SosType::Sos2 => "S2",
                }
            )?;
            for member in &s.members {
                let name =
                    vars.get(member.variable.index()).map_or("<unknown>", |v| v.name.as_str());
                write!(out, " {} : {}", name, member.weight)?;
            }
            writeln!(out)?;
        }
    }

    writeln!(out, "End")?;
    Ok(())
}

/// Convenience: render the LP into a `String`.
///
/// # Errors
///
/// Returns [`IoError`] if writing fails.
///
/// # Panics
///
/// Panics if the writer's internal buffer is not valid UTF-8
pub fn to_lp_string(model: &ModelCore) -> Result<String, IoError> {
    let mut buf = Vec::new();
    write_lp(model, &mut buf)?;
    Ok(String::from_utf8(buf).expect("LP writer emits ASCII"))
}

/// Reserve a unique name. Returns `base` if free, otherwise appends
/// `_2`, `_3`, ... until it no longer collides with a name in `used`. The chosen
/// label is recorded so later split rows cannot reuse it.
fn unique_label(used: &mut FxHashSet<String>, base: &str) -> String {
    if used.insert(base.to_string()) {
        return base.to_string();
    }
    let mut n = 2;
    loop {
        let candidate = format!("{base}_{n}");
        if used.insert(candidate.clone()) {
            return candidate;
        }
        n += 1;
    }
}

/// Write a quadratic expression using CPLEX's bracket notation. Objective
/// brackets contain twice the polynomial coefficients and are divided by two; a
/// constraint bracket contains the polynomial coefficients directly.
fn write_quadratic<W: Write>(
    out: &mut W,
    t: &QuadraticTerms,
    vars: &[oximo_core::ResolvedVariable],
    constraint: bool,
) -> std::io::Result<()> {
    let mut first = true;
    for &(v, coef) in t.linear() {
        write_signed_term(out, &mut first, coef, vars[v.index()].name.as_str())?;
    }
    if !t.quadratic().is_empty() {
        if first {
            write!(out, " [")?;
        } else {
            write!(out, " + [")?;
        }
        let mut first_quad = true;
        for &(row, col, hessian) in t.quadratic() {
            let coefficient = if constraint { hessian } else { 2.0 * hessian };
            if !coefficient.is_finite() {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::InvalidInput,
                    "LP quadratic bracket coefficient exceeds finite f64 range",
                ));
            }
            let body = if row == col {
                format!("{}^2", vars[row.index()].name)
            } else {
                format!("{} * {}", vars[col.index()].name, vars[row.index()].name)
            };
            write_signed_term(out, &mut first_quad, coefficient, &body)?;
        }
        write!(out, " ]")?;
        if !constraint {
            write!(out, "/2")?;
        }
        first = false;
    }
    if first {
        write!(out, " 0")?;
        if constraint {
            write!(out, " {}", vars.first().map_or("_empty", |v| v.name.as_str()))?;
        }
    }
    Ok(())
}

fn write_signed_term<W: Write>(
    out: &mut W,
    first: &mut bool,
    coefficient: f64,
    body: &str,
) -> std::io::Result<()> {
    if coefficient == 0.0 {
        return Ok(());
    }

    let negative = coefficient < 0.0;
    let magnitude = coefficient.abs();

    if *first {
        if negative {
            write!(out, " - ")?;
        } else {
            write!(out, " ")?;
        }
        *first = false;
    } else if negative {
        write!(out, " - ")?;
    } else {
        write!(out, " + ")?;
    }

    let unit_magnitude = (magnitude - 1.0).abs() < f64::EPSILON;

    if !unit_magnitude {
        write!(out, "{magnitude} ")?;
    }
    write!(out, "{body}")?;
    Ok(())
}
