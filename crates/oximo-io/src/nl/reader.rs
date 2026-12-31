//! Reader for the portable (ASCII) subset of the AMPL NL format.
//!
//! The reader deliberately builds the `Model` only after all records have been
//! validated.  This keeps malformed files from leaving a partially populated
//! model behind and also lets the `J`/`G` linear records be merged with their
//! nonlinear `C`/`O` trees.

#![allow(clippy::many_single_char_names)]

const MAX_EXPRESSION_DEPTH: usize = 256;

use oximo_core::ModelCore;
use std::fs::File;
use std::io::Read;
use std::path::Path;

use oximo_core::{Domain, Expr, Model, ObjectiveSense, VariableHandle};
use oximo_expr::AffineBuilder;
use rustc_hash::FxHashMap;

use super::attachments::REAL_SUFFIX;
use crate::error::IoError;

#[derive(Debug, Clone, Copy)]
struct Header {
    n_var: usize,
    n_con: usize,
    n_obj: usize,
    _n_ranges: usize,
    _nl_con: usize,
    _nl_obj: usize,
    nl_c: usize,
    nl_o: usize,
    nl_both: usize,
    n_bin: usize,
    n_int: usize,
    nl_int_b: usize,
    nl_int_c: usize,
    nl_int_o: usize,
    n_defined: usize,
}

#[derive(Debug, Default)]
struct Parsed {
    header: Option<Header>,
    name: Option<String>,
    bounds: Vec<(f64, f64)>,
    starts: Vec<(usize, f64)>,
    rows: Vec<(u8, Vec<f64>)>,
    c_expr: Vec<Option<Node>>,
    objective: Option<(ObjectiveSense, Node)>,
    jac: Vec<Vec<(usize, f64)>>,
    grad: Vec<(usize, f64)>,
    definitions: Vec<Definition>,
}

/// One `V` segment, where variable `index` stands for `linear + body`.
#[derive(Debug)]
struct Definition {
    index: usize,
    linear: Vec<(usize, f64)>,
    body: Node,
}

#[derive(Debug, Clone)]
enum Node {
    Const(f64),
    Var(usize),
    Unary(u32, Box<Node>),
    Binary(u32, Box<Node>, Box<Node>),
    Nary(u32, Vec<Node>),
}

/// Read an ASCII NL stream.
///
/// # Errors
///
/// Returns [`IoError`] when the stream is malformed or uses unsupported NL
/// semantics.
pub fn read_nl<R: Read>(mut input: R) -> Result<Model, IoError> {
    let mut bytes = Vec::new();
    input.read_to_end(&mut bytes)?;
    parse_bytes(&bytes, None, None)
}

/// Read an NL file and optional sibling `.col`/`.row` sidecars.
///
/// # Errors
///
/// Returns [`IoError`] for I/O failures, malformed input, or unsupported NL
/// sections.
pub fn read_nl_file(path: impl AsRef<Path>) -> Result<Model, IoError> {
    let path = path.as_ref();
    let mut bytes = Vec::new();
    File::open(path)?.read_to_end(&mut bytes)?;
    let stem = path.with_extension("");
    let cols = read_names(&stem.with_extension("col"), "column")?;
    let rows = read_names(&stem.with_extension("row"), "row")?;
    parse_bytes(&bytes, Some(&stem), Some((&cols, &rows)))
}

fn read_names(path: &Path, what: &str) -> Result<Vec<String>, IoError> {
    if !path.exists() {
        return Ok(Vec::new());
    }
    let text = std::fs::read_to_string(path)?;
    let names = text.lines().map(|line| line.trim_end_matches('\r').to_owned()).collect::<Vec<_>>();
    for name in &names {
        if name.is_empty() {
            return Err(invalid("sidecar", format!("empty {what} name")));
        }
        if name.chars().any(char::is_control) {
            return Err(invalid("sidecar", format!("{what} name contains a control character")));
        }
    }
    Ok(names)
}

fn parse_bytes(
    bytes: &[u8],
    stem: Option<&Path>,
    names: Option<(&[String], &[String])>,
) -> Result<Model, IoError> {
    let first_end = bytes
        .iter()
        .position(|b| *b == b'\n')
        .ok_or_else(|| invalid("header", "missing first line"))?;
    let first =
        std::str::from_utf8(&bytes[..first_end]).map_err(|_| invalid("header", "not UTF-8"))?;
    let binary = first.trim_start().starts_with('b');
    if !binary && !first.trim_start().starts_with('g') {
        return Err(invalid("header", "unsupported NL header"));
    }
    let mut header_end = 0usize;
    let mut header_lines = Vec::with_capacity(10);
    for _ in 0..10 {
        let end = bytes[header_end..]
            .iter()
            .position(|b| *b == b'\n')
            .ok_or_else(|| invalid("header", "truncated header"))?
            + header_end;
        header_lines.push(
            String::from_utf8(bytes[header_end..end].to_vec())
                .map_err(|_| invalid("header", "header is not UTF-8"))?,
        );
        header_end = end + 1;
    }
    let (header, name) = parse_header(&header_lines)?;
    let mut p = Parsed { header: Some(header), name, ..Parsed::default() };
    if binary {
        parse_binary_body(&bytes[header_end..], &mut p)?;
    } else {
        let text =
            std::str::from_utf8(bytes).map_err(|_| invalid("body", "ASCII NL is not UTF-8"))?;
        let mut lines = text.lines().map(str::to_owned).collect::<Vec<_>>();
        parse_body(&mut lines, &mut p)?;
    }
    build_model(p, stem, names)
}

fn parse_header(lines: &[String]) -> Result<(Header, Option<String>), IoError> {
    if lines.len() < 10 {
        return Err(invalid("header", "expected ten lines"));
    }

    let (first, comment) = split_comment(&lines[0]);
    let mut f = first.split_whitespace();
    let magic = f.next().unwrap_or_default();
    if magic != "g3" && magic != "b3" {
        return Err(invalid("header", format!("unsupported header {magic}")));
    }

    let name =
        comment.and_then(|c| c.strip_prefix("problem ").map(str::trim).map(ToOwned::to_owned));
    let a = nums(&lines[1], 5)?;
    let b = nums(&lines[2], 2)?;
    let d = nums(&lines[4], 3)?;
    let i = nums(&lines[6], 5)?;
    if magic == "b3" && nums(&lines[5], 2)?.get(2).is_some_and(|&kind| kind > 1) {
        return Err(IoError::UnsupportedNl {
            section: "header".into(),
            feature: "binary numbers that are not little-endian".into(),
        });
    }

    let n_defined = nums(&lines[9], 5)?
        .iter()
        .take(5)
        .try_fold(a[0], |total, &n| total.checked_add(n))
        .ok_or_else(|| invalid("header", "invalid counts"))?
        - a[0];
    let h = Header {
        n_var: a[0],
        n_con: a[1],
        n_obj: a[2],
        _n_ranges: a[3],
        _nl_con: b[0],
        _nl_obj: b[1],
        nl_c: d[0],
        nl_o: d[1],
        nl_both: d[2],
        n_bin: i[0],
        n_int: i[1],
        nl_int_b: i[2],
        nl_int_c: i[3],
        nl_int_o: i[4],
        n_defined,
    };
    if h.n_obj > 1 || h.n_var == usize::MAX {
        return Err(invalid("header", "invalid counts"));
    }
    Ok((h, name))
}

fn nums(line: &str, n: usize) -> Result<Vec<usize>, IoError> {
    let (body, _) = split_comment(line);
    let vals = body
        .split_whitespace()
        .map(|s| s.parse::<usize>().map_err(|_| invalid("header", format!("invalid integer {s}"))))
        .collect::<Result<Vec<_>, _>>()?;
    if vals.len() < n {
        return Err(invalid("header", "too few fields"));
    }
    Ok(vals)
}

fn parse_body(lines: &mut [String], p: &mut Parsed) -> Result<(), IoError> {
    let h = p.header.unwrap();
    let mut i = 10usize;
    while i < lines.len() {
        let line = lines[i].trim().to_owned();
        if line.is_empty() {
            i += 1;
        } else {
            let tag = line.as_bytes()[0] as char;
            parse_ascii_segment(tag, &line, lines, &mut i, p, h)?;
        }
    }
    if p.bounds.len() != h.n_var {
        return Err(invalid("b", "missing variable bounds"));
    }
    if p.rows.len() != h.n_con {
        return Err(invalid("r", "missing constraint bounds"));
    }
    Ok(())
}

fn parse_ascii_segment(
    tag: char,
    line: &str,
    lines: &[String],
    pos: &mut usize,
    parsed: &mut Parsed,
    header: Header,
) -> Result<(), IoError> {
    match tag {
        'C' => parse_ascii_c(line, lines, pos, parsed, header),
        'O' => parse_ascii_o(line, lines, pos, parsed),
        'r' => parse_ascii_r(lines, pos, parsed, header),
        'b' => parse_ascii_b(lines, pos, parsed, header),
        'x' => parse_ascii_x(line, lines, pos, parsed),
        'J' | 'G' => parse_ascii_jg(tag, line, lines, pos, parsed, header),
        'k' => {
            *pos += 1 + parse_suffix(line, 'k')?;
            Ok(())
        }
        'S' => parse_ascii_suffix(line, lines, pos),
        'd' => parse_ascii_dual(line, lines, pos),
        'F' => Err(IoError::UnsupportedNl {
            section: "F".into(),
            feature: "imported functions".into(),
        }),
        'L' | 'N' => Err(IoError::UnsupportedNl {
            section: tag.to_string(),
            feature: "logical/network constraints".into(),
        }),
        // TODO: retain suffixes/duals once the core model has a representation
        // for these semantic sections.
        'V' => parse_ascii_v(line, lines, pos, parsed),
        _ => Err(invalid("body", format!("unknown segment {tag}"))),
    }
}

fn parse_ascii_c(
    line: &str,
    lines: &[String],
    pos: &mut usize,
    parsed: &mut Parsed,
    header: Header,
) -> Result<(), IoError> {
    let idx = parse_suffix(line, 'C')?;
    *pos += 1;
    let node = parse_expr(lines, pos, 0)?;
    if idx >= header.n_con {
        return Err(invalid("C", "row index out of range"));
    }
    if parsed.c_expr.len() < header.n_con {
        parsed.c_expr.resize(header.n_con, None);
    }
    parsed.c_expr[idx] = Some(node);
    Ok(())
}

fn parse_ascii_v(
    line: &str,
    lines: &[String],
    pos: &mut usize,
    parsed: &mut Parsed,
) -> Result<(), IoError> {
    let fields = nums(&line[1..], 3).map_err(|_| invalid("V", "invalid segment header"))?;
    let (index, n) = (fields[0], fields[1]);
    *pos += 1;
    let mut linear = Vec::with_capacity(bounded_capacity(n, lines.len().saturating_sub(*pos)));
    for _ in 0..n {
        let values = record(lines, pos, "V")?;
        if values.len() != 2 {
            return Err(invalid("V", "expected index and coefficient"));
        }
        linear.push((as_index(values[0])?, values[1]));
    }

    let body = parse_expr(lines, pos, 0)?;
    parsed.definitions.push(Definition { index, linear, body });

    Ok(())
}

fn parse_ascii_o(
    line: &str,
    lines: &[String],
    pos: &mut usize,
    parsed: &mut Parsed,
) -> Result<(), IoError> {
    let fields = line[1..].split_whitespace().collect::<Vec<_>>();
    if fields.len() < 2 {
        return Err(invalid("O", "missing objective sense"));
    }
    let sense = match fields[1] {
        "0" => ObjectiveSense::Minimize,
        "1" => ObjectiveSense::Maximize,
        _ => return Err(invalid("O", "invalid objective sense")),
    };
    *pos += 1;
    parsed.objective = Some((sense, parse_expr(lines, pos, 0)?));
    Ok(())
}

fn parse_ascii_r(
    lines: &[String],
    pos: &mut usize,
    parsed: &mut Parsed,
    header: Header,
) -> Result<(), IoError> {
    *pos += 1;
    for _ in 0..header.n_con {
        let vals = record(lines, pos, "r")?;
        if vals.is_empty() {
            return Err(invalid("r", "empty row"));
        }
        let row_type =
            u8::try_from(as_index(vals[0])?).map_err(|_| invalid("r", "row type out of range"))?;
        if row_type == 5 {
            return Err(complementarity());
        }

        parsed.rows.push((row_type, vals[1..].to_vec()));
    }

    Ok(())
}

fn parse_ascii_b(
    lines: &[String],
    pos: &mut usize,
    parsed: &mut Parsed,
    header: Header,
) -> Result<(), IoError> {
    *pos += 1;
    for _ in 0..header.n_var {
        parsed.bounds.push(decode_bound(&record(lines, pos, "b")?)?);
    }
    Ok(())
}

fn parse_ascii_x(
    line: &str,
    lines: &[String],
    pos: &mut usize,
    parsed: &mut Parsed,
) -> Result<(), IoError> {
    let n = parse_suffix(line, 'x')?;
    *pos += 1;
    for _ in 0..n {
        let values = record(lines, pos, "x")?;
        if values.len() != 2 {
            return Err(invalid("x", "expected index and value"));
        }
        parsed.starts.push((as_index(values[0])?, values[1]));
    }
    Ok(())
}

fn parse_ascii_jg(
    tag: char,
    line: &str,
    lines: &[String],
    pos: &mut usize,
    parsed: &mut Parsed,
    header: Header,
) -> Result<(), IoError> {
    let fields = line[1..]
        .split_whitespace()
        .map(|x| x.parse::<usize>().map_err(|_| invalid("J/G", "invalid header")))
        .collect::<Result<Vec<_>, _>>()?;
    if fields.len() < 2 {
        return Err(invalid("J/G", "missing count"));
    }
    let row = fields[0];
    if tag == 'J' && row >= header.n_con {
        return Err(invalid("J", "row index out of range"));
    }
    let n = fields[1];
    *pos += 1;
    let mut entries = Vec::with_capacity(bounded_capacity(n, lines.len().saturating_sub(*pos)));
    for _ in 0..n {
        let values = record(lines, pos, "J/G")?;
        if values.len() != 2 {
            return Err(invalid("J/G", "expected index and coefficient"));
        }
        entries.push((as_index(values[0])?, values[1]));
    }
    if tag == 'G' {
        parsed.grad = entries;
    } else {
        if parsed.jac.len() <= row {
            parsed.jac.resize(row + 1, Vec::new());
        }
        parsed.jac[row] = entries;
    }
    Ok(())
}

fn parse_ascii_suffix(line: &str, lines: &[String], pos: &mut usize) -> Result<(), IoError> {
    let fields = line[1..].split_whitespace().collect::<Vec<_>>();
    if fields.len() < 2 {
        return Err(invalid("S", "missing suffix count"));
    }
    let n = fields[1].parse::<usize>().map_err(|_| invalid("S", "invalid suffix count"))?;
    *pos += 1;
    for _ in 0..n {
        let _ = record(lines, pos, "S")?;
    }
    Ok(())
}

fn parse_ascii_dual(line: &str, lines: &[String], pos: &mut usize) -> Result<(), IoError> {
    let n = parse_suffix(line, 'd')?;
    *pos += 1;
    for _ in 0..n {
        let _ = record(lines, pos, "d")?;
    }
    Ok(())
}

struct Bin<'a> {
    bytes: &'a [u8],
    pos: usize,
}
impl<'a> Bin<'a> {
    fn new(bytes: &'a [u8]) -> Self {
        Self { bytes, pos: 0 }
    }
    fn byte(&mut self) -> Result<u8, IoError> {
        let b = self.bytes.get(self.pos).copied().ok_or_else(|| invalid("binary", "truncated"))?;
        self.pos += 1;
        Ok(b)
    }
    fn i32(&mut self) -> Result<i32, IoError> {
        let end = self.pos.checked_add(4).ok_or_else(|| invalid("binary", "overflow"))?;
        let x =
            self.bytes.get(self.pos..end).ok_or_else(|| invalid("binary", "truncated integer"))?;
        self.pos = end;
        Ok(i32::from_le_bytes(x.try_into().unwrap()))
    }
    fn f64(&mut self) -> Result<f64, IoError> {
        let end = self.pos.checked_add(8).ok_or_else(|| invalid("binary", "overflow"))?;
        let x =
            self.bytes.get(self.pos..end).ok_or_else(|| invalid("binary", "truncated number"))?;
        self.pos = end;
        Ok(f64::from_le_bytes(x.try_into().unwrap()))
    }

    /// Type of a bound, a digit character. Other bytes give an invalid type.
    fn bound_type(&mut self) -> Result<u8, IoError> {
        Ok(self.byte()?.wrapping_sub(b'0'))
    }
}

fn parse_binary_body(bytes: &[u8], p: &mut Parsed) -> Result<(), IoError> {
    let h = p.header.unwrap();
    let mut b = Bin::new(bytes);
    while b.pos < bytes.len() {
        parse_binary_segment(b.byte()? as char, &mut b, p, h)?;
    }
    if p.bounds.len() != h.n_var {
        return Err(invalid("b", "missing variable bounds"));
    }
    if p.rows.len() != h.n_con {
        return Err(invalid("r", "missing row bounds"));
    }
    Ok(())
}

fn parse_binary_segment(
    tag: char,
    b: &mut Bin<'_>,
    p: &mut Parsed,
    h: Header,
) -> Result<(), IoError> {
    match tag {
        'C' => parse_binary_c(b, p, h),
        'V' => parse_binary_v(b, p),
        'O' => parse_binary_o(b, p),
        'r' => parse_binary_r(b, p, h),
        'b' => parse_binary_b(b, p, h),
        'x' => parse_binary_x(b, p),
        'k' => skip_binary_ints(b, "k"),
        'd' => skip_binary_duals(b),
        'S' => skip_binary_suffix(b),
        'J' => parse_binary_j(b, p, h),
        'G' => parse_binary_g(b, p),
        'F' | 'L' | 'N' => Err(IoError::UnsupportedNl {
            section: tag.to_string(),
            feature: match tag {
                'F' => "imported functions",
                'L' | 'N' => "logical/network constraints",
                _ => unreachable!(),
            }
            .into(),
        }),
        x => Err(invalid("binary", format!("unknown segment {x}"))),
    }
}

fn parse_binary_c(b: &mut Bin<'_>, p: &mut Parsed, h: Header) -> Result<(), IoError> {
    let idx = nonneg(b.i32()?, "C index")?;
    let node = parse_binary_expr(b, 0)?;
    if idx >= h.n_con {
        return Err(invalid("C", "row index out of range"));
    }
    if p.c_expr.len() < h.n_con {
        p.c_expr.resize(h.n_con, None);
    }
    p.c_expr[idx] = Some(node);
    Ok(())
}

fn parse_binary_v(b: &mut Bin<'_>, p: &mut Parsed) -> Result<(), IoError> {
    let index = nonneg(b.i32()?, "V index")?;
    let n = nonneg(b.i32()?, "V count")?;
    let _owner = nonneg(b.i32()?, "V owner")?;
    let mut linear = Vec::with_capacity(bounded_capacity(n, b.bytes.len().saturating_sub(b.pos)));
    for _ in 0..n {
        linear.push((nonneg(b.i32()?, "V variable index")?, b.f64()?));
    }

    let body = parse_binary_expr(b, 0)?;
    p.definitions.push(Definition { index, linear, body });

    Ok(())
}

fn parse_binary_o(b: &mut Bin<'_>, p: &mut Parsed) -> Result<(), IoError> {
    let _idx = nonneg(b.i32()?, "O index")?;
    let sense = match b.i32()? {
        0 => ObjectiveSense::Minimize,
        1 => ObjectiveSense::Maximize,
        _ => return Err(invalid("O", "invalid sense")),
    };
    p.objective = Some((sense, parse_binary_expr(b, 0)?));
    Ok(())
}

fn parse_binary_r(b: &mut Bin<'_>, p: &mut Parsed, h: Header) -> Result<(), IoError> {
    for _ in 0..h.n_con {
        let ty = b.bound_type()?;
        let vals = match ty {
            0 => vec![b.f64()?, b.f64()?],
            1 | 2 | 4 => vec![b.f64()?],
            3 => vec![],
            5 => return Err(complementarity()),
            _ => return Err(invalid("r", "invalid row type")),
        };
        p.rows.push((ty, vals));
    }

    Ok(())
}

fn parse_binary_b(b: &mut Bin<'_>, p: &mut Parsed, h: Header) -> Result<(), IoError> {
    for _ in 0..h.n_var {
        let ty = b.bound_type()?;
        let bounds = match ty {
            0 => (b.f64()?, b.f64()?),
            1 => (f64::NEG_INFINITY, b.f64()?),
            2 => (b.f64()?, f64::INFINITY),
            3 => (f64::NEG_INFINITY, f64::INFINITY),
            4 => {
                let x = b.f64()?;
                (x, x)
            }
            _ => return Err(invalid("b", "invalid bound type")),
        };
        p.bounds.push(bounds);
    }

    Ok(())
}

fn parse_binary_x(b: &mut Bin<'_>, p: &mut Parsed) -> Result<(), IoError> {
    let n = nonneg(b.i32()?, "x count")?;
    for _ in 0..n {
        p.starts.push((nonneg(b.i32()?, "x index")?, b.f64()?));
    }
    Ok(())
}

fn skip_binary_ints(b: &mut Bin<'_>, section: &str) -> Result<(), IoError> {
    let n = nonneg(b.i32()?, format!("{section} count").as_str())?;
    for _ in 0..n {
        let _ = b.i32()?;
    }
    Ok(())
}

fn skip_binary_duals(b: &mut Bin<'_>) -> Result<(), IoError> {
    let n = nonneg(b.i32()?, "d count")?;
    for _ in 0..n {
        let _ = b.i32()?;
        let _ = b.f64()?;
    }
    Ok(())
}

fn skip_binary_suffix(b: &mut Bin<'_>) -> Result<(), IoError> {
    let kind = b.i32()?;
    let n = nonneg(b.i32()?, "S count")?;
    let name_len = nonneg(b.i32()?, "S name length")?;
    let end =
        b.pos.checked_add(name_len).ok_or_else(|| invalid("binary", "suffix name overflow"))?;
    if b.bytes.get(b.pos..end).is_none() {
        return Err(invalid("binary", "truncated suffix name"));
    }
    b.pos = end;
    for _ in 0..n {
        let _ = b.i32()?;
        if kind & REAL_SUFFIX == 0 {
            let _ = b.i32()?;
        } else {
            let _ = b.f64()?;
        }
    }
    Ok(())
}

fn parse_binary_j(b: &mut Bin<'_>, p: &mut Parsed, h: Header) -> Result<(), IoError> {
    let row = nonneg(b.i32()?, "J row")?;
    if row >= h.n_con {
        return Err(invalid("J", "row index out of range"));
    }
    let n = nonneg(b.i32()?, "J count")?;
    let mut entries = Vec::with_capacity(bounded_capacity(n, b.bytes.len().saturating_sub(b.pos)));
    for _ in 0..n {
        entries.push((nonneg(b.i32()?, "J index")?, b.f64()?));
    }
    if p.jac.len() <= row {
        p.jac.resize(row + 1, Vec::new());
    }
    p.jac[row] = entries;
    Ok(())
}

fn parse_binary_g(b: &mut Bin<'_>, p: &mut Parsed) -> Result<(), IoError> {
    let _row = nonneg(b.i32()?, "G row")?;
    let n = nonneg(b.i32()?, "G count")?;
    let mut entries = Vec::with_capacity(bounded_capacity(n, b.bytes.len().saturating_sub(b.pos)));
    for _ in 0..n {
        entries.push((nonneg(b.i32()?, "G index")?, b.f64()?));
    }
    p.grad = entries;
    Ok(())
}

fn parse_binary_expr(b: &mut Bin<'_>, depth: usize) -> Result<Node, IoError> {
    match b.byte()? as char {
        'v' => Ok(Node::Var(nonneg(b.i32()?, "variable index")?)),
        'n' => Ok(Node::Const(b.f64()?)),
        's' => {
            let end = b.pos.checked_add(2).ok_or_else(|| invalid("binary", "overflow"))?;
            let bytes =
                b.bytes.get(b.pos..end).ok_or_else(|| invalid("binary", "truncated short"))?;
            b.pos = end;
            Ok(Node::Const(f64::from(i16::from_le_bytes(bytes.try_into().unwrap()))))
        }
        'l' => Ok(Node::Const(f64::from(b.i32()?))),
        'o' => {
            let c = u32::try_from(nonneg(b.i32()?, "opcode")?)
                .map_err(|_| invalid("binary", "opcode out of range"))?;
            let ar = match c {
                13..=16 | 37..=47 | 49..=53 => 1,
                0..=5 | 48 | 58 => 2,
                11 | 12 | 54 => nonneg(b.i32()?, "n-ary operator arity")?,
                _ => {
                    return Err(IoError::UnsupportedNl {
                        section: "expression".into(),
                        feature: format!("opcode {c}"),
                    });
                }
            };
            if matches!(c, 11 | 12 | 54) {
                let mut xs =
                    Vec::with_capacity(bounded_capacity(ar, b.bytes.len().saturating_sub(b.pos)));
                let child_depth = next_expression_depth(depth)?;
                for _ in 0..ar {
                    xs.push(parse_binary_expr(b, child_depth)?);
                }
                Ok(Node::Nary(c, xs))
            } else {
                let child_depth = next_expression_depth(depth)?;
                let a = parse_binary_expr(b, child_depth)?;
                if ar == 1 {
                    Ok(Node::Unary(c, Box::new(a)))
                } else {
                    Ok(Node::Binary(c, Box::new(a), Box::new(parse_binary_expr(b, child_depth)?)))
                }
            }
        }
        x => Err(invalid("binary expression", format!("unknown token {x}"))),
    }
}

fn parse_expr(lines: &[String], i: &mut usize, depth: usize) -> Result<Node, IoError> {
    if *i >= lines.len() {
        return Err(invalid("expression", "truncated"));
    }
    let s = lines[*i].trim();
    *i += 1;
    if let Some(v) = s.strip_prefix('v') {
        return Ok(Node::Var(v.parse().map_err(|_| invalid("expression", "bad variable index"))?));
    }
    if let Some(v) = s.strip_prefix('n') {
        return Ok(Node::Const(parse_float(v)?));
    }
    let code: u32 = s
        .strip_prefix('o')
        .ok_or_else(|| invalid("expression", format!("unexpected token {s}")))?
        .parse()
        .map_err(|_| invalid("expression", "bad opcode"))?;
    let arity = match code {
        13..=16 | 37..=47 | 49..=53 => 1,
        0..=5 | 48 | 58 => 2,
        11 | 12 | 54 => {
            if *i >= lines.len() {
                return Err(invalid("expression", "missing sum arity"));
            }
            let n = lines[*i]
                .trim()
                .parse::<usize>()
                .map_err(|_| invalid("expression", "bad sum arity"))?;
            *i += 1;
            n
        }
        _ => {
            return Err(IoError::UnsupportedNl {
                section: "expression".into(),
                feature: format!("opcode {code}"),
            });
        }
    };
    if matches!(code, 11 | 12 | 54) {
        let mut xs = Vec::with_capacity(bounded_capacity(arity, lines.len().saturating_sub(*i)));
        let child_depth = next_expression_depth(depth)?;
        for _ in 0..arity {
            xs.push(parse_expr(lines, i, child_depth)?);
        }
        return Ok(Node::Nary(code, xs));
    }
    let child_depth = next_expression_depth(depth)?;
    let a = parse_expr(lines, i, child_depth)?;
    if arity == 1 {
        Ok(Node::Unary(code, Box::new(a)))
    } else {
        let b = parse_expr(lines, i, child_depth)?;
        Ok(Node::Binary(code, Box::new(a), Box::new(b)))
    }
}

fn build_model(
    p: Parsed,
    stem: Option<&Path>,
    names: Option<(&[String], &[String])>,
) -> Result<Model, IoError> {
    let h = p.header.unwrap();
    for &(lb, ub) in &p.bounds {
        if lb.is_nan() || ub.is_nan() {
            return Err(invalid("b", "NaN bound"));
        }
    }
    for &(_, value) in &p.starts {
        if value.is_nan() {
            return Err(invalid("x", "NaN initial value"));
        }
    }
    for (_, values) in &p.rows {
        if values.iter().any(|value| value.is_nan()) {
            return Err(invalid("r", "NaN row bound"));
        }
    }
    for entries in &p.jac {
        if entries.iter().any(|(_, value)| value.is_nan()) {
            return Err(invalid("J", "NaN coefficient"));
        }
    }
    if p.grad.iter().any(|(_, value)| value.is_nan()) {
        return Err(invalid("G", "NaN coefficient"));
    }
    let (cols, rows) = names.unwrap_or((&[], &[]));
    if (!cols.is_empty() && cols.len() != h.n_var) || (!rows.is_empty() && rows.len() < h.n_con) {
        return Err(invalid("sidecar", "name count does not match header"));
    }
    ensure_unique(cols, "column")?;
    ensure_unique(rows, "row")?;
    let model_name = p
        .name
        .or_else(|| {
            stem.and_then(|x| x.file_stem()).and_then(|x| x.to_str()).map(ToOwned::to_owned)
        })
        .unwrap_or_else(|| "nl_model".into());
    let m = Model::untyped(model_name);
    let domains = domains(&h);
    let starts = start_values(&p.starts, h.n_var);
    let mut vars = Vec::with_capacity(h.n_var);
    for (j, domain) in domains.iter().enumerate().take(h.n_var) {
        let name = cols.get(j).cloned().unwrap_or_else(|| format!("x{j}"));
        let (lb, ub) = p.bounds[j];
        let mut b = m.__var(name).bounds(lb, ub).domain(*domain);
        if let Some(Some(v)) = starts.get(j) {
            b = b.initial(*v);
        }
        vars.push(b.build());
    }
    let vars = define_variables(&m, vars, p.definitions, h.n_defined)?;
    let mut exprs = Vec::with_capacity(h.n_con);
    let c_nodes = p.c_expr.into_iter().chain(std::iter::repeat_with(|| None));
    for (j, base) in c_nodes.take(h.n_con).enumerate() {
        let base = base.unwrap_or(Node::Const(0.0));
        let entries = p.jac.get(j).map_or(&[][..], Vec::as_slice);
        exprs.push(lower_with_linear(&m, &vars, base, entries, "J")?);
    }
    for (j, expr) in exprs.into_iter().enumerate() {
        let (kind, vals) = &p.rows[j];
        let (lo, hi) = match (*kind, vals.as_slice()) {
            (0, x) if x.len() == 2 => (x[0], x[1]),
            (1, x) if x.len() == 1 => (f64::NEG_INFINITY, x[0]),
            (2, x) if x.len() == 1 => (x[0], f64::INFINITY),
            (3, _) => (f64::NEG_INFINITY, f64::INFINITY),
            (4, x) if x.len() == 1 => (x[0], x[0]),
            _ => return Err(invalid("r", "invalid row type")),
        };
        let name = rows.get(j).cloned().unwrap_or_else(|| format!("c{j}"));
        m.__add_constraint_interval(name, expr, lo, hi);
    }
    if h.n_obj == 0 {
        if p.objective.is_some() {
            return Err(invalid("O", "objective record present with zero objectives"));
        }
        m.__feasibility();
    } else {
        let (sense, node) = p.objective.ok_or_else(|| invalid("O", "missing objective record"))?;
        let e = lower_with_linear(&m, &vars, node, &p.grad, "G")?;
        match sense {
            ObjectiveSense::Minimize => m.__minimize(e),
            ObjectiveSense::Maximize => m.__maximize(e),
        }
    }
    Ok(m)
}

/// What the `v<i>` tokens of an expression refer to.
struct Variables<'a> {
    decision: Vec<VariableHandle<'a>>,
    defined: FxHashMap<usize, Expr<'a>>,
    n_defined: usize,
}

impl<'a> Variables<'a> {
    fn get(&self, index: usize, section: &'static str) -> Result<Expr<'a>, IoError> {
        if let Some(variable) = self.decision.get(index) {
            return Ok(variable.as_dynamic());
        }
        if let Some(expression) = self.defined.get(&index) {
            return Ok(expression.clone());
        }
        Err(invalid(
            section,
            if self.declares(index) {
                "defined variable used before its definition"
            } else {
                "variable index out of range"
            },
        ))
    }

    fn declares(&self, index: usize) -> bool {
        index.checked_sub(self.decision.len()).is_some_and(|i| i < self.n_defined)
    }
}

fn define_variables<'a>(
    m: &'a ModelCore,
    decision: Vec<VariableHandle<'a>>,
    definitions: Vec<Definition>,
    n_defined: usize,
) -> Result<Variables<'a>, IoError> {
    let mut vars = Variables { decision, defined: FxHashMap::default(), n_defined };
    for Definition { index, linear, body } in definitions {
        if !vars.declares(index) {
            return Err(invalid("V", "defined variable index out of range"));
        }

        if vars.defined.contains_key(&index) {
            return Err(invalid("V", "duplicate defined variable"));
        }

        if linear.iter().any(|(_, c)| c.is_nan()) {
            return Err(invalid("V", "NaN coefficient"));
        }

        let value = lower_with_linear(m, &vars, body, &linear, "V")?;
        vars.defined.insert(index, value);
    }

    if vars.defined.len() != n_defined {
        let found = vars.defined.len();
        return Err(invalid("V", format!("expected {n_defined} defined variables, found {found}")));
    }

    Ok(vars)
}

/// Lower `body` plus the linear terms of a `J`, `G` or `V` segment.
fn lower_with_linear<'a>(
    m: &'a ModelCore,
    vars: &Variables<'a>,
    body: Node,
    terms: &[(usize, f64)],
    section: &'static str,
) -> Result<Expr<'a>, IoError> {
    let mut decision = Vec::with_capacity(terms.len());
    let mut defined = Vec::new();
    for &(index, coefficient) in terms {
        if let Some(variable) = vars.decision.get(index) {
            if coefficient != 0.0 {
                decision.push((coefficient, *variable));
            }
        } else if section == "V" {
            defined.push((coefficient, vars.get(index, section)?));
        } else {
            return Err(invalid(section, "variable index out of range"));
        }
    }

    let mut value = if let Some((_, first)) = decision.first() {
        let mut linear = AffineBuilder::with_capacity(first.arena(), decision.len());
        for &(coefficient, variable) in &decision {
            linear.add_term(coefficient, variable);
        }

        if let Node::Const(constant) = body {
            linear.add_constant(constant);
            linear.finish().as_dynamic()
        } else {
            lower(m, vars, body, 0)? + linear.finish()
        }
    } else {
        lower(m, vars, body, 0)?
    };

    for (coefficient, variable) in defined {
        value.add_term(coefficient, variable);
    }

    Ok(value)
}

fn lower<'a>(
    m: &'a ModelCore,
    vars: &Variables<'a>,
    n: Node,
    depth: usize,
) -> Result<Expr<'a>, IoError> {
    match n {
        Node::Const(x) => Ok(m.__constant(x).as_dynamic()),
        Node::Var(i) => vars.get(i, "expression"),
        Node::Unary(c, a) => {
            let child_depth = next_expression_depth(depth)?;
            let x = lower(m, vars, *a, child_depth)?;
            Ok(match c {
                13 => x.floor().as_dynamic(),
                14 => x.ceil().as_dynamic(),
                15 => x.abs().as_dynamic(),
                16 => -x,
                37 => x.tanh().as_dynamic(),
                38 => x.tan().as_dynamic(),
                39 => x.sqrt().as_dynamic(),
                40 => x.sinh().as_dynamic(),
                41 => x.sin().as_dynamic(),
                42 => x.log10().as_dynamic(),
                43 => x.log().as_dynamic(),
                44 => x.exp().as_dynamic(),
                45 => x.cosh().as_dynamic(),
                46 => x.cos().as_dynamic(),
                47 => x.atanh().as_dynamic(),
                49 => x.atan().as_dynamic(),
                50 => x.asinh().as_dynamic(),
                51 => x.asin().as_dynamic(),
                52 => x.acosh().as_dynamic(),
                53 => x.acos().as_dynamic(),
                _ => return Err(invalid("expression", "unsupported unary opcode")),
            })
        }
        Node::Binary(58, a, b) => {
            if !matches!(*b, Node::Const(digits) if digits == 0.0) {
                return Err(IoError::UnsupportedNl {
                    section: "expression".into(),
                    feature: "trunc with nonzero digits".into(),
                });
            }
            let child_depth = next_expression_depth(depth)?;
            Ok(lower(m, vars, *a, child_depth)?.trunc().as_dynamic())
        }
        Node::Binary(c, a, b) => {
            let child_depth = next_expression_depth(depth)?;
            let x = lower(m, vars, *a, child_depth)?;
            let y = lower(m, vars, *b, child_depth)?;
            Ok(match c {
                0 => x + y,
                1 => x - y,
                2 => x * y,
                3 => x / y,
                4 => (x % y).as_dynamic(),
                5 => x.pow(y),
                48 => x.atan2(y).as_dynamic(),
                _ => return Err(invalid("expression", "unsupported binary opcode")),
            })
        }
        Node::Nary(code, xs) => {
            let mut it = xs.into_iter();
            let Some(first) = it.next() else {
                return Ok(m
                    .__constant(match code {
                        54 => 0.0,
                        11 => f64::INFINITY,
                        12 => f64::NEG_INFINITY,
                        _ => return Err(invalid("expression", "unsupported n-ary opcode")),
                    })
                    .as_dynamic());
            };
            let child_depth = next_expression_depth(depth)?;
            let mut e = lower(m, vars, first, child_depth)?;
            for x in it {
                let next = lower(m, vars, x, child_depth)?;
                e = match code {
                    54 => e + next,
                    11 => e.min(next).as_dynamic(),
                    12 => e.max(next).as_dynamic(),
                    _ => return Err(invalid("expression", "unsupported n-ary opcode")),
                };
            }
            Ok(e)
        }
    }
}

fn domains(h: &Header) -> Vec<Domain> {
    let mut d = Vec::with_capacity(h.n_var);
    let both = h.nl_both;
    let c = h.nl_c.saturating_sub(both);
    let o = h.nl_o.saturating_sub(h.nl_c);
    for (n, int) in [(both, h.nl_int_b), (c, h.nl_int_c), (o, h.nl_int_o)] {
        d.extend(std::iter::repeat_n(Domain::Real, n.saturating_sub(int)));
        d.extend(std::iter::repeat_n(Domain::Integer, int.min(n)));
    }
    let linear = h.n_var.saturating_sub(d.len() + h.n_bin + h.n_int);
    d.extend(std::iter::repeat_n(Domain::Real, linear));
    d.extend(std::iter::repeat_n(Domain::Binary, h.n_bin));
    d.extend(std::iter::repeat_n(Domain::Integer, h.n_int));
    d.truncate(h.n_var);
    d
}

fn record(lines: &[String], i: &mut usize, section: &str) -> Result<Vec<f64>, IoError> {
    if *i >= lines.len() {
        return Err(invalid(section, "truncated"));
    }
    let (s, _) = split_comment(&lines[*i]);
    *i += 1;
    s.split_whitespace().map(parse_float).collect()
}
fn decode_bound(v: &[f64]) -> Result<(f64, f64), IoError> {
    if v.is_empty() {
        return Err(invalid("b", "empty bound"));
    }
    let kind = as_index(v[0])?;
    Ok(match (kind, v.get(1).copied(), v.get(2).copied()) {
        (0, Some(a), Some(b)) => (a, b),
        (1, Some(b), _) => (f64::NEG_INFINITY, b),
        (2, Some(a), _) => (a, f64::INFINITY),
        (3, _, _) => (f64::NEG_INFINITY, f64::INFINITY),
        (4, Some(a), _) => (a, a),
        _ => return Err(invalid("b", "invalid bound type")),
    })
}
fn parse_suffix(s: &str, c: char) -> Result<usize, IoError> {
    s.strip_prefix(c)
        .ok_or_else(|| invalid("segment", "bad header"))?
        .split_whitespace()
        .next()
        .unwrap_or("0")
        .parse()
        .map_err(|_| invalid("segment", "bad count"))
}
#[expect(clippy::cast_precision_loss, clippy::cast_possible_truncation, clippy::cast_sign_loss)]
fn as_index(x: f64) -> Result<usize, IoError> {
    if !x.is_finite() || x < 0.0 || x.fract() != 0.0 {
        return Err(invalid("index", "not a nonnegative integer"));
    }
    if x > usize::MAX as f64 {
        return Err(invalid("index", "index out of range"));
    }
    Ok(x as usize)
}
fn nonneg(x: i32, field: &str) -> Result<usize, IoError> {
    if x < 0 {
        return Err(invalid("binary", format!("negative {field}")));
    }
    usize::try_from(
        u32::try_from(x).map_err(|_| invalid("binary", format!("{field} out of range")))?,
    )
    .map_err(|_| invalid("binary", format!("{field} out of range")))
}
fn parse_float(s: &str) -> Result<f64, IoError> {
    s.parse().map_err(|_| invalid("number", format!("invalid number {s}")))
}
fn split_comment(s: &str) -> (&str, Option<&str>) {
    match s.split_once('#') {
        Some((a, b)) => (a.trim(), Some(b.trim())),
        None => (s.trim(), None),
    }
}
fn ensure_unique(xs: &[String], what: &str) -> Result<(), IoError> {
    let mut seen = rustc_hash::FxHashSet::default();
    for x in xs {
        if !seen.insert(x) {
            return Err(invalid("sidecar", format!("duplicate {what} name {x}")));
        }
    }
    Ok(())
}
fn invalid(section: &str, message: impl Into<String>) -> IoError {
    IoError::InvalidNl { section: section.into(), message: message.into() }
}

fn complementarity() -> IoError {
    IoError::UnsupportedNl { section: "r".into(), feature: "complementarity".into() }
}

fn bounded_capacity(requested: usize, remaining: usize) -> usize {
    requested.min(remaining)
}

fn next_expression_depth(depth: usize) -> Result<usize, IoError> {
    let next = depth.saturating_add(1);
    if next > MAX_EXPRESSION_DEPTH {
        Err(invalid("expression", "nesting too deep"))
    } else {
        Ok(next)
    }
}

fn start_values(starts: &[(usize, f64)], n_var: usize) -> Vec<Option<f64>> {
    let mut values = vec![None; n_var];
    for &(index, value) in starts {
        if let Some(slot) = values.get_mut(index)
            && slot.is_none()
        {
            *slot = Some(value);
        }
    }
    values
}

#[cfg(test)]
mod tests {
    use super::*;
    use oximo_core::Relate;

    fn header(n_var: usize, n_con: usize, n_obj: usize) -> String {
        format!(
            "g3 1 1 0\n {n_var} {n_con} {n_obj} 0 0\n 0 0\n 0 0\n 0 0 0\n 0 0 0 1\n 0 0 0 0 0\n 0 0\n 0 0\n 0 0 0 0 0\n"
        )
    }

    fn assert_invalid(result: Result<Model, IoError>, section: &str, message: &str) {
        match result {
            Err(IoError::InvalidNl { section: got_section, message: got_message }) => {
                assert_eq!(got_section, section);
                assert_eq!(got_message, message);
            }
            other => panic!("expected InvalidNl, got {other:?}"),
        }
    }

    fn assert_unsupported(result: Result<Model, IoError>, section: &str, feature: &str) {
        match result {
            Err(IoError::UnsupportedNl { section: got_section, feature: got_feature }) => {
                assert_eq!(got_section, section);
                assert_eq!(got_feature, feature);
            }
            other => panic!("expected UnsupportedNl, got {other:?}"),
        }
    }

    #[test]
    fn reads_netlib_diet_with_sidecars() {
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/nl/NETLIB/diet/diet.nl");
        let m = read_nl_file(path).expect("diet NL should parse");
        assert_eq!(m.num_variables(), 8);
        assert_eq!(m.num_constraints(), 4);
        assert_eq!(m.try_objective().unwrap().sense, ObjectiveSense::Minimize);
        assert_eq!(m.resolved_variables()[0].name, "Buy['BEEF']");
    }

    #[test]
    fn rejects_invalid_sidecar_names() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("names.col");
        std::fs::write(&path, "x\0\n").unwrap();
        match read_names(&path, "column") {
            Err(IoError::InvalidNl { section, message }) => {
                assert_eq!(section, "sidecar");
                assert_eq!(message, "column name contains a control character");
            }
            other => panic!("expected InvalidNl, got {other:?}"),
        }
    }

    #[test]
    fn reads_minlp_fixtures() {
        for rel in [
            "tests/fixtures/nl/MINLPlib/alkyl/alkyl.nl",
            "tests/fixtures/nl/MINLPlib/ann_compressor_exp/ann_compressor_exp.nl.txt",
        ] {
            let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join(rel);
            let m = read_nl_file(path).expect("MINLP fixture should parse");
            assert!(m.num_variables() > 0);
            assert!(m.num_constraints() > 0);
            assert!(!m.signature().is_linear());
        }
    }

    #[test]
    fn reads_binary_writer_output() {
        let m = Model::untyped("binary");
        let x = m.__var("x").bounds(0.0, 10.0).build().as_dynamic();
        let y = m.__var("y").bounds(-2.0, 2.0).build().as_dynamic();
        m.__add_constraint("row", (x.sin() + 2.0 * y.clone()).le(4.0));
        m.__minimize(x.powi(2) + y);
        let mut bytes = Vec::new();
        super::super::write_nl_with(&m, &mut bytes, &super::super::WriteOptions::binary()).unwrap();
        let got = read_nl(&bytes[..]).expect("binary output should parse");
        assert_eq!(got.num_variables(), 2);
        assert_eq!(got.num_constraints(), 1);
        assert_eq!(got.try_objective().unwrap().sense, ObjectiveSense::Minimize);
    }

    #[test]
    fn preserves_range_rows() {
        let m = Model::untyped("range");
        let x = m.__var("x").bounds(-10.0, 10.0).build().as_dynamic();
        m.__add_range("band", x.clone(), -1.0, 2.0);
        m.__minimize(x);
        let text = super::super::to_nl_string(&m).unwrap();
        let got = read_nl(text.as_bytes()).unwrap();
        assert_eq!(got.num_constraints(), 1);
        assert!(got.constraints().algebraic()[0].is_range());
    }

    #[test]
    fn restores_integer_domain_buckets() {
        let m = Model::untyped("integer");
        let x = m.__var("x").binary().build().as_dynamic();
        let y = m.__var("y").integer().bounds(-3.0, 3.0).build().as_dynamic();
        m.__add_constraint("row", (x.clone() + y.clone()).ge(0.0));
        m.__minimize(x + y);
        let text = super::super::to_nl_string(&m).unwrap();
        let got = read_nl(text.as_bytes()).unwrap();
        assert!(matches!(got.resolved_variables()[0].domain, Domain::Binary));
        assert!(matches!(got.resolved_variables()[1].domain, Domain::Integer));
    }

    #[test]
    fn rejects_truncated_header() {
        assert_invalid(read_nl("g3 1 1 0\n".as_bytes()), "header", "truncated header");
    }

    #[test]
    fn rejects_unknown_segment() {
        let text = format!("{}Z\n", header(0, 0, 0));
        assert_invalid(read_nl(text.as_bytes()), "body", "unknown segment Z");
    }

    #[test]
    fn rejects_out_of_range_j_row() {
        let text = format!("{}J 1 0\n", header(0, 1, 0));
        assert_invalid(read_nl(text.as_bytes()), "J", "row index out of range");
    }

    #[test]
    fn rejects_unsupported_opcode() {
        let text = format!("{}O 0 0\no999\n", header(0, 0, 1));
        assert_unsupported(read_nl(text.as_bytes()), "expression", "opcode 999");
    }

    #[test]
    fn rejects_deep_expression_nesting() {
        let mut text = format!("{}O 0 0\n", header(0, 0, 1));
        for _ in 0..=MAX_EXPRESSION_DEPTH {
            text.push_str("o16\n");
        }
        text.push_str("n0\n");
        assert_invalid(read_nl(text.as_bytes()), "expression", "nesting too deep");
    }

    #[test]
    fn rejects_unsupported_function_section() {
        let text = format!("{}F\n", header(0, 0, 0));
        assert_unsupported(read_nl(text.as_bytes()), "F", "imported functions");
    }

    #[test]
    fn reads_defined_variables_with_linear_terms() {
        let header = header(2, 0, 1).replace(
            " 0 0 0 0 0\n 0 0\n 0 0\n 0 0 0 0 0\n",
            " 0 0 0 0 0\n 0 0\n 0 0\n 0 0 0 0 2\n",
        );
        let text = format!(
            "{header}V2 1 1\n1 3\no2\nv0\nv0\nV3 0 1\no0\nv2\nn1\nO0 0\no2\nv3\nv2\nb\n3\n3\n"
        );
        let m = read_nl(text.as_bytes()).unwrap();
        let objective = m.try_objective().unwrap().expr;
        let value = oximo_expr::evaluate(&m.arena(), objective, &&[2.0, 5.0][..]).unwrap();
        let t = 2.0 * 2.0 + 3.0 * 5.0;
        assert_eq!(value, (t + 1.0) * t);
    }

    #[test]
    fn linear_part_can_use_an_earlier_defined_variable() {
        let mut lines: Vec<String> = header(1, 0, 1).lines().map(str::to_owned).collect();
        lines[9] = " 0 0 0 0 2".into();
        let text = format!(
            "{}\nV1 0 1\no41\nv0\nV2 2 1\n0 2\n1 -3\nn4\nO0 0\nv2\nb\n3\n",
            lines.join("\n")
        );
        let m = read_nl(text.as_bytes()).unwrap();
        let objective = m.try_objective().unwrap().expr;
        let value = oximo_expr::evaluate(&m.arena(), objective, &&[0.7][..]).unwrap();
        assert!((value - (2.0 * 0.7 - 3.0 * 0.7_f64.sin() + 4.0)).abs() < 1e-15);
    }

    #[test]
    fn rejects_an_incomplete_common_expression_count() {
        let mut lines: Vec<String> = header(1, 0, 1).lines().map(str::to_owned).collect();
        lines[9] = " 0 0 0 0".into();
        let text = format!("{}\nO0 0\nv0\nb\n3\n", lines.join("\n"));
        assert!(matches!(read_nl(text.as_bytes()), Err(IoError::InvalidNl { .. })));
    }

    #[test]
    fn rejects_invalid_defined_variables() {
        let read = |count: usize, body: &str| {
            let mut lines: Vec<String> = header(1, 0, 1).lines().map(str::to_owned).collect();
            lines[9] = format!(" 0 0 0 0 {count}");
            read_nl(format!("{}\n{body}O0 0\nv1\nb\n3\n", lines.join("\n")).as_bytes())
        };
        let one = "V1 0 1\no41\nv0\n";
        assert!(read(1, one).is_ok());

        for (count, body, section, message) in [
            (0, one, "V", "defined variable index out of range"),
            (1, "V0 0 1\nv0\n", "V", "defined variable index out of range"),
            (1, "V2 0 1\nv0\n", "V", "defined variable index out of range"),
            (
                usize::MAX - 1,
                "V1 0 1\nv2\n",
                "expression",
                "defined variable used before its definition",
            ),
            (usize::MAX, one, "header", "invalid counts"),
            (1, "V1 0 1\nv1\n", "expression", "defined variable used before its definition"),
            (1, "V1 0 1\nv2\n", "expression", "variable index out of range"),
            (2, "V1 0 1\nv0\nV1 0 1\nv0\n", "V", "duplicate defined variable"),
            (2, "V1 0 1\nv0\nV2 1 1\n3 1\nn0\n", "V", "variable index out of range"),
            (
                2,
                "V1 1 1\n2 1\nn0\nV2 0 1\nv0\n",
                "V",
                "defined variable used before its definition",
            ),
            (2, one, "V", "expected 2 defined variables, found 1"),
            (1, "V1 1 1\n0 NaN\nn0\n", "V", "NaN coefficient"),
            (1, "V1 1 1\n0\nn0\n", "V", "expected index and coefficient"),
            (1, "V1 x 1\nn0\n", "V", "invalid segment header"),
            (1, "", "V", "expected 1 defined variables, found 0"),
        ] {
            assert_invalid(read(count, body), section, message);
        }
    }

    #[test]
    fn reads_feasibility_header_without_objective() {
        let m = read_nl(header(0, 0, 0).as_bytes()).expect("feasibility NL should parse");
        assert!(m.is_feasibility());
        assert!(m.try_objective().is_err());
    }
}
