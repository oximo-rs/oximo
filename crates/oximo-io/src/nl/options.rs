//! Caller-facing options for the `.nl` writer.
//!
//! Mirrors the configuration surface of the official AMPL `nl-writer2`:
//! ASCII vs binary output, precision control, comment toggle, NaN/Inf
//! handling, and pluggable sources for the segments oximo's `Model` cannot
//! supply directly (imported functions `F`, suffixes `S`, dual seeds `d`,
//! complementarity entries in `r`). They name variables and constraints by
//! model ID. The writer translates those to positions in the file.

use oximo_core::ConstraintId;
use oximo_expr::VarId;

/// Encoding of the body that follows the (always-ASCII) 10-line header.
#[derive(Copy, Clone, Debug, Default, PartialEq, Eq)]
pub enum NlFormat {
    /// ASCII `g` header, every token on its own line.
    #[default]
    Ascii,
    /// Binary `b` header, ints and opcodes as 4-byte LE, doubles as 8-byte LE,
    /// bound types as one digit character, integer-valued numeric constants
    /// emitted as `s` (short) or `l` (long) when they fit.
    Binary,
}

/// Options for the writer.
///
/// `Default::default()` matches the writer's original behaviour: ASCII output
/// with trailing `\t# ...` comments, shortest-round-trip numeric formatting,
/// and an error on NaN/Inf constants.
#[derive(Clone, Debug)]
#[expect(clippy::struct_excessive_bools, reason = "independent output switches")]
pub struct WriteOptions {
    pub format: NlFormat,
    /// `None` -> shortest round-trip (default Rust `{}` for `f64`).
    /// `Some(n)` -> `n` significant digits in scientific notation (`{:.*e}`,
    /// e.g. `3.142e0`).
    pub precision: Option<u32>,
    /// Emit trailing `\t# ...` comments in the header and segment introducers
    /// (ASCII format only). Ignored in binary mode.
    pub comments: bool,
    /// When `true`, NaN/Inf numeric constants are emitted as `Infinity` /
    /// `-Infinity` / `NaN` strings (matching AMPL `NL_LIB_GFMT`). When `false`
    /// (default) the writer fails with `IoError::InvalidNumber`.
    pub nonfinite_strings: bool,
    /// When `true`, a `write_nl_files` call also emits the sibling
    /// `<stub>.row` (constraint names) and `<stub>.col` (variable names) files
    /// next to the `.nl`, and populates the header's `max_name_len` fields.
    pub aux_files: bool,
    /// Write an expression that is used more than once as one defined variable
    /// (`V` segment).
    pub share_expressions: bool,
    /// Imported function declarations (F segments). Empty by default.
    pub functions: Vec<ImportedFunction>,
    /// Suffix entries (S segments). Empty by default.
    pub suffixes: Vec<SuffixData>,
    /// Dual seeds (d segment), at most one per constraint. Empty by default.
    pub dual_init: Vec<(ConstraintId, f64)>,
    /// Constraints that complement a variable. Empty by default.
    ///
    /// The bounds of the variable fix the constraint that goes with it:
    ///
    /// | Variable       | Constraint                                               |
    /// | -------------- | -------------------------------------------------------- |
    /// | `x >= l`       | `body >= rhs`                                            |
    /// | `x <= u`       | `body <= rhs`                                            |
    /// | `l <= x <= u`  | no bounds; `body >= 0` at `l`, `<= 0` at `u`, else `= 0` |
    /// | free           | `body = rhs`                                             |
    ///
    /// Other pairs fail with [`IoError::InvalidNlOption`].
    ///
    /// [`IoError::InvalidNlOption`]: crate::IoError::InvalidNlOption
    pub complementarity: Vec<(ConstraintId, VarId)>,
}

impl Default for WriteOptions {
    fn default() -> Self {
        Self {
            format: NlFormat::Ascii,
            precision: None,
            comments: true,
            nonfinite_strings: false,
            aux_files: false,
            share_expressions: true,
            functions: Vec::new(),
            suffixes: Vec::new(),
            dual_init: Vec::new(),
            complementarity: Vec::new(),
        }
    }
}

impl WriteOptions {
    /// ASCII with comments. Identity with `Default::default()`.
    pub fn ascii() -> Self {
        Self::default()
    }

    /// ASCII, no trailing comments. Slimmer files for production use.
    pub fn ascii_lean() -> Self {
        Self { comments: false, ..Self::default() }
    }

    /// Binary `b` header. Comments are unused in binary mode.
    pub fn binary() -> Self {
        Self { format: NlFormat::Binary, comments: false, ..Self::default() }
    }
}

/// One entry in the `F` segment: an externally-defined function the model
/// references via opcode `f<i> <n_args>` inside expression graphs.
#[derive(Clone, Debug)]
pub struct ImportedFunction {
    /// Name without whitespace.
    pub name: String,
    pub allow_string_args: bool,
    pub n_args: ArgumentCount,
}

/// How many arguments an [`ImportedFunction`] takes.
#[derive(Copy, Clone, Debug, PartialEq, Eq)]
pub enum ArgumentCount {
    Exact(u32),
    AtLeast(u32),
}

/// One `S` segment: a named suffix with its values. Each name may be used once
/// per kind of target.
#[derive(Clone, Debug, PartialEq)]
pub struct SuffixData {
    /// Name without whitespace.
    pub name: String,
    pub values: SuffixValues,
}

/// Values of a suffix, all integer or all real.
#[derive(Clone, Debug, PartialEq)]
pub enum SuffixValues {
    Int(SuffixTarget<i32>),
    Real(SuffixTarget<f64>),
}

/// What the values of a suffix belong to.
/// Entities that are not listed have the value 0, and each may be listed once.
#[derive(Clone, Debug, PartialEq)]
pub enum SuffixTarget<T> {
    Variables(Vec<(VarId, T)>),
    Constraints(Vec<(ConstraintId, T)>),
    Objective(T),
    Problem(T),
}
