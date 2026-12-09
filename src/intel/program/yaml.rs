//! The YAML subset `.ze_info` is written in.
//!
//! The ZE Info spec (intel-graphics-compiler, `IGC/ZEBinWriter/zebin/spec/zeinfo.md`)
//! gives the attributes as nested `key: value` sequences, vectors of them
//! and `TypexN` arrays written `[256, 2, 1]`. The syntax below follows the
//! YAML 1.2.2 spec (yaml.org/spec/1.2.2): block mappings and block
//! sequences by indentation (chapter 8.2), compact mappings in sequence
//! entries (`- key: value`, 8.2.1), plain, single- and double-quoted
//! scalars (7.3), flow sequences of scalars (7.4.1), comments (6.6), the
//! document markers `---` / `...` (9.1), and the core schema's null, bool
//! and int forms (10.3.2).
//!
//! Everything else fails closed with [`Error::BadBinary`]: tabs, anchors,
//! aliases, tags, directives, block scalars, flow mappings, nested flow
//! collections, explicit keys, multi-line scalars, duplicate keys, more than
//! one document, and nesting deeper than [`MAX_DEPTH`].

use crate::runtime::error::{Error, Result};

/// Deepest nesting accepted (`.ze_info` uses about five levels).
pub(crate) const MAX_DEPTH: usize = 32;

/// A parsed node.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum Value {
    /// An empty node, `~` or `null`.
    Null,
    /// A scalar, unescaped. `quoted` scalars are always strings (core
    /// schema: only plain scalars resolve to null, bool or int).
    Scalar {
        text: String,
        quoted: bool,
    },
    Seq(Vec<Value>),
    /// Entries in file order; keys are unique.
    Map(Vec<(String, Value)>),
}

fn bad(line: usize, what: &str) -> Error {
    Error::BadBinary(format!(".ze_info line {line}: {what}"))
}

fn bad_value(what: &str) -> Error {
    Error::BadBinary(format!(".ze_info: {what}"))
}

impl Value {
    /// The entries of a mapping; `Null` is an empty mapping.
    pub(crate) fn map(&self, what: &str) -> Result<&[(String, Value)]> {
        match self {
            Value::Map(m) => Ok(m),
            Value::Null => Ok(&[]),
            _ => Err(bad_value(&format!("{what}: expected a mapping"))),
        }
    }

    /// The items of a sequence; `Null` is an empty sequence.
    pub(crate) fn seq(&self, what: &str) -> Result<&[Value]> {
        match self {
            Value::Seq(s) => Ok(s),
            Value::Null => Ok(&[]),
            _ => Err(bad_value(&format!("{what}: expected a sequence"))),
        }
    }

    /// Any scalar's text.
    pub(crate) fn str(&self, what: &str) -> Result<&str> {
        match self {
            Value::Scalar { text, .. } => Ok(text),
            _ => Err(bad_value(&format!("{what}: expected a string"))),
        }
    }

    /// A plain scalar in the core schema's int forms (10.3.2):
    /// `[-+]?[0-9]+`, `0o[0-7]+`, `0x[0-9a-fA-F]+`.
    pub(crate) fn int(&self, what: &str) -> Result<i64> {
        let err = || bad_value(&format!("{what}: expected an integer"));
        let Value::Scalar {
            text,
            quoted: false,
        } = self
        else {
            return Err(err());
        };
        let t = text.as_str();
        let parsed = if let Some(h) = t.strip_prefix("0x") {
            digits(h, 16)
        } else if let Some(o) = t.strip_prefix("0o") {
            digits(o, 8)
        } else {
            let (neg, d) = match t.as_bytes().first() {
                Some(b'-') => (true, &t[1..]),
                Some(b'+') => (false, &t[1..]),
                _ => (false, t),
            };
            digits(d, 10).and_then(|v| if neg { v.checked_neg() } else { Some(v) })
        };
        parsed.ok_or_else(err)
    }

    /// A plain scalar in the core schema's bool forms (10.3.2).
    pub(crate) fn bool(&self, what: &str) -> Result<bool> {
        match self {
            Value::Scalar {
                text,
                quoted: false,
            } => match text.as_str() {
                "true" | "True" | "TRUE" => Ok(true),
                "false" | "False" | "FALSE" => Ok(false),
                _ => Err(bad_value(&format!("{what}: expected a bool"))),
            },
            _ => Err(bad_value(&format!("{what}: expected a bool"))),
        }
    }
}

/// Non-empty digits of `radix` into an `i64`.
fn digits(s: &str, radix: u32) -> Option<i64> {
    if s.is_empty() || !s.chars().all(|c| c.is_digit(radix)) {
        return None;
    }
    i64::from_str_radix(s, radix).ok()
}

/// One non-blank, non-comment line; `indent` and `text` move right when a
/// `- ` entry indicator is consumed.
#[derive(Clone, Copy)]
struct Line<'a> {
    no: usize,
    indent: usize,
    text: &'a str,
}

/// Parses one YAML document.
///
/// # Errors
///
/// [`Error::BadBinary`] for anything outside the subset (see the module
/// docs).
pub(crate) fn parse(src: &str) -> Result<Value> {
    let mut lines = Vec::new();
    let (mut started, mut ended) = (false, false);
    for (i, raw) in src.split('\n').enumerate() {
        let no = i + 1;
        let raw = raw.strip_suffix('\r').unwrap_or(raw);
        if raw.contains('\t') {
            return Err(bad(no, "tab"));
        }
        let text = raw.trim_end_matches(' ');
        let body = text.trim_start_matches(' ');
        if body.is_empty() || body.starts_with('#') {
            continue;
        }
        if ended {
            return Err(bad(no, "content after the end of the document"));
        }
        let indent = text.len() - body.len();
        if indent == 0 && (body == "---" || body.starts_with("--- ")) {
            if started || body != "---" {
                return Err(bad(no, "more than one document, or content after `---`"));
            }
            started = true;
            continue;
        }
        if indent == 0 && body == "..." {
            ended = true;
            continue;
        }
        if indent == 0 && body.starts_with('%') {
            return Err(bad(no, "directive"));
        }
        started = true;
        lines.push(Line {
            no,
            indent,
            text: body,
        });
    }
    let mut p = Parser { lines, pos: 0 };
    let v = p.block(0, 0)?;
    if let Some(l) = p.lines.get(p.pos) {
        return Err(bad(l.no, "bad indentation"));
    }
    Ok(v)
}

struct Parser<'a> {
    lines: Vec<Line<'a>>,
    pos: usize,
}

/// `- ` or a lone `-` starts a block sequence entry (8.2.1).
fn is_entry(text: &str) -> bool {
    text == "-" || text.starts_with("- ")
}

/// Characters of an unquoted mapping key (`.ze_info` keys are identifiers).
fn key_char(c: char) -> bool {
    c.is_ascii_alphanumeric() || matches!(c, '_' | '-' | '.')
}

/// `key: rest` (or `key:` at the end of the line) with an identifier key.
fn split_key(text: &str) -> Option<(&str, &str)> {
    let end = text.find(|c: char| !key_char(c))?;
    let (key, rest) = text.split_at(end);
    let rest = rest.strip_prefix(':')?;
    if key.is_empty() || key.starts_with('-') || !(rest.is_empty() || rest.starts_with(' ')) {
        return None;
    }
    Some((key, rest.trim_start_matches(' ')))
}

impl<'a> Parser<'a> {
    fn peek(&self) -> Option<Line<'a>> {
        self.lines.get(self.pos).copied()
    }

    /// The node starting at the current line if it is indented at least
    /// `min`; `Null` otherwise.
    fn block(&mut self, min: usize, depth: usize) -> Result<Value> {
        let Some(l) = self.peek() else {
            return Ok(Value::Null);
        };
        if l.indent < min {
            return Ok(Value::Null);
        }
        if depth > MAX_DEPTH {
            return Err(bad(l.no, "nested too deeply"));
        }
        if is_entry(l.text) {
            self.seq(l.indent, depth)
        } else if split_key(l.text).is_some() {
            self.map(l.indent, depth)
        } else {
            Err(bad(
                l.no,
                "a scalar on its own line (multi-line scalars are not supported)",
            ))
        }
    }

    /// After an entry whose value ended on its line: a deeper line would
    /// continue it, which the subset does not allow.
    fn no_continuation(&self, indent: usize) -> Result<()> {
        match self.peek() {
            Some(l) if l.indent > indent => Err(bad(l.no, "bad indentation")),
            _ => Ok(()),
        }
    }

    fn seq(&mut self, n: usize, depth: usize) -> Result<Value> {
        let mut items = Vec::new();
        while let Some(l) = self.peek() {
            if l.indent != n || !is_entry(l.text) {
                break;
            }
            let after = &l.text[1..];
            let rest = after.trim_start_matches(' ');
            if rest.is_empty() || rest.starts_with('#') {
                self.pos += 1;
                let v = self.block(n + 1, depth + 1)?;
                items.push(v);
                continue;
            }
            // Compact nested node: the entry's content starts in this line,
            // at the column after the indicator and its spaces.
            let at = n + 1 + (after.len() - rest.len());
            if is_entry(rest) || split_key(rest).is_some() {
                self.lines[self.pos] = Line {
                    no: l.no,
                    indent: at,
                    text: rest,
                };
                items.push(self.block(at, depth + 1)?);
            } else {
                self.pos += 1;
                items.push(inline(rest, l.no)?);
                self.no_continuation(n)?;
            }
        }
        Ok(Value::Seq(items))
    }

    fn map(&mut self, n: usize, depth: usize) -> Result<Value> {
        let mut entries: Vec<(String, Value)> = Vec::new();
        while let Some(l) = self.peek() {
            if l.indent != n || is_entry(l.text) {
                break;
            }
            let (key, rest) =
                split_key(l.text).ok_or_else(|| bad(l.no, "expected `key: value`"))?;
            if entries.iter().any(|(k, _)| k == key) {
                return Err(bad(l.no, &format!("duplicate key `{key}`")));
            }
            self.pos += 1;
            let v = if rest.is_empty() || rest.starts_with('#') {
                match self.peek() {
                    Some(next) if next.indent > n => self.block(n + 1, depth + 1)?,
                    // A block sequence may sit at the key's own indentation
                    // when it is a mapping value (8.2.1, example 8.22).
                    Some(next) if next.indent == n && is_entry(next.text) => {
                        self.seq(n, depth + 1)?
                    }
                    _ => Value::Null,
                }
            } else {
                let v = inline(rest, l.no)?;
                self.no_continuation(n)?;
                v
            };
            entries.push((key.to_string(), v));
        }
        Ok(Value::Map(entries))
    }
}

/// What may follow a closed quote or flow sequence: nothing, or a comment.
fn tail(rest: &str, no: usize) -> Result<()> {
    let t = rest.trim_start_matches(' ');
    if t.is_empty() || (t.starts_with('#') && t.len() < rest.len()) {
        Ok(())
    } else {
        Err(bad(no, "unexpected text after a value"))
    }
}

/// A value that starts on the line of its key or entry indicator.
fn inline(text: &str, no: usize) -> Result<Value> {
    if let Some(inner) = text.strip_prefix('[') {
        let (items, rest) = flow_seq(inner, no)?;
        tail(rest, no)?;
        return Ok(Value::Seq(items));
    }
    let (v, rest) = scalar(text, no, false)?;
    tail(rest, no)?;
    Ok(v)
}

/// The items of a flow sequence after its `[`, and the text after its `]`.
fn flow_seq(mut s: &str, no: usize) -> Result<(Vec<Value>, &str)> {
    let mut items = Vec::new();
    s = s.trim_start_matches(' ');
    if let Some(rest) = s.strip_prefix(']') {
        return Ok((items, rest));
    }
    loop {
        let (v, rest) = scalar(s.trim_start_matches(' '), no, true)?;
        items.push(v);
        let rest = rest.trim_start_matches(' ');
        if let Some(r) = rest.strip_prefix(']') {
            return Ok((items, r));
        }
        s = rest
            .strip_prefix(',')
            .ok_or_else(|| bad(no, "expected `,` or `]` in a flow sequence"))?;
    }
}

/// One scalar at the start of `s`, and the text after it. In a flow
/// sequence (`flow`), plain scalars also end at `,` and `]`.
fn scalar(s: &str, no: usize, flow: bool) -> Result<(Value, &str)> {
    if let Some(body) = s.strip_prefix('\'') {
        // 7.3.2: `''` is a quote; everything else is literal.
        let mut text = String::new();
        let mut it = body.char_indices();
        while let Some((i, c)) = it.next() {
            if c == '\'' {
                if body[i + 1..].starts_with('\'') {
                    text.push('\'');
                    it.next();
                } else {
                    return Ok((Value::Scalar { text, quoted: true }, &body[i + 1..]));
                }
            } else {
                text.push(c);
            }
        }
        return Err(bad(no, "unterminated single-quoted scalar"));
    }
    if let Some(body) = s.strip_prefix('"') {
        // 7.3.1 with the escapes of 5.7 that a name or version can need.
        let mut text = String::new();
        let mut it = body.char_indices();
        while let Some((i, c)) = it.next() {
            match c {
                '"' => return Ok((Value::Scalar { text, quoted: true }, &body[i + 1..])),
                '\\' => text.push(match it.next().map(|(_, e)| e) {
                    Some('\\') => '\\',
                    Some('"') => '"',
                    Some('/') => '/',
                    Some('n') => '\n',
                    Some('t') => '\t',
                    Some('r') => '\r',
                    Some('0') => '\0',
                    _ => return Err(bad(no, "unsupported escape in a double-quoted scalar")),
                }),
                _ => text.push(c),
            }
        }
        return Err(bad(no, "unterminated double-quoted scalar"));
    }
    // Plain scalar (7.3.3): ends at ` #`, and in flow context at `,` or `]`.
    let mut end = s.len();
    if let Some(i) = s.find(" #") {
        end = i;
    }
    if flow && let Some(i) = s.find([',', ']']) {
        end = end.min(i);
    }
    let text = s[..end].trim_end_matches(' ');
    let rest = &s[end..];
    let first = text.chars().next().ok_or_else(|| bad(no, "empty value"))?;
    let indicator = matches!(
        first,
        '&' | '*' | '!' | '|' | '>' | '%' | '@' | '`' | '{' | '}' | '[' | ']' | ',' | '#'
    ) || (matches!(first, '-' | '?' | ':')
        && (text.len() == 1 || text[1..].starts_with(' ')));
    if indicator {
        return Err(bad(no, &format!("unsupported syntax `{text}`")));
    }
    if text.contains(": ") || text.ends_with(':') || (flow && text.contains(['[', '{', '}'])) {
        return Err(bad(no, &format!("unsupported plain scalar `{text}`")));
    }
    let v = match text {
        "~" | "null" | "Null" | "NULL" => Value::Null,
        _ => Value::Scalar {
            text: text.to_string(),
            quoted: false,
        },
    };
    Ok((v, rest))
}
