//! Python value semantics the port has to reproduce exactly: `float(x)`, `int(x)`, `str(x)`
//! and truthiness of JSON values, plus `subprocess.list2cmdline`.

use serde_json::Value;

/// Python's `float(str)`: surrounding whitespace ignored, single underscores allowed between
/// digits, `inf`/`nan` spellings accepted. `None` where Python raises `ValueError`.
pub(crate) fn float_str(s: &str) -> Option<f64> {
    let t = s.trim();
    if t.is_empty() {
        return None;
    }
    let cleaned = strip_underscores(t)?;
    // Rust also accepts these spellings; anything with letters other than an exponent,
    // inf/infinity/nan is rejected by both.
    cleaned.parse::<f64>().ok()
}

/// Removes underscores that sit between two ASCII digits; `None` if any other underscore.
fn strip_underscores(t: &str) -> Option<String> {
    if !t.contains('_') {
        return Some(t.to_string());
    }
    let b = t.as_bytes();
    let mut out = String::with_capacity(t.len());
    for (i, ch) in t.char_indices() {
        if ch == '_' {
            let before = i > 0 && b[i - 1].is_ascii_digit();
            let after = b.get(i + 1).is_some_and(u8::is_ascii_digit);
            if !(before && after) {
                return None;
            }
        } else {
            out.push(ch);
        }
    }
    Some(out)
}

/// Python's `float(value)` for a JSON value: numbers, booleans (1/0) and numeric strings.
pub(crate) fn float(value: &Value) -> Option<f64> {
    match value {
        Value::Number(n) => n.as_f64(),
        Value::Bool(b) => Some(f64::from(u8::from(*b))),
        Value::String(s) => float_str(s),
        _ => None,
    }
}

/// Python's `int(str)` (base 10): whitespace, sign, digit underscores. `None` on ValueError.
pub(crate) fn int_str(s: &str) -> Option<i128> {
    let t = s.trim();
    let (neg, body) = match t.as_bytes().first() {
        Some(b'-') => (true, &t[1..]),
        Some(b'+') => (false, &t[1..]),
        _ => (false, t),
    };
    if body.is_empty() || !body.as_bytes()[0].is_ascii_digit() {
        return None;
    }
    let digits = strip_underscores(body)?;
    if !digits.bytes().all(|c| c.is_ascii_digit()) || digits.len() > 38 {
        return None;
    }
    let n: i128 = digits.parse().ok()?;
    Some(if neg { -n } else { n })
}

/// Python's `int(value)` for a JSON value, with Python's exception text on failure.
pub(crate) fn int(value: &Value) -> Result<i128, String> {
    match value {
        Value::Bool(b) => Ok(i128::from(*b)),
        Value::Number(n) => {
            if let Some(i) = n.as_i64() {
                Ok(i128::from(i))
            } else if let Some(u) = n.as_u64() {
                Ok(i128::from(u))
            } else {
                let f = n.as_f64().unwrap_or(f64::NAN);
                if f.is_nan() {
                    Err("cannot convert float NaN to integer".into())
                } else if f.is_infinite() {
                    Err("cannot convert float infinity to integer".into())
                } else {
                    Ok(f.trunc() as i128)
                }
            }
        }
        Value::String(s) => int_str(s)
            .ok_or_else(|| format!("invalid literal for int() with base 10: {}", repr_str(s))),
        other => Err(format!(
            "int() argument must be a string, a bytes-like object or a real number, not '{}'",
            type_name(other)
        )),
    }
}

/// Python type name of a JSON value as `json.loads` would produce it.
pub(crate) fn type_name(v: &Value) -> &'static str {
    match v {
        Value::Null => "NoneType",
        Value::Bool(_) => "bool",
        Value::Number(n) if n.is_f64() => "float",
        Value::Number(_) => "int",
        Value::String(_) => "str",
        Value::Array(_) => "list",
        Value::Object(_) => "dict",
    }
}

/// Python's `repr(str)` for ordinary text (quotes chosen like Python, common escapes).
pub(crate) fn repr_str(s: &str) -> String {
    let quote = if s.contains('\'') && !s.contains('"') {
        '"'
    } else {
        '\''
    };
    let mut out = String::with_capacity(s.len() + 2);
    out.push(quote);
    for c in s.chars() {
        match c {
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if c == quote => {
                out.push('\\');
                out.push(c);
            }
            c if (c as u32) < 0x20 || c as u32 == 0x7f => {
                out.push_str(&format!("\\x{:02x}", c as u32))
            }
            c => out.push(c),
        }
    }
    out.push(quote);
    out
}

/// Python truthiness of a JSON value.
pub(crate) fn truthy(v: &Value) -> bool {
    match v {
        Value::Null => false,
        Value::Bool(b) => *b,
        Value::Number(n) => n.as_f64().is_some_and(|f| f != 0.0),
        Value::String(s) => !s.is_empty(),
        Value::Array(a) => !a.is_empty(),
        Value::Object(o) => !o.is_empty(),
    }
}

/// Python's `str(value)` for scalar JSON values (`None`, `True`, numbers, text).
pub(crate) fn str_of(v: &Value) -> String {
    match v {
        Value::Null => "None".into(),
        Value::Bool(true) => "True".into(),
        Value::Bool(false) => "False".into(),
        Value::String(s) => s.clone(),
        other => other.to_string(),
    }
}

/// `subprocess.list2cmdline`: the MS C runtime quoting rules, exactly as Python applies them.
pub(crate) fn list2cmdline<'a>(args: impl IntoIterator<Item = &'a str>) -> String {
    let mut result = String::new();
    for arg in args {
        let mut backslashes = 0usize;
        if !result.is_empty() {
            result.push(' ');
        }
        let quote = arg.is_empty() || arg.contains(' ') || arg.contains('\t');
        if quote {
            result.push('"');
        }
        for c in arg.chars() {
            match c {
                '\\' => backslashes += 1,
                '"' => {
                    result.push_str(&"\\".repeat(backslashes * 2));
                    backslashes = 0;
                    result.push_str("\\\"");
                }
                c => {
                    result.push_str(&"\\".repeat(backslashes));
                    backslashes = 0;
                    result.push(c);
                }
            }
        }
        result.push_str(&"\\".repeat(backslashes));
        if quote {
            result.push_str(&"\\".repeat(backslashes));
            result.push('"');
        }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn python_conversions() {
        assert_eq!(float_str(" 1_000 "), Some(1000.0));
        assert_eq!(float_str("1__0"), None);
        assert_eq!(float_str("_1"), None);
        assert!(float_str("inf").unwrap().is_infinite());
        assert_eq!(int_str(" -1_920 "), Some(-1920));
        assert_eq!(int_str("1920.0"), None);
        assert_eq!(int(&json!(1920.7)), Ok(1920));
        assert_eq!(int(&json!(true)), Ok(1));
        assert_eq!(
            int(&json!("x")),
            Err("invalid literal for int() with base 10: 'x'".to_string())
        );
        assert!(int(&json!(null)).unwrap_err().ends_with("not 'NoneType'"));
        assert_eq!(str_of(&json!(null)), "None");
        assert!(!truthy(&json!("")) && truthy(&json!("0")) && !truthy(&json!(0)));
        assert_eq!(
            list2cmdline(["a b", "", r#"c"d"#, r"e\"]),
            r#""a b" "" c\"d e\"#
        );
    }
}
