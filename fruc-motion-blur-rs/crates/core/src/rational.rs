//! Exact rational numbers for frame rates, standing in for Python's `fractions.Fraction`
//! (ffprobe reports rates like `30000/1001`, and the filter graph multiplies them exactly).
//! Adapted from the video compressor's `rational.rs`.

use std::fmt;

/// A reduced fraction with a positive denominator. Display: `"a/b"` (always both parts, as
/// the ffmpeg filter arguments need). Build values with [`Rational::new`] so they stay reduced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rational {
    pub num: i64,
    pub den: i64,
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        (a, b) = (b, a % b);
    }
    a
}

/// Matches `\d+(_\d+)*` at `b[*i..]`, advancing `i`; returns the digits without underscores.
fn digit_groups(b: &[u8], i: &mut usize) -> Option<String> {
    let mut out = String::new();
    let mut j = *i;
    loop {
        let start = j;
        while b.get(j).is_some_and(u8::is_ascii_digit) {
            j += 1;
        }
        if j == start {
            break;
        }
        out.push_str(std::str::from_utf8(&b[start..j]).ok()?);
        *i = j;
        // A single underscore continues the number only if a digit follows it.
        if b.get(j) == Some(&b'_') && b.get(j + 1).is_some_and(u8::is_ascii_digit) {
            j += 1;
        } else {
            break;
        }
    }
    (!out.is_empty()).then_some(out)
}

fn parse_i128(digits: &str) -> Option<i128> {
    // Values beyond i64 are rejected later anyway; this only guards the parse.
    if digits.len() > 38 {
        return None;
    }
    digits.parse().ok()
}

fn trim_start_ascii(b: &[u8]) -> &[u8] {
    let n = b.iter().take_while(|c| c.is_ascii_whitespace()).count();
    &b[n..]
}

impl Default for Rational {
    /// `0/1`.
    fn default() -> Self {
        Self { num: 0, den: 1 }
    }
}

impl Rational {
    /// `num/den` reduced; `None` when `den` is zero.
    pub fn new(num: i64, den: i64) -> Option<Self> {
        Self::from_i128(i128::from(num), i128::from(den))
    }

    fn from_i128(num: i128, den: i128) -> Option<Self> {
        if den == 0 {
            return None;
        }
        let (num, den) = if den < 0 { (-num, -den) } else { (num, den) };
        let g = i128::from(gcd(
            u64::try_from(num.unsigned_abs()).ok()?,
            u64::try_from(den.unsigned_abs()).ok()?,
        ))
        .max(1);
        Some(Self {
            num: i64::try_from(num / g).ok()?,
            den: i64::try_from(den / g).ok()?,
        })
    }

    /// `n/1`.
    pub fn from_int(n: i64) -> Self {
        Self { num: n, den: 1 }
    }

    /// Parses what Python's `Fraction(str)` accepts (3.12 grammar, ASCII digits): optional
    /// surrounding whitespace and sign, then either `"a/b"` (blanks around the slash
    /// allowed) or a decimal `"1"`, `"1.5"`, `".5"`, `"5."` with an optional exponent
    /// (`"1e3"`, `"6E+1"`); digit groups may be separated by single underscores (`"1_000"`).
    /// Everything else, and values whose parts do not fit in an `i64`, is rejected.
    pub fn parse(text: &str) -> Option<Self> {
        let b = text.trim().as_bytes();
        let mut i = 0;
        let neg = match b.first() {
            Some(b'-') => {
                i = 1;
                true
            }
            Some(b'+') => {
                i = 1;
                false
            }
            _ => false,
        };
        // Lookahead: a digit, or "." followed by a digit.
        let starts_ok = match b.get(i) {
            Some(c) if c.is_ascii_digit() => true,
            Some(b'.') => b.get(i + 1).is_some_and(u8::is_ascii_digit),
            _ => false,
        };
        if !starts_ok {
            return None;
        }
        let num = digit_groups(b, &mut i).unwrap_or_default();
        let r = if b.get(i..).is_some_and(|rest| {
            let t = trim_start_ascii(rest);
            t.first() == Some(&b'/')
        }) {
            // "a / b"
            while b.get(i).is_some_and(u8::is_ascii_whitespace) {
                i += 1;
            }
            i += 1; // '/'
            while b.get(i).is_some_and(u8::is_ascii_whitespace) {
                i += 1;
            }
            let den = digit_groups(b, &mut i)?;
            if i != b.len() || num.is_empty() {
                return None;
            }
            Self::from_i128(parse_i128(&num)?, parse_i128(&den)?)?
        } else {
            let mut numerator = if num.is_empty() { 0 } else { parse_i128(&num)? };
            let mut denominator: i128 = 1;
            if b.get(i) == Some(&b'.') {
                i += 1;
                let decimal = digit_groups(b, &mut i).unwrap_or_default();
                if !decimal.is_empty() {
                    let scale = 10i128.checked_pow(u32::try_from(decimal.len()).ok()?)?;
                    numerator = numerator
                        .checked_mul(scale)?
                        .checked_add(parse_i128(&decimal)?)?;
                    denominator = scale;
                }
            }
            if matches!(b.get(i), Some(b'e' | b'E')) {
                i += 1;
                let exp_neg = match b.get(i) {
                    Some(b'-') => {
                        i += 1;
                        true
                    }
                    Some(b'+') => {
                        i += 1;
                        false
                    }
                    _ => false,
                };
                let exp: u32 = digit_groups(b, &mut i)?.parse().ok()?;
                let p = 10i128.checked_pow(exp)?;
                if exp_neg {
                    denominator = denominator.checked_mul(p)?;
                } else {
                    numerator = numerator.checked_mul(p)?;
                }
            }
            if i != b.len() {
                return None;
            }
            Self::from_i128(numerator, denominator)?
        };
        Some(if neg {
            Self {
                num: -r.num,
                den: r.den,
            }
        } else {
            r
        })
    }

    /// Closest fraction with denominator 1000, for when only a float rate is known.
    pub fn approx(x: f64) -> Option<Self> {
        if !x.is_finite() || x <= 0.0 || x > 1e12 {
            return None;
        }
        Self::new((x * 1000.0).round() as i64, 1000)
    }

    /// `self * k`, exactly. `None` on overflow.
    pub fn mul_int(self, k: i64) -> Option<Self> {
        Self::from_i128(
            i128::from(self.num).checked_mul(i128::from(k))?,
            i128::from(self.den),
        )
    }

    /// `self / k` for a non-zero integer `k`, exactly. `None` on overflow or `k == 0`.
    pub fn div_int(self, k: i64) -> Option<Self> {
        Self::from_i128(
            i128::from(self.num),
            i128::from(self.den).checked_mul(i128::from(k))?,
        )
    }

    /// Correctly rounded conversion like Python's `float(Fraction)` (exact while both
    /// parts fit in 53 bits, which covers every real frame rate).
    pub fn to_f64(self) -> f64 {
        self.num as f64 / self.den as f64
    }

    pub fn is_positive(self) -> bool {
        self.num > 0
    }

    /// `self > n`, exactly.
    pub fn gt_int(self, n: i64) -> bool {
        i128::from(self.num) > i128::from(n) * i128::from(self.den)
    }
}

impl fmt::Display for Rational {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.num, self.den)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn text(s: &str) -> Option<String> {
        Rational::parse(s).map(|r| r.to_string())
    }

    #[test]
    fn parses_and_reduces() {
        assert_eq!(text("30000/1001").as_deref(), Some("30000/1001"));
        assert_eq!(text("60/2").as_deref(), Some("30/1"));
        assert_eq!(text(" 25 ").as_deref(), Some("25/1"));
        assert_eq!(text("29.97").as_deref(), Some("2997/100"));
        assert_eq!(text("3 / 1").as_deref(), Some("3/1"));
        assert_eq!(text("-5/1").as_deref(), Some("-5/1"));
        // Python's Fraction also takes exponents and digit underscores.
        assert_eq!(text("1e3").as_deref(), Some("1000/1"));
        assert_eq!(text("600e-1").as_deref(), Some("60/1"));
        assert_eq!(text("1_000/1").as_deref(), Some("1000/1"));
        assert_eq!(text(".5").as_deref(), Some("1/2"));
        assert_eq!(text("60.").as_deref(), Some("60/1"));
        for bad in [
            "0/0", "1/0", "abc", "", ".", "N/A", "_1", "1_", "1__2", "1.5/2", "/1", "1/", "0x10",
        ] {
            assert_eq!(Rational::parse(bad), None, "{bad:?}");
        }
    }

    #[test]
    fn new_reduces_and_normalises_sign() {
        assert_eq!(Rational::new(120, -4), Some(Rational { num: -30, den: 1 }));
        assert_eq!(Rational::new(0, 7), Some(Rational { num: 0, den: 1 }));
        assert_eq!(Rational::new(1, 0), None);
        assert_eq!(Rational::default().to_string(), "0/1");
    }

    #[test]
    fn exact_arithmetic_and_float() {
        let r = Rational::parse("60000/1001").unwrap();
        let half = r.div_int(2).unwrap();
        assert_eq!(half.to_string(), "30000/1001");
        assert_eq!(half.to_f64(), 30000.0 / 1001.0);
        assert_eq!(half.mul_int(8).unwrap().to_string(), "240000/1001");
        assert_eq!(
            Rational::from_int(60).mul_int(2).unwrap().to_string(),
            "120/1"
        );
        assert_eq!(r.div_int(0), None);
        assert!(Rational::from_int(481).gt_int(480));
        assert!(!Rational::from_int(480).gt_int(480));
        assert_eq!(Rational::approx(59.94).unwrap().to_string(), "2997/50");
        assert_eq!(Rational::approx(0.0), None);
    }
}
