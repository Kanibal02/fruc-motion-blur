//! User-facing number formatting (same output as the video compressor).

/// `12.3 MB`-style size (decimal units).
pub fn fmt_size(bytes: u64) -> String {
    let b = bytes as f64;
    if b >= 1e9 {
        format!("{:.2} GB", b / 1e9)
    } else if b >= 1e6 {
        format!("{:.1} MB", b / 1e6)
    } else {
        format!("{:.0} KB", b / 1e3)
    }
}

/// `m:ss` or `h:mm:ss`, rounded to the nearest second (half to even, like Python).
/// Non-finite input prints as `0:00`.
pub fn fmt_dur(secs: f64) -> String {
    let secs = if secs.is_finite() {
        secs.round_ties_even() as i64
    } else {
        0
    };
    // Python's // and % floor toward negative infinity.
    let (h, m, s) = (
        secs.div_euclid(3600),
        secs.rem_euclid(3600) / 60,
        secs.rem_euclid(60),
    );
    if h != 0 {
        format!("{h}:{m:02}:{s:02}")
    } else {
        format!("{m}:{s:02}")
    }
}

/// `HH:MM:SS` (Python `format_time`): truncated to whole seconds, negative and missing
/// values print as `00:00:00`, hours may exceed two digits.
pub fn format_time(secs: Option<f64>) -> String {
    let total = match secs {
        Some(s) if s.is_finite() => (s.trunc() as i64).max(0),
        _ => 0,
    };
    let (hours, rest) = (total / 3600, total % 3600);
    format!("{hours:02}:{:02}:{:02}", rest / 60, rest % 60)
}

/// Seconds from `"52"`, `"0:52"`, `"1:02:03"`, each also with decimals (`.` or `,`).
pub fn parse_time(text: &str) -> Option<f64> {
    let text = text.trim().replace(',', ".");
    let parts: Vec<&str> = text.split(':').collect();
    if text.is_empty() || parts.len() > 3 {
        return None;
    }
    let last = parts.len() - 1;
    let mut s = 0.0;
    for (i, p) in parts.iter().enumerate() {
        let plain = p
            .bytes()
            .all(|b| b.is_ascii_digit() || (i == last && b == b'.'));
        if p.is_empty() || !plain {
            return None;
        }
        s = s * 60.0 + p.parse::<f64>().ok()?;
    }
    s.is_finite().then_some(s)
}

/// `"0:52"`, or with tenths where there are some: `"0:52.3"`.
pub fn time_text(seconds: f64) -> String {
    let tenths = (seconds.max(0.0) * 10.0).round() as u64;
    let (m, s, d) = (tenths / 600, tenths % 600 / 10, tenths % 10);
    if d == 0 {
        format!("{m}:{s:02}")
    } else {
        format!("{m}:{s:02}.{d}")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn times() {
        for (t, want) in [
            ("52", Some(52.0)),
            ("0:52", Some(52.0)),
            (" 1:02:03.5 ", Some(3723.5)),
            ("2:30,25", Some(150.25)),
            ("", None),
            ("a", None),
            ("1:", None),
            ("-3", None),
            ("1.5:20", None),
            ("1e3", None),
        ] {
            assert_eq!(parse_time(t), want, "{t}");
        }
        assert_eq!(time_text(52.0), "0:52");
        assert_eq!(time_text(150.26), "2:30.3");
        assert_eq!(time_text(59.97), "1:00");
    }

    #[test]
    fn clock_times() {
        assert_eq!(format_time(None), "00:00:00");
        assert_eq!(format_time(Some(3723.9)), "01:02:03");
        assert_eq!(format_time(Some(-5.0)), "00:00:00");
        assert_eq!(format_time(Some(360000.0)), "100:00:00");
    }

    #[test]
    fn sizes() {
        assert_eq!(fmt_size(500), "0 KB");
        assert_eq!(fmt_size(1500), "2 KB");
        assert_eq!(fmt_size(2500), "2 KB");
        assert_eq!(fmt_size(24_300_000), "24.3 MB");
        assert_eq!(fmt_size(12_345_678), "12.3 MB");
        assert_eq!(fmt_size(1_500_000_000), "1.50 GB");
    }

    #[test]
    fn durations() {
        assert_eq!(fmt_dur(0.5), "0:00");
        assert_eq!(fmt_dur(1.5), "0:02");
        assert_eq!(fmt_dur(2.5), "0:02");
        assert_eq!(fmt_dur(10.0), "0:10");
        assert_eq!(fmt_dur(65.0), "1:05");
        assert_eq!(fmt_dur(3723.0), "1:02:03");
        assert_eq!(fmt_dur(f64::NAN), "0:00");
    }
}
