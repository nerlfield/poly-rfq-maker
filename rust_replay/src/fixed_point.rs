pub const SCALE: i64 = 1_000_000;
pub const BUY_SAFETY_CAP_E6: i64 = 909_090;
pub const MIN_BID_E6: i64 = 1_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RoundMode {
    Nearest,
    Floor,
    Ceil,
}

#[inline]
pub fn ceil_div(numerator: i64, denominator: i64) -> i64 {
    let num = numerator as i128;
    let den = denominator as i128;
    ((num + den - 1) / den) as i64
}

#[inline]
pub fn floor_div(numerator: i64, denominator: i64) -> i64 {
    ((numerator as i128) / (denominator as i128)) as i64
}

#[inline]
pub fn e6_to_float(value_e6: i64) -> f64 {
    (value_e6 as f64) / (SCALE as f64)
}

/// Exact equivalent of Python `float_to_e6(value, rounding)`:
/// parses shortest round-trip decimal string (`format!("{value}")`) and scales by 10^6 in exact integer math.
pub fn float_to_e6(value: f64, mode: RoundMode) -> i64 {
    debug_assert!(value.is_finite());
    if value == 0.0 {
        return 0;
    }
    let s = format!("{}", value);
    let bytes = s.as_bytes();
    let mut neg = false;
    let mut i = 0usize;
    if bytes[0] == b'-' {
        neg = true;
        i = 1;
    }
    // Parse mantissa digits + decimal point + optional exponent (e.g. 1e-7)
    let mut digits: Vec<u8> = Vec::with_capacity(24);
    let mut dot_pos: Option<usize> = None;
    let mut exp10: i32 = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b == b'.' {
            dot_pos = Some(digits.len());
        } else if b == b'e' || b == b'E' {
            let exp_str = &s[i + 1..];
            exp10 = exp_str.parse::<i32>().unwrap_or(0);
            break;
        } else if b.is_ascii_digit() {
            digits.push(b - b'0');
        }
        i += 1;
    }
    let frac_digits = match dot_pos {
        Some(p) => (digits.len() - p) as i32,
        None => 0,
    };
    // Value = int(digits) * 10^(exp10 - frac_digits)
    // Scaled by 10^6: int(digits) * 10^(exp10 - frac_digits + 6)
    let shift = exp10 - frac_digits + 6;
    if shift >= 0 {
        let mut acc: i128 = 0;
        for &d in &digits {
            acc = acc * 10 + (d as i128);
        }
        for _ in 0..shift {
            acc *= 10;
        }
        return if neg { -acc as i64 } else { acc as i64 };
    }
    // Negative shift: need to divide int(digits) by 10^(-shift)
    let k = (-shift) as usize;
    let (int_slice, rem_slice) = if k >= digits.len() {
        (&digits[..0], &digits[..])
    } else {
        let split = digits.len() - k;
        (&digits[..split], &digits[split..])
    };
    let mut q: i128 = 0;
    for &d in int_slice {
        q = q * 10 + (d as i128);
    }
    let has_nonzero_rem = rem_slice.iter().any(|&d| d != 0);
    // First fractional digit after the split (zero-padded on the left if k > digits.len())
    let first_rem_digit = if k > digits.len() {
        0u8
    } else if !rem_slice.is_empty() {
        rem_slice[0]
    } else {
        0u8
    };
    let inc = match mode {
        RoundMode::Floor => neg && has_nonzero_rem,
        RoundMode::Ceil => !neg && has_nonzero_rem,
        RoundMode::Nearest => first_rem_digit >= 5,
    };
    if inc {
        q += 1;
    }
    if neg { -(q as i64) } else { q as i64 }
}

#[inline]
pub fn max_shares_e6_for_request(
    is_buy: bool,
    is_notional: bool,
    requested_value_e6: i64,
    price_e6: i64,
) -> i64 {
    debug_assert!(requested_value_e6 > 0);
    debug_assert!(price_e6 > 0 && price_e6 < SCALE);
    if is_buy {
        debug_assert!(price_e6 <= BUY_SAFETY_CAP_E6);
    } else {
        debug_assert!(price_e6 >= MIN_BID_E6);
    }
    if is_notional {
        floor_div(((requested_value_e6 as i128) * (SCALE as i128) / (price_e6 as i128)) as i64, 1)
    } else {
        requested_value_e6
    }
}
