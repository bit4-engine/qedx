use alloc::vec::Vec;

use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::num::ExactInt;

/// Result of `extended_gcd(a, b)` satisfying `a * x + b * y == g` with `g >= 0`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ExtGcd {
    pub g: ExactInt,
    pub x: ExactInt,
    pub y: ExactInt,
}

/// Solution to a modular congruence `x ≡ remainder (mod modulus)` with `0 <= remainder < modulus`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CongruenceSolution {
    pub remainder: ExactInt,
    pub modulus: ExactInt,
}

/// Parametric family of solutions `x = x0 + step_x * t`, `y = y0 + step_y * t` (`t ∈ Z`)
/// to `a * x + b * y = c`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DiophantineSolution {
    pub x0: ExactInt,
    pub y0: ExactInt,
    pub step_x: ExactInt,
    pub step_y: ExactInt,
}

pub fn extended_gcd(a: &ExactInt, b: &ExactInt, budget: &mut Budget) -> QedxResult<ExtGcd> {
    let mut old_r = a.clone();
    let mut r = b.clone();
    let mut old_s = ExactInt::one();
    let mut s = ExactInt::zero();
    let mut old_t = ExactInt::zero();
    let mut t = ExactInt::one();

    while !r.is_zero() {
        budget.consume(1)?;
        let (q, rem) = old_r.div_rem(&r, budget)?;
        old_r = r;
        r = rem;

        let next_s = old_s.sub(&q.mul(&s, budget)?, budget)?;
        old_s = s;
        s = next_s;

        let next_t = old_t.sub(&q.mul(&t, budget)?, budget)?;
        old_t = t;
        t = next_t;
    }

    if old_r.is_neg() {
        old_r = old_r.neg(budget)?;
        old_s = old_s.neg(budget)?;
        old_t = old_t.neg(budget)?;
    }

    Ok(ExtGcd {
        g: old_r,
        x: old_s,
        y: old_t,
    })
}

pub fn lcm(a: &ExactInt, b: &ExactInt, budget: &mut Budget) -> QedxResult<ExactInt> {
    if a.is_zero() || b.is_zero() {
        budget.consume(1)?;
        return Ok(ExactInt::zero());
    }
    let aa = a.abs(budget)?;
    let ba = b.abs(budget)?;
    let g = aa.gcd(&ba, budget)?;
    let (q, _) = aa.div_rem(&g, budget)?;
    q.mul(&ba, budget)
}

/// Canonical Euclidean residue in `0..|m|`.
pub fn mod_euclid(a: &ExactInt, m: &ExactInt, budget: &mut Budget) -> QedxResult<ExactInt> {
    if m.is_zero() {
        return Err(QedxError::DivisionByZero);
    }
    let m_abs = m.abs(budget)?;
    let (_, mut r) = a.div_rem(&m_abs, budget)?;
    if r.is_neg() {
        r = r.add(&m_abs, budget)?;
    }
    Ok(r)
}

pub fn mod_inv(a: &ExactInt, m: &ExactInt, budget: &mut Budget) -> QedxResult<Option<ExactInt>> {
    if m.is_zero() || m.is_neg() {
        return Err(QedxError::DomainError("modulus must be positive"));
    }
    let eg = extended_gcd(a, m, budget)?;
    if !eg.g.is_one() {
        return Ok(None);
    }
    Ok(Some(mod_euclid(&eg.x, m, budget)?))
}

pub fn mod_pow(
    base: &ExactInt,
    exp: &ExactInt,
    modulus: &ExactInt,
    budget: &mut Budget,
) -> QedxResult<ExactInt> {
    if modulus.is_zero() || modulus.is_neg() {
        return Err(QedxError::DomainError("modulus must be positive"));
    }
    if modulus.is_one() {
        budget.consume(1)?;
        return Ok(ExactInt::zero());
    }

    let (mut cur_base, mut e) = if exp.is_neg() {
        let Some(inv) = mod_inv(base, modulus, budget)? else {
            return Err(QedxError::DomainError(
                "base is not invertible modulo modulus for negative exponent",
            ));
        };
        (inv, exp.neg(budget)?)
    } else {
        (mod_euclid(base, modulus, budget)?, exp.clone())
    };

    if let (Some(bu), Some(eu), Some(mu)) = (
        cur_base.to_i64().and_then(|v| u64::try_from(v).ok()),
        e.to_i64().and_then(|v| u64::try_from(v).ok()),
        modulus.to_i64().and_then(|v| u64::try_from(v).ok()),
    ) {
        budget.consume(1 + (64 - eu.leading_zeros()))?;
        return Ok(ExactInt::from_u64(mod_pow_u64(bu, eu, mu)));
    }

    let two = ExactInt::from_i64(2);
    let mut res = ExactInt::one();
    while !e.is_zero() {
        budget.consume(1)?;
        let (half, rem) = e.div_rem(&two, budget)?;
        if !rem.is_zero() {
            res = mod_euclid(&res.mul(&cur_base, budget)?, modulus, budget)?;
        }
        e = half;
        if !e.is_zero() {
            cur_base = mod_euclid(&cur_base.mul(&cur_base, budget)?, modulus, budget)?;
        }
    }
    Ok(res)
}

pub fn is_prime(n: &ExactInt, budget: &mut Budget) -> QedxResult<bool> {
    if n.is_neg() || n.is_zero() || n.is_one() {
        budget.consume(1)?;
        return Ok(false);
    }
    if let Some(v) = n.to_i64().and_then(|x| u64::try_from(x).ok()) {
        budget.consume(16)?;
        return Ok(is_prime_u64(v));
    }

    // Small prime divisibility filter
    const SMALL: [i64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for p in SMALL {
        let pe = ExactInt::from_i64(p);
        let (_, r) = n.div_rem(&pe, budget)?;
        if r.is_zero() {
            return Ok(false);
        }
    }

    // Deterministic/strong Miller-Rabin over 12 prime bases
    let one = ExactInt::one();
    let two = ExactInt::from_i64(2);
    let n_minus_1 = n.sub(&one, budget)?;
    let mut d = n_minus_1.clone();
    let mut s = 0u32;
    loop {
        let (q, rem) = d.div_rem(&two, budget)?;
        if rem.is_zero() {
            d = q;
            s += 1;
        } else {
            break;
        }
    }

    for &a_i64 in &SMALL {
        let a = ExactInt::from_i64(a_i64);
        let mut x = mod_pow(&a, &d, n, budget)?;
        if x == one || x == n_minus_1 {
            continue;
        }
        let mut witnessed = true;
        for _ in 1..s {
            x = mod_euclid(&x.mul(&x, budget)?, n, budget)?;
            if x == n_minus_1 {
                witnessed = false;
                break;
            }
        }
        if witnessed {
            return Ok(false);
        }
    }
    Ok(true)
}

pub fn prime_factorize(n: &ExactInt, budget: &mut Budget) -> QedxResult<Vec<(ExactInt, u32)>> {
    if n.is_neg() || n.is_zero() {
        return Err(QedxError::DomainError(
            "prime factorization requires positive integer",
        ));
    }
    if n.is_one() {
        budget.consume(1)?;
        return Ok(Vec::new());
    }

    let mut raw_primes: Vec<ExactInt> = Vec::new();
    let mut rem = n.clone();

    // Trial division by 2 and 3
    let two = ExactInt::from_i64(2);
    let three = ExactInt::from_i64(3);
    for small in [&two, &three] {
        loop {
            budget.consume(1)?;
            let (q, r) = rem.div_rem(small, budget)?;
            if r.is_zero() {
                raw_primes.push(small.clone());
                rem = q;
            } else {
                break;
            }
        }
    }

    // Trial division 6k ± 1 up to min(isqrt(rem), 100_000)
    let mut k: i64 = 5;
    let limit_cap = ExactInt::from_i64(100_000);
    while !rem.is_one() {
        let k_int = ExactInt::from_i64(k);
        if k_int > limit_cap {
            break;
        }
        let sq = k_int.mul(&k_int, budget)?;
        if sq > rem {
            break;
        }
        for cand in [k, k + 2] {
            let c_int = ExactInt::from_i64(cand);
            loop {
                budget.consume(1)?;
                let (q, r) = rem.div_rem(&c_int, budget)?;
                if r.is_zero() {
                    raw_primes.push(c_int.clone());
                    rem = q;
                } else {
                    break;
                }
            }
        }
        k += 6;
    }

    if !rem.is_one() {
        factor_recursive(&rem, &mut raw_primes, budget)?;
    }

    raw_primes.sort();
    let mut grouped: Vec<(ExactInt, u32)> = Vec::new();
    for p in raw_primes {
        if let Some(last) = grouped.last_mut()
            && last.0 == p
        {
            last.1 += 1;
        } else {
            grouped.push((p, 1));
        }
    }
    Ok(grouped)
}

fn factor_recursive(
    n: &ExactInt,
    out: &mut Vec<ExactInt>,
    budget: &mut Budget,
) -> QedxResult<()> {
    if n.is_one() {
        return Ok(());
    }
    if is_prime(n, budget)? {
        out.push(n.clone());
        return Ok(());
    }
    let d = pollard_rho(n, budget)?;
    let (q, _) = n.div_rem(&d, budget)?;
    factor_recursive(&d, out, budget)?;
    factor_recursive(&q, out, budget)
}

fn pollard_rho(n: &ExactInt, budget: &mut Budget) -> QedxResult<ExactInt> {
    if let Some(nu) = n.to_i64().and_then(|v| u64::try_from(v).ok()) {
        if nu.is_multiple_of(2) {
            return Ok(ExactInt::from_i64(2));
        }
        for c in 1u64..100 {
            let mut x = 2u64 % nu;
            let mut y = x;
            let mut d = 1u64;
            while d == 1 {
                budget.consume(1)?;
                x = ((u128::from(x) * u128::from(x) + u128::from(c)) % u128::from(nu)) as u64;
                y = ((u128::from(y) * u128::from(y) + u128::from(c)) % u128::from(nu)) as u64;
                y = ((u128::from(y) * u128::from(y) + u128::from(c)) % u128::from(nu)) as u64;
                let diff = x.abs_diff(y);
                d = gcd_u64(diff, nu);
            }
            if d > 1 && d < nu {
                return Ok(ExactInt::from_u64(d));
            }
        }
        return Err(QedxError::FuelExhausted);
    }

    let one = ExactInt::one();
    for c_val in 1i64..64 {
        let c = ExactInt::from_i64(c_val);
        let mut x = ExactInt::from_i64(2);
        let mut y = x.clone();
        let mut d = one.clone();
        while d.is_one() {
            budget.consume(1)?;
            x = mod_euclid(&x.mul(&x, budget)?.add(&c, budget)?, n, budget)?;
            y = mod_euclid(&y.mul(&y, budget)?.add(&c, budget)?, n, budget)?;
            y = mod_euclid(&y.mul(&y, budget)?.add(&c, budget)?, n, budget)?;
            let diff = x.sub(&y, budget)?.abs(budget)?;
            d = diff.gcd(n, budget)?;
        }
        if d > one && &d < n {
            return Ok(d);
        }
    }
    Err(QedxError::FuelExhausted)
}

/// Solve `a * x ≡ b (mod m)`. Returns `None` if `gcd(a, m) ∤ b`.
pub fn solve_linear_congruence(
    a: &ExactInt,
    b: &ExactInt,
    m: &ExactInt,
    budget: &mut Budget,
) -> QedxResult<Option<CongruenceSolution>> {
    if m.is_zero() || m.is_neg() {
        return Err(QedxError::DomainError("modulus must be positive"));
    }
    let eg = extended_gcd(a, m, budget)?;
    let (q, rem) = b.div_rem(&eg.g, budget)?;
    if !rem.is_zero() {
        return Ok(None);
    }
    let (mod_red, _) = m.div_rem(&eg.g, budget)?;
    let prod = eg.x.mul(&q, budget)?;
    let r = mod_euclid(&prod, &mod_red, budget)?;
    Ok(Some(CongruenceSolution {
        remainder: r,
        modulus: mod_red,
    }))
}

/// Generalized Chinese Remainder Theorem for `(a_i, m_i)` systems (handles non-coprime moduli).
pub fn solve_crt(
    congruences: &[(ExactInt, ExactInt)],
    budget: &mut Budget,
) -> QedxResult<Option<CongruenceSolution>> {
    if congruences.is_empty() {
        budget.consume(1)?;
        return Ok(Some(CongruenceSolution {
            remainder: ExactInt::zero(),
            modulus: ExactInt::one(),
        }));
    }

    let (ref a0, ref m0) = congruences[0];
    if m0.is_zero() || m0.is_neg() {
        return Err(QedxError::DomainError("modulus must be positive"));
    }
    let mut cur_r = mod_euclid(a0, m0, budget)?;
    let mut cur_m = m0.clone();

    for (ai, mi) in &congruences[1..] {
        if mi.is_zero() || mi.is_neg() {
            return Err(QedxError::DomainError("modulus must be positive"));
        }
        let rhs = ai.sub(&cur_r, budget)?;
        let Some(k_sol) = solve_linear_congruence(&cur_m, &rhs, mi, budget)? else {
            return Ok(None);
        };
        let next_m = cur_m.mul(&k_sol.modulus, budget)?;
        let shift = cur_m.mul(&k_sol.remainder, budget)?;
        cur_r = mod_euclid(&cur_r.add(&shift, budget)?, &next_m, budget)?;
        cur_m = next_m;
    }

    Ok(Some(CongruenceSolution {
        remainder: cur_r,
        modulus: cur_m,
    }))
}

/// Solve `a * x + b * y = c` over the integers.
pub fn solve_linear_diophantine(
    a: &ExactInt,
    b: &ExactInt,
    c: &ExactInt,
    budget: &mut Budget,
) -> QedxResult<Option<DiophantineSolution>> {
    if a.is_zero() && b.is_zero() {
        budget.consume(1)?;
        return if c.is_zero() {
            Ok(Some(DiophantineSolution {
                x0: ExactInt::zero(),
                y0: ExactInt::zero(),
                step_x: ExactInt::one(),
                step_y: ExactInt::zero(),
            }))
        } else {
            Ok(None)
        };
    }

    let eg = extended_gcd(a, b, budget)?;
    let (k, rem) = c.div_rem(&eg.g, budget)?;
    if !rem.is_zero() {
        return Ok(None);
    }

    let x0 = eg.x.mul(&k, budget)?;
    let y0 = eg.y.mul(&k, budget)?;
    let (step_x, _) = b.div_rem(&eg.g, budget)?;
    let (a_div_g, _) = a.div_rem(&eg.g, budget)?;
    let step_y = a_div_g.neg(budget)?;

    Ok(Some(DiophantineSolution {
        x0,
        y0,
        step_x,
        step_y,
    }))
}

fn mod_pow_u64(mut base: u64, mut exp: u64, m: u64) -> u64 {
    let mut res = 1u64;
    base %= m;
    while exp > 0 {
        if exp & 1 == 1 {
            res = ((u128::from(res) * u128::from(base)) % u128::from(m)) as u64;
        }
        exp >>= 1;
        if exp > 0 {
            base = ((u128::from(base) * u128::from(base)) % u128::from(m)) as u64;
        }
    }
    res
}

fn is_prime_u64(n: u64) -> bool {
    if n < 2 {
        return false;
    }
    const BASES: [u64; 12] = [2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37];
    for &p in &BASES {
        if n == p {
            return true;
        }
        if n.is_multiple_of(p) {
            return false;
        }
    }
    let d = (n - 1) >> (n - 1).trailing_zeros();
    let s = (n - 1).trailing_zeros();
    for &a in &BASES {
        if a >= n {
            continue;
        }
        let mut x = mod_pow_u64(a, d, n);
        if x == 1 || x == n - 1 {
            continue;
        }
        let mut composite = true;
        for _ in 1..s {
            x = ((u128::from(x) * u128::from(x)) % u128::from(n)) as u64;
            if x == n - 1 {
                composite = false;
                break;
            }
        }
        if composite {
            return false;
        }
    }
    true
}

fn gcd_u64(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let r = a % b;
        a = b;
        b = r;
    }
    a
}
