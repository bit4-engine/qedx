use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::num::{ExactInt, ExactRat};

pub fn factorial(n: u32, budget: &mut Budget) -> QedxResult<ExactInt> {
    let mut acc = ExactInt::one();
    for i in 2..=n {
        budget.consume(1)?;
        acc = acc.mul(&ExactInt::from_u64(u64::from(i)), budget)?;
    }
    Ok(acc)
}

pub fn permutations(n: u32, k: u32, budget: &mut Budget) -> QedxResult<ExactInt> {
    if k > n {
        budget.consume(1)?;
        return Ok(ExactInt::zero());
    }
    let mut acc = ExactInt::one();
    for i in (n - k + 1)..=n {
        budget.consume(1)?;
        acc = acc.mul(&ExactInt::from_u64(u64::from(i)), budget)?;
    }
    Ok(acc)
}

pub fn combinations(n: u32, k: u32, budget: &mut Budget) -> QedxResult<ExactInt> {
    if k > n {
        budget.consume(1)?;
        return Ok(ExactInt::zero());
    }
    let k = k.min(n - k);
    let mut acc = ExactInt::one();
    for i in 1..=k {
        budget.consume(1)?;
        let num_factor = ExactInt::from_u64(u64::from(n - k + i));
        let den_factor = ExactInt::from_u64(u64::from(i));
        acc = acc.mul(&num_factor, budget)?;
        let (q, r) = acc.div_rem(&den_factor, budget)?;
        debug_assert!(r.is_zero());
        acc = q;
    }
    Ok(acc)
}

pub fn multinomial(ks: &[u32], budget: &mut Budget) -> QedxResult<ExactInt> {
    let mut total: u32 = 0;
    for &k in ks {
        total = total
            .checked_add(k)
            .ok_or(QedxError::DomainError("multinomial sum overflow"))?;
    }
    let mut num = factorial(total, budget)?;
    for &k in ks {
        let dk = factorial(k, budget)?;
        let (q, r) = num.div_rem(&dk, budget)?;
        debug_assert!(r.is_zero());
        num = q;
    }
    Ok(num)
}

pub fn catalan(n: u32, budget: &mut Budget) -> QedxResult<ExactInt> {
    let two_n = n
        .checked_mul(2)
        .ok_or(QedxError::DomainError("Catalan index overflow"))?;
    let c = combinations(two_n, n, budget)?;
    let (q, r) = c.div_rem(&ExactInt::from_u64(u64::from(n) + 1), budget)?;
    debug_assert!(r.is_zero());
    Ok(q)
}

pub fn binomial_prob(
    n: u32,
    k: u32,
    p: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    if p.is_neg() || *p > ExactRat::one() {
        return Err(QedxError::DomainError("probability must satisfy 0 <= p <= 1"));
    }
    if k > n {
        budget.consume(1)?;
        return Ok(ExactRat::zero());
    }
    let ways = ExactRat::from_int(combinations(n, k, budget)?);
    let q = ExactRat::one().sub(p, budget)?;
    let p_k = rat_pow_u32(p, k, budget)?;
    let q_nk = rat_pow_u32(&q, n - k, budget)?;
    ways.mul(&p_k, budget)?.mul(&q_nk, budget)
}

pub fn hypergeometric_prob(
    pop: u32,
    succ: u32,
    draws: u32,
    k: u32,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    if succ > pop || draws > pop {
        return Err(QedxError::DomainError("invalid hypergeometric population parameters"));
    }
    if k > succ || k > draws || draws - k > pop - succ {
        budget.consume(1)?;
        return Ok(ExactRat::zero());
    }
    let num1 = combinations(succ, k, budget)?;
    let num2 = combinations(pop - succ, draws - k, budget)?;
    let den = combinations(pop, draws, budget)?;
    ExactRat::new(num1.mul(&num2, budget)?, den, budget)
}

fn rat_pow_u32(r: &ExactRat, exp: u32, budget: &mut Budget) -> QedxResult<ExactRat> {
    let e_i32 = i32::try_from(exp).map_err(|_| QedxError::BitLimitExceeded)?;
    r.pow_i32(e_i32, budget)
}
