use crate::budget::Budget;
use crate::error::{QedxError, QedxResult};
use crate::num::ExactRat;

/// Exact rational 2D point `(x, y)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Point2Rat {
    pub x: ExactRat,
    pub y: ExactRat,
}

/// Exact rational 3D point `(x, y, z)`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Point3Rat {
    pub x: ExactRat,
    pub y: ExactRat,
    pub z: ExactRat,
}

/// Exact triangle area in R^2 via the shoelace formula:
/// `A = |x1*(y2 - y3) + x2*(y3 - y1) + x3*(y1 - y2)| / 2`.
pub fn triangle_area_2d(
    a: &Point2Rat,
    b: &Point2Rat,
    c: &Point2Rat,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    let dy_bc = b.y.sub(&c.y, budget)?;
    let dy_ca = c.y.sub(&a.y, budget)?;
    let dy_ab = a.y.sub(&b.y, budget)?;
    let t1 = a.x.mul(&dy_bc, budget)?;
    let t2 = b.x.mul(&dy_ca, budget)?;
    let t3 = c.x.mul(&dy_ab, budget)?;
    let sum = t1.add(&t2, budget)?.add(&t3, budget)?;
    let abs_sum = sum.abs(budget)?;
    abs_sum.div(&ExactRat::from_i64(2), budget)
}

/// Squared Euclidean distance from point `p = (x0, y0)` to line `a*x + b*y + c = 0`:
/// `d^2 = (a*x0 + b*y0 + c)^2 / (a^2 + b^2)`.
pub fn point_to_line_dist_sq_2d(
    p: &Point2Rat,
    a: &ExactRat,
    b: &ExactRat,
    c: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    let a2 = a.mul(a, budget)?;
    let b2 = b.mul(b, budget)?;
    let denom = a2.add(&b2, budget)?;
    if denom.is_zero() {
        return Err(QedxError::DomainError("line normal (a, b) cannot be zero"));
    }
    let ax = a.mul(&p.x, budget)?;
    let by = b.mul(&p.y, budget)?;
    let num = ax.add(&by, budget)?.add(c, budget)?;
    let num_sq = num.mul(&num, budget)?;
    num_sq.div(&denom, budget)
}

/// Squared Euclidean distance from point `p = (x0, y0, z0)` to plane `a*x + b*y + c*z + d = 0`:
/// `d^2 = (a*x0 + b*y0 + c*z0 + d)^2 / (a^2 + b^2 + c^2)`.
pub fn point_to_plane_dist_sq_3d(
    p: &Point3Rat,
    a: &ExactRat,
    b: &ExactRat,
    c: &ExactRat,
    d: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    let a2 = a.mul(a, budget)?;
    let b2 = b.mul(b, budget)?;
    let c2 = c.mul(c, budget)?;
    let denom = a2.add(&b2, budget)?.add(&c2, budget)?;
    if denom.is_zero() {
        return Err(QedxError::DomainError("plane normal (a, b, c) cannot be zero"));
    }
    let ax = a.mul(&p.x, budget)?;
    let by = b.mul(&p.y, budget)?;
    let cz = c.mul(&p.z, budget)?;
    let num = ax.add(&by, budget)?.add(&cz, budget)?.add(d, budget)?;
    let num_sq = num.mul(&num, budget)?;
    num_sq.div(&denom, budget)
}

/// Exact intersection point of two 2D lines `a1*x + b1*y = c1` and `a2*x + b2*y = c2`.
/// Returns `Ok(None)` when the lines are parallel or coincident (`det == 0`).
pub fn intersect_lines_2d(
    a1: &ExactRat,
    b1: &ExactRat,
    c1: &ExactRat,
    a2: &ExactRat,
    b2: &ExactRat,
    c2: &ExactRat,
    budget: &mut Budget,
) -> QedxResult<Option<Point2Rat>> {
    let det = a1.mul(b2, budget)?.sub(&a2.mul(b1, budget)?, budget)?;
    if det.is_zero() {
        return Ok(None);
    }
    let x_num = c1.mul(b2, budget)?.sub(&c2.mul(b1, budget)?, budget)?;
    let y_num = a1.mul(c2, budget)?.sub(&a2.mul(c1, budget)?, budget)?;
    Ok(Some(Point2Rat {
        x: x_num.div(&det, budget)?,
        y: y_num.div(&det, budget)?,
    }))
}

/// Exact rational coefficient of `pi` in the volume of standard 3D solids:
/// - `"sphere"`: `(4/3) * r^3`
/// - `"cylinder"`: `r^2 * h`
/// - `"cone"`: `(1/3) * r^2 * h`
pub fn solid_volume_pi_coeff(
    kind: &str,
    r: &ExactRat,
    h: Option<&ExactRat>,
    budget: &mut Budget,
) -> QedxResult<ExactRat> {
    if r.is_neg() || r.is_zero() {
        return Err(QedxError::DomainError("radius r must be > 0"));
    }
    let r2 = r.mul(r, budget)?;
    match kind.trim().to_ascii_lowercase().as_str() {
        "sphere" => {
            let r3 = r2.mul(r, budget)?;
            r3.mul(&ExactRat::from_i64(4), budget)?
                .div(&ExactRat::from_i64(3), budget)
        }
        "cylinder" => {
            let hv = h.ok_or(QedxError::InvalidExpression("cylinder requires height h"))?;
            if hv.is_neg() || hv.is_zero() {
                return Err(QedxError::DomainError("height h must be > 0"));
            }
            r2.mul(hv, budget)
        }
        "cone" => {
            let hv = h.ok_or(QedxError::InvalidExpression("cone requires height h"))?;
            if hv.is_neg() || hv.is_zero() {
                return Err(QedxError::DomainError("height h must be > 0"));
            }
            r2.mul(hv, budget)?.div(&ExactRat::from_i64(3), budget)
        }
        _ => Err(QedxError::InvalidExpression(
            "solid kind must be sphere, cylinder, or cone",
        )),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::string::ToString;

    #[test]
    fn exact_geometry_solvers_and_zero_normal_guards() {
        let mut b = Budget::default_native();
        let a = Point2Rat {
            x: ExactRat::from_i64(0),
            y: ExactRat::from_i64(0),
        };
        let p2 = Point2Rat {
            x: ExactRat::from_i64(4),
            y: ExactRat::from_i64(0),
        };
        let c = Point2Rat {
            x: ExactRat::from_i64(1),
            y: ExactRat::from_i64(3),
        };
        assert_eq!(triangle_area_2d(&a, &p2, &c, &mut b).unwrap(), ExactRat::from_i64(6));

        let d2 = point_to_line_dist_sq_2d(
            &Point2Rat {
                x: ExactRat::from_i64(1),
                y: ExactRat::from_i64(2),
            },
            &ExactRat::from_i64(3),
            &ExactRat::from_i64(4),
            &ExactRat::from_i64(-1),
            &mut b,
        )
        .unwrap();
        assert_eq!(d2.to_string(), "4");
        assert!(point_to_line_dist_sq_2d(&a, &ExactRat::zero(), &ExactRat::zero(), &ExactRat::one(), &mut b).is_err());

        let dp2 = point_to_plane_dist_sq_3d(
            &Point3Rat {
                x: ExactRat::from_i64(1),
                y: ExactRat::from_i64(2),
                z: ExactRat::from_i64(2),
            },
            &ExactRat::from_i64(2),
            &ExactRat::from_i64(1),
            &ExactRat::from_i64(2),
            &ExactRat::from_i64(-2),
            &mut b,
        )
        .unwrap();
        assert_eq!(dp2.to_string(), "4");

        let pt = intersect_lines_2d(
            &ExactRat::from_i64(1),
            &ExactRat::from_i64(1),
            &ExactRat::from_i64(5),
            &ExactRat::from_i64(1),
            &ExactRat::from_i64(-1),
            &ExactRat::from_i64(1),
            &mut b,
        )
        .unwrap()
        .unwrap();
        assert_eq!(pt.x, ExactRat::from_i64(3));
        assert_eq!(pt.y, ExactRat::from_i64(2));
        assert!(
            intersect_lines_2d(
                &ExactRat::from_i64(2),
                &ExactRat::from_i64(4),
                &ExactRat::from_i64(1),
                &ExactRat::from_i64(1),
                &ExactRat::from_i64(2),
                &ExactRat::from_i64(3),
                &mut b,
            )
            .unwrap()
            .is_none()
        );

        let r = ExactRat::from_i64(3);
        let h = ExactRat::from_i64(5);
        assert_eq!(solid_volume_pi_coeff("sphere", &r, None, &mut b).unwrap(), ExactRat::from_i64(36));
        assert_eq!(solid_volume_pi_coeff("cylinder", &r, Some(&h), &mut b).unwrap(), ExactRat::from_i64(45));
        assert_eq!(solid_volume_pi_coeff("cone", &r, Some(&h), &mut b).unwrap(), ExactRat::from_i64(15));
    }
}
