use qedx_core::{Budget, ExactRat, ExprArena, diff, diff_n};
use qedx_phys::{RlcDamping, classify_rlc, solve_harmonic_oscillator, solve_rc_charging};
use qedx_verify::is_equiv_expr;

#[test]
fn rc_circuit_and_harmonic_oscillator_satisfy_symbolic_odes() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let t = arena.intern_sym("t");

    // RC charging: R=2 Ohm, C=1/2 F -> tau = 1 s, V(t) = 10*(1 - exp(-t))
    let r = ExactRat::from_i32(2);
    let c = ExactRat::Small(1, 2);
    let v0 = ExactRat::from_i32(10);
    let rc = solve_rc_charging(&mut arena, &r, &c, &v0, t, &mut budget).unwrap();
    assert_eq!(rc.tau_s, ExactRat::one());

    // Verify ODE: R*C*V'(t) + V(t) == V0
    let dv = diff(&mut arena, rc.voltage_expr, t, &mut budget).unwrap();
    let tau_e = arena.rat(rc.tau_s.clone(), &mut budget).unwrap();
    let tau_dv = arena.mul(vec![tau_e, dv], &mut budget).unwrap();
    let lhs_rc = arena.add(vec![tau_dv, rc.voltage_expr], &mut budget).unwrap();
    let v0_e = arena.rat(v0, &mut budget).unwrap();
    assert!(is_equiv_expr(&mut arena, lhs_rc, v0_e, &mut budget).equivalent);

    // Simple Harmonic Oscillator: m=2 kg, k=8 N/m -> omega = 2 rad/s, T = pi s
    let m = ExactRat::from_i32(2);
    let k = ExactRat::from_i32(8);
    let x0 = ExactRat::from_i32(3);
    let vel0 = ExactRat::from_i32(4);
    let sho = solve_harmonic_oscillator(&mut arena, &m, &k, &x0, &vel0, t, &mut budget).unwrap();
    assert_eq!(sho.omega_sq, ExactRat::from_i32(4));

    // Verify ODE: m * x''(t) + k * x(t) == 0
    let x_dd = diff_n(&mut arena, sho.position_expr, t, 2, &mut budget).unwrap();
    let m_e = arena.rat(m, &mut budget).unwrap();
    let k_e = arena.rat(k, &mut budget).unwrap();
    let t1 = arena.mul(vec![m_e, x_dd], &mut budget).unwrap();
    let t2 = arena.mul(vec![k_e, sho.position_expr], &mut budget).unwrap();
    let ode_lhs = arena.add(vec![t1, t2], &mut budget).unwrap();
    let zero = arena.int(0, &mut budget).unwrap();
    assert!(is_equiv_expr(&mut arena, ode_lhs, zero, &mut budget).equivalent);

    // RLC damping regimes: R^2 - 4*L/C
    // R=4, L=1, C=1/4 -> Delta = 16 - 16 = 0 -> CriticallyDamped
    assert_eq!(
        classify_rlc(
            &ExactRat::from_i32(4),
            &ExactRat::one(),
            &ExactRat::Small(1, 4),
            &mut budget
        )
        .unwrap()
        .damping,
        RlcDamping::CriticallyDamped
    );
    assert_eq!(
        classify_rlc(
            &ExactRat::from_i32(2),
            &ExactRat::one(),
            &ExactRat::Small(1, 4),
            &mut budget
        )
        .unwrap()
        .damping,
        RlcDamping::Underdamped
    );
    assert_eq!(
        classify_rlc(
            &ExactRat::from_i32(6),
            &ExactRat::one(),
            &ExactRat::Small(1, 4),
            &mut budget
        )
        .unwrap()
        .damping,
        RlcDamping::Overdamped
    );
}
