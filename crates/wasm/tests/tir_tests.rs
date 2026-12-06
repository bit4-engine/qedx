use qedx_wasm::{
    TirSession,
    api::{
        chem_eq_json, equiv_detailed_json, equiv_detailed_json_mode, eval_detailed_json,
        factor_json, prove_json, score_prm_json, solve_ode_json, solve_physics_json,
        tir_exec_json,
    },
};

#[test]
fn stateful_tir_session_executes_math_units_chem_phys_and_recovers_errors() {
    let mut sess = TirSession::new();

    // Stateful binding + descending-degree polynomial formatting + solve
    assert_eq!(sess.exec("<c>e1 = 3*x^2 - 7*x + 2</c>"), "<r>3*x^2 - 7*x + 2</r>");
    assert_eq!(sess.exec("<c>solve(e1 = 0, x)</c>"), "<r>x in {1/3, 2}</r>");

    // AST-scoped binding rules: binding `x` must not overwrite bound variable in `solve(..., x)`
    assert_eq!(sess.exec("<c>x = 5</c>"), "<r>5</r>");
    assert_eq!(sess.exec("<c>solve(x^2 - 1 = 0, x)</c>"), "<r>x in {-1, 1}</r>");
    // Nor overwrite unit symbol `m` in `convert(..., m/s)`
    assert_eq!(sess.exec("<c>m = 72</c>"), "<r>72</r>");
    assert_eq!(sess.exec("<c>convert(m, km/h, m/s)</c>"), "<r>20 m/s</r>");
    // Reserved constants/commands cannot be shadowed
    assert!(sess.exec("<c>e = 2</c>").contains("ReservedIdentifier"));
    assert!(sess.exec("<c>pi = 3</c>").contains("ReservedIdentifier"));

    // Unit mismatch recovery
    let err = sess.exec("<c>convert(10, m, s)</c>");
    assert!(err.starts_with("<err code=\"UnitMismatch\">"));

    // Trig & log identity evaluation inside TIR
    assert_eq!(
        sess.exec("<c>sin(pi/6)^2 + cos(pi/6)^2 + ln(e^3)</c>"),
        "<r>4</r>"
    );

    // Redox balancing + unbalanceable error
    assert_eq!(
        sess.exec("<c>balance(MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O)</c>"),
        "<r>MnO4^- + 5 Fe^2+ + 8 H^+ -> Mn^2+ + 5 Fe^3+ + 4 H2O</r>"
    );
    let chem_err = sess.exec("<c>balance(H2O -> H2 + CO2)</c>");
    assert!(chem_err.starts_with("<err code=\"Unbalanceable\">"));

    // Dimensional check + physics + ODE TIR calls
    assert_eq!(sess.exec("<c>dimcheck(F = m*a, F=force;m=mass;a=accel)</c>"), "<r>valid</r>");
    let dim_err = sess.exec("<c>dimcheck(F = m*v, F=force;m=mass;v=velocity)</c>");
    assert!(dim_err.starts_with("<err code=\"UnitMismatch\">"));
    assert_eq!(
        sess.exec("<c>phys(v, m=2 kg; F=10 N; dx=10 m; v0=0 m/s)</c>"),
        "<r>v = 10 m/s</r>"
    );
    assert!(sess.exec("<c>ode(rlc, 2, 1, 1)</c>").contains("CriticallyDamped"));

    // Equivalence check: `x` is currently bound to `5`, so `sqrt(x^2) == x` is true at x=5,
    // whereas an unbound variable `u` fails sign-aware probing!
    assert_eq!(sess.exec("<c>equiv(sqrt(x^2), x)</c>"), "<r>true</r>");
    assert_eq!(sess.exec("<c>equiv(sqrt(u^2), u)</c>"), "<r>false</r>");
    assert_eq!(sess.exec("<c>equiv((u+1)*(u-1), u^2 - 1)</c>"), "<r>true</r>");

    // Calculus TIR calls (v0.3)
    assert_eq!(sess.exec("<c>integrate(2*x*exp(x^2), x)</c>"), "<r>exp(x^2)</r>");
    assert_eq!(sess.exec("<c>limit((1 - cos(x))/x^2, x, 0)</c>"), "<r>1/2</r>");
    assert_eq!(sess.exec("<c>taylor(exp(x), x, 0, 2)</c>"), "<r>1/2*x^2 + x + 1</r>");
    assert!(sess.exec("<c>factor(x^2 - 1, x)</c>").starts_with("<r>"));
}

#[test]
fn wasm_workbench_json_endpoints_produce_expected_payloads() {
    let ev = eval_detailed_json("1/2 + 1/3 + 0", "pedagogic");
    assert!(ev.contains("\"ok\":true"));
    assert!(ev.contains("\"verified\":true"));
    assert!(ev.contains("\"final_plain\":\"5/6\""));

    // Transcendental identity StepGraph simplifies to 4 and verifies cleanly
    let trig_ev = eval_detailed_json("sin(pi/6)^2 + cos(pi/6)^2 + ln(e^3)", "pedagogic");
    assert!(trig_ev.contains("\"ok\":true"));
    assert!(trig_ev.contains("\"verified\":true"));
    assert!(trig_ev.contains("\"final_plain\":\"4\""));

    let eq_bad = equiv_detailed_json("sqrt(x^2)", "x");
    assert!(eq_bad.contains("\"equivalent\":false"));

    let eq_euler = equiv_detailed_json("exp(i*pi)", "-1");
    assert!(eq_euler.contains("\"equivalent\":true"));

    let eq_pole_strict = equiv_detailed_json_mode("(x^2 - 1)/(x - 1)", "x + 1", true);
    assert!(eq_pole_strict.contains("\"equivalent\":false"));
    let eq_pole_generic = equiv_detailed_json_mode("(x^2 - 1)/(x - 1)", "x + 1", false);
    assert!(eq_pole_generic.contains("\"equivalent\":true"));

    let prm = score_prm_json("(x + 1)^2 || x^2 + 2*x + 1 || x^2 + 2*x + 2");
    assert!(prm.contains("\"first_error_step\":1"));
    assert!(prm.contains("AlgebraicMismatch"));

    let prop_ok = prove_json("prop", "P -> Q, Q -> R |- P -> R");
    assert!(prop_ok.contains("\"valid\":true"));
    let sos_ok = prove_json("sos", "x^4 - 2*x^2 + 2");
    assert!(sos_ok.contains("\"valid\":true"));
    let sos_bad = prove_json("sos", "x^2 - 2*x");
    assert!(sos_bad.contains("\"valid\":false"));
    let ind_ok = prove_json("induction", "2*k - 1 || n^2");
    assert!(ind_ok.contains("\"valid\":true"));

    let fac = factor_json("x^4 - 1", "x");
    assert!(fac.contains("\"ok\":true"));

    let phys = solve_physics_json("v", "m=2 kg; F=10 N; dx=10 m; v0=0 m/s");
    assert!(phys.contains("\"ok\":true"));
    assert!(phys.contains("10"));

    let ode = solve_ode_json("rlc", "2, 1, 1");
    assert!(ode.contains("\"ok\":true"));
    assert!(ode.contains("CriticallyDamped"));

    let gibbs = chem_eq_json("gibbs", "-92.2, -198.7, 298");
    assert!(gibbs.contains("\"ok\":true"));
    assert!(gibbs.contains("Spontaneous"));

    let mut sess = TirSession::new();
    let j1 = tir_exec_json(&mut sess, "a = 1/2 + 1/3");
    assert!(j1.contains("\"ok\":true"));
    assert!(j1.contains("[\"a\",\"5/6\"]"));
}
