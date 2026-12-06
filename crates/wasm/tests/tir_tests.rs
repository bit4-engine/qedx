use qedx_wasm::{
    TirSession,
    api::{
        equiv_detailed_json, eval_detailed_json, factor_json, prove_json, score_prm_json,
        tir_exec_json,
    },
};

#[test]
fn stateful_tir_session_executes_math_units_chem_phys_and_recovers_errors() {
    let mut sess = TirSession::new();

    // Stateful binding + solve
    assert_eq!(sess.exec("<c>e1 = 3*x^2 - 7*x + 2</c>"), "<r>-7*x + 3*x^2 + 2</r>");
    assert_eq!(sess.exec("<c>solve(e1 = 0, x)</c>"), "<r>x in {1/3, 2}</r>");

    // Unit conversion + clean UnitMismatch recovery
    assert_eq!(sess.exec("<c>convert(72, km/h, m/s)</c>"), "<r>20 m/s</r>");
    let err = sess.exec("<c>convert(10, m, s)</c>");
    assert!(err.starts_with("<err code=\"UnitMismatch\">"));

    // Redox balancing + unbalanceable error
    assert_eq!(
        sess.exec("<c>balance(MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O)</c>"),
        "<r>MnO4^- + 5 Fe^2+ + 8 H^+ -> Mn^2+ + 5 Fe^3+ + 4 H2O</r>"
    );
    let chem_err = sess.exec("<c>balance(H2O -> H2 + CO2)</c>");
    assert!(chem_err.starts_with("<err code=\"Unbalanceable\">"));

    // Dimensional check
    assert_eq!(sess.exec("<c>dimcheck(F = m*a, F=force;m=mass;a=accel)</c>"), "<r>valid</r>");
    let dim_err = sess.exec("<c>dimcheck(F = m*v, F=force;m=mass;v=velocity)</c>");
    assert!(dim_err.starts_with("<err code=\"UnitMismatch\">"));

    // Equivalence check
    assert_eq!(sess.exec("<c>equiv(sqrt(x^2), x)</c>"), "<r>false</r>");
    assert_eq!(sess.exec("<c>equiv((x+1)*(x-1), x^2 - 1)</c>"), "<r>true</r>");

    // Calculus TIR calls (v0.3)
    assert_eq!(sess.exec("<c>integrate(2*x*exp(x^2), x)</c>"), "<r>exp(x^2)</r>");
    assert_eq!(sess.exec("<c>limit((1 - cos(x))/x^2, x, 0)</c>"), "<r>1/2</r>");
    assert_eq!(sess.exec("<c>taylor(exp(x), x, 0, 2)</c>"), "<r>x + 1/2*x^2 + 1</r>");
    assert!(sess.exec("<c>factor(x^2 - 1, x)</c>").starts_with("<r>"));
}

#[test]
fn wasm_workbench_json_endpoints_produce_expected_payloads() {
    let ev = eval_detailed_json("1/2 + 1/3 + 0", "pedagogic");
    assert!(ev.contains("\"ok\":true"));
    assert!(ev.contains("\"verified\":true"));
    assert!(ev.contains("\"final_plain\":\"5/6\""));

    let eq_bad = equiv_detailed_json("sqrt(x^2)", "x");
    assert!(eq_bad.contains("\"equivalent\":false"));

    let eq_good = equiv_detailed_json("(x+1)*(x-1)", "x^2 - 1");
    assert!(eq_good.contains("\"equivalent\":true"));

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

    let mut sess = TirSession::new();
    let j1 = tir_exec_json(&mut sess, "a = 1/2 + 1/3");
    assert!(j1.contains("\"ok\":true"));
    assert!(j1.contains("[\"a\",\"5/6\"]"));
}
