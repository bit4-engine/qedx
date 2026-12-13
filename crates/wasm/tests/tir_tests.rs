use qedx_core::Budget;
use qedx_verify::score_math_steps;
use qedx_wasm::{
    TirSession,
    api::{
        chem_eq_json, equiv_detailed_json, equiv_detailed_json_mode, eval_detailed_json,
        expand_json, factor_json, numeric_json, partial_fractions_json, plot_implicit_json,
        plot_sample_json, plot_surface_3d_json, prove_json, score_prm_json, solve_complex_json,
        solve_ode_json, solve_physics_json, tir_exec_json,
    },
    matrix_api::matrix_op_json,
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

#[test]
fn v05_wasm_tir_and_json_endpoints() {
    let mut sess = TirSession::new();
    assert_eq!(sess.exec("<c>expand((x + 1)^2)</c>"), "<r>x^2 + 2*x + 1</r>");
    assert!(sess.exec("<c>solve_complex(x^2 + 1 = 0, x)</c>").contains('i'));
    assert!(sess.exec("<c>det([[1, 2], [3, 4]])</c>") == "<r>-2</r>");
    assert_eq!(sess.exec("<c>rref([[1, 2], [2, 4]])</c>"), "<r>[[1, 2], [0, 0]]</r>");
    assert_eq!(sess.exec("<c>is_prime(101)</c>"), "<r>true</r>");
    assert_eq!(sess.exec("<c>factor_int(360)</c>"), "<r>2^3 * 3^2 * 5</r>");
    assert_eq!(sess.exec("<c>gcd(48, 18)</c>"), "<r>6</r>");
    assert_eq!(sess.exec("<c>crt(2, 3, 3, 5, 2, 7)</c>"), "<r>23 mod 105</r>");
    assert!(sess.exec("<c>partial_fractions(1, x^2 - 1, x)</c>").starts_with("<r>"));

    // Expanded JSON endpoints
    let exp = expand_json("(x - 2)*(x + 3)");
    assert!(exp.contains("\"ok\":true") && exp.contains("x^2 + x - 6"));

    let pf = partial_fractions_json("1", "x^2 - 1", "x");
    assert!(pf.contains("\"ok\":true") && pf.contains("\"terms\""));

    let cx = solve_complex_json("x^2 + 2*x + 5 = 0", "x");
    assert!(
        cx.contains("\"ok\":true")
            && cx.contains("roots")
            && (cx.contains("-1 + 2*i") || cx.contains("2*i - 1")),
        "unexpected cx payload: {cx}"
    );

    // Matrix JSON ops
    let det_j = matrix_op_json("det", "[[2, 1], [1, 3]]", "");
    assert!(det_j.contains("\"plain\":\"5\""));
    let inv_j = matrix_op_json("inv", "[[1, 2], [3, 4]]", "");
    assert!(inv_j.contains("\"invertible\":true"));
    let eig_j = matrix_op_json("eig", "[[2, 1], [1, 2]]", "");
    assert!(eig_j.contains("\"ok\":true") && eig_j.contains("eigenvalues_plain"));
    let lin_j = matrix_op_json("linsolve", "[[1, 2], [3, 4]]", "[5, 11]");
    assert!(lin_j.contains("\"status\":\"unique\"") && lin_j.contains("[1, 2]"));
    let mul_j = matrix_op_json("matmul", "[[1, 2], [3, 4]]", "[[2, 0], [1, 2]]");
    assert!(mul_j.contains("[[4, 4], [10, 8]]"));

    // Numeric & Plot JSON endpoints
    let ni = numeric_json("nintegrate", "x^2; x; 0; 3");
    assert!(ni.contains("\"ok\":true") && ni.contains("\"value\":9"));
    let nr = numeric_json("nroots", "x^2 - 4; x; -3; 3");
    assert!(nr.contains("\"ok\":true") && nr.contains("-2") && nr.contains("2"));
    let pl = plot_sample_json("a*sin(x)", "a=2", -3.2, 3.2, 120);
    assert!(pl.contains("\"ok\":true"));
    assert!(pl.contains("\"free_params\":[\"a\"]"));
    assert!(pl.contains("\"segments\""));

    // PRM bridgeability no longer constant 1.0 on divergent steps
    let mut budget = Budget::default_native();
    let prm = score_math_steps(&["(x + 1)^2", "x^2 + 2*x + 1", "x^3 + 9*x^2 + 7*x + 12"], &mut budget);
    assert!(prm.step_scores[1].bridgeability < 1.0, "expected real bridgeability < 1.0, got {}", prm.step_scores[1].bridgeability);

    // Compact verbosity hides cosmetic no-op transitions and formats fractions as 2/x
    let ev = eval_detailed_json("1/x + 1/x", "compact");
    assert!(ev.contains("\"final_plain\":\"2/x\""));
    assert!(ev.contains("\"final_latex\":\"\\\\frac{2}{x}\""));

    // v0.6 Track A + Track C TIR commands
    assert_eq!(sess.exec("<c>grad(x^2*y + y^3, x, y)</c>"), "<r>[2*x*y, x^2 + 3*y^2]</r>");
    assert_eq!(sess.exec("<c>sys2(x + y = 7, x*y = 12, x, y)</c>"), "<r>(3, 4), (4, 3)</r>");
    let ode2_r = sess.exec("<c>ode2(1, -3, 2, 3, 1, 4)</c>");
    assert!(ode2_r.starts_with("<r>") && ode2_r.contains("exp("), "got {ode2_r}");
    assert_eq!(sess.exec("<c>solve(x^4 - 5*x^2 + 4 = 0, x)</c>"), "<r>x in {-2, -1, 1, 2}</r>");

    assert_eq!(sess.exec("<c>cross(1, 0, 0, 0, 1, 0)</c>"), "<r>[0, 0, 1]</r>");
    let rel_r = sess.exec("<c>relativity(1, 0.6)</c>");
    assert!(rel_r.starts_with("<r>[1.25,") && rel_r.ends_with("]</r>"), "got {rel_r}");
    let bohr_r = sess.exec("<c>bohr(3, 2)</c>");
    assert!(bohr_r.starts_with("<r>[") && bohr_r.contains(",656."), "got {bohr_r}");
    let smi_r = sess.exec("<c>smiles(CC(=O)Oc1ccccc1C(=O)O)</c>");
    assert!(smi_r.starts_with("<r>[C9H8O4,") && smi_r.ends_with(",6]</r>"), "got {smi_r}");
    let far_r = sess.exec("<c>faraday(2, 964.8533, 2, 63.546)</c>");
    assert_eq!(far_r, "<r>[0.63546,0.01]</r>");

    // v0.6 Track B endpoints & TIR
    let lu_r = sess.exec("<c>lu([[2, 1], [4, 3]])</c>");
    assert!(lu_r.starts_with("<r>[[") && lu_r.ends_with(",2]</r>"), "got {lu_r}");
    let qr_r = sess.exec("<c>qr([[1, 1], [1, -1]])</c>");
    assert!(qr_r.starts_with("<r>[[[") && qr_r.ends_with("]]]</r>"), "got {qr_r}");
    assert_eq!(sess.exec("<c>fft(1, 0, -1, 0)</c>"), "<r>[0,2,0,2]</r>");

    let eig3 = matrix_op_json("eig", "[[1, 1, 0], [0, 2, 1], [0, 0, 3]]", "");
    assert!(eig3.contains("\"eigenvectors\":[") && eig3.contains("\"numeric_eigenvalues\":["));
    let lu_j = matrix_op_json("lu", "[[2, 1], [4, 3]]", "");
    assert!(lu_j.contains("\"op\":\"lu\"") && lu_j.contains("\"det_approx\":2"));
    let qr_j = matrix_op_json("qr", "[[1, 1], [1, -1]]", "");
    assert!(qr_j.contains("\"op\":\"qr\"") && qr_j.contains("\"q_plain\""));
    let fft_j = numeric_json("fft", "1, 0, -1, 0");
    assert!(fft_j.contains("\"kind\":\"fft\"") && fft_j.contains("\"n\":4"));
    let imp_j = plot_implicit_json("x^2 + y^2 = 4", "", -3.0, 3.0, -3.0, 3.0, 48);
    assert!(imp_j.contains("\"ok\":true") && imp_j.contains("\"segments\":[["));
    let s3d_j = plot_surface_3d_json("a*(x^2 - y^2)", "a=1", -2.0, 2.0, -2.0, 2.0, 16);
    assert!(s3d_j.contains("\"ok\":true") && s3d_j.contains("\"free_params\":[\"a\"]") && s3d_j.contains("\"nx\":17"));

    // Clean StepGraph regression checks: no noisy 1*1/10 or 6^-1 steps, multi-group split
    let sg1 = eval_detailed_json("(2*x + 3*x) + 0 + 1/10 + 2/10", "standard");
    assert!(sg1.contains("\"verified\":true") && sg1.contains("\"final_plain\":\"5*x + 3/10\""), "sg1: {sg1}");
    assert!(!sg1.contains("1*1/10") && !sg1.contains("2*1/10") && !sg1.contains("evaluate rational power"), "noisy step leaked into sg1: {sg1}");
    assert!(
        sg1.contains("\"CombineLikeTerms\"")
            && sg1.contains("\"DivRewrite\"")
            && sg1.contains("\"AddIdentity\"")
            && sg1.contains("\"ConstantFold\""),
        "expected clean step rules in sg1: {sg1}"
    );

    let sg2 = eval_detailed_json("sin(pi/6)^2 + cos(pi/6)^2 + ln(e^3)", "standard");
    assert!(sg2.contains("\"verified\":true") && sg2.contains("\"final_plain\":\"4\""), "sg2: {sg2}");
    assert!(
        sg2.contains("\"TrigIdentity\"")
            && sg2.contains("\"LogExpIdentity\"")
            && sg2.contains("\"ConstantFold\""),
        "expected step-by-step trig + log + fold in sg2: {sg2}"
    );

    let sg3 = eval_detailed_json("2*x + 3*y + 4*x + 5*y", "standard");
    assert!(sg3.contains("\"verified\":true") && sg3.contains("\"final_plain\":\"6*x + 8*y\""), "sg3: {sg3}");
    assert_eq!(sg3.matches("\"CombineLikeTerms\"").count(), 2, "expected 2 distinct CombineLikeTerms steps: {sg3}");

    // Round-2 stress audit invariants: no 1/x->x^-1 identity spam, no --x, no 3*-1/6, no *1/(4*x)
    let sg_recip = eval_detailed_json("1/x + 1/x", "standard");
    assert!(sg_recip.contains("\"verified\":true") && sg_recip.contains("\"final_plain\":\"2/x\""));
    assert!(!sg_recip.contains("\"MulIdentity\""), "unexpected MulIdentity in 1/x + 1/x: {sg_recip}");

    let sg_neg = eval_detailed_json("-(2*x - 3*x)", "standard");
    assert!(sg_neg.contains("\"verified\":true") && sg_neg.contains("\"final_plain\":\"x\""));
    assert!(!sg_neg.contains("--x") && !sg_neg.contains("--1*x"), "double-minus leaked: {sg_neg}");

    let sg_nested = eval_detailed_json("1/(1/2) + 3/(-6)", "standard");
    assert!(sg_nested.contains("\"verified\":true") && sg_nested.contains("\"final_plain\":\"3/2\""));
    assert!(!sg_nested.contains("3*-1/6") && !sg_nested.contains("(-6)^-1") && !sg_nested.contains("\"1*2\""), "noisy nested frac: {sg_nested}");

    let sg_pow = eval_detailed_json("(2*x)^3 / (4*x)", "standard");
    assert!(sg_pow.contains("\"verified\":true") && sg_pow.contains("\"final_plain\":\"2*x^2\""));
    assert!(!sg_pow.contains("*1/(4*x)"), "redundant reciprocal distribute leaked: {sg_pow}");

    // v0.7 Phase 1 TIR endpoints: factorial, comb, perm, catalan, mod, sum, prod & postfix/pipe syntax
    assert_eq!(sess.exec("<c>factorial(10)</c>"), "<r>3628800</r>");
    assert_eq!(sess.exec("<c>comb(10, 3)</c>"), "<r>120</r>");
    assert_eq!(sess.exec("<c>perm(5, 3)</c>"), "<r>60</r>");
    assert_eq!(sess.exec("<c>catalan(4)</c>"), "<r>14</r>");
    assert_eq!(sess.exec("<c>mod(-3, 5)</c>"), "<r>2</r>");
    assert_eq!(sess.exec("<c>sum(k^2, k, 1, 10)</c>"), "<r>385</r>");
    assert_eq!(sess.exec("<c>prod(k, k, 1, 5)</c>"), "<r>120</r>");
    assert_eq!(sess.exec("<c>sum(k*x, k, 1, 5)</c>"), "<r>15*x</r>");
    assert_eq!(sess.exec("<c>n_hi = 5</c>"), "<r>5</r>");
    assert_eq!(sess.exec("<c>sum(k, k, 1, n_hi)</c>"), "<r>15</r>");

    let ev_p1 = eval_detailed_json("5! + log10(1000) + i^2 + |2 - 5|", "standard");
    assert!(
        ev_p1.contains("\"verified\":true") && ev_p1.contains("\"final_plain\":\"125\""),
        "ev_p1: {ev_p1}"
    );

    // v0.7 Phase 2 TIR checks
    let gcd_r = sess.exec("<c>(x^2 - 1)/(x - 1)</c>");
    assert!(gcd_r == "<r>x + 1</r>" || gcd_r == "<r>1 + x</r>", "gcd_r: {gcd_r}");
    let rad_r = sess.exec("<c>1/(sqrt(3) + 1)</c>");
    assert!(!rad_r.contains("/(sqrt("), "rad_r: {rad_r}");
    assert_eq!(sess.exec("<c>limit(1/x, x, 0+)</c>"), "<r>+inf</r>");
    assert_eq!(sess.exec("<c>limit(1/x, x, 0)</c>"), "<r>DNE</r>");
    assert_eq!(sess.exec("<c>limit((1 + 1/x)^x, x, inf)</c>"), "<r>e</r>");
    assert_eq!(sess.exec("<c>solve(sqrt(x + 3) + sqrt(x) = 3, x)</c>"), "<r>x in {1}</r>");
    let int_r = sess.exec("<c>integrate(atan(x), x)</c>");
    assert!(int_r.starts_with("<r>") && int_r.contains("atan(x)"), "int_r: {int_r}");

    // v0.7 Phase 3 TIR & JSON endpoints: SVD, LSTSQ, stats, linreg, erf/normal_cdf, hessian, critical2d
    let svd_tir = sess.exec("<c>svd([[3, 0], [0, 4]])</c>");
    assert!(svd_tir.starts_with("<r>[[4,3],"), "svd_tir: {svd_tir}");
    let ls_tir = sess.exec("<c>lstsq([[1, 1], [1, 2], [1, 3]], [2, 3, 4])</c>");
    assert_eq!(ls_tir, "<r>[[1,1],0,2]</r>");
    let stats_tir = sess.exec("<c>stats(2, 4, 4, 4, 5, 5, 7, 9)</c>");
    assert!(stats_tir.starts_with("<r>[5,4.5,"), "stats_tir: {stats_tir}");
    let linreg_tir = sess.exec("<c>linreg([1, 2, 3, 4], [3, 5, 7, 9])</c>");
    assert_eq!(linreg_tir, "<r>[2,1,1,1]</r>");
    assert_eq!(sess.exec("<c>erf(0)</c>"), "<r>0.000000</r>");
    assert_eq!(sess.exec("<c>normal_cdf(0)</c>"), "<r>0.500000</r>");
    let hess_tir = sess.exec("<c>hessian(x^2 + 3*x*y + y^2, x, y)</c>");
    assert!(hess_tir.contains("[2, 3]") && hess_tir.contains("[3, 2]"), "hess_tir: {hess_tir}");
    let crit_tir = sess.exec("<c>critical2d(x^3 - 3*x + y^2, x, y)</c>");
    assert!(crit_tir.contains("(1, 0): local_min") && crit_tir.contains("(-1, 0): saddle"), "crit_tir: {crit_tir}");

    let svd_j = matrix_op_json("svd", "[[3, 0], [0, 4]]", "");
    assert!(svd_j.contains("\"op\":\"svd\"") && svd_j.contains("\"u_plain\"") && svd_j.contains("\"vt_plain\""));
    let lstsq_j = matrix_op_json("lstsq", "[[1, 1], [1, 2], [1, 3]]", "[2, 3, 4]");
    assert!(lstsq_j.contains("\"op\":\"lstsq\"") && lstsq_j.contains("\"rank\":2"));
    let stats_j = numeric_json("stats", "2, 4, 4, 4, 5, 5, 7, 9");
    assert!(stats_j.contains("\"kind\":\"stats\"") && stats_j.contains("\"mean\":5"));
    let linreg_j = numeric_json("linreg", "1, 2, 3, 4; 3, 5, 7, 9");
    assert!(linreg_j.contains("\"kind\":\"linreg\"") && linreg_j.contains("\"slope\":2"));

    let param_j = qedx_wasm::api::plot_parametric_json(
        "a*cos(t)",
        "a*sin(t)",
        "a=2",
        0.0,
        std::f64::consts::TAU,
        64,
    );
    assert!(
        param_j.contains("\"ok\":true") && param_j.contains("\"free_params\":[\"a\"]"),
        "param_j: {param_j}"
    );

    // BUG Q5: compound combinatorics expressions inside TIR
    assert_eq!(sess.exec("<c>comb(18, 2) * comb(24, 2)</c>"), "<r>42228</r>");
    assert_eq!(sess.exec("<c>perm(13, 5) * perm(10, 3)</c>"), "<r>111196800</r>");
    assert_eq!(sess.exec("<c>3*catalan(4) + 2*catalan(3)</c>"), "<r>52</r>");
    assert_eq!(sess.exec("<c>factorial(5) + comb(6, 2)</c>"), "<r>135</r>");

    // BUG Q9: add(qty1, qty2) executes unit addition and dimensional mismatch cleanly
    assert_eq!(sess.exec("<c>add(500 m, 1 km)</c>"), "<r>1500 m</r>");
    let add_err = sess.exec("<c>add(108 km/h, 19 s)</c>");
    assert!(add_err.starts_with("<err code=\"UnitMismatch\">cannot combine "), "add_err={add_err}");

    // v0.7.1 single-call physics/chemistry TIR commands
    assert_eq!(
        sess.exec("<c>balance_chem(Al + HCl -> AlCl3 + H2)</c>"),
        "<r>2 Al + 6 HCl -> 2 AlCl3 + 3 H2</r>"
    );
    assert_eq!(
        sess.exec("<c>lorentz(2, 1, 0, 0, 0, 3, 0, 0, 0, 4)</c>"),
        "<r>[26, 0, 0] N</r>"
    );
    assert_eq!(sess.exec("<c>rotation(2, 4, 0, 3, ke)</c>"), "<r>36 J</r>");
    assert_eq!(sess.exec("<c>rotation(2, 4, 0, 3, theta)</c>"), "<r>9 rad</r>");
    assert_eq!(sess.exec("<c>resistors(6, 3, 8)</c>"), "<r>10 Ohm</r>");
    let pe_hit = sess.exec("<c>photoelectric(400, 2.0)</c>");
    assert!(pe_hit.starts_with("<r>") && pe_hit.ends_with(" eV</r>"), "pe_hit={pe_hit}");
}

#[test]
fn web_demo_regression_fixes_phys_ohm_matmul_and_cubic_eig() {
    let phys_ohm = solve_physics_json("P", "V=12 V; R=4 ohm");
    assert!(
        phys_ohm.contains("\"ok\":true") && phys_ohm.contains("\"value_plain\":\"36\""),
        "phys_ohm={phys_ohm}"
    );

    let phys_bad = solve_physics_json("P", "V=12 V; R=4 nope");
    assert!(phys_bad.contains("\"ok\":false") && !phys_bad.contains("<err"), "phys_bad={phys_bad}");

    let matmul_vec = matrix_op_json("matmul", "[[1, 2], [3, 4]]", "[5, 11]");
    assert!(
        matmul_vec.contains("\"ok\":true") && matmul_vec.contains("[[27], [59]]"),
        "matmul_vec={matmul_vec}"
    );

    let eig_cubic = matrix_op_json("eig", "[[2, 1, -1], [-3, -1, 2], [-2, 1, 2]]", "");
    assert!(
        eig_cubic.contains("\"ok\":true")
            && eig_cubic.contains("\"status\":\"numeric_only\"")
            && eig_cubic.contains("\"numeric_eigenvalues\":["),
        "eig_cubic={eig_cubic}"
    );
}

#[test]
fn gate_g1_lagrange2d_symbolic_irrational_extrema() {
    let mut sess = TirSession::new();
    let lag = sess.exec("<c>lagrange2d(x + y, x^2 + y^2 - 1, x, y)</c>");
    assert!(
        lag.starts_with("<r>") && !lag.contains("<err") && lag.contains("sqrt(2)"),
        "lag={lag}"
    );
}
