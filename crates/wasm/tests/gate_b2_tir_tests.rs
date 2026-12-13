use qedx_wasm::{TirSession, TirValue};

#[test]
fn gate_b2_chained_typed_workflows_and_subscripting() {
    let mut sess = TirSession::new();

    assert_eq!(sess.exec("<c>A = [[1, 2], [3, 4]]</c>"), "<r>[[1, 2], [3, 4]]</r>");
    assert!(matches!(sess.get_binding("A"), Some(TirValue::Matrix(_))));

    assert_eq!(sess.exec("<c>d = det(A)</c>"), "<r>-2</r>");
    assert!(matches!(sess.get_binding("d"), Some(TirValue::Rat(_))));

    assert_eq!(sess.exec("<c>inv_a = inv(A)</c>"), "<r>[[-2, 1], [3/2, -1/2]]</r>");
    assert_eq!(sess.exec("<c>L = rref(A)</c>"), "<r>[[1, 0], [0, 1]]</r>");
    assert_eq!(sess.exec("<c>det(L)</c>"), "<r>1</r>");
    assert_eq!(sess.exec("<c>det(inv_a)</c>"), "<r>-1/2</r>");

    assert_eq!(
        sess.exec("<c>s = solve(x^2 - 5*x + 6 = 0, x)</c>"),
        "<r>x in {2, 3}</r>"
    );
    assert!(matches!(sess.get_binding("s"), Some(TirValue::Set { .. })));
    assert_eq!(sess.exec("<c>eval(x + 1, x = s[0])</c>"), "<r>3</r>");
    assert_eq!(sess.exec("<c>eval(x + 1, x = s[1])</c>"), "<r>4</r>");

    // Single semicolon-chained command
    let mut chain_sess = TirSession::new();
    let chained = chain_sess.exec(
        "<c>A = [[1, 2], [3, 4]]; d = det(A); s = solve(x^2 - 5*x + 6 = 0, x); eval(x + d, x = s[1])</c>",
    );
    assert_eq!(chained, "<r>1</r>");

    // Quantity & grad & LU & QR chaining
    assert_eq!(sess.exec("<c>q = 10 m</c>"), "<r>10 m</r>");
    assert!(matches!(sess.get_binding("q"), Some(TirValue::Qty { .. })));
    assert_eq!(sess.exec("<c>convert(q, cm)</c>"), "<r>1000 cm</r>");
    assert_eq!(sess.exec("<c>add(q, 50 cm)</c>"), "<r>21/2 m</r>");

    assert_eq!(
        sess.exec("<c>g = grad(x^2*y, x, y)</c>"),
        "<r>[2*x*y, x^2]</r>"
    );
    assert_eq!(
        sess.exec("<c>eval(g[0], x = 2, y = 3)</c>"),
        "<r>12</r>"
    );

    assert!(sess.exec("<c>lu_r = lu(A)</c>").starts_with("<r>[["));
    assert_eq!(sess.exec("<c>det(lu_r[1])</c>"), "<r>1</r>");

    assert!(sess.exec("<c>qr_r = qr([[1, 1], [1, -1]])</c>").starts_with("<r>[[["));
    let det_q = sess.exec("<c>dq = det(qr_r[0])</c>");
    assert!(det_q.starts_with("<r>-") && det_q.ends_with("</r>"), "det_q={det_q}");
    let dq_f = sess.exec("<c>nintegrate(dq, t, 0, 1)</c>");
    let det_q_f: f64 = dq_f
        .trim_start_matches("<r>")
        .trim_end_matches("</r>")
        .parse()
        .unwrap();
    assert!(
        (det_q_f + 1.0).abs() < 1e-5,
        "det(Q)={det_q}, approx={det_q_f}"
    );
}

#[test]
fn gate_b2_binding_type_errors_and_out_of_bounds_never_silent() {
    let mut sess = TirSession::new();
    sess.exec("<c>A = [[1, 2], [3, 4]]</c>");
    sess.exec("<c>d = det(A)</c>");
    sess.exec("<c>s = solve(x^2 - 5*x + 6 = 0, x)</c>");
    sess.exec("<c>q = 10 m</c>");

    for bad_cmd in ["s + 1", "A + 1", "det(d)", "q + 1", "d[0]"] {
        let out = sess.exec(bad_cmd);
        assert!(
            out.starts_with("<err code=\"BindingTypeError\">"),
            "expected BindingTypeError for `{bad_cmd}`, got `{out}`"
        );
    }

    let oob = sess.exec("s[99]");
    assert!(
        oob.starts_with("<err code=\"IndexOutOfBounds\">"),
        "expected IndexOutOfBounds for `s[99]`, got `{oob}`"
    );
}

#[test]
fn gate_b2_universal_bindings_and_symbolic_bounds() {
    let mut sess = TirSession::new();

    // Universal binding wiring across previously-ignoring verbs
    sess.exec("<c>M = [[2, 1], [0, 3]]</c>");
    sess.exec("<c>J = [[2, 1], [0, 2]]</c>");
    sess.exec("<c>P = [[0, 1], [1, 0]]</c>");
    sess.exec("<c>Q = [[1, 0], [0, -1]]</c>");
    assert_eq!(sess.exec("<c>eig(M)</c>"), "<r>lambda in {2, 3}</r>");
    assert_eq!(sess.exec("<c>jordan(J)</c>"), "<r>[[2, 1], [0, 2]]</r>");
    assert_eq!(sess.exec("<c>commutator(P, Q)</c>"), "<r>[[0, -2], [2, 0]]</r>");

    sess.exec("<c>a = 48</c>");
    sess.exec("<c>b = 18</c>");
    assert_eq!(sess.exec("<c>gcd(a, b)</c>"), "<r>6</r>");
    assert_eq!(sess.exec("<c>factor_int(a)</c>"), "<r>2^4 * 3</r>");
    assert_eq!(sess.exec("<c>is_prime(b + 1)</c>"), "<r>true</r>");
    assert!(sess.exec("<c>sylow(b - 6)</c>").starts_with("<r>p=2^2"));

    sess.exec("<c>r = 2</c>");
    let gb = sess.exec("<c>groebner(x^2 + y^2 - r^2; x - y, x, y)</c>");
    assert!(
        gb.contains("y^2 - 2") && gb.contains("x - y"),
        "gb={gb}"
    );
    let ci = sess.exec("<c>c_res = contour_int(1, x^2 + (r + 1)^2, x)</c>");
    assert!(
        ci.starts_with("<r>") && sess.exec("<c>equiv(c_res, pi/3)</c>") == "<r>true</r>",
        "ci={ci}"
    );

    sess.exec("<c>xs = [1, 2, 3, 4]</c>");
    sess.exec("<c>ys = [3, 5, 7, 9]</c>");
    assert!(sess.exec("<c>stats(xs)</c>").starts_with("<r>[2.5,2.5,"));
    assert_eq!(sess.exec("<c>linreg(xs, ys)</c>"), "<r>[2,1,1,1]</r>");
    assert_eq!(sess.exec("<c>fft([1, 0, -1, 0])</c>"), "<r>[0,2,0,2]</r>");

    sess.exec("<c>v4 = [5, 3, 4, 0]</c>");
    assert_eq!(sess.exec("<c>minkowski(v4, v4)</c>"), "<r>0</r>");

    sess.exec("<c>poly_e = x^2 + 2*x + 1</c>");
    assert_eq!(sess.exec("<c>tcb_poly_eq(poly_e, (x + 1)^2)</c>"), "<r>valid</r>");

    sess.exec("<c>mass_q = 2 kg</c>");
    sess.exec("<c>force_v = 10</c>");
    assert_eq!(
        sess.exec("<c>phys(v, m=mass_q; F=force_v N; dx=10 m; v0=0 m/s)</c>"),
        "<r>v = 10 m/s</r>"
    );

    // Symbolic bounds
    let nint = sess.exec("<c>nintegrate(sin(x), x, 0, pi)</c>");
    let nint_v: f64 = nint.trim_start_matches("<r>").trim_end_matches("</r>").parse().unwrap();
    assert!((nint_v - 2.0).abs() < 1e-5, "nint={nint}");

    let nrt = sess.exec("<c>nroots(cos(x), x, 0, pi)</c>");
    assert!(nrt.starts_with("<r>x in {1.57079"), "nrt={nrt}");

    let rel_sym = sess.exec("<c>relativity(1, sqrt(9/25))</c>");
    assert!(rel_sym.starts_with("<r>[1.25,"), "rel_sym={rel_sym}");

    let far_sym = sess.exec("<c>faraday(2, 10*60, 2, 63.546)</c>");
    assert!(far_sym.starts_with("<r>["), "far_sym={far_sym}");

    assert_eq!(sess.exec("<c>normal_cdf(pi - pi)</c>"), "<r>0.500000</r>");
}

#[test]
fn gate_b2_reserved_identifiers_complete_and_compact_savings() {
    let mut sess = TirSession::new();
    let verbs = [
        "eval", "solve", "solve_complex", "convert", "add", "equiv", "balance", "balance_chem",
        "dimcheck", "diff", "grad", "sys2", "ode2", "integrate", "nintegrate", "nroots", "limit",
        "taylor", "factor", "expand", "partial_fractions", "rref", "det", "inv", "eig", "lu", "qr",
        "fft", "factor_int", "is_prime", "gcd", "crt", "factorial", "comb", "perm", "catalan",
        "mod", "sum", "prod", "svd", "lstsq", "stats", "linreg", "erf", "normal_cdf", "hessian",
        "critical2d", "phys", "ode", "cross", "relativity", "lorentz", "rotation", "resistors",
        "photoelectric", "bohr", "ph_weak", "gibbs", "smiles", "faraday", "tcb_poly_eq",
        "tcb_deriv", "tcb_antideriv", "tcb_sos", "eval_ball", "curl", "laplacian", "lagrange2d",
        "laplace", "inv_laplace", "expm2", "pde_mode", "groebner", "residue", "contour_int",
        "asymptotic", "series_test", "sylow", "jordan", "euler_lagrange", "hamiltonian",
        "poisson", "commutator", "minkowski", "partition_z", "huckel", "point_group", "eyring",
    ];
    for v in verbs {
        let out = sess.exec(&format!("{v} = 5"));
        assert!(
            out.starts_with("<err code=\"ReservedIdentifier\">"),
            "expected ReservedIdentifier for `{v} = 5`, got `{out}`"
        );
    }

    // Verify >= 25% character reduction vs legacy verbose <r> baselines
    let new_rel = sess.exec("<c>relativity(1, 0.6)</c>");
    let old_rel = "<r>gamma=1.250000, E=8.9876e16 J, K=1.7975e16 J</r>";
    let new_bohr = sess.exec("<c>bohr(3, 2)</c>");
    let old_bohr = "<r>dE=1.8897 eV, lambda=656.11 nm</r>";
    let new_stats = sess.exec("<c>stats(2, 4, 4, 4, 5, 5, 7, 9)</c>");
    let old_stats = "<r>mean=5.0000, median=4.5000, std=2.1381, var=4.5714, min=2.0000, max=9.0000</r>";
    let new_linreg = sess.exec("<c>linreg([1, 2, 3, 4], [3, 5, 7, 9])</c>");
    let old_linreg = "<r>y = 2.0000*x + 1.0000 (R^2=1.0000, r=1.0000)</r>";
    let new_far = sess.exec("<c>faraday(2, 964.8533, 2, 63.546)</c>");
    let old_far = "<r>m=0.6355 g (0.0100 mol)</r>";

    let old_total = old_rel.len() + old_bohr.len() + old_stats.len() + old_linreg.len() + old_far.len();
    let new_total = new_rel.len() + new_bohr.len() + new_stats.len() + new_linreg.len() + new_far.len();
    assert!(
        new_total * 100 <= old_total * 75,
        "expected >= 25% length reduction: new_total={new_total}, old_total={old_total}"
    );
}
