use qedx_core::{
    Budget, CriticalPointKind, ExprArena, classify_critical_2d, correlation, erf_f64,
    least_squares_qr, linear_regression, mean, median, normal_cdf, quantile, std_dev, summarize,
    svd_decompose, variance,
};
use qedx_parse::{FormatKind, ParseMode, format_expr, parse_expr};

fn approx_eq(a: f64, b: f64, tol: f64) {
    assert!((a - b).abs() < tol, "expected {a} ~ {b} (tol={tol})");
}

#[test]
fn phase3_stats_regression_and_normal_cdf() {
    let data = [2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0];
    approx_eq(mean(&data).unwrap(), 5.0, 1e-12);
    approx_eq(variance(&data, false).unwrap(), 4.0, 1e-12);
    approx_eq(std_dev(&data, false).unwrap(), 2.0, 1e-12);
    approx_eq(median(&data).unwrap(), 4.5, 1e-12);
    approx_eq(quantile(&data, 0.25).unwrap(), 4.0, 1e-12);

    let summ = summarize(&data).unwrap();
    assert_eq!(summ.count, 8);
    approx_eq(summ.min, 2.0, 1e-12);
    approx_eq(summ.max, 9.0, 1e-12);
    approx_eq(summ.variance_sample, 32.0 / 7.0, 1e-12);

    // Pearson correlation + linear regression
    let xs = [1.0, 2.0, 3.0, 4.0];
    let ys = [3.0, 5.0, 7.0, 9.0];
    approx_eq(correlation(&xs, &ys).unwrap(), 1.0, 1e-12);
    let ys_neg = [10.0, 8.0, 6.0, 4.0];
    approx_eq(correlation(&xs, &ys_neg).unwrap(), -1.0, 1e-12);

    let lr = linear_regression(&xs, &ys).unwrap();
    approx_eq(lr.slope, 2.0, 1e-12);
    approx_eq(lr.intercept, 1.0, 1e-12);
    approx_eq(lr.r_squared, 1.0, 1e-12);
    approx_eq(lr.rmse, 0.0, 1e-12);

    // Noisy points: (1, 1), (2, 2), (3, 2) -> mean_x=2, mean_y=5/3, slope=0.5, intercept=2/3
    let lr_noisy = linear_regression(&[1.0, 2.0, 3.0], &[1.0, 2.0, 2.0]).unwrap();
    approx_eq(lr_noisy.slope, 0.5, 1e-12);
    approx_eq(lr_noisy.intercept, 2.0 / 3.0, 1e-12);

    // erf & normal_cdf across Maclaurin and continued-fraction regimes
    approx_eq(erf_f64(0.0), 0.0, 1e-15);
    approx_eq(erf_f64(1.0), 0.842_700_792_949_714_9, 1e-12);
    approx_eq(erf_f64(-1.0), -0.842_700_792_949_714_9, 1e-12);
    approx_eq(erf_f64(3.0), 0.999_977_909_503_001_4, 1e-11);
    approx_eq(normal_cdf(0.0, 0.0, 1.0).unwrap(), 0.5, 1e-12);
    approx_eq(normal_cdf(1.959_963_984_540_054, 0.0, 1.0).unwrap(), 0.975, 1e-9);
}

#[test]
fn phase3_svd_and_qr_least_squares() {
    let mut budget = Budget::default_native();
    let cases = [
        vec![vec![3.0, 0.0], vec![0.0, 4.0]],
        vec![vec![1.0, 2.0], vec![3.0, 4.0], vec![5.0, 6.0]],
        vec![vec![1.0, 2.0, 3.0], vec![4.0, 5.0, 6.0]],
        vec![vec![1.0, 2.0], vec![2.0, 4.0]],
    ];

    for a in &cases {
        let m = a.len();
        let n = a[0].len();
        let k = m.min(n);
        let svd = svd_decompose(a, &mut budget).unwrap();
        assert_eq!(svd.s.len(), k);
        assert_eq!(svd.u.len(), m);
        assert_eq!(svd.vt.len(), k);

        // Verify A ~= U * diag(S) * Vt
        for (i, row) in a.iter().enumerate() {
            for (j, &a_ij) in row.iter().enumerate() {
                let mut rec = 0.0;
                for r in 0..k {
                    rec += svd.u[i][r] * svd.s[r] * svd.vt[r][j];
                }
                approx_eq(rec, a_ij, 1e-9);
            }
        }
        // Verify U^T U = I_k
        for p in 0..k {
            for q in 0..k {
                let mut dot = 0.0;
                for row in svd.u.iter().take(m) {
                    dot += row[p] * row[q];
                }
                approx_eq(dot, if p == q { 1.0 } else { 0.0 }, 1e-9);
            }
        }
    }

    // Overdetermined full-rank least squares: fit y = x + 1 to (1,2), (2,3), (3,5)
    let a = vec![vec![1.0, 1.0], vec![1.0, 2.0], vec![1.0, 3.0]];
    let b = vec![2.0, 3.0, 5.0];
    let ls = least_squares_qr(&a, &b, &mut budget).unwrap();
    assert_eq!(ls.rank, 2);
    // Normal equations A^T * (A*x - b) == 0
    for j in 0..2 {
        let mut grad_j = 0.0;
        for i in 0..3 {
            let ax_i = a[i][0] * ls.x[0] + a[i][1] * ls.x[1];
            grad_j += a[i][j] * (ax_i - b[i]);
        }
        approx_eq(grad_j, 0.0, 1e-10);
    }

    // Rank-deficient minimum-norm fallback
    let a_def = vec![vec![1.0, 2.0], vec![2.0, 4.0]];
    let b_def = vec![5.0, 10.0];
    let ls_def = least_squares_qr(&a_def, &b_def, &mut budget).unwrap();
    assert_eq!(ls_def.rank, 1);
    approx_eq(ls_def.x[0], 1.0, 1e-9);
    approx_eq(ls_def.x[1], 2.0, 1e-9);
    approx_eq(ls_def.residual_norm, 0.0, 1e-9);
}

#[test]
fn phase3_classify_critical_2d_all_types() {
    let mut arena = ExprArena::new();
    let mut budget = Budget::default_native();
    let x = arena.intern_sym("x");
    let y = arena.intern_sym("y");

    let e_min = parse_expr("x^2 + y^2", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let pts_min = classify_critical_2d(&mut arena, e_min, x, y, &mut budget).unwrap();
    assert_eq!(pts_min.len(), 1);
    assert_eq!(pts_min[0].kind, CriticalPointKind::LocalMin);

    let e_max = parse_expr("-x^2 - y^2", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let pts_max = classify_critical_2d(&mut arena, e_max, x, y, &mut budget).unwrap();
    assert_eq!(pts_max.len(), 1);
    assert_eq!(pts_max[0].kind, CriticalPointKind::LocalMax);

    let e_sad = parse_expr("x^2 - y^2", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let pts_sad = classify_critical_2d(&mut arena, e_sad, x, y, &mut budget).unwrap();
    assert_eq!(pts_sad.len(), 1);
    assert_eq!(pts_sad[0].kind, CriticalPointKind::Saddle);

    let e_cubic =
        parse_expr("x^3 - 3*x + y^2", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let pts_cubic = classify_critical_2d(&mut arena, e_cubic, x, y, &mut budget).unwrap();
    assert_eq!(pts_cubic.len(), 2);
    let summary: Vec<(String, String, CriticalPointKind)> = pts_cubic
        .iter()
        .map(|cp| {
            (
                format_expr(&arena, cp.x, FormatKind::Plain),
                format_expr(&arena, cp.y, FormatKind::Plain),
                cp.kind,
            )
        })
        .collect();
    assert!(summary.contains(&("1".into(), "0".into(), CriticalPointKind::LocalMin)), "got {:?}", summary);
    assert!(summary.contains(&("-1".into(), "0".into(), CriticalPointKind::Saddle)), "got {:?}", summary);
}
