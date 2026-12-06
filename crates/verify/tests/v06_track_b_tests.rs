use qedx_core::{
    Budget, ExactInt, ExactMatrix, ExactRat, ExprArena, exact_eigenpairs, fft_1d, ifft_1d,
    lu_decompose, qr_decompose, qr_eigenvalues_real, sample_implicit_2d, sample_surface_3d,
    symmetric_jacobi_eigen,
};
use qedx_parse::{ParseMode, parse_expr};

fn rat(n: i64) -> ExactRat {
    ExactRat::new(ExactInt::from_i64(n), ExactInt::one(), &mut Budget::default_native()).unwrap()
}

#[test]
#[allow(clippy::needless_range_loop)]
fn exact_3x3_eigenpairs_and_lu_qr_jacobi() {
    let mut budget = Budget::default_native();

    // Upper triangular 3x3 matrix with eigenvalues 1, 2, 3 and independent eigenvectors
    // [[1, 1, 0], [0, 2, 1], [0, 0, 3]]
    let m = ExactMatrix::new(
        3,
        3,
        vec![
            rat(1), rat(1), rat(0),
            rat(0), rat(2), rat(1),
            rat(0), rat(0), rat(3),
        ],
    )
    .unwrap();
    let pairs = exact_eigenpairs(&m, &mut budget).unwrap();
    assert_eq!(pairs.len(), 3);
    for pair in &pairs {
        assert!(!pair.basis.is_empty());
        for v in &pair.basis {
            // Verify A * v == lambda * v exactly
            for r in 0..3 {
                let mut av_r = ExactRat::zero();
                for (c, vc) in v.iter().enumerate() {
                    av_r = av_r
                        .add(&m.get(r, c).mul(vc, &mut budget).unwrap(), &mut budget)
                        .unwrap();
                }
                let lv_r = pair.eigenvalue.mul(&v[r], &mut budget).unwrap();
                assert_eq!(av_r, lv_r);
            }
        }
    }

    // LU decomposition P*A = L*U
    let a = vec![
        vec![2.0, 1.0, 1.0],
        vec![4.0, -6.0, 0.0],
        vec![-2.0, 7.0, 2.0],
    ];
    let lu = lu_decompose(&a, &mut budget).unwrap();
    assert!((lu.det_approx - (-16.0)).abs() < 1e-9, "det = {}", lu.det_approx);
    for i in 0..3 {
        let orig_row = lu.p[i];
        for j in 0..3 {
            let lu_ij: f64 = (0..3).map(|k| lu.l[i][k] * lu.u[k][j]).sum();
            assert!((lu_ij - a[orig_row][j]).abs() < 1e-10);
        }
    }

    // Householder QR decomposition Q*R = A and Q^T*Q = I
    let qr = qr_decompose(&a, &mut budget).unwrap();
    for i in 0..3 {
        for j in 0..3 {
            let qr_ij: f64 = (0..3).map(|k| qr.q[i][k] * qr.r[k][j]).sum();
            assert!((qr_ij - a[i][j]).abs() < 1e-9);
            let qtq_ij: f64 = (0..3).map(|k| qr.q[k][i] * qr.q[k][j]).sum();
            let expected = if i == j { 1.0 } else { 0.0 };
            assert!((qtq_ij - expected).abs() < 1e-9);
        }
    }

    // Symmetric Jacobi eigenvalues/eigenvectors on [[2, 1], [1, 2]] -> {3, 1}
    let sym = vec![vec![2.0, 1.0], vec![1.0, 2.0]];
    let jac = symmetric_jacobi_eigen(&sym, &mut budget).unwrap();
    assert!((jac.eigenvalues[0] - 3.0).abs() < 1e-10);
    assert!((jac.eigenvalues[1] - 1.0).abs() < 1e-10);

    // QR eigenvalues on rotation matrix [[0, -1], [1, 0]] -> +-i
    let rot = vec![vec![0.0, -1.0], vec![1.0, 0.0]];
    let eigs_rot = qr_eigenvalues_real(&rot, &mut budget).unwrap();
    assert_eq!(eigs_rot.len(), 2);
    assert!(eigs_rot.iter().all(|&(re, im)| re.abs() < 1e-9 && (im.abs() - 1.0).abs() < 1e-9));

    // QR eigenvalues on 3x3 diagonalizable matrix [[1, 1, 0], [0, 2, 1], [0, 0, 3]] -> {3, 2, 1}
    let tri = vec![
        vec![1.0, 1.0, 0.0],
        vec![0.0, 2.0, 1.0],
        vec![0.0, 0.0, 3.0],
    ];
    let mut eigs_tri = qr_eigenvalues_real(&tri, &mut budget).unwrap();
    eigs_tri.sort_by(|x, y| x.0.total_cmp(&y.0));
    assert!((eigs_tri[0].0 - 1.0).abs() < 1e-5);
    assert!((eigs_tri[1].0 - 2.0).abs() < 1e-5);
    assert!((eigs_tri[2].0 - 3.0).abs() < 1e-5);
}

#[test]
fn fft_1d_radix2_and_prime_roundtrip_plus_parseval() {
    let mut budget = Budget::default_native();

    // Power-of-2 cosine wave cos(2*pi*k/8) -> peaks at bins 1 and 7 with magnitude 4.0
    let sig8: Vec<f64> = (0..8)
        .map(|n| (2.0 * core::f64::consts::PI * (n as f64) / 8.0).cos())
        .collect();
    let bins8 = fft_1d(&sig8, &mut budget).unwrap();
    assert_eq!(bins8.len(), 8);
    assert!((bins8[1].magnitude - 4.0).abs() < 1e-10);
    assert!((bins8[7].magnitude - 4.0).abs() < 1e-10);
    assert!(bins8[0].magnitude < 1e-10);

    // Parseval identity: sum |x|^2 == (1/N) * sum |X|^2
    let time_energy: f64 = sig8.iter().map(|x| x * x).sum();
    let freq_energy: f64 = bins8.iter().map(|b| b.magnitude * b.magnitude).sum::<f64>() / 8.0;
    assert!((time_energy - freq_energy).abs() < 1e-10);

    let pairs8: Vec<(f64, f64)> = bins8.iter().map(|b| (b.re, b.im)).collect();
    let rec8 = ifft_1d(&pairs8, &mut budget).unwrap();
    for (orig, rec) in sig8.iter().zip(rec8.iter()) {
        assert!((orig - rec).abs() < 1e-10);
    }

    // Prime length direct DFT (N = 5) roundtrip
    let sig5 = vec![1.5, -0.5, 2.0, 0.25, -1.0];
    let bins5 = fft_1d(&sig5, &mut budget).unwrap();
    let pairs5: Vec<(f64, f64)> = bins5.iter().map(|b| (b.re, b.im)).collect();
    let rec5 = ifft_1d(&pairs5, &mut budget).unwrap();
    for (orig, rec) in sig5.iter().zip(rec5.iter()) {
        assert!((orig - rec).abs() < 1e-10);
    }
}

#[test]
fn implicit_marching_squares_and_surface_3d_sampler() {
    let mut budget = Budget::default_native();
    let mut arena = ExprArena::new();
    let x_sym = arena.intern_sym("x");
    let y_sym = arena.intern_sym("y");

    // Implicit circle x^2 + y^2 - 4 = 0
    let circle = parse_expr("x^2 + y^2 - 4", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let rep = sample_implicit_2d(
        &mut arena,
        circle,
        x_sym,
        y_sym,
        &[],
        -3.0,
        3.0,
        -3.0,
        3.0,
        64,
        &mut budget,
    )
    .unwrap();
    assert!(rep.segments.len() > 80, "expected >= 80 circle segments, got {}", rep.segments.len());
    for &((x1, y1), (x2, y2)) in &rep.segments {
        let r1 = (x1 * x1 + y1 * y1).sqrt();
        let r2 = (x2 * x2 + y2 * y2).sqrt();
        assert!((r1 - 2.0).abs() < 0.05, "segment endpoint radius {r1}");
        assert!((r2 - 2.0).abs() < 0.05, "segment endpoint radius {r2}");
    }

    // Elliptic curve y^2 - x^3 + x = 0
    let elliptic = parse_expr("y^2 - x^3 + x", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let ell_rep = sample_implicit_2d(
        &mut arena,
        elliptic,
        x_sym,
        y_sym,
        &[],
        -2.0,
        3.0,
        -3.0,
        3.0,
        48,
        &mut budget,
    )
    .unwrap();
    assert!(ell_rep.segments.len() > 30);

    // 3D Surface z = x^2 - y^2 on [-2, 2] x [-2, 2]
    let saddle = parse_expr("x^2 - y^2", ParseMode::Lenient, &mut arena, &mut budget).unwrap();
    let surf = sample_surface_3d(
        &mut arena,
        saddle,
        x_sym,
        y_sym,
        &[],
        -2.0,
        2.0,
        -2.0,
        2.0,
        20,
        &mut budget,
    )
    .unwrap();
    assert_eq!(surf.nx, 21);
    assert_eq!(surf.ny, 21);
    assert!((surf.z_min - (-4.0)).abs() < 1e-9);
    assert!((surf.z_max - 4.0).abs() < 1e-9);
}
