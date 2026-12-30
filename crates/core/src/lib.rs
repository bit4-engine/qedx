#![no_std]
#![warn(clippy::all)]

extern crate alloc;

pub mod abstract_alg;
pub mod analysis_ito;
pub mod ast;
pub mod asymptotics;
pub mod budget;
pub mod calculus;
pub mod combinatorics;
pub mod complex_analysis;
pub mod constraint;
pub mod discrete_la;
pub mod error;
pub mod float_math;
pub mod geometry;
pub mod groebner;
pub mod identities;
pub mod kernel;
pub mod linalg;
pub mod linalg_v06;
pub mod multivar;
pub mod num;
pub mod num_theory;
pub mod numeric;
pub mod ode;
pub mod pde;
pub mod plot3d;
pub mod poly;
pub mod proof;
pub mod simplify;
pub mod solve;
pub mod stats;
pub mod step;
pub mod stochastic;
pub mod tensor_gr;
pub mod transforms;

pub use abstract_alg::{FpPoly, JordanBlock, JordanResult, Permutation, jordan_normal_form, sylow_counts};
pub use analysis_ito::{
    betti_number_from_boundaries, ito_lemma_1d, l2_inner_product_poly, l2_proj_coeff,
};
pub use ast::{ConstKind, ExprArena, ExprId, ExprNode, RelOp, SymId, UnaryOp};
pub use asymptotics::{
    AsymptoticClass, AsymptoticResult, ConvergenceReport, ConvergenceVerdict, asymptotic_inf,
    series_convergence,
};
pub use budget::Budget;
pub use calculus::{
    CriticalPoint2D, CriticalPointKind, IntegralResult, LimitPoint, LimitValue,
    check_integrand_poles_on_interval, classify_critical_2d, definite_integral, diff, diff_n,
    divergence, gradient, hessian, integrate, jacobian, limit, substitute, taylor_series,
};
pub use combinatorics::{
    binomial_prob, catalan, combinations, factorial, hypergeometric_prob, multinomial, permutations,
};
pub use complex_analysis::{PoleInfo, contour_integral_real_axis, laurent_series, residue_at_pole};
pub use constraint::{Constraint, ConstraintSet};
pub use discrete_la::{
    dijkstra_shortest_path, gram_schmidt_2d_orth, kruskal_mst_weight, least_squares_2param,
    linear_recurrence_nth,
};
pub use error::{QedxError, QedxResult};
pub use geometry::{
    Point2Rat, Point3Rat, circle_power_chord_segment, conic_eccentricity_sq, conic_focal_dist_sq,
    intersect_lines_2d, law_of_cosines_c_sq, point_to_line_dist_sq_2d, point_to_plane_dist_sq_3d,
    solid_volume_pi_coeff, triangle_area_2d,
};
pub use groebner::{MonomialOrder, MultiPoly, div_rem_multi, groebner_basis, ideal_membership_cert};
pub use identities::simplify_identities;
pub use kernel::verify_graph;
pub use linalg::{ExactMatrix, LinearSolution, RowOp, RrefResult, solve_linear_system};
pub use linalg_v06::{
    ExactEigenpair, FftBin, LeastSquaresResult, LuResult, NumericEigenResult, QrResult, SvdResult,
    exact_eigenpairs, fft_1d, ifft_1d, least_squares_qr, lu_decompose, qr_decompose,
    qr_eigenvalues_real, svd_decompose, symmetric_jacobi_eigen,
};
pub use multivar::{
    SylvesterKind, classify_hessian_sylvester, curl, directional_derivative,
    lagrange_multipliers_2d, lagrange_multipliers_2d_exact, laplacian,
};
pub use num::{Ball64, BigInt, ExactInt, ExactRat, eval_expr_ball};
pub use num_theory::{
    CongruenceSolution, DiophantineSolution, ExtGcd, extended_gcd, is_prime, lcm, mod_euclid,
    mod_inv, mod_pow, prime_factorize, solve_crt, solve_linear_congruence,
    solve_linear_diophantine,
};
pub use numeric::{
    PlotSampleReport, eval_expr_f64, nintegrate_simpson, nroots_interval, ode_rk4_1st, ode_rk4_2nd,
    sample_plot_2d,
};
pub use ode::{Ode2Solution, OdeForcing, solve_ode2_const_coeff};
pub use pde::{BoundaryCond, PdeKind, PdeModeSolution, solve_pde_mode};
pub use plot3d::{ImplicitPlotReport, Surface3DReport, sample_implicit_2d, sample_surface_3d};
pub use poly::{Factorization, PartialFractionTerm, UniPoly, partial_fractions};
pub use proof::{
    InductionProof, InequalityProof, Prop, PropProofResult, SosTerm, parse_prop,
    prove_cauchy_schwarz, prove_poly_nonneg, prove_prop, prove_sum_induction,
};
pub use simplify::{expand_expr, simplify};
pub use solve::{
    Bound, EquationSolution, Interval, IntervalSet, QuadMethod, SolveResult, SolveStep,
    extract_poly_deg3, solve_equation, solve_equation_complex, solve_inequality, solve_system_2x2,
};
pub use stats::{
    LinRegResult, StatsSummary, correlation, covariance, erf_f64, linear_regression, mean, median,
    normal_cdf, normal_pdf, quantile, std_dev, summarize, variance,
};
pub use step::{RuleId, Step, StepGraph, StepId, StepRelation, Verbosity};
pub use stochastic::{
    bayes_posterior, binomial_pmf, discrete_moments, geometric_pmf, hypergeometric_pmf,
    markov_steady_state_2x2, uniform_moments, z_score_exact,
};
pub use tensor_gr::{
    CustomLieAlgebra, DiagonalMetric, GeneralMetric, LieAlgebraKind, christoffel_diagonal,
    christoffel_general, einstein_tensor_general, invert_symbolic_metric, lie_bracket_basis,
    lie_killing_form, lie_su3_bracket, ricci_scalar_2d_diagonal, ricci_scalar_general,
    ricci_tensor_general, su2_casimir_eigenvalue, su3_structure_constant_expr,
};
pub use transforms::{inv_laplace_transform, laplace_transform, matrix_exp_2x2, solve_ode_system_2x2};
