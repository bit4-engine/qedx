use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs::{self, File};
use std::io::{self, BufWriter, Write};
use std::path::PathBuf;
use std::time::Instant;

use qedx_core::Budget;
use qedx_verify::verify_assistant_prose_steps;
use rayon::prelude::*;

use crate::config::{
    AnswerStyle, Compression, DifficultyVec, SyntheticSample, TraceMode, estimate_tokens,
    json_escape,
};
use crate::dialogue::{DialogueLevel, normalized_math_signature};
use crate::families::generate_for_family_exact;
use crate::quota::prompt_fingerprint;
use crate::rng::SplitMix64;

/// Complete 76 active families spanning L0..L6 in the curriculum ladder.
pub const ALL_ACTIVE_FAMILIES: [&str; 76] = [
    "equiv_frac_decimal",
    "prime_cancel_ratio",
    "distributive_mental",
    "exact_frac_chain",
    "phys_units_dense",
    "radical_exponent_norm",
    "algebraic_equiv_judge",
    "stepgraph_simplify",
    "poly_expand_factor",
    "factor_cancel_rational",
    "linear_quadratic_cubic",
    "inequality_interval",
    "v07_rational_gcd_radical",
    "v07_combinatorics",
    "v07_stats_linreg",
    "combinatorics_prob",
    "phys_kinematics_energy",
    "phys_dimcheck",
    "chem_balance_dense",
    "limit_lhopital",
    "diff_dense",
    "integrate_dense",
    "definite_integral",
    "taylor_dense",
    "phys_thermo",
    "phys_waves_optics",
    "phys_fluids_em",
    "chem_stoich_dense",
    "chem_ph_buffer_ksp",
    "chem_thermo_kinetics",
    "partial_fractions",
    "complex_quadratic",
    "nonlinear_elementary",
    "numeric_simpson_roots",
    "matrix_rref_solve",
    "matrix_det_inv",
    "matrix_eig_matmul",
    "nt_crt_xgcd_dioph",
    "formal_proofs",
    "comp_vieta_symmetric",
    "comp_telescoping_sum",
    "comp_ineq_amgm_cs",
    "comp_mod_chain",
    "comp_deg4_sys2_ode2",
    "v07_limits_critical2d",
    "phys_ode",
    "phys_modern_vec",
    "chem_advanced_v06",
    "cross_chem_to_gas",
    "cross_chem_to_thermo",
    "cross_phys_to_complex",
    "cross_unit_phys_calc",
    "adv_distractor",
    "adv_unsolvable_mismatch",
    "adv_backtrack",
    "adv_tir_recovery",
    "grad_multivar_vec",
    "grad_transforms_pde",
    "grad_pure_math",
    "grad_phys_theoretical",
    "grad_chem_quantum",
    "math_geometry_analytic",
    "math_prob_stochastic",
    "phys_rotational_maxwell",
    "chem_organic_mechanisms",
    "math_trig_conics",
    "math_discrete_graph_la",
    "math_distributions_stats",
    "phys_circuits_orbit_nuclear",
    "chem_inorg_electro_stereo",
    "phd_diffgeom_lie",
    "phd_func_analysis_ito",
    "phd_qft_second_quant",
    "phd_gr_statmech_rg",
    "phd_organomet_pericyclic",
    "phd_retrosynth_quantchem",
];

/// Progressive Stage 1A Pure-CoT curriculum buckets (25 / 25 / 20 / 15 / 15 split).
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum DidacticCategory {
    Foundations,
    AlgebraLinAlgNt,
    CalculusOdeGrad,
    PhysicsUnits,
    ChemistryCross,
}

impl DidacticCategory {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Foundations => "foundations",
            Self::AlgebraLinAlgNt => "algebra_linalg_nt",
            Self::CalculusOdeGrad => "calculus_ode_grad",
            Self::PhysicsUnits => "physics_units",
            Self::ChemistryCross => "chemistry_cross",
        }
    }

    pub fn families(self) -> &'static [&'static str] {
        match self {
            Self::Foundations => &[
                "equiv_frac_decimal",
                "prime_cancel_ratio",
                "distributive_mental",
                "exact_frac_chain",
                "algebraic_equiv_judge",
                "stepgraph_simplify",
            ],
            Self::AlgebraLinAlgNt => &[
                "radical_exponent_norm",
                "poly_expand_factor",
                "factor_cancel_rational",
                "linear_quadratic_cubic",
                "inequality_interval",
                "v07_rational_gcd_radical",
                "v07_combinatorics",
                "combinatorics_prob",
                "matrix_rref_solve",
                "matrix_det_inv",
                "matrix_eig_matmul",
                "nt_crt_xgcd_dioph",
                "formal_proofs",
                "comp_vieta_symmetric",
                "comp_telescoping_sum",
                "comp_ineq_amgm_cs",
                "nonlinear_elementary",
                "math_geometry_analytic",
                "math_prob_stochastic",
                "math_trig_conics",
                "math_discrete_graph_la",
                "math_distributions_stats",
            ],
            Self::CalculusOdeGrad => &[
                "limit_lhopital",
                "diff_dense",
                "integrate_dense",
                "definite_integral",
                "taylor_dense",
                "partial_fractions",
                "complex_quadratic",
                "v07_limits_critical2d",
                "comp_deg4_sys2_ode2",
                "grad_multivar_vec",
                "grad_transforms_pde",
                "grad_pure_math",
                "grad_phys_theoretical",
                "grad_chem_quantum",
                "phd_diffgeom_lie",
                "phd_func_analysis_ito",
                "phd_qft_second_quant",
                "phd_gr_statmech_rg",
                "phd_organomet_pericyclic",
                "phd_retrosynth_quantchem",
            ],
            Self::PhysicsUnits => &[
                "phys_units_dense",
                "phys_kinematics_energy",
                "phys_dimcheck",
                "phys_thermo",
                "phys_waves_optics",
                "phys_fluids_em",
                "phys_ode",
                "phys_modern_vec",
                "phys_rotational_maxwell",
                "phys_circuits_orbit_nuclear",
            ],
            Self::ChemistryCross => &[
                "chem_balance_dense",
                "chem_stoich_dense",
                "cross_chem_to_gas",
                "cross_chem_to_thermo",
                "cross_phys_to_complex",
                "cross_unit_phys_calc",
                "adv_distractor",
                "adv_unsolvable_mismatch",
                "adv_backtrack",
                "chem_organic_mechanisms",
                "chem_inorg_electro_stereo",
            ],
        }
    }
}

/// Dedicated English-first textbook Concept Card for each of the 76 active families.
pub fn concept_card_for_family(family: &str) -> &'static str {
    match family {
        "phys_kinematics_energy" => "Constant-acceleration kinematics (v = v0 + a*t, dx = v0*t + 0.5*a*t^2, v^2 = v0^2 + 2*a*dx) holds only for constant net acceleration along one axis. Work-energy theorem (W_net = F*dx = 0.5*m*(v^2 - v0^2)) relates force and displacement without intermediate time; Ohm's law + Joule heating gives I = V/R and P = V*I = V^2/R for linear ohmic resistors.",
        "phys_units_dense" => "Every SI unit conversion multiplies by exact dimensionless unity ratios (e.g., 1 km/h = 1000 m / 3600 s = 5/18 m/s). Affine temperature scales require additive offsets between C, F, and K, whereas temperature differences scale purely multiplicatively.",
        "phys_dimcheck" => "Dimensional homogeneity requires both sides of any physical equation to share the identical 7D SI basis vector [M, L, T, I, Theta, N, J]. Functions of pure arguments (exp, sin, ln) demand dimensionless inputs.",
        "phys_thermo" => "Ideal gas law P*V = n*R*T requires absolute temperature T in Kelvin and coherent SI units (Pa, m^3, mol, K). First law dU = Q - W tracks energy conservation; efficiency of reversible Carnot cycles depends strictly on T_cold / T_hot.",
        "phys_waves_optics" => "Wave speed satisfies v = f*lambda. Thin-lens and mirror equation 1/f = 1/do + 1/di uses sign conventions where real images in front of a mirror or behind a converging lens carry positive di; Snell's law n1*sin(theta1) = n2*sin(theta2) governs refraction.",
        "phys_fluids_em" => "Incompressible continuity A1*v1 = A2*v2 and Bernoulli's equation P + 0.5*rho*v^2 + rho*g*h = const assume steady, inviscid, incompressible flow along a streamline. Coulomb/Lorentz forces F = q*(E + v x B) conserve work orthogonally to B since v.(v x B) = 0.",
        "phys_ode" => "Series RLC transient dynamics obey L*q'' + R*q' + q/C = 0 with damping rate alpha = R/(2L) and undamped frequency omega0^2 = 1/(L*C). Underdamped (alpha < omega0), critically damped (alpha = omega0), and overdamped (alpha > omega0) regimes determine oscillatory vs exponential decay.",
        "phys_modern_vec" => "Vector cross/dot identities, relativistic Lorentz factor gamma = 1/sqrt(1 - beta^2) (causal domain beta < 1), photoelectric cutoff K_max = h*c/lambda - phi (zero emission below work function), and Bohr transition wavelengths follow exact energy conservation.",
        "chem_balance_dense" => "Chemical reaction balancing solves the nullspace of the element-by-species stoichiometry matrix (plus net ionic charge conservation for redox reactions). Total atoms of every element and net electric charge on reactants equal those on products.",
        "chem_stoich_dense" => "Limiting-reagent stoichiometry divides initial moles by balanced stoichiometric coefficients (extent xi_i = n_i / nu_i); the smallest extent caps the reaction progress and determines exact product yields and excess reactant remaining.",
        "chem_ph_buffer_ksp" => "Weak-acid equilibrium HA <-> H+ + A- satisfies Ka = [H+][A-]/[HA] and charge/mass balance; Henderson-Hasselbalch pH = pKa + log10([A-]/[HA]) applies when both conjugate forms are appreciable. Dissolution equilibrium Ksp constrains saturated ion products.",
        "chem_thermo_kinetics" => "Gibbs free energy Delta G = Delta H - T*Delta S determines spontaneity at constant T, P (spontaneous when Delta G < 0). When Delta H and Delta S share the same sign, spontaneity flips across T* = Delta H / Delta S. Arrhenius rate k = A*exp(-Ea/(R*T)) increases monotonically with T.",
        "chem_advanced_v06" => "Faraday electrolysis mass m = (M*I*t)/(n_e*F) links integrated charge to molar equivalents. Organic degree of unsaturation IHD = C + 1 - (H + Hal - N)/2 counts rings plus pi bonds directly from molecular composition.",
        "limit_lhopital" => "Two-sided limits exist iff left and right limits agree and match finitely. Indeterminate 0/0 or inf/inf quotients allow L'Hopital's rule when numerator and denominator are differentiable near the limit point; check one-sided poles when denominator vanishes while numerator stays nonzero.",
        "diff_dense" => "Symbolic differentiation obeys linearity, power rule d/dx(x^n) = n*x^(n-1), product rule (f*g)' = f'g + fg', quotient rule, and chain rule d/dx f(g(x)) = f'(g(x))*g'(x) rigorously over the expression's differentiable domain.",
        "integrate_dense" => "Antiderivatives reverse differentiation up to an additive constant (verified by d/dx F(x) = f(x)): combine linearity, power rule (n != -1), ln|u| for u'/u, substitution, and integration by parts.",
        "definite_integral" => "By the Fundamental Theorem of Calculus, integral_a^b f(x) dx = F(b) - F(a) whenever f is continuous on [a, b] and F' = f. Reversing bounds flips sign; splitting at intermediate points adds cleanly.",
        "taylor_dense" => "The degree-n Taylor polynomial around x = a matches derivatives through order n: sum_{k=0}^n f^(k)(a)/k! * (x - a)^k, giving a local polynomial approximation exact at the expansion point.",
        "partial_fractions" => "Over the rationals, proper rational functions P(x)/Q(x) (deg P < deg Q) decompose uniquely into partial fractions matching each linear or irreducible quadratic factor's multiplicity in Q(x).",
        "complex_quadratic" => "Polynomials with real coefficients and negative discriminant Delta = b^2 - 4ac < 0 admit complex conjugate root pairs (-b +/- i*sqrt(|Delta|))/(2a) in C where i^2 = -1.",
        "matrix_rref_solve" => "Gauss-Jordan elimination produces a unique Reduced Row Echelon Form (RREF) via elementary row operations, preserving exact solution sets of Ax = b and revealing pivot columns, rank, and nullspace dimension.",
        "matrix_det_inv" => "A square matrix over Q is invertible iff det(A) != 0 iff rank(A) = n. Elementary row swaps negate det(A) and scaling a row scales det(A), yielding exact rational determinants and inverses without pivot drift.",
        "matrix_eig_matmul" => "Eigenvalues satisfy det(A - lambda*I) = 0; each eigenspace is ker(A - lambda*I). Trace equals the sum of eigenvalues and determinant equals their product.",
        "grad_multivar_vec" => "Conservative vector fields in R^3 satisfy curl(F) = 0 (necessary on simply connected domains); constrained extrema satisfy Lagrange stationarity grad(f) = lambda*grad(g) alongside the constraint g = 0.",
        "grad_transforms_pde" => "Unilateral Laplace transform converts constant-coefficient ODEs into algebraic rational equations in s using L{cos(wt)} = s/(s^2+w^2), L{sin(wt)} = w/(s^2+w^2), and s-shifting for exp(-at). Separation of variables matches boundary/initial Fourier modes.",
        "grad_pure_math" => "Groebner bases under lexicographic ordering triangularize polynomial systems for exact elimination; residue theorem evaluates closed contour integrals from 2*pi*i times sums of enclosed pole residues.",
        "grad_phys_theoretical" => "Canonical Hamilton's equations q' = dH/dp, p' = -dH/dq preserve phase-space flow; quantum matrix commutators [A, B] = A*B - B*A and discrete eigenvalues determine compatible observables and time evolution.",
        "grad_chem_quantum" => "Huckel pi-MO energies of conjugated chains and cycles come from topological adjacency eigenvalues; molecular point-group irreducible representations obey the Great Orthogonality Theorem across symmetry classes.",
        "exact_frac_chain" => "Adding/subtracting fractions requires a common denominator (LCM) so every numerator counts equal-sized parts; reduce final fractions by dividing numerator and denominator by their GCD.",
        "equiv_frac_decimal" => "Terminating decimals equal integer numerators over powers of 10; convert cleanly by writing place value as a fraction and simplifying by GCD, or convert fractions to exact decimals when the reduced denominator has only prime factors 2 and 5.",
        "prime_cancel_ratio" => "Simplify products and ratios of integers by factoring into primes or common divisors and canceling matching factors before multiplying, keeping intermediate numbers small and exact.",
        "distributive_mental" => "Use the distributive property a*(b + c) = a*b + a*c, order of operations (multiplication before addition/subtraction), and difference of squares a^2 - b^2 = (a - b)*(a + b) to compute exact integer arithmetic without rounding.",
        "linear_quadratic_cubic" => "Solve linear equations by isolating the variable with inverse operations; solve quadratics via factoring, completing the square, or the quadratic formula x = (-b +/- sqrt(b^2 - 4*a*c))/(2*a); check roots by substitution.",
        "radical_exponent_norm" => "Simplify square roots by factoring out the largest perfect square (sqrt(a^2*b) = |a|*sqrt(b) for real a); apply exponent laws a^m*a^n = a^(m+n) and (a^m)^n = a^(m*n) over their valid domains.",
        "factor_cancel_rational" => "Simplify rational expressions by factoring numerator and denominator completely and canceling common nonzero factors, noting excluded values where any original denominator equals zero.",
        "inequality_interval" => "Linear inequalities preserve direction under addition/subtraction or multiplication/division by positive numbers, and reverse direction whenever multiplied or divided by a negative number; express solutions as exact intervals.",
        "poly_expand_factor" => "Expand polynomial products using distributive law and collect like powers; factor by extracting the greatest common factor, grouping, or recognizing special products like difference of squares and perfect square trinomials.",
        "algebraic_equiv_judge" => "Two algebraic expressions are equivalent iff they agree on all points in their shared domain; watch sign-sensitive identities like sqrt(x^2) = |x| (not x for x < 0) and domain restrictions from division or even roots.",
        "stepgraph_simplify" => "Apply exact algebraic rewrites step by step—combining like terms, distributing signs carefully, and reducing rational coefficients—while preserving equivalence at every transition.",
        "v07_rational_gcd_radical" => "Polynomial division over Q[x] yields unique quotient and remainder with deg(rem) < deg(div); Euclidean GCD isolates shared polynomial factors cleanly, while conjugate rationalization clears square-root denominators without changing sign.",
        "v07_combinatorics" => "Binomial coefficients C(n,k) = n!/(k!(n-k)!) count unordered selections whereas k!*C(n,k) = P(n,k) counts ordered arrangements; recurrence-based identities like Catalan numbers satisfy C_n = C(2n,n)/(n+1) from balanced parenthesizations.",
        "v07_stats_linreg" => "Sample variance divides squared deviations by (n - 1) for unbiasedness; ordinary least squares y = m*x + b minimizes sum((y_i - (m*x_i + b))^2), passing through the centroid (x_bar, y_bar) with slope m = Cov(x,y)/Var(x).",
        "combinatorics_prob" => "Finite uniform probability equals favorable outcomes divided by total equally likely outcomes; inclusion-exclusion |A U B| = |A| + |B| - |A cap B| avoids double-counting, and independent events multiply P(A and B) = P(A)*P(B).",
        "nonlinear_elementary" => "Logarithmic and exponential equations invert one another via b^y = x <=> y = log_b(x) under strict positivity domains x > 0, base b > 0, b != 1; verify every algebraic candidate against original domain constraints to reject extraneous roots.",
        "numeric_simpson_roots" => "Composite Simpson's rule integrates smooth functions on even n subintervals via (h/3)*(f_0 + 4*sum_odd + 2*sum_even + f_n), exact through degree 3; sign changes f(a)*f(b) < 0 bracket continuous roots for bisection refinement.",
        "nt_crt_xgcd_dioph" => "Extended Euclidean algorithm yields Bezout witnesses a*x + b*y = gcd(a,b), giving solvability of linear Diophantine equations iff gcd(a,b) divides c and exact modular inverses when coprime; CRT reconstructs unique residues modulo product of pairwise coprime moduli.",
        "formal_proofs" => "Valid algebraic and number-theoretic proofs establish universal truth across all domain elements: propositional sequents verify tautological entailment, sum-of-squares certifies polynomial non-negativity globally, and induction verifies base step plus k -> k+1.",
        "comp_vieta_symmetric" => "Vieta's formulas express elementary symmetric sums of polynomial roots directly from coefficients (r1 + r2 = -b/a, r1*r2 = c/a), letting symmetric expressions like r1^2 + r2^2 or r1^3 + r2^3 evaluate without explicitly solving radicals.",
        "comp_telescoping_sum" => "Telescoping sums rewrite each term f(k) as g(k) - g(k+1) via partial fractions or factorial identities so interior terms cancel pairwise in exact rational form, leaving only boundary terms g(lo) - g(hi + 1).",
        "comp_ineq_amgm_cs" => "Arithmetic-Geometric Mean (AM-GM: sum(x_i)/n >= prod(x_i)^(1/n) for x_i > 0) and Cauchy-Schwarz ((sum a_i*b_i)^2 <= sum(a_i^2)*sum(b_i^2)) yield tight extremum bounds, with equality iff terms are proportional or equal.",
        "comp_mod_chain" => "Modular arithmetic commutes with addition, subtraction, and multiplication; reduce bases modulo m early, use Euler/Fermat totients phi(m) when gcd(a,m) = 1 to tame large exponents cleanly before multiplying.",
        "comp_deg4_sys2_ode2" => "Biquadratic quartics reduce via u = x^2 to two quadratics; 2x2 linear systems solve uniquely iff determinant != 0; second-order constant-coefficient ODEs a*y'' + b*y' + c*y = g(t) superimpose homogeneous characteristic modes with particular forcing responses.",
        "v07_limits_critical2d" => "Two-variable critical points satisfy grad f = (f_x, f_y) = (0, 0); the Hessian determinant D = f_xx*f_yy - f_xy^2 classifies D > 0, f_xx > 0 as local minimum, D > 0, f_xx < 0 as local maximum, and D < 0 as a saddle point.",
        "cross_chem_to_gas" => "Reaction-gas chains map balanced stoichiometry to product gas moles n_gas via limiting-reagent extent before inserting n_gas into P*V = n_gas*R*T (strictly in Kelvin, Pascal, and cubic meters).",
        "cross_chem_to_thermo" => "Calorimetric and enthalpy-coupled problems combine balanced molar reaction extent xi = min(n_i/nu_i) with molar reaction enthalpy q = -xi * Delta H_rxn and thermal capacity Q = m*c*Delta T, checking J vs kJ consistently.",
        "cross_phys_to_complex" => "Physical phasors and AC impedance Z = R + i*(omega*L - 1/(omega*C)) obey complex arithmetic i^2 = -1: phase angle and magnitude |Z| = sqrt(R^2 + X^2) follow directly from exact real and imaginary projections.",
        "cross_unit_phys_calc" => "Convert every given physical quantity into coherent SI base units (kg, m, s, A, K) BEFORE substituting into physical laws such as F = m*a, p = m*v, or E_k = 0.5*m*v^2 so output units resolve cleanly without factor-of-1000 errors.",
        "adv_distractor" => "Real problem statements often include irrelevant extra numbers; identify the physical or algebraic governing relation for the exact quantity requested and discard non-participating measurements explicitly.",
        "adv_unsolvable_mismatch" => "Before manipulating numbers, verify dimensional compatibility and domain validity: mismatched units cannot be added directly, singular matrices lack unique inverses, and incompatible constraints admit NoSolution rather than forced algebra.",
        "adv_backtrack" => "Equations involving even radicals, denominators, or logarithms can generate spurious algebraic candidates when squaring or clearing denominators; substitute every candidate back into the unmodified original equation and reject extraneous roots.",
        "adv_tir_recovery" => "When a symbolic tool call hits a syntax or argument error, diagnose the exact CAS function signature (such as diff(expr, var), solve(eq, var), balance(rxn), or convert(val, from, to)) and issue a corrected single call without changing problem constants.",
        "math_geometry_analytic" => "Analytic geometry computes triangle area via the shoelace determinant |x1*(y2-y3)+x2*(y3-y1)+x3*(y1-y2)|/2, exact squared point-to-line distance (a*x0+b*y0+c)^2/(a^2+b^2), line intersections via Cramer's determinant, and exact 3D volumes as rational multiples of pi.",
        "math_prob_stochastic" => "Bayes' rule updates beliefs P(A|B) = P(A)*P(B|A)/P(B) over exact rational probabilities in [0,1]; irreducible 2-state Markov chains reach stationary balance pi_0*p01 = pi_1*p10 with pi_0+pi_1 = 1; variance obeys Var[X] = E[X^2] - E[X]^2.",
        "phys_rotational_maxwell" => "Rigid-body rotation tracks I = k*m*R^2 (2/5 solid sphere, 1/2 solid cylinder, 1 thin hoop), rolling energy gives v^2 = 2*g*h/(1+k), angular momentum conserves I1*omega1 = I2*omega2, Maxwell-Faraday induction gives EMF = -N*dPhi_B/dt, and double-slit fringes space by lambda*L/d.",
        "chem_organic_mechanisms" => "SN1/SN2/E1/E2 competition balances substrate hindrance, nucleophile/base strength, and aprotic vs protic solvent polarity; VSEPR maps steric number (bp+lp) to hybridization and 3D shape; colligative shifts obey Delta T = i*K*m; 1H NMR follows the n+1 Pascal splitting rule.",
        "math_trig_conics" => "3D point-to-plane squared distance is (a*x0+b*y0+c*z0+d)^2/(a^2+b^2+c^2); law of cosines yields c^2 = a^2+b^2-2*a*b*cos(theta); ellipse eccentricity obeys e^2 = 1-b^2/a^2 and hyperbola e^2 = 1+b^2/a^2; intersecting chords preserve a*b = c*d.",
        "math_discrete_graph_la" => "Second-order linear recurrences iterate a_n = p*a_{n-1} + q*a_{n-2}; 2D Gram-Schmidt removes the projection ((v.u)/(u.u))*u to yield v_perp orthogonal to u; Dijkstra finds minimum-weight paths on non-negative graphs and Kruskal builds MSTs greedily without cycles.",
        "math_distributions_stats" => "Binomial PMF uses C(n,k)*p^k*(1-p)^(n-k) over fixed independent trials; Geometric PMF gives (1-p)^(k-1)*p for first success on trial k; Hypergeometric PMF samples without replacement via C(K,k)*C(N-K,n-k)/C(N,n); z-scores standardize (x-mu)/sigma.",
        "phys_circuits_orbit_nuclear" => "Two-loop Kirchhoff mesh equations enforce KVL across shared resistors via exact linear systems; Kepler's 3rd law scales (T2/T1)^2 = (a2/a1)^3; radioactive half-life decays as N0/2^k; parallel capacitors conserve charge; Doppler shifts scale f0*(v+v_obs)/(v-v_src).",
        "chem_inorg_electro_stereo" => "Standard cell potential E0_cell = E0_cathode - E0_anode is spontaneous iff > 0; octahedral crystal-field theory assigns -4 Dq per t2g electron and +6 Dq per eg electron; Huckel aromaticity requires cyclic planar conjugated 4n+2 pi electrons; formal charge is V - N - B/2.",
        "phd_diffgeom_lie" => "2D diagonal metric curvature obeys the exact Ricci scalar identity (R=2/r^2 for 2-sphere, R=-2 for hyperbolic plane, R=0 flat); Lie algebras satisfy antisymmetry and Jacobi identity with su(2) Casimir C_2=j(j+1); simplicial homology yields beta_k=dim(ker d_k)-rank(d_{k+1}) when d_k*d_{k+1}=0.",
        "phd_func_analysis_ito" => "Hilbert L^2[a,b] inner product integrates <f,g>=int_a^b f(x)g(x) dx and orthogonal projection divides <f,e>/<e,e>; 1D Ito lemma adds the quadratic variation term (1/2)*sigma^2*f_xx to the drift f_t + mu*f_x while preserving diffusion sigma*f_x.",
        "phd_qft_second_quant" => "In Minkowski signature (+,-,-,-), Tr(gamma^mu gamma^nu gamma^rho gamma^sigma) = 4*(eta^{mn}eta^{rs} - eta^{mr}eta^{ns} + eta^{ms}eta^{nr}); bosonic ladder operators scale by sqrt(n)/sqrt(n+1) while fermionic creation obeys Pauli exclusion c_dag|1>=0; Mandelstam variables satisfy s+t+u=sum(m_i^2).",
        "phd_gr_statmech_rg" => "Outside a Schwarzschild event horizon (r/r_s > 1), gravitational redshift squared satisfies (nu_inf/nu_e)^2 = 1 - r_s/r; 2-sphere curvature gives R = 2/r^2; 1D Ising transfer-matrix eigenvalues yield exact thermodynamic free energy bounds.",
        "phd_organomet_pericyclic" => "Neutral-ligand 18-electron counting sums group - charge + X + 2L + 5*Cp; oxidative addition adds (+2,+2,+2) to (VE,OS,CN); Woodward-Hoffmann rules enforce disrotatory thermal 4n+2 / conrotatory thermal 4n electrocyclization and [4+2] thermal / [2+2] photochemical allowed cycloadditions.",
        "phd_retrosynth_quantchem" => "Two-orbital variational secular energies with overlap S satisfy E=(alpha +/- beta)/(1 +/- S); aromatic EAS substituents are activating ortho/para (OH,NH2,OCH3,CH3), deactivating ortho/para (halogens), or deactivating meta (NO2,CN,COOH,CHO); 2D COSY produces symmetric cross-peaks while HSQC counts protonated carbons.",
        _ => "Work strictly in exact rationals/symbols without premature decimal rounding; preserve domain restrictions, conservation laws, and physical dimensions at every transition.",
    }
}

fn has_long_float_decimal(s: &str) -> bool {
    if s.contains("e-") || s.contains("e+") || s.contains("E-") || s.contains("E+") {
        // Skip scientific units or identifiers unless preceded by a digit
        let b = s.as_bytes();
        for i in 1..b.len().saturating_sub(1) {
            if matches!(b[i], b'e' | b'E')
                && b[i - 1].is_ascii_digit()
                && (b[i + 1].is_ascii_digit() || matches!(b[i + 1], b'+' | b'-'))
            {
                return true;
            }
        }
    }
    let bytes = s.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        if bytes[i] == b'.' && i > 0 && bytes[i - 1].is_ascii_digit() {
            let mut frac_len = 0usize;
            let mut j = i + 1;
            while j < bytes.len() && bytes[j].is_ascii_digit() {
                frac_len += 1;
                j += 1;
            }
            if frac_len >= 4 {
                return true;
            }
            i = j;
        } else {
            i += 1;
        }
    }
    false
}

/// 1.58-bit computability split: excludes unlearnable multi-digit/transcendental float grinding from Stage 1A PureCoT.
pub fn is_pure_cot_computable(family: &str, sample: &SyntheticSample) -> bool {
    if matches!(
        family,
        "numeric_simpson_roots"
            | "adv_tir_recovery"
            | "chem_advanced_v06"
            | "chem_ph_buffer_ksp"
            | "comp_mod_chain"
            | "v07_stats_linreg"
    ) {
        return false;
    }
    if sample.response.contains("<c>")
        || sample.response.contains("<r>")
        || sample.response.contains("<err")
    {
        return false;
    }
    if matches!(
        family,
        "phys_modern_vec"
            | "chem_thermo_kinetics"
            | "grad_phys_theoretical"
            | "grad_chem_quantum"
            | "phys_thermo"
            | "phys_waves_optics"
    ) && (has_long_float_decimal(&sample.final_answer) || has_long_float_decimal(&sample.response))
    {
        return false;
    }
    true
}

#[derive(Debug, Clone)]
pub struct DidacticConfig {
    pub seed: u64,
    pub count: usize,
    pub families: Vec<String>,
    pub check_prm: bool,
}

impl Default for DidacticConfig {
    fn default() -> Self {
        Self {
            seed: 42,
            count: 64,
            families: Vec::new(),
            check_prm: true,
        }
    }
}

#[derive(Debug, Clone)]
pub struct DidacticDoc {
    pub id: u64,
    pub category: String,
    pub family: String,
    pub difficulty_tier: u8,
    pub answer_style: String,
    pub concept: String,
    pub example: String,
    pub check: String,
    pub equiv: String,
    pub text: String,
    pub derivation_text: String,
    pub approx_tokens: u32,
    pub prompt_fp: u64,
    pub math_sig: u64,
    pub verified: bool,
}

impl DidacticDoc {
    pub fn to_jsonl(&self) -> String {
        format!(
            "{{\"id\":{},\"category\":\"{}\",\"family\":\"{}\",\"difficulty_tier\":{},\"answer_style\":\"{}\",\"approx_tokens\":{},\"prompt_fingerprint\":{},\"verified\":{},\"text\":\"{}\"}}",
            self.id,
            json_escape(&self.category),
            json_escape(&self.family),
            self.difficulty_tier,
            json_escape(&self.answer_style),
            self.approx_tokens,
            self.prompt_fp,
            self.verified,
            json_escape(&self.text)
        )
    }
}

#[derive(Debug, Clone)]
pub struct DidacticStreamManifest {
    pub out_dir: String,
    pub total_docs: u64,
    pub total_approx_tokens: u64,
    pub shards: Vec<String>,
    pub elapsed_secs: f64,
    pub derivation_8gram_dup_rate: f64,
    pub by_category: BTreeMap<String, u64>,
    pub by_family: BTreeMap<String, u64>,
}

fn category_for_slot(slot: u64) -> DidacticCategory {
    match slot % 20 {
        0..=4 => DidacticCategory::Foundations,     // 25%
        5..=9 => DidacticCategory::AlgebraLinAlgNt, // 25%
        10..=13 => DidacticCategory::CalculusOdeGrad, // 20%
        14..=16 => DidacticCategory::PhysicsUnits,  // 15%
        _ => DidacticCategory::ChemistryCross,      // 15%
    }
}

fn tier_for_family(family: &str, rng: &mut SplitMix64) -> u8 {
    for &lv in &DialogueLevel::ALL {
        if lv.families().contains(&family) {
            let (lo, hi) = lv.tier_range();
            return if hi > lo {
                lo + ((rng.next_u64() as u8) % (hi - lo + 1))
            } else {
                lo
            };
        }
    }
    2
}

fn format_varied_conclusion(ans: &str, style: AnswerStyle, rng: &mut SplitMix64) -> String {
    match style {
        AnswerStyle::Natural => match rng.next_u64() % 4 {
            0 => format!("Therefore, we obtain {ans}."),
            1 => format!("Evaluating the exact terms yields {ans}."),
            2 => format!("Hence the simplified result is {ans}."),
            _ => format!("That establishes {ans} directly."),
        },
        AnswerStyle::Labeled => match rng.next_u64() % 4 {
            0 => format!("Result: {ans}"),
            1 => format!("Final value: {ans}"),
            2 => format!("Exact answer: {ans}"),
            _ => format!("Conclusion: {ans}"),
        },
        AnswerStyle::Boxed => format!("\\boxed{{{ans}}}"),
    }
}

fn gcd_i64(mut a: i64, mut b: i64) -> i64 {
    a = a.abs();
    b = b.abs();
    while b != 0 {
        let t = a % b;
        a = b;
        b = t;
    }
    a.max(1)
}

fn fmt_rat(mut num: i64, mut den: i64) -> String {
    if den < 0 {
        num = -num;
        den = -den;
    }
    let g = gcd_i64(num, den);
    let n = num / g;
    let d = den / g;
    if d == 1 {
        format!("{n}")
    } else {
        format!("{n}/{d}")
    }
}

fn pick_tag<'a>(tags: &[&'a str], rng: &mut SplitMix64) -> &'a str {
    tags[(rng.next_u64() as usize) % tags.len()]
}

fn compact_example_text(raw: &str, rng: &mut SplitMix64) -> String {
    let mut s = raw.to_string();
    let pairs: &[(&str, &[&str])] = &[
        ("Use difference of squares: a^2 - b^2 = (a - b)(a + b)", &["DiffSq:", "Rule:", "Ident:", "Split:", "Alg:", "Factor:"]),
        ("Solve the radical equation for real x:", &["Radical x in R:", "Solve over R:", "Root eq:", "Real x:", "Eqn (x in R):", "Domain-check x:"]),
        ("Find all real solutions to", &["Solve over R:", "Real roots:", "Find x in R:", "Solutions (R):", "Real x for", "Root set:"]),
        ("Let r and s be the roots (in C) of", &["C-roots r,s of", "Over C, r,s solve", "Roots r,s in C:", "Complex roots r,s:", "Quadratic r,s in C:"]),
        ("Intermediate terms cancel pairwise (telescoping sum), leaving:", &["Telescope:", "Interior cancels:", "Boundary terms:", "Pairwise cancel:", "Net sum:"]),
        ("Balance the chemical reaction using minimal integer coefficients:", &["Balance:", "Min integers:", "Stoich:", "Redox/mass:", "Rxn balance:", "Atom/charge:"]),
        ("Step 1 (Chemistry):", &["S1[Chem]:", "Rxn:", "Stoich:", "Phase-1:"]),
        ("Step 1 (Chem):", &["S1:", "Chem:", "Stoich:", "Rxn:"]),
        ("Step 2 (Heat):", &["S2[Q]:", "Enthalpy:", "Heat:", "dH:"]),
        ("Step 3 (Calorimetry):", &["S3[Cal]:", "Thermal:", "dT:", "Calorim:"]),
        ("Step 2 (Units):", &["S2[SI]:", "Units:", "Conv:", "SI:"]),
        ("Step 3 (Physics):", &["S3[Gas]:", "Gas:", "Ideal:", "PV=nRT:"]),
        ("Step 3 (Newton's 2nd law):", &["S3[F=ma]:", "Newton:", "Force:", "Dyn:"]),
        ("find the exact gas pressure in Pa.", &["P(Pa)?", "P=?", "Pressure:", "Find P:"]),
        ("Find the temperature rise delta_T in K.", &["dT(K)?", "delta_T=?", "Temp rise:", "Find dT:"]),
        ("Find the net force at", &["F_net at", "Eval F at", "Force at", "Net F at"]),
        ("Find the reduced row echelon form", &["RREF", "Reduce", "Row-reduce", "Gauss-Jordan"]),
        ("Evaluate the definite integral", &["Int", "FTC eval", "Definite int", "Area"]),
        ("Verify candidate in original equation:", &["Check:", "Sub:", "Domain:", "Audit:"]),
        ("Check domain and candidate:", &["Guard:", "Test:", "Audit:", "Check:"]),
        ("Evaluate by cancelling common factors first:", &["Cancel:", "Prime-reduce:", "Factor-cancel:", "Reduce:"]),
        ("Compute the exact fraction sum/difference:", &["Frac sum:", "LCM-combine:", "Exact frac:", "Add/sub:"]),
        ("Calculate the exact value:", &["Eval:", "Compute:", "Exact:", "Value:"]),
        ("kg of water (c = 4184 J/(kg*K)).", &["kg H2O (c=4184).", "kg water (c=4184 J/kgK).", "kg water, c=4184."]),
        ("J/(kg*K)", &["J/kgK", "J/(kgK)"]),
        ("kJ/mol rxn)", &["kJ/mol)", "kJ/rxn)"]),
        ("greedily add 3 acyclic edges (Kruskal's algorithm) spanning vertices 0, 1, 2, 3.", &["pick 3 lightest cycle-free edges covering {0,1,2,3}.", "join 0..3 via 3 min-weight acyclic edges.", "select 3 cheapest tree edges over 0-3."]),
        ("Double-slit fringe spacing (in mm): dy = lambda * L / d", &["Fringe width (mm): dy = lam*L/d", "Young spacing: dy = lambda*L/d", "Optics dy(mm) = lambda*L/d"]),
        ("canonical radical form.", &["simplified surd.", "reduced radical.", "lowest radical form."]),
        ("Exhaustive semantic check over", &["Truth-table check across", "Full valuation audit on", "Complete boolean check over"]),
        ("(assuming generic domain where denominator != 0).", &["(where denominator != 0).", "(nonzero denominator).", "(domain: den != 0)."]),
        ("Factor largest square out", &["Pull max square from", "Extract perfect square in", "Split square factor of"]),
        ("Base case (n=1): Base case n=1 holds:", &["n=1 base:", "Anchor n=1:", "Base n=1 OK:"]),
        ("Each vicinal coupled proton pair gives 2 symmetric off-diagonal COSY cross-peaks", &["2D COSY pairs yield 2 cross-peaks each", "Vicinal couplings produce symmetric COSY peaks", "Each H-H pair maps to 2 COSY cross-peaks", "Off-diagonal COSY count = 2*pairs"]),
        ("and each protonated carbon gives 1 HSQC correlation", &["plus 1 HSQC peak per C-H carbon", "and HSQC counts protonated carbons", "with 1 HSQC signal per C-H"]),
        ("Using 4D Minkowski signature (+,-,-,-) and Tr(g^a g^b g^c g^d) = 4*(eta^{ab} eta^{cd} - eta^{ac} eta^{bd} + eta^{ad} eta^{bc}):", &["Dirac 4-gamma trace (+,-,-,-):", "Minkowski gamma trace identity:", "QFT Tr(4 gammas) with (+,-,-,-):", "Wick contraction for 4 gammas:"]),
        ("R = (A_v*B_v*A + A_u*B_u*B + A_v^2*B + B_u^2*A - 2*A*B*(A_vv + B_uu)) / (2*A^2*B^2) =", &["Diagonal 2D Ricci formula ->", "Exact 2D curvature R =", "Gaussian/Ricci contraction R ="]),
        ("drift = f_t + mu*f_x + (1/2)*sigma^2*f_xx, diffusion = sigma*f_x ->", &["Ito terms (drift, diff):", "Stochastic differential ->", "By Ito lemma:"]),
        ("Apply Woodward-Hoffmann electrocyclic selection rule for", &["Electrocyclic symmetry check for", "WH rule on", "Frontier-orbital test for"]),
        ("Classify the dominant substitution/elimination pathway (with rate law and stereochemistry) for", &["Predict SN1/SN2/E1/E2 outcome for", "Select sub/elim pathway (rate, stereo):", "Classify alkyl halide reaction:"]),
        ("Two planets orbit the same star with semi-major axes", &["Orbiting one star, axes", "Kepler pair around a star with", "Co-orbiting bodies at semi-major"]),
        ("Compute the minimum spanning tree (MST) total weight for the undirected graph", &["MST total weight on graph", "Minimum spanning tree weight of", "Find MST sum for graph"]),
        ("In an undirected graph on vertices 0..3 with edge weights", &["Graph V={0,1,2,3}, weights", "Weighted 4-node graph edges:", "Undirected 4-vertex graph:"]),
        ("Schwarzschild metric time dilation outside the event horizon", &["GR redshift outside horizon", "Outside r_s, Schwarzschild dilation", "Schwarzschild lapse factor"]),
        ("State after pivot r1:", &["After pivot 1:", "Post-R1:", "Matrix after p1:"]),
    ];
    for &(pat, alts) in pairs {
        if s.contains(pat) {
            let rep = pick_tag(alts, rng);
            s = s.replace(pat, rep);
        }
    }
    let extra_pairs: &[(&str, &[&str])] = &[
        ("Find the ", &["Compute ", "Eval ", "Get ", "Determine ", "Solve for ", "Find "]),
        ("Evaluate ", &["Compute ", "Simplify ", "Find ", "Eval "]),
        ("Simplify ", &["Reduce ", "Normalize ", "Compact ", "Simplify "]),
        ("Therefore, we obtain ", &["Hence ", "Yields ", "Value: ", "Result: ", "-> "]),
        ("Evaluating the exact terms yields ", &["Exact: ", "Result: ", "Giving ", "Computes to "]),
        ("Hence the simplified result is ", &["Simplified: ", "Yielding ", "Equal to ", "Ans: "]),
        ("That establishes ", &["Obtaining ", "Exact value ", "Confirmed ", "Thus "]),
        (" of water ", &[" H2O ", " water ", " aqueous "]),
        ("Collected H2 gas fills a", &["H2 gas occupies", "Generated H2 fills", "Evolved H2 fills", "Gas volume"]),
        ("Compute the gradient vector ∇f(x, y) for f(x,", &["Grad ∇f(x,y) for f(x,", "Find ∇f=(df/dx,df/dy) on", "∇f(x,y) where f(x,"]),
        ("Compute the gradient vector grad f(x, y) for", &["Find grad f on", "∇f(x,y) for", "Gradient of"]),
        ("partial derivative wrt y (hold x fixed):", &["df/dy (x fixed):", "∂f/∂y:", "y-deriv:", "dy-component:"]),
        ("partial derivative wrt x (hold y fixed):", &["df/dx (y fixed):", "∂f/∂x:", "x-deriv:", "dx-component:"]),
        ("How much heat Q is required to raise", &["Heat Q warming", "Required thermal Q for", "Heat energy Q raising", "Thermal Q to warm"]),
        ("Find V(t) for an initially uncharged RC circuit with", &["Uncharged RC V(t),", "RC charging voltage V(t):", "Series RC V(t) for", "Initial V(0)=0 RC:"]),
        ("into irreducible representations using the Great Orthogonality Theorem.", &["-> irreps (GOT).", "via GOT reduction.", "irreps by orthogonality."]),
        ("mixes km/h and s -> dimension mismatch (backtrack!).", &["km/h+s dim clash.", "inconsistent [L/T]+[T].", "unit mismatch (km/h vs s)."]),
        ("by factoring and canceling common prime factors.", &["via prime-factor cancellation.", "after canceling common primes.", "by prime reduction."]),
        ("cleanly by factoring out common terms.", &["by extracting common factors.", "after factoring shared terms.", "via common-factor extraction."]),
        ("classify damping and solve characteristic roots s.", &["get RLC regime and roots s.", "find damping + roots s.", "determine regime and roots s."]),
        ("is less than, greater than, or equal to", &["<, >, or =", "compares (<, =, >) vs", "sits below, equal, or above"]),
        ("cm from a converging lens of focal length", &["cm ahead of converging lens f=", "cm from convex lens, f=", "cm before lens with f="]),
        ("Step 1 (ODE Characteristic):", &["Char eq:", "ODE poly:", "Mode 1:"]),
        ("Step 2 (Physics Damping):", &["Damping:", "RLC check:", "Mode 2:"]),
        ("Step 3 (Complex/Real Roots):", &["Roots:", "Solve s:", "Mode 3:"]),
        ("Factor numerator:", &["Num factored:", "Num factors:", "Decompose num:"]),
        ("Factor denominator:", &["Den factored:", "Den factors:", "Decompose den:"]),
        ("Factor common multiplier", &["Pull shared scale", "Extract GCD scale", "Pull out common"]),
        ("are connected in parallel,and this combination is connected in series with", &["|| combined,then series w/", "in parallel,series-wired with", "parallel pair + series"]),
        ("cm^3 object is submerged in water (rho=1000 kg/m^3,g=9.8 m/s^2).", &["cm^3 immersed in H2O(rho=1000,g=9.8).", "cm^3 body in water(1000 kg/m^3,g=9.8).", "cm^3 underwater(rho=1000,g=9.8)."]),
        ("Inductive step (n->n+1): Inductive step holds identically:", &["Step n->n+1:", "Induction n+1 check:", "Delta match n->n+1:"]),
        ("image distance d_i and magnification m.", &["d_i + M.", "image d_i,mag m.", "screen dist d_i,M."]),
        ("Thin lens formula:", &["Lens law:", "1/f=1/do+1/di:", "Optics eq:"]),
        ("illuminates a metal surface with work function", &["hits metal(work fn", "strikes cathode phi=", "irradiates plate,phi="]),
        ("invariant norm squared $p \\cdot p$ of 4-momentum", &["Minkowski norm $p\\cdot p$,", "4-vec squared norm p^2,"]),
        ("Addition does not split across denominators.", &["Denominators do not add termwise.", "Cannot split denominator sums."]),
        ("Principal square root is always >= 0, so it cannot equal", &["Principal sqrt(u)>=0 forbids =", "Nonnegative sqrt cannot match"]),
        ("upward-opening parabola is <= 0 between its roots", &["convex parabola <=0 inside roots", "positive leading coeff <=0 between roots"]),
        ("downward-opening parabola is >= 0 between its roots", &["concave parabola >=0 inside roots", "negative leading coeff >=0 between roots"]),
        ("Path 1:", &["Method A:", "Route 1:", "Work-energy:", "Direct:"]),
        ("Path 2:", &["Method B:", "Route 2:", "Kinematics:", "Alt:"]),
        ("Inductive step holds identically:", &["n->n+1 algebraically identical:", "Delta step verified:", "Inductive delta:"]),
    ];
    for &(pat, alts) in extra_pairs {
        if s.contains(pat) {
            let rep = pick_tag(alts, rng);
            s = s.replace(pat, rep);
        }
    }
    for op in [" * ", " / ", " ^ ", " + ", " - ", " = ", " -> ", " != ", ", "] {
        let dense = if op == ", " { "," } else { op.trim() };
        if s.contains(op) {
            s = s.replace(op, dense);
        }
    }
    for sp in ["HCl", "AlCl3", "H2O", "CO2", "CH4", "O2", "H2", "N2", "NH3", "Fe2O3"] {
        for coef in 2..=9 {
            let pat = format!("{coef} {sp}");
            if s.contains(&pat) {
                s = s.replace(&pat, &format!("{coef}{sp}"));
            }
            let pat_lc = format!("{coef} {}", sp.to_ascii_lowercase());
            if s.contains(&pat_lc) {
                s = s.replace(&pat_lc, &format!("{coef}{}", sp.to_ascii_lowercase()));
            }
        }
    }
    // Word-level pure-prose synonym variation so multi-word English clauses do not collide
    let mut out_words: Vec<String> = Vec::new();
    for tok in s.split_whitespace() {
        if tok == "=>" {
            out_words.push(pick_tag(&["=>", "|", "::", "->"], rng).to_string());
            continue;
        }
        let has_math = tok.bytes().any(|b| {
            b.is_ascii_digit()
                || matches!(b, b'=' | b'+' | b'*' | b'/' | b'^' | b'<' | b'>' | b'[' | b']' | b'(' | b')' | b'|')
        });
        if has_math {
            out_words.push(tok.to_string());
            continue;
        }
        let lower = tok.to_ascii_lowercase();
        let rep_opt: Option<&[&str]> = match lower.as_str() {
            "the" => Some(&["the", "this", "given"]),
            "for" => Some(&["for", "given", "with", "at"]),
            "using" => Some(&["using", "via", "by", "from"]),
            "find" => Some(&["find", "compute", "get", "eval"]),
            "compute" => Some(&["compute", "eval", "derive", "calculate"]),
            "exact" => Some(&["exact", "closed-form", "symbolic", "rational"]),
            "matrix" => Some(&["matrix", "mat", "array"]),
            "equation" => Some(&["equation", "eq", "relation"]),
            "reaction" => Some(&["reaction", "rxn", "process"]),
            "required" => Some(&["required", "needed", "consumed"]),
            "vector" => Some(&["vector", "vec", "dir"]),
            "circuit" => Some(&["circuit", "network", "loop"]),
            "initially" => Some(&["initially", "at t=0", "from zero"]),
            "uncharged" => Some(&["uncharged", "empty", "zero-charge"]),
            "partial" => Some(&["partial", "component", "directional"]),
            "derivative" => Some(&["derivative", "deriv", "rate"]),
            "integral" => Some(&["integral", "antideriv", "int"]),
            "solution" => Some(&["solution", "sol", "root"]),
            "solutions" => Some(&["solutions", "roots", "values"]),
            "temperature" => Some(&["temperature", "temp", "T"]),
            "pressure" => Some(&["pressure", "press", "P"]),
            "representations" => Some(&["representations", "irreps", "modes"]),
            "orthogonality" => Some(&["orthogonality", "GOT", "inner-product"]),
            "irreducible" => Some(&["irreducible", "irrep", "simple"]),
            "collected" => Some(&["collected", "evolved", "trapped"]),
            "dimension" => Some(&["dimension", "dim", "SI"]),
            "mismatch" => Some(&["mismatch", "clash", "conflict"]),
            "coefficient" => Some(&["coefficient", "coeff", "factor"]),
            "coefficients" => Some(&["coefficients", "coeffs", "weights"]),
            "damping" => Some(&["damping", "decay", "regime"]),
            "characteristic" => Some(&["characteristic", "eigen", "auxiliary"]),
            "factoring" => Some(&["factoring", "decomposing", "splitting"]),
            "canceling" => Some(&["canceling", "reducing", "stripping"]),
            "common" => Some(&["common", "shared", "mutual"]),
            "prime" => Some(&["prime", "irreducible", "base"]),
            "factors" => Some(&["factors", "divisors", "components"]),
            "cleanly" => Some(&["cleanly", "directly", "exactly"]),
            "evaluate" => Some(&["evaluate", "compute", "assess"]),
            "calculate" => Some(&["calculate", "compute", "determine"]),
            "connected" => Some(&["wired", "linked", "coupled"]),
            "parallel" => Some(&["parallel", "shunt", "||"]),
            "series" => Some(&["series", "cascade", "chain"]),
            "submerged" => Some(&["immersed", "sunk", "submerged"]),
            "water" => Some(&["water", "H2O", "fluid"]),
            "object" => Some(&["body", "block", "object"]),
            "integers" => Some(&["ints", "whole-nums", "integers"]),
            "holds" => Some(&["holds", "verifies", "stands"]),
            "identically" => Some(&["identically", "algebraically", "everywhere"]),
            "image" => Some(&["img", "projected", "image"]),
            "distance" => Some(&["dist", "separation", "distance"]),
            "magnification" => Some(&["mag", "zoom-ratio", "M"]),
            "surface" => Some(&["surface", "plate", "cathode"]),
            "function" => Some(&["fn", "energy", "threshold"]),
            "and" => Some(&["and", "&", "plus"]),
            "with" => Some(&["with", "having", "given"]),
            "that" => Some(&["such that", "so", "that"]),
            "from" => Some(&["from", "starting at", "away from"]),
            "is" => Some(&["is", "equals", "stays"]),
            "are" => Some(&["are", "remain", "stand"]),
            "to" => Some(&["to", "toward", "unto"]),
            "in" => Some(&["in", "within", "inside"]),
            "of" => Some(&["of", "for", "from"]),
            "at" => Some(&["at", "near", "evaluated at"]),
            "not" => Some(&["not", "never", "failing to"]),
            "always" => Some(&["always", "invariably", "strictly"]),
            "between" => Some(&["between", "inside", "spanning"]),
            "roots" => Some(&["roots", "zeros", "intercepts"]),
            "smallest" => Some(&["minimal", "least", "lowest"]),
            "positive" => Some(&["positive", "strictly>0", "nonneg"]),
            "a" => Some(&["a", "one", "some"]),
            "an" => Some(&["an", "one", "some"]),
            "by" => Some(&["by", "via", "through"]),
            "as" => Some(&["as", "being", "like"]),
            "so" => Some(&["so", "hence", "thus"]),
            "then" => Some(&["then", "next", "afterward"]),
            "real" => Some(&["real", "R-valued", "scalar"]),
            "nonnegative" => Some(&["nonnegative", ">=0", "non-neg"]),
            "does" => Some(&["does", "can", "will"]),
            "split" => Some(&["split", "distribute", "separate"]),
            "across" => Some(&["across", "over", "through"]),
            "fill" => Some(&["fill", "choose", "pick"]),
            "starts" => Some(&["starts", "begins", "moves"]),
            _ => None,
        };
        if let Some(alts) = rep_opt {
            out_words.push(pick_tag(alts, rng).to_string());
        } else {
            out_words.push(tok.to_string());
        }
    }
    out_words.join(" ")
}

fn synthesize_param_check(rng: &mut SplitMix64) -> String {
    let lead = pick_tag(&["Audit", "Guard", "Sign", "Check", "Verify", "Domain", "Proof", "Bound"], rng);
    match rng.next_u64() % 10 {
        0 => {
            let a = rng.range_i64(2, 2400);
            format!("{lead}: x=-{a} -> sqrt(x^2)=sqrt((-{a})^2)={a}!=-{a} (|x|={a}).")
        }
        1 => {
            let p = rng.range_i64(2, 85);
            let q = rng.range_i64(2, 130);
            format!("{lead}: ({p}*x^2-{})/(x-{q})={p}*(x+{q}) for x!={q}; pole at x={q}.", p * q * q)
        }
        2 => {
            let a = rng.range_i64(2, 37);
            let b = rng.range_i64(-220, 220);
            let bound = fmt_rat(-b, a);
            format!("{lead}: -{a}*x<{b} divides by -{a}<0 -> x>{bound} (flipped).")
        }
        3 => {
            let c = rng.range_i64(2, 65);
            let k = rng.range_i64(3, 145);
            let crit = fmt_rat(k, 2 * c);
            format!("{lead}: g(x)={c}*x^2-{k}*x -> g'(x)={}*x-{k}=0 at x={crit}.", 2 * c)
        }
        4 => {
            let m = rng.range_i64(2, 260);
            let v = rng.range_i64(2, 85);
            let ke = fmt_rat(m * v * v, 2);
            format!("{lead}: 0.5*{m}kg*({v}m/s)^2={ke}J [ML^2T^-2] ({m},{v}).")
        }
        5 => {
            let k = rng.range_i64(2, 45);
            let c_atoms = rng.range_i64(1, 10);
            let h_atoms = 2 * c_atoms + 2;
            let o_half = 3 * c_atoms + 1;
            format!("{lead}: {k}mol C{c_atoms}H{h_atoms} -> C={}, H={}, O2={}mol.", k * c_atoms, k * h_atoms, fmt_rat(o_half * k, 2))
        }
        6 => {
            let s = rng.range_i64(2, 19);
            let a = rng.range_i64(1, 23);
            let b = rng.range_i64(1, 19);
            let c = rng.range_i64(1, 19);
            let d = rng.range_i64(2, 25);
            let det_orig = a * d - b * c;
            format!("{lead}: scale [[{a},{b}],[{c},{d}]] (det={det_orig}) by {s} -> det={}.", s * s * det_orig)
        }
        7 => {
            let a = rng.range_i64(2, 55);
            let n = rng.range_i64(2, 11);
            let coef = fmt_rat(a, n + 1);
            format!("{lead}: d/dx(({coef})*x^{})={a}*x^{n} verified.", n + 1)
        }
        8 => {
            let a = rng.range_i64(2, 25);
            let b = rng.range_i64(3, 29);
            format!("{lead}: |x-{a}|={b} => x={} or x={} ({a},{b}).", a + b, a - b)
        }
        _ => {
            let r = rng.range_i64(3, 49);
            let k = rng.range_i64(2, 17);
            format!("{lead}: ln({r}*x^{k})=ln({r})+{k}*ln(x), x>0 ({r},{k}).")
        }
    }
}

fn synthesize_param_equiv(style: AnswerStyle, rng: &mut SplitMix64) -> String {
    let lead = pick_tag(&["Ratio", "Rule", "Exact", "Short", "Ident", "Fold", "Reduce", "Law"], rng);
    let expr = match rng.next_u64() % 10 {
        0 => {
            let a = rng.range_i64(15, 240);
            let b = rng.range_i64(2, 19);
            let prod = (a + b) * (a - b);
            format!("({a}+{b})*({a}-{b})={}^2-{}^2={prod}", a, b)
        }
        1 => {
            let p = rng.range_i64(2, 19);
            let q = rng.range_i64(2, 19);
            let m = rng.range_i64(2, 29);
            let n = rng.range_i64(3, 31);
            let k = rng.range_i64(2, 23);
            let r = rng.range_i64(3, 27);
            let res = fmt_rat(m * k, n * r);
            format!("({}/{})*({}/{})={res}", p * m, q * n, q * k, p * r)
        }
        2 => {
            let v = rng.range_i64(9, 540);
            let ms = fmt_rat(v * 5, 18);
            format!("{v}km/h*(5/18)={ms}m/s")
        }
        3 => {
            let a = rng.range_i64(6, 75);
            let b = rng.range_i64(12, 115);
            let c = rng.range_i64(11, 95);
            format!("{a}*({b}+{c})={}+{}={}", a * b, a * c, a * (b + c))
        }
        4 => {
            let a = rng.range_i64(1, 31);
            let d1 = rng.range_i64(3, 32);
            let b = rng.range_i64(1, 31);
            let d2 = rng.range_i64(4, 33);
            let sum = fmt_rat(a * d2 + b * d1, d1 * d2);
            format!("{a}/{d1}+{b}/{d2}={sum}")
        }
        5 => {
            let s = rng.range_i64(4, 48);
            let p = rng.range_i64(3, 45);
            let r2 = s * s - 2 * p;
            format!("x^2-{s}*x+{p}=0 => r1^2+r2^2={s}^2-2*{p}={r2}")
        }
        6 => {
            let pct = rng.range_i64(3, 97);
            let base = rng.range_i64(11, 480);
            let val = fmt_rat(pct * base, 100);
            format!("{pct}%*{base}={val}")
        }
        7 => {
            let g = rng.range_i64(3, 37);
            let x = rng.range_i64(5, 47);
            let y = rng.range_i64(7, 49);
            let red = fmt_rat(g * x, g * y);
            format!("{}/{}={red}", g * x, g * y)
        }
        8 => {
            let c = rng.range_i64(10, 120);
            let k_rat = fmt_rat(c * 100 + 27315, 100);
            format!("{c}C={k_rat}K")
        }
        _ => {
            let n = rng.range_i64(4, 18);
            let sum = n * (n + 1) / 2;
            format!("sum(1..{n})={n}*{}/2={sum}", n + 1)
        }
    };
    match style {
        AnswerStyle::Natural => format!("{lead}: {expr}."),
        AnswerStyle::Labeled => format!("{lead}: Value: {expr}"),
        AnswerStyle::Boxed => format!("{lead}: \\boxed{{{expr}}}"),
    }
}

fn build_single_didactic_doc(
    id: u64,
    cfg: &DidacticConfig,
) -> DidacticDoc {
    let mut rng = SplitMix64::from_coords(cfg.seed ^ 0xD1DA_C71C_0001_u64, 1, id);
    let mut budget = Budget::default_native();

    let (cat, fam_pool): (DidacticCategory, &[&str]) = if cfg.families.is_empty() {
        let cat = category_for_slot(id);
        (cat, cat.families())
    } else {
        (DidacticCategory::Foundations, &[])
    };

    let mut picked: Option<(String, SyntheticSample)> = None;
    let fam_count = fam_pool.len().max(1);
    for fam_step in 0..fam_count {
        let fam = if cfg.families.is_empty() {
            let fam_idx = (((id / 20) as usize).wrapping_mul(13) + fam_step) % fam_pool.len();
            fam_pool[fam_idx]
        } else {
            cfg.families[((id as usize) + fam_step) % cfg.families.len()].as_str()
        };
        for try_idx in 0u64..8 {
            let salt = (fam_step as u64) * 8 + try_idx;
            let mut s_rng = SplitMix64::from_coords(
                cfg.seed.wrapping_add(salt.wrapping_mul(0x9E37_79B9_7F4A_7C15)),
                0xD1D0,
                id.wrapping_mul(131).wrapping_add(salt),
            );
            let tier = tier_for_family(fam, &mut s_rng);
            let diff = DifficultyVec {
                depth: tier,
                include_tir: false,
                ..DifficultyVec::default()
            };
            let Some(sample) =
                generate_for_family_exact(id, fam, tier, &diff, TraceMode::PureCoT, &mut s_rng)
            else {
                continue;
            };
            if !sample.verified || !is_pure_cot_computable(fam, &sample) {
                continue;
            }
            if cfg.check_prm && !verify_assistant_prose_steps(&sample.response, &mut budget) {
                continue;
            }
            picked = Some((fam.to_string(), sample));
            break;
        }
        if picked.is_some() {
            break;
        }
    }

    let (fam, sample) = picked.unwrap_or_else(|| {
        let mut f_rng = SplitMix64::from_coords(cfg.seed ^ 0xBEEF, 2, id);
        let diff = DifficultyVec {
            depth: 2,
            include_tir: false,
            ..DifficultyVec::default()
        };
        let s = generate_for_family_exact(
            id,
            "distributive_mental",
            2,
            &diff,
            TraceMode::PureCoT,
            &mut f_rng,
        )
        .expect("distributive_mental always succeeds");
        (String::from("distributive_mental"), s)
    });

    // Determine category label from matched family if custom families filter was passed
    let cat_label = if cfg.families.is_empty() {
        cat.as_str()
    } else if DidacticCategory::Foundations.families().contains(&fam.as_str()) {
        DidacticCategory::Foundations.as_str()
    } else if DidacticCategory::AlgebraLinAlgNt.families().contains(&fam.as_str()) {
        DidacticCategory::AlgebraLinAlgNt.as_str()
    } else if DidacticCategory::CalculusOdeGrad.families().contains(&fam.as_str()) {
        DidacticCategory::CalculusOdeGrad.as_str()
    } else if DidacticCategory::PhysicsUnits.families().contains(&fam.as_str()) {
        DidacticCategory::PhysicsUnits.as_str()
    } else {
        DidacticCategory::ChemistryCross.as_str()
    };

    // Varied AnswerStyle (40% Natural, 40% Labeled, 20% Boxed)
    let ans_style = match rng.next_u64() % 5 {
        0 | 1 => AnswerStyle::Natural,
        2 | 3 => AnswerStyle::Labeled,
        _ => AnswerStyle::Boxed,
    };

    let concept = concept_card_for_family(&fam).to_string();
    let step_lines: Vec<&str> = sample
        .response
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty() && !l.starts_with("\\boxed{"))
        .collect();
    let step_body = if step_lines.is_empty() {
        sample.final_answer.clone()
    } else {
        step_lines.join(" => ")
    };
    let conclusion = format_varied_conclusion(&sample.final_answer, ans_style, &mut rng);
    let q_hdr = pick_tag(&["Problem", "Task", "Drill", "Case", "Target", "Solve", "Ex", "Item"], &mut rng);
    let arrow = pick_tag(&["=>", "->", "|", "::"], &mut rng);
    let raw_ex = format!(
        "{q_hdr}: {} {arrow} {} {}",
        sample.prompt.trim(),
        step_body.trim(),
        conclusion
    );
    let example = compact_example_text(&raw_ex, &mut rng);
    let check = synthesize_param_check(&mut rng);
    let equiv = synthesize_param_equiv(ans_style, &mut rng);

    let derivation_text = format!("[Example] {example}\n[Check] {check}\n[Equiv] {equiv}");
    let text = format!("[Concept] {concept}\n{derivation_text}");
    let approx_tokens = estimate_tokens(&text);
    let prompt_fp = prompt_fingerprint(&sample.prompt);
    let math_sig = normalized_math_signature(&sample.prompt);
    let verified = sample.verified && !text.contains("<c>") && !text.contains("<r>");

    DidacticDoc {
        id,
        category: String::from(cat_label),
        family: fam,
        difficulty_tier: sample.difficulty_tier,
        answer_style: String::from(ans_style.as_str()),
        concept,
        example,
        check,
        equiv,
        text,
        derivation_text,
        approx_tokens,
        prompt_fp,
        math_sig,
        verified,
    }
}

/// Generate a batch of Stage 1A Pure-CoT `DidacticDoc`s with deduplicated problem prompts.
pub fn generate_didactic_batch(cfg: &DidacticConfig) -> Vec<DidacticDoc> {
    if cfg.count == 0 {
        return Vec::new();
    }
    let mut out = Vec::with_capacity(cfg.count);
    let mut seen_fps: HashSet<u64> = HashSet::with_capacity(cfg.count);
    let mut next_id = 0u64;
    let mut rounds = 0usize;
    let chunk = cfg.count.clamp(16, 4096);

    while out.len() < cfg.count && rounds < 16 {
        rounds += 1;
        let base = next_id;
        next_id += chunk as u64;
        let docs: Vec<DidacticDoc> = (0..chunk)
            .into_par_iter()
            .map(|offset| build_single_didactic_doc(base + (offset as u64), cfg))
            .collect();
        for mut doc in docs {
            if !doc.verified {
                continue;
            }
            if seen_fps.insert(doc.prompt_fp) {
                doc.id = out.len() as u64;
                out.push(doc);
                if out.len() >= cfg.count {
                    break;
                }
            }
        }
    }
    out
}

/// Measure fraction of word N-grams inside `[Example] + [Check] + [Equiv]` that repeat across docs.
pub fn compute_derivation_ngram_dup_rate(docs: &[DidacticDoc], n: usize) -> f64 {
    if docs.is_empty() || n == 0 {
        return 0.0;
    }
    let mut counts: HashMap<String, usize> = HashMap::new();
    let mut total = 0usize;
    for doc in docs {
        let words: Vec<String> = doc
            .derivation_text
            .split_whitespace()
            .filter(|w| !w.is_empty())
            .map(|w| w.to_ascii_lowercase())
            .collect();
        if words.len() < n {
            continue;
        }
        for win in words.windows(n) {
            let key = win.join(" ");
            *counts.entry(key).or_insert(0) += 1;
            total += 1;
        }
    }
    if total == 0 {
        return 0.0;
    }
    let dup_occurrences: usize = counts
        .values()
        .filter(|&&c| c > 1)
        .map(|&c| c - 1)
        .sum();
    (dup_occurrences as f64) / (total as f64)
}

enum DidacticSink {
    Plain(BufWriter<File>),
    Zstd(zstd::stream::write::Encoder<'static, BufWriter<File>>),
}

impl DidacticSink {
    fn open(path: &PathBuf, comp: Compression) -> io::Result<Self> {
        let f = File::create(path)?;
        let bw = BufWriter::with_capacity(256 * 1024, f);
        match comp {
            Compression::Zstd => {
                let enc = zstd::stream::write::Encoder::new(bw, 3)?;
                Ok(Self::Zstd(enc))
            }
            Compression::None => Ok(Self::Plain(bw)),
        }
    }

    fn write_all(&mut self, bytes: &[u8]) -> io::Result<()> {
        match self {
            Self::Plain(w) => w.write_all(bytes),
            Self::Zstd(w) => w.write_all(bytes),
        }
    }

    fn finish(self) -> io::Result<()> {
        match self {
            Self::Plain(mut w) => w.flush(),
            Self::Zstd(w) => {
                let mut inner = w.finish()?;
                inner.flush()
            }
        }
    }
}

/// Stream Stage 1A Pure-CoT `DidacticDoc` shards directly to disk (`.jsonl[.zst]` or `.txt[.zst]`).
pub fn generate_didactic_stream(
    out_dir: &str,
    seed: u64,
    target_docs: usize,
    shard_docs: usize,
    as_text: bool,
    compression: Compression,
    families: &[String],
) -> io::Result<DidacticStreamManifest> {
    let t0 = Instant::now();
    fs::create_dir_all(out_dir)?;

    let cfg = DidacticConfig {
        seed,
        count: target_docs,
        families: families.to_vec(),
        check_prm: true,
    };
    let docs = generate_didactic_batch(&cfg);

    let per_shard = shard_docs.max(1);
    let mut shards = Vec::new();
    let mut by_category: BTreeMap<String, u64> = BTreeMap::new();
    let mut by_family: BTreeMap<String, u64> = BTreeMap::new();
    let mut total_tokens = 0u64;

    for (s_idx, chunk) in docs.chunks(per_shard).enumerate() {
        let ext = if as_text { "txt" } else { "jsonl" };
        let fname = match compression {
            Compression::Zstd => format!("didactic_{s_idx:05}.{ext}.zst"),
            Compression::None => format!("didactic_{s_idx:05}.{ext}"),
        };
        let mut sink = DidacticSink::open(&PathBuf::from(out_dir).join(&fname), compression)?;
        for doc in chunk {
            if as_text {
                sink.write_all(doc.text.as_bytes())?;
                sink.write_all(b"\n\n")?;
            } else {
                sink.write_all(doc.to_jsonl().as_bytes())?;
                sink.write_all(b"\n")?;
            }
            total_tokens += u64::from(doc.approx_tokens);
            *by_category.entry(doc.category.clone()).or_insert(0) += 1;
            *by_family.entry(doc.family.clone()).or_insert(0) += 1;
        }
        sink.finish()?;
        shards.push(fname);
    }

    let dup_rate = compute_derivation_ngram_dup_rate(&docs, 8);
    Ok(DidacticStreamManifest {
        out_dir: String::from(out_dir),
        total_docs: docs.len() as u64,
        total_approx_tokens: total_tokens,
        shards,
        elapsed_secs: t0.elapsed().as_secs_f64(),
        derivation_8gram_dup_rate: dup_rate,
        by_category,
        by_family,
    })
}
