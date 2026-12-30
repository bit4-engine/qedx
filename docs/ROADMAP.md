# `qedx` Roadmap

## Phase 0 (`v0.1a`) — Foundation & Exact Core
- [x] Workspace structure (`crates/core`, `units`, `phys`, `chem`, `parse`, `verify`, `gen`, `wasm`, `py`, `cli`)
- [x] `qedx-core` (`#![no_std] + alloc`): SVO `ExactInt`/`ExactRat`, `BigInt`, hash-consed `ExprArena`, `Budget`, `Constraint`, `StepGraph`, bounded simplifier, independent `ProofKernel`
- [x] `qedx-units` (`#![no_std] + alloc`): 7D SI `DimVec`, exact affine conversions, `Quantity`
- [x] `qedx-parse` (`#![no_std] + alloc`): `Strict` + `Lenient` LaTeX parser, `Plain`/`LaTeX`/`Json`/`ChatMl` formatters
- [x] `qedx-cli` (`eval`, `convert`) + compiling workspace stubs + deterministic property tests & `wasm32` build

## Phase 1 (`v0.1b`) — Core Math, Physics & Chemistry Solvers
- [x] **Math v0.1**: GCD/LCM, prime factorization, modular arithmetic & Diophantine equations, 1st–3rd degree equations/inequalities, exact rational RREF / nullspace linear solver
- [x] **Physics v0.1**: CODATA constants, dimensional analysis proofs, 1D/2D kinematics, Newton mechanics, work-energy-momentum, DC Ohm/Kirchhoff `FormulaGraph` (with Multi-Path derivations)
- [x] **Chemistry v0.1**: Static 118-element periodic table, ion/hydrate formula parser, RREF/nullspace reaction & acidic/basic redox balancing, stoichiometry & limiting reagent

## Phase 2 (`v0.1c`) — Verification, Synthetic Factory, WASM & Python
- [x] **`qedx-verify`**: `is_equiv`, `is_equiv_qty` (sig-fig & tolerance), bounded expansion, sign-aware Schwartz-Zippel, 3-axis PRM (`soundness`, `progress`, `bridgeability`)
- [x] **`qedx-gen`**: Rayon deterministic backward generator, Multi-Path, Backtrack, Tool-Error-Recovery, Counterexample/Unsolvable, ChatML & JSONL exporters + Hard-Example Mining
- [x] **`qedx-wasm`**: `wasm-bindgen` stateful `<c>...</c>` TIR engine (`< 300 KiB` gzipped initial v0.1c target; expanded to `~450 KiB` gzipped with full PhD/TCB engines under `--profile wasm-release`)
- [x] **`qedx-py`**: C-ABI native bridge + Python `qedx` package for `sft_rlvr_6l.py` (with `pyproject.toml`)

## Phase 3 (`v0.2`) — Algebra, Proofs & Intermediate STEM
- [x] Polynomial factoring (`UniPoly::factor_over_q`), Euclidean division & GCD, log/exp/trig exact identities, combinatorics & discrete probability
- [x] Formal proofs & counterexamples: SOS polynomial non-negativity, Cauchy-Schwarz Lagrange gap, mathematical induction (`prove_sum_induction`), propositional logic (`prove_prop`)
- [x] Physics v0.2: Ideal gas (`PV=nRT`), Carnot efficiency, thin lens, Snell/TIR, hydrostatics/buoyancy, Coulomb & capacitor energy
- [x] Chemistry v0.2: Strong/weak acid quadratic pH, Henderson-Hasselbalch buffers, $K_{sp}$ solubility, Hess's Law via RREF/linear solver, $\Delta G = \Delta H - T\Delta S$, Nernst & 0/1/2-order kinetics

## Phase 4 (`v0.3`) — Calculus, Linear Algebra & Adaptive Curriculum
- [x] Symbolic differentiation (`diff`, `diff_n`), integration (elementary, u-substitution, by parts `integrate`, `definite_integral`), limits with L'Hôpital (`limit`), Taylor series (`taylor_series`), 1×1–3×3 eigenvalues (`characteristic_poly`, `eigenvalues`)
- [x] Physics ODEs: symbolic RC charging/discharging, simple harmonic oscillator ($m x'' + k x = 0$), exact RLC damping classification
- [x] Closed-loop adaptive RLVR curriculum (`qedx.rlvr.RLVRCurriculumLoop`) connecting `sft_rlvr_6l.py` rollouts and failure telemetry to `qedx-gen` + calculus TIR support

## Phase 5 (`v0.8.5`) — Graduate / Professor-Level STEM, Isolated LCF TCB & `Ball64`
- [x] **Physically Isolated LCF TCB (`crates/tcb` / `qedx-tcb`)**: Zero-dependency `#![no_std] + alloc` proof certificate checker (`PolyIdentity`, `SosNonNeg`, `DerivativeCheck`, `AntiderivativeCheck`, `IdealMembership`, `LinearSystemWitness`, `EigenpairWitness`, `EquationalChain`) sharing zero AST/rational/simplifier code with `qedx-core`
- [x] **Rigorous `Ball64` Interval Arithmetic (`crates/core/src/num/ball.rs`)**: Outward ULP rounding (`next_up`/`next_down`) with conservative transcendental error enclosures (`mid ± rad`) inside `#![no_std]` WASM
- [x] **Multivariate Calculus, Transforms & PDEs**: `curl`, `laplacian`, `directional_derivative`, Sylvester Hessian classification (`classify_hessian_sylvester`), 2D Lagrange multipliers (`lagrange_multipliers_2d`), symbolic `laplace` / `inv_laplace`, exact 2×2 matrix exponential `matrix_exp_2x2`, canonical 1D Heat / 1D Wave / 2D Laplace PDE modes with symbolic zero-residual checks (`solve_pde_mode`)
- [x] **Pure Math Graduate Core**: Reduced monic Gröbner bases & cofactor-certified ideal membership (`groebner_basis`, `ideal_membership_cert`), Cauchy residues & contour integrals (`residue_at_pole`, `contour_integral_real_axis`, `laurent_series`), finite fields $\mathbb{F}_p[x]$ & Sylow counts & Jordan Normal Form (`FpPoly`, `Permutation`, `sylow_counts`, `jordan_normal_form`), asymptotics & series convergence tests (`asymptotic_inf`, `series_convergence`)
- [x] **Theoretical Physics & Quantum/Physical Chemistry**: Symbolic `euler_lagrange`, Legendre `legendre_hamiltonian`, `poisson_bracket`, Pauli spin algebra (`ComplexMat2`), Minkowski inner products, canonical partition function $Z(\beta)$ (`canonical_partition_discrete`), Hückel MO (`huckel_mo`), exact GOT point-group reductions (`point_group_reduce` for $C_{2v}, C_{3v}, D_{2h}, D_{3h}, T_d, O_h$), Eyring transition-state kinetics (`eyring_rate_ball`)
- [x] **Proof-Carrying PRM & Tier 6–8 `grad` Curriculum**: Strategy-agnostic `score_proof_chain_tcb`, 26 stateless graduate/TCB/Ball TIR verbs, and 5 verified graduate families (`grad_multivar_vec`, `grad_transforms_pde`, `grad_pure_math`, `grad_phys_theoretical`, `grad_chem_quantum`) targetable via `curriculum="grad"` and `families=[...]`

## Phase 6 — 76-Family Research STEM, Lean 4 Bridge & 3-Round Adversarial Hardening
- [x] **65 → 70 → 76 Active Families (`L0..L6`)**: Added geometry/stochastic/rotational/Maxwell/organic engines (65), 12 STEM TIR verbs + Socratic/WhatIf arcs (70), and PhD research engines `tensor_gr.rs`, `analysis_ito.rs`, `qft_gr.rs`, `research_chem.rs` (`phd_research.rs`, 76 families)
- [x] **New `qedx-tcb` Proof Certificates**: Added `ChainComplexExactness` (full exactness over $\mathbb{Q}$: $d_k d_{k+1} = 0$ and $\operatorname{rank}(d_k) + \operatorname{rank}(d_{k+1}) = \operatorname{cols}(d_k)$, i.e., $\operatorname{im}(d_{k+1}) = \ker(d_k)$, dimension-capped `<= 128`) and `LieJacobiCheck` (structure constants antisymmetry + Jacobi identity, `n <= 16`)
- [x] **Lean 4 RLVR Bridge & Hybrid Corpus Pipeline**: Added `crates/py/python/qedx/lean_bridge.py` (`LeanVerifier` with depth-counting comment/string lexer, strict forbidden-token filter, single-theorem header check, safe `unavailable` fallback when `lean` is absent) and `build_hybrid_research_corpus.py`, verified with `exam_v2` oracle **76/76 families (`1.0 / 1.0 / 1.0`)**
- [x] **3-Round Adversarial Hardening Audit**: Exact `ricci_2d` sphere cancellation (`1/2`, `2/r^2`), DoS caps in `discrete_la.rs` (`MAX_GRAPH_NODES = 4096`, `MAX_GRAPH_EDGES = 65_536`) and `qedx-tcb`, interior-pole guard in `l2_inner_product_poly`, `STRICT_DOMAIN_VERBS` off-task guard in `qedx-verify` PRM, top-level semicolon splitting in `qedx-cli tir`, RLVR answer normalization (`0` oracle fails across 76×2×4 rollouts), and `dup8 < 0.01` across seeds in `didactic.rs`
- [x] **Deep STEM Hardening & Edge-Case Closure**: Shared algebraic/32-interval pole guard (`check_integrand_poles_on_interval`) across `definite_integral` and `l2_inner`; adaptive narrow-domain probing, constant implicit-complex evaluation (`sqrt(-4) == 2*i`), and `StrictDomain` transcendental pole checks in `qedx-verify`; general symmetric 2D–4D (off-diagonal) Christoffel/Ricci/Einstein tensors, `CustomLieAlgebra`, and built-in 8D `su(3)` Gell-Mann algebra (`tensor_gr.rs`); momentum-slashed / $\gamma^5$ / 6-index Dirac traces & multi-mode bosonic Wick normal ordering (`qft_gr.rs`); `#![no_std]` `MolGraph` SMILES reactions, sphere-by-sphere CIP `R/S`/`E/Z` stereochemistry (`mol_graph.rs`), and extended $\eta^3$-allyl/$\eta^6$-arene/M–M electron counting; 9 new TIR verbs + `STRICT_DOMAIN_VERBS` guards + deeper 6-family L6 traces; hardened POSIX-rlimit / heartbeat-capped `LeanVerifier` sandbox verified live against Lean 4
