<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
  <img alt="qedx" src="assets/logo-light.svg" width="184" height="52" />
</picture>

**Exact STEM Computation, Proof-Carrying StepGraphs, and Microsecond RLVR/PRM Verification.**

Designed for [Bit4](https://github.com/bit4-engine) training and live zero-KV browser inference, `qedx` replaces floating-point drift and slow Python CAS bottlenecks with a deterministic, fuel-bounded Rust engine across **Mathematics, Physics, and Chemistry** (**76 active families** across `L0..L6` from arithmetic to graduate/PhD research STEM), compiling down to a **480.3 KiB gzipped WebAssembly** sandbox (`1,499.41 kB` raw / `491.82 kB` gzip).

---

## Core Guarantees

- **Zero Floating-Point Drift & `Ball64`/`WideBall` Enclosures:** Arbitrary-precision SVO `BigInt` / `BigRational` (`ExactInt`, `ExactRat`) and exact algebraic radicals/constants ($\sqrt{n}, \pi, e, i$) ensure `0.1 + 0.2 = 3/10`, paired with outward-ULP `Ball64` interval arithmetic (`mid ± rad`) and a 24-byte `#![no_std]` `WideBall { mid, rad, exp2 }` wide-exponent ball, Herbie-style symbolic pre-pass, Sterbenz exact zero, and full IEEE-754 binary64 `exp_f64`/`sqrt_f64`.
- **Fuel-Bounded `#![no_std]` Arena AST:** Hash-consed `ExprArena` with deterministic `Budget` limits prevents runaway polynomial blowups and guarantees total memory safety (`#![forbid(unsafe_code)]` across core, TCB, and domain crates).
- **Isolated LCF TCB (`qedx-tcb`) + `StepGraph` / `ProofKernel`:** Every algebraic rewrite records its `RuleId`, side-conditions (`ConstraintSet`), cost, and multi-tier verbosity (`Compact`, `Standard`, `Pedagogic`), audited by `verify_graph`, while zero-dependency `qedx-tcb` independently checks proof certificates (`PolyIdentity`, `SosNonNeg`, `DerivativeCheck`, `AntiderivativeCheck`, `IdealMembership`, `LinearSystemWitness`, `EigenpairWitness`, `EquationalChain`, `DerivationChain`, `ChainComplexExactness`, `LieJacobiCheck`).
- **Anti-Reward-Hacking RLVR & TIR-Native PRM (`qedx-verify`):** Sign-aware Schwartz–Zippel + bounded symbolic equivalence rejects false domain collapses (e.g., $\sqrt{x^2} \not\equiv x$), while `score_math_steps_grounded` and `STRICT_DOMAIN_VERBS` guard `<c>...</c><r>...</r>` TIR scoring against off-task hijacks (`OffTask = 0.0`, wrong-final cap `<= 0.02`) and pinpoint `first_error_step`.
- **Zero-Poisoning Synthetic Data Factory (`qedx-gen`) & Lean 4 Bridge:** Deterministic `(seed, shard_id)` Rayon backward generator across **76 active families (`L0..L6`)** emitting Multi-Path solutions, Backtrack self-corrections, clean single-call TIR traces, Socratic/WhatIf dialogues, and formal proofs/refutations in ChatML and JSONL—with `exam_v2` oracle **76/76 (`1.0 / 1.0 / 1.0`)** and an optional `LeanVerifier` RLVR bridge (`crates/py/python/qedx/lean_bridge.py`).
- **Full STEM & Graduate Coverage (`L0..L6`):**
  - **Mathematics:** Number theory (CRT, Diophantine, Miller–Rabin/Pollard-rho), exact RREF linear algebra & eigenvalues/JNF, degree 1–3 solving, factoring over $\mathbb{Q}$, symbolic calculus with algebraic/interval pole detection, Gröbner bases, Cauchy residues, $\mathbb{F}_p[x]$ & Sylow counts, propositional logic, SOS/induction proofs, **Itô calculus / $L^2$ inner products / Betti homology (`analysis_ito`)**, and **general 2D–4D off-diagonal Ricci/Einstein tensors & 8D `su(3)` / custom Lie algebras (`tensor_gr`)**.
  - **Physics (`qedx-units`, `qedx-phys`):** 7D SI `DimVec([i8; 7])` dimensional proofs, affine temperature scales (`°C`/`°F`/`K`), CODATA constants, Multi-Path `FormulaGraph`, thermodynamics/optics/fluids/EM, symbolic RC/RLC/SHO ODEs, Euler–Lagrange/Hamiltonian/Poisson brackets, and **momentum-slashed / $\gamma^5$ / 6-index Dirac traces, multi-mode bosonic Wick normal ordering, Lorentz boosts, and GR metrics (`qft_gr`)**.
  - **Chemistry (`qedx-chem`, `research_chem`, `mol_graph`):** 118-element periodic table, hydrate/ion parsing, RREF reaction & half-cell redox balancing, stoichiometry, weak-acid/buffer/Ksp equilibria, Hess's Law / Gibbs / Nernst / kinetics, Hückel MO, point-group reductions, Eyring rates, **extended organometallic ($\eta^3$-allyl, $\eta^6$-arene, M–M) / pericyclic Woodward–Hoffmann rules**, a **`#![no_std]` `MolGraph` SMILES reaction & CIP `R/S`/`E/Z` stereochemistry engine**, and an **RDKit-aligned `check_atom_valence` guard** (accepting hypervalent anionic `P`/`PF6-` and odd halogen valences `{1,3,5,7}` such as `ClO4-` while rejecting invalid hypervalent `C`/`O`/`F`/`Cl`).
- **Independent 5-Oracle Adversarial Audit (`qedx.audit`):** Live **`134/134` (`100%`) TIR verb coverage** verified against `python_fraction`, SymPy `1.14.0`, `mpmath` `1.3.0` (**100-digit** `Ball64`/`WideBall` enclosure audit: `0` enclosure/tightness violations, max normal overestimation `1.509e-10`), Z3 `5.5.0.0`, RDKit `2026.9.3`, and Lean 4 `v4.37.1`. Large sweep across `293` normalized structures (`N_inv = 151`, `N_val = 457`): **`FA = 0`**, **`FR = 0`**, **`CP95 Upper (FAR) = 1.96%`**, **`CP99 Upper (FAR) = 3.00%`**, **`6/6` (`100%`) canary Mutation Score**, and **`35/35` permanent counterexample regressions**.
- **Agent-Agnostic Scientific Discovery (`qedx.discovery`, `discovery_episode.v1`):** Frozen v1 benchmark (`7` task families, `14` isomorphism classes, `PublicSimulatorProxy`, `0` firewall leaks, `0.0`-bit metadata MI, exact non-myopic Bellman DP vs. greedy gap `33.3%`, `21/21` golden fixtures) plus a separate ADMG/SCM extension (`100K` 5D novelty: `15,181` AST | `54,910` exact McKay-canonical ADMGs | `45,779` mechanisms | `41,821` 7-pt dose–response behaviors | `3,093` graph-derived strategies, and `4/4` Sliced KS / Energy Distance Causal Twins).

---

## Workspace Architecture

| Crate | Path | `no_std` | `unsafe` | Role |
| :--- | :--- | :---: | :---: | :--- |
| `qedx-tcb` | [`crates/tcb`](crates/tcb) | yes | `forbid` | Isolated zero-dependency LCF certificate checker (incl. `ChainComplexExactness`, `LieJacobiCheck`) |
| `qedx-core` | [`crates/core`](crates/core) | yes | `forbid` | Exact arithmetic, `Ball64`/`WideBall` + symbolic pre-pass, Arena AST, `StepGraph`, `ProofKernel`, calculus, `tensor_gr`, `analysis_ito`, `qft_gr`, `research_chem` |
| `qedx-units` | [`crates/units`](crates/units) | yes | `forbid` | 7D SI dimensional vectors, exact unit conversions, affine temperatures |
| `qedx-chem` | [`crates/chem`](crates/chem) | yes | `forbid` | Periodic table, RREF reaction/redox balancer, stoichiometry, equilibrium, thermochem, `MolGraph` + RDKit-aligned `check_atom_valence` |
| `qedx-phys` | [`crates/phys`](crates/phys) | yes | `forbid` | CODATA constants, dimensional proofs, `FormulaGraph`, RC/RLC/SHO ODEs |
| `qedx-parse` | [`crates/parse`](crates/parse) | yes | `forbid` | Strict & lenient LaTeX/ASCII parser (`\boxed{}`, `\frac`, implicit mul) & renderers |
| `qedx-verify` | [`crates/verify`](crates/verify) | yes | `forbid` | RLVR equivalence (`is_equiv_str`, `is_equiv_qty_str`) & TIR-native 3-axis PRM (`STRICT_DOMAIN_VERBS`) |
| `qedx-gen` | [`crates/gen`](crates/gen) | std | `forbid` | Deterministic Rayon backward synthetic factory (76 active families `L0..L6`) + hard-example mining |
| `qedx-wasm` | [`crates/wasm`](crates/wasm) | std | `allow` (FFI) | Stateful `<c>...</c>` TIR sandbox + Physics/ODE/Chem/PhD Workbench API (`480.3 KiB` gzipped) |
| `qedx-py` | [`crates/py`](crates/py) | std | `allow` (FFI) | C-ABI + Python `ctypes` bindings, `RLVRCurriculumLoop`, `LeanVerifier`, `qedx.audit` (5-oracle suite), and frozen `qedx.discovery` (v1 + ADMG/SCM) |
| `qedx-cli` | [`crates/cli`](crates/cli) | std | `forbid` | Unified developer, benchmark, didactic, and dataset generation CLI |

Further details:
- [`docs/CAPABILITIES.md`](docs/CAPABILITIES.md) — pure capabilities matrix (11 crates, 134 TIR verbs, 11 TCB certs, 76 families, `qedx.audit`, `qedx.discovery`)
- [`docs/DISCOVERY_CONTRACT_V1.md`](docs/DISCOVERY_CONTRACT_V1.md) — frozen agent-agnostic `discovery_episode.v1` contract & ADMG/SCM extension
- [`docs/ARCHITECTURE.md`](docs/ARCHITECTURE.md)
- [`docs/ROADMAP.md`](docs/ROADMAP.md)

---

## Quickstart

### 1. Rust Workspace & CLI
```bash
# Run full test suite & strict lints
cargo test --workspace
cargo clippy --workspace --all-targets -- -D warnings

# Exact evaluation with ProofKernel-verified StepGraph
cargo run -p qedx-cli -- eval "(2*x + 3*x) + 1/10 + 2/10" --verbosity pedagogic --format latex

# Symbolic calculus, formal proofs, chemistry, physics, and TIR
cargo run -p qedx-cli -- integrate "2*x*exp(x^2)" x
cargo run -p qedx-cli -- prove sos "x^4 - 2*x^2 + 2"
cargo run -p qedx-cli -- balance "MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O"
cargo run -p qedx-cli -- tir "e1 = 3*x^2 - 7*x + 2; solve(e1 = 0, x)"
cargo run -p qedx-cli -- tir "ricci_2d(4, 4*sin(theta)^2, theta, phi)"

# Generate deterministic verified synthetic traces (76 families across L0..L6)
cargo run -p qedx-cli -- gen --count 1000 --seed 2026 --domain mixed --format chatml
```

### 2. Academic Website & Live Browser WASM Workbench (`web/`)
The [`web/`](web) site packages the live `qedx_wasm` ESM runtime inside an Astro + React + KaTeX academic interface across 5 live tabs (**TIR Notebook**, **StepGraph & ProofKernel**, **RLVR & 3-Axis PRM**, **Formal Proofs**, and **Physics & Chem Lab**):

```bash
cd web
npm install
npm run dev
```

To recompile the WASM binary and regenerate TypeScript/ESM bindings from Rust (requires `wasm32-unknown-unknown` target and `wasm-bindgen-cli 0.2.130`):

```bash
cd web
npm run build:wasm
```

### 3. Python RLVR / PRM Bridge (`crates/py`)
```bash
cargo build -p qedx-py --release
PYTHONPATH=crates/py/python python3 -c '
import qedx
print(qedx.is_equiv(r"\sqrt{x^2}", "x"))
print(qedx.score_prm("(x + 1)^2 || x^2 + 2*x + 1 || x^2 + 2*x + 2"))
'
```

---

## License

Dual-licensed under **MIT** or **Apache-2.0**.
