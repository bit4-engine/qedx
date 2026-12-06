<picture>
  <source media="(prefers-color-scheme: dark)" srcset="assets/logo-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="assets/logo-light.svg" />
  <img alt="qedx" src="assets/logo-light.svg" width="184" height="52" />
</picture>

**Exact STEM Computation, Proof-Carrying StepGraphs, and Microsecond RLVR/PRM Verification.**

Designed for [Bit4](https://github.com/bit4-engine) training and live zero-KV browser inference, `qedx` replaces floating-point drift and slow Python CAS bottlenecks with a deterministic, fuel-bounded Rust engine across **Mathematics, Physics, and Chemistry**, compiling down to a **~210 KiB gzipped WebAssembly** sandbox (`< 300 KiB` budget).

---

## Core Guarantees

- **Zero Floating-Point Drift:** Arbitrary-precision SVO `BigInt` / `BigRational` (`ExactInt`, `ExactRat`) and exact algebraic radicals/constants ($\sqrt{n}, \pi, e, i$) ensure `0.1 + 0.2 = 3/10`.
- **Fuel-Bounded `#![no_std]` Arena AST:** Hash-consed `ExprArena` with deterministic `Budget` limits prevents runaway polynomial blowups and guarantees total memory safety (`#![forbid(unsafe_code)]` across all core and domain crates).
- **Proof-Carrying `StepGraph` + `ProofKernel`:** Every algebraic rewrite records its `RuleId`, side-conditions (`ConstraintSet`), cost, and multi-tier verbosity (`Compact`, `Standard`, `Pedagogic`), independently validated by `verify_graph`.
- **Anti-Reward-Hacking RLVR & 3-Axis PRM (`qedx-verify`):** Sign-aware Schwartz–Zippel + bounded symbolic equivalence rejects false domain collapses (e.g., $\sqrt{x^2} \not\equiv x$), while `score_math_steps` pinpoints the exact `first_error_step` across reasoning chains.
- **Zero-Poisoning Synthetic Data Factory (`qedx-gen`):** Deterministic `(seed, shard_id)` Rayon backward generator emitting Multi-Path solutions, deliberate Backtrack self-corrections, TIR tool-error recovery traces, and formal proofs/refutations in ChatML and JSONL.
- **Full STEM Coverage:**
  - **Mathematics:** Number theory (CRT, Diophantine, Miller–Rabin/Pollard-rho), exact RREF linear algebra & 1–3×3 eigenvalues, degree 1–3 Multi-Path equation/inequality solving, factoring over $\mathbb{Q}$, symbolic calculus (differentiation, elementary/u-sub/by-parts integration, limits + L'Hôpital, Taylor series), propositional logic, SOS non-negativity certificates, and sum induction.
  - **Physics (`qedx-units`, `qedx-phys`):** 7D SI `DimVec([i8; 7])` dimensional proofs, affine temperature scales (`°C`/`°F`/`K`), CODATA constants, Multi-Path `FormulaGraph` with physical domain pruning, thermodynamics/optics/fluids/EM, and symbolic RC/RLC/SHO ODEs.
  - **Chemistry (`qedx-chem`):** 118-element periodic table, hydrate/ion parsing, RREF reaction & half-cell redox balancing with independent conservation verification, limiting-reagent stoichiometry, weak-acid/buffer/Ksp equilibria, and Hess's Law / Gibbs / Nernst / kinetics.

---

## Workspace Architecture

| Crate | Path | `no_std` | `unsafe` | Role |
| :--- | :--- | :---: | :---: | :--- |
| `qedx-core` | [`crates/core`](crates/core) | yes | `forbid` | Exact arithmetic, Arena AST, `Budget`, `StepGraph`, `ProofKernel`, algebra, calculus, proofs |
| `qedx-units` | [`crates/units`](crates/units) | yes | `forbid` | 7D SI dimensional vectors, exact unit conversions, affine temperatures |
| `qedx-chem` | [`crates/chem`](crates/chem) | yes | `forbid` | Periodic table, RREF reaction/redox balancer, stoichiometry, equilibrium, thermochem |
| `qedx-phys` | [`crates/phys`](crates/phys) | yes | `forbid` | CODATA constants, dimensional proofs, `FormulaGraph`, RC/RLC/SHO ODEs |
| `qedx-parse` | [`crates/parse`](crates/parse) | yes | `forbid` | Strict & lenient LaTeX/ASCII parser (`\boxed{}`, `\frac`, implicit mul) & renderers |
| `qedx-verify` | [`crates/verify`](crates/verify) | yes | `forbid` | RLVR equivalence (`is_equiv_str`, `is_equiv_qty_str`) & 3-axis PRM scorer |
| `qedx-gen` | [`crates/gen`](crates/gen) | std | `forbid` | Deterministic Rayon backward synthetic trace factory + hard-example mining |
| `qedx-wasm` | [`crates/wasm`](crates/wasm) | std | `allow` (FFI) | Stateful `<c>...</c>` TIR sandbox + Physics/ODE/Chem-Eq Workbench API (~210 KiB gzipped) |
| `qedx-py` | [`crates/py`](crates/py) | std | `allow` (FFI) | C-ABI + Python `ctypes` bindings & `RLVRCurriculumLoop` |
| `qedx-cli` | [`crates/cli`](crates/cli) | std | `forbid` | Unified developer & dataset generation CLI |

Further details:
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

# Generate deterministic verified synthetic traces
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
