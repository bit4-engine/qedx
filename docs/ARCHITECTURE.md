# `qedx` Architecture Specification

`qedx` is a deterministic, zero-floating-point-drift STEM computation, proof-carrying step engine, RLVR/PRM verifier, and synthetic data factory built in Rust for **Bit4** (232 MB / 0-KV context models + live WASM TIR inference) and general STEM verification across **Mathematics, Physics, and Chemistry**.

---

## 1. Workspace Topology

Directories use short names under `crates/`, while Cargo package names are prefixed with `qedx-*` (preventing `core` from shadowing Rust's built-in `::core` in `#![no_std]` crates and avoiding `gen` keyword collisions in Rust Edition 2024):

| Directory | Package | Environment | Role |
| :--- | :--- | :--- | :--- |
| `crates/tcb` | `qedx-tcb` | `#![no_std] + alloc` | Physically isolated, zero-dependency LCF-style proof certificate checker (polynomial, SOS, derivative/antiderivative, ideal cofactor, linear/eigenpair witnesses) |
| `crates/core` | `qedx-core` | `#![no_std] + alloc` | SVO exact arithmetic, `Ball64` interval arithmetic, hash-consed arena AST, deterministic `Budget`, `Constraint`, `StepGraph`, rewrite auditor `ProofKernel`, multivar, transforms, PDE, Gröbner, complex/abstract alg |
| `crates/units` | `qedx-units` | `#![no_std] + alloc` | 7-component SI dimensional algebra `[M, L, T, I, Θ, N, J]`, exact rational affine conversions (`°C ↔ K ↔ °F`, `km/h ↔ m/s`), `Quantity` |
| `crates/phys` | `qedx-phys` | `#![no_std] + alloc` | CODATA constants, multi-hop `FormulaGraph`, multi-path physics solvers, dimensional analysis & Buckingham Π proofs |
| `crates/chem` | `qedx-chem` | `#![no_std] + alloc` | Static 118-element periodic table (`const`), molecular/ion parser, RREF/nullspace reaction & redox balancing, stoichiometry & equilibria |
| `crates/parse` | `qedx-parse` | `#![no_std] + alloc` | Dual-mode parser (`Strict` TIR + `Lenient` fuzzy LaTeX) & multi-format emitters (`Plain`, `LaTeX`, `Json`, `ChatMl`) |
| `crates/verify` | `qedx-verify` | `#![no_std] + alloc` | Microsecond `is_equiv` / `is_equiv_qty`, low-fuel E-Graph check, sign-aware Schwartz-Zippel point testing, 3-axis PRM scorer |
| `crates/gen` | `qedx-gen` | `std + rayon` | Deterministic backward synthetic generator, Multi-Path, Backtrack, Tool-Error-Recovery, Counterexample/Unsolvable, Hard-Example Mining |
| `crates/wasm` | `qedx-wasm` | `wasm32` | Live browser TIR runtime (`< 300 KiB` gzipped target with `wasm-opt -Oz`), feature flags `math`, `phys`, `chem` |
| `crates/py` | `qedx-py` | `std` (PyO3) | Native Python bindings for RLVR/PRM loops and online adaptive curriculum |
| `crates/cli` | `qedx-cli` | `std` | Local REPL/evaluator, unit converter, benchmarks, and differential fuzzing harness |

**Dependency DAG:** Both `qedx-tcb` and `qedx-core` have zero external crate dependencies and share no code between each other. `qedx-units`, `qedx-phys`, `qedx-chem`, `qedx-parse`, `qedx-verify` form an acyclic DAG on top (`qedx-verify` uses `qedx-tcb` as its independent proof gate).

---

## 2. Core Engine (`qedx-core`)

### 2.1 Small-Value Optimized Exact Arithmetic
- **`BigInt`**: Sign-magnitude representation (`neg: bool`, little-endian base-$2^{32}$ `limbs: Vec<u32>`). Zero is normalized (`neg = false, limbs = []`). All operations accept `&mut Budget` and enforce bit-width limits before allocation/multiplication.
- **`ExactInt`**: `Small(i64) | Big(BigInt)`. Automatically demotes to `Small` whenever a value fits in `i64::MIN..=i64::MAX`, handling `i64::MIN` negation and `i64::MIN / -1` promotion cleanly.
- **`ExactRat`**: `Small(i32, u32) | Big(ExactInt, ExactInt)`. Invariants: `den > 0`, `gcd(|num|, den) == 1`, zero is `Small(0, 1)`. Decimal and scientific literals (`"0.1"`, `"1.5e-3"`) are parsed directly into exact fractions without ever touching IEEE-754 `f64`.

### 2.2 Hash-Consed Arena AST (`ExprArena`)
- Nodes are stored flat in `Vec<ExprNode>` and referenced by `ExprId(u32)` handles.
- Deterministic FNV-1a open-addressed hash table deduplicates subexpressions at `intern()` time:
  - Structural equality is `O(1)` (`a == b`).
  - Cloning is `O(1)`.
  - Deduplicated interns consume zero additional node budget.
- Canonical ordering for commutative `Add` and `Mul` nodes ensures deterministic normalized trees.

### 2.3 Deterministic Fuel & Resource Budgets (`Budget`)
- `Budget { fuel: u32, max_nodes: u32, max_bits: u32 }`.
- Every arithmetic/AST/simplifier operation checks fuel, node count, and bit width and returns `Result<_, QedxError>` (`FuelExhausted`, `NodeLimitExceeded`, `BitLimitExceeded`, `DivisionByZero`, `DomainError`, `InvalidExpression`, `ProofVerificationFailed`).
- Panics are forbidden across core libraries (`#![forbid(unsafe_code)]`).

### 2.4 Domain Constraints, `StepGraph`, and `ProofKernel`
- **`Constraint`**: Tracks `NonZero(ExprId)`, `NonNegative(ExprId)`, `Positive(ExprId)`, `Integer(SymId)` introduced by rules such as `x^0 -> 1` (requiring `NonZero(x)`).
- **`StepGraph`**: Records `{ id, parents, rule_id, relation, before, after, added_conditions, cost, note }`.
  - Relations distinguish `Equiv` ($\iff$), `Implies` ($\implies$), `Refutes`, `Definition`, `Check`.
  - Filtered at render time by `Verbosity::{Compact, Standard, Pedagogic}`.
- **`ProofKernel` (`verify_graph`)**: Independent checker that verifies step-chain continuity (`root -> ... -> final_expr`), required side-conditions, and algebraic validity via deterministic sign-diverse exact rational evaluation (`-7/3, -2, -1/2, 1/3, 2, 5/2`).

---

## 3. STEM Extensions (`qedx-units`, `qedx-phys`, `qedx-chem`)

- **`qedx-units`**: 7-byte `DimVec([i8; 7])` (`M, L, T, I, Θ, N, J`) + exact rational `scale` & `offset`. Supports SI prefixes (`n`..`G`), compound units (`km/h`, `m/s^2`, `kg*m/s^2`, `N*m`), and affine temperatures (`K`, `°C`, `°F`), rejecting illegal dimensional operations (`m + s`, `°C * m`) with `UnitMismatch`.
- **`qedx-phys`** *(Faz 1+)*: CODATA constants, multi-hop `FormulaGraph`, multi-path kinematic/energy derivations, physical domain pruning ($t \ge 0, m > 0$), Buckingham $\Pi$ dimensional proofs.
- **`qedx-chem`** *(Faz 1+)*: Static 118-element periodic table (`< 4 KiB`), formula & ion parser (`Ca3(PO4)2`, `CuSO4·5H2O`, `MnO4^-`), RREF/nullspace reaction & redox balancing, limiting reagent & equilibrium solvers.

---

## 4. Parsing, Verification, Synthesis & Live TIR

- **Dual-Mode Parser (`qedx-parse`)**:
  - `Strict`: Deterministic unambiguous grammar for live `<c>...</c>` TIR tool calls.
  - `Lenient`: Accepts implicit multiplication (`2x`, `3(x+1)`), LaTeX commands (`\frac12`, `\frac{a}{b}`, `\sqrt{x}`, `\sqrt x`, `\pi`, `\cdot`, `\times`, `\left(`, `\right)`), and unwraps `\boxed{...}`.
- **RLVR & PRM (`qedx-verify`)** *(Faz 2+)*: Canonical + low-fuel E-Graph + sign-aware Schwartz-Zippel equivalence (`is_equiv`, `is_equiv_qty`) plus 3-axis Process Reward (`soundness`, `progress`, `bridgeability`).
- **Synthetic Factory (`qedx-gen`)** *(Faz 2+)*: Seeded Rayon backward synthesis, Multi-Path, Backtrack, Tool-Error-Recovery, Counterexample/Unsolvable, gated by `ProofKernel` before emission.
