# Bit4 Agent Guide: `qedx` STEM Verification, Dataset Synthesis (`qedx-gen v2`), and Layer-B PRM Filtering

This handbook is written for the **Bit4** model-training and RLVR orchestration agent. It documents the exact CLI commands, Python C-ABI bindings, JSONL/streaming schemas, Process Reward Model (PRM) scoring rules, and closed-loop hard-example mining interfaces provided by `qedx v0.7.0`.

> [!NOTE]
> **Current Version Notice (`qedx v0.8.5`):** This handbook documents the baseline `v0.7.0` Bit4 training pipeline. `qedx` is now at **`v0.8.5`** with **76 active families (`L0..L6`)**, **134 TIR verbs**, 24-byte `WideBall` interval arithmetic, RDKit-aligned SMILES valence guards, the 5-oracle **`qedx.audit`** suite (`134/134` coverage, `35` permanent regressions), and the frozen agent-agnostic **`qedx.discovery`** (`discovery_episode.v1`) benchmark. See [`docs/CAPABILITIES.md`](CAPABILITIES.md) and [`docs/DISCOVERY_CONTRACT_V1.md`](DISCOVERY_CONTRACT_V1.md) for the current canonical specifications.

> **What's New in `qedx v0.7.0` for Bit4**
> - **StepGraph Cleanup (`4b7361b`, `a9808f5`):** Eliminated redundant AST micro-steps, fixed negative/reciprocal/nested fraction formatting, and expanded fast-skipped derivation steps for cleaner `DirectCoT` traces.
> - **Phase 1–2 CAS Expansion (`2ffae50`, `f1bdf84`):** Added `n!`, `|x|`, `i^k`, `log10`/`log2`/`log(b,x)`, `sec`/`csc`/`cot`, `sinh`/`cosh`/`tanh`, `floor`/`ceil`/`round`/`sign`, `comb`/`perm`/`catalan`/`mod`, finite `sum`/`prod`; polynomial GCD cancellation (`UniPoly::gcd`), radical rationalization, `ln(a)-ln(b)` collapse, parametric/abs/two-radical `solve`, inverse-trig/hyperbolic/log `integrate`, and one-sided (`0+`/`0-`) & transcendental `limit`.
> - **Phase 3–4 Stats, SVD/LSTSQ, 2D Hessian & `qedx-gen` v0.7 (`b2946cf`, `3836a92`):** Added `#![no_std]` `stats`/`linreg`/`erf`/`normal_cdf`, `svd`/`lstsq`, `hessian`/`critical2d`, new Python C-ABI bindings (`solve`, `integrate`, `limit`, `stats`, `linreg`, `matrix_op`), and 4 verified `v07_*` synthetic data families (`v07_combinatorics`, `v07_rational_gcd_radical`, `v07_stats_linreg`, `v07_limits_critical2d`).

---

## 1. Environment Build & Quick Setup

From the repository root:

```bash
# Build both the release CLI (data generation, filter, verify, TIR) and Python C-ABI library
cargo build --release -p qedx-cli -p qedx-py
```

Binary & shared library paths:
- **CLI binary**: `./target/release/qedx-cli`
- **Shared library (`qedx-py`)**:
  - macOS: `./target/release/libqedx_py.dylib`
  - Linux: `./target/release/libqedx_py.so`
  - Windows: `./target/release/qedx_py.dll`
- **Python package path**: `PYTHONPATH=./crates/py/python` (optionally override library location via `QEDX_LIB_PATH=/abs/path/to/libqedx_py.so`)

Smoke test:

```bash
PYTHONPATH=./crates/py/python python3 -c "
import qedx
assert qedx.is_equiv('(x+2)^2', 'x^2 + 4*x + 4')
assert qedx.is_equiv_qty('216 km/h', '60 m/s')
print(qedx.balance_reaction('MnO4^- + Fe^2+ + H^+ -> Mn^2+ + Fe^3+ + H2O'))
print('solve:', qedx.solve('sqrt(x + 3) + sqrt(x) = 3', 'x'))
print('limit:', qedx.limit('(1 + 1/x)^x', 'x', 'inf'))
print('stats:', qedx.stats([2, 4, 4, 4, 5, 5, 7, 9])['mean'])
print('linreg:', qedx.linreg([1, 2, 3, 4], [3, 5, 7, 9])['slope'])
print('svd:', qedx.matrix_op('svd', '[[3, 0], [0, 4]]')['s'])
"
```

---

## 2. Layer A: High-Entropy Verified STEM Dataset Synthesis (`qedx-gen v2`)

`qedx-gen v2` synthesizes deterministic, parallel, **0%-poisoned** reasoning traces using exact rational (`ExactRat`/`BigInt`), symbolic (`ExprArena` + `ProofKernel`), unit-dimensional (`7D DimVec`), physics (`FormulaGraph` / ODE), and chemistry (`RREF` + stoichiometry) engines.

### 2.1 Key Design Properties for Bit4
- **`0-KV`-Friendly `Dense-Step` Traces**: No verbose filler paragraphs; every intermediate step (pivots/matrix checkpoints, L'Hôpital derivatives, Taylor derivatives, CRT substitution, unit cancellations, balanced atom equations, cover-up partial fractions) is explicitly written on concise lines.
- **Equivalence & Simplification Intuition**: Dedicated `math_equiv_arith` families train `1/2 = 2/4 = 0.5`, prime cancellation, factoring shortcuts (`k*a + k*b`, `a^2 - b^2`), radical/fractional exponent normalization, identity vs. counterexample/domain-trap discrimination, and `StepGraph` reductions.
- **Anti-Mode-Collapse Answer Formatting**: Conclusions vary automatically across **41% Natural** (`Therefore, ...` / `Conclusion: ...`), **41% Labeled** (`Answer: ...` / `Result: ...` / `Final answer: ...`), and **18% Boxed** (`\boxed{...}`).
- **Structural Diversity & Quota Control**: `QuotaTracker` caps `(family, difficulty_tier, template_id)` buckets and performs bounded-RAM 64-bit FNV-1a prompt deduplication so 1B–2B+ token runs do not collapse into repetitive templates.
- **`O(1)` RAM `.zst` Streaming**: `generate_stream` writes Rayon chunks (`16,384` samples per chunk) directly into `zstd`-compressed shard files (`shard_00000.txt.zst` / `.chatml.zst` / `.jsonl.zst`) plus a `manifest.json` report.

### 2.2 Domain & Curriculum Distributions

In `domain = mixed` (`generate_one_v2`), families are sampled in the following proportions:

| Slice | Share | Families / Sub-generators |
| --- | --- | --- |
| Equivalence & Arithmetic | 14% | `equiv_frac_decimal`, `prime_cancel_ratio`, `distributive_mental`, `radical_exponent_norm`, `algebraic_equiv_judge`, `stepgraph_simplify`, `exact_frac_chain` |
| Algebra & Equations | 14% | `poly_expand_factor`, `partial_fractions`, `factor_cancel_rational`, `linear_quadratic_cubic`, `complex_quadratic`, `nonlinear_elementary`, `inequality_interval` |
| Calculus & Numerics | 10% | `diff_dense`, `integrate_dense`, `definite_integral`, `limit_lhopital`, `taylor_dense`, `numeric_simpson_roots` |
| LinAlg, Number Theory & Proofs | 10% | `matrix_rref_solve`, `matrix_det_inv`, `matrix_eig_matmul`, `nt_crt_xgcd_dioph`, `combinatorics_prob`, `formal_proofs` |
| Competition / MATH L4–L5 (`v0.6`) | 9% | `comp_vieta_symmetric`, `comp_telescoping_sum`, `comp_ineq_amgm_cs`, `comp_mod_chain`, `comp_deg4_sys2_ode2` (deg-4+, 2×2 nonlinear, 2nd-order ODE, gradient) |
| v0.7 Combinatorics, Rational/Radical, Stats & 2D Calculus (`v0.7`) | 7% | `v07_combinatorics` (`comb`/`perm`/`catalan`/`binomial_prob`), `v07_rational_gcd_radical` (`UniPoly::gcd` cancellation, radical solve), `v07_stats_linreg` (descriptive stats, exact OLS), `v07_limits_critical2d` (one-sided/transcendental limits, 2D Hessian `critical2d`) |
| Physics & Units (`v0.6`) | 14% | `phys_kinematics_energy`, `phys_thermo`, `phys_waves_optics`, `phys_fluids_em`, `phys_ode`, `phys_modern_vec` (3D Lorentz force, rotation, parallel/series circuits, relativity, photoelectric, Bohr), `phys_units_dense`, `phys_dimcheck` |
| Chemistry (`v0.6`) | 12% | `chem_balance_dense`, `chem_stoich_dense`, `chem_ph_buffer_ksp`, `chem_thermo_kinetics`, `chem_advanced_v06` (ICE equilibrium, Arrhenius, Faraday electrolysis, SMILES Hill formula + IHD + molar mass) |
| Cross-Domain Chains | 5% | `cross_chem_to_gas` (Stoich → Ideal Gas), Chemistry → Calorimetry, RLC → Complex Roots, Unit → Calculus → Force |
| Adversarial & Negative Examples | 5% | `adv_distractor` (`unused:` trap quantities), unsolvable / `UnitMismatch` / empty solution sets, `adv_backtrack` (catch wrong step & recover), TIR error recovery |

Curriculum profiles (`--curriculum`):

| Profile | Tier 1 | Tier 2 | Tier 3 | Tier 4 | Tier 5 | Recommended Stage |
| --- | --- | --- | --- | --- | --- | --- |
| `easy` | 55% | 35% | 10% | 0% | 0% | Initial RLVR warm-up (zero `comp_*` / complex chem) |
| `pretrain` | 30% | 35% | 20% | 10% | 5% | Early base pretraining |
| `balanced` | 15% | 30% | 30% | 15% | 10% | Main 1B–2B token pretrain / mid-train |
| `hard` | 5% | 15% | 30% | 30% | 20% | Late mid-train / SFT / hard RLVR |

Trace modes: `--tir` emits **100%** `<c>...</c>` TIR traces (`tir` + `tir_error_recovery`), `--mixed-tir` emits a ~25–30% TIR mix, and `--no-tir` emits **0%** `<c>` tags (`PureCoT`).

### 2.3 CLI Generation Recipes

#### A. Base Pretrain Corpus (`textbook`, `--no-tir`, 2B tokens in `.txt.zst` shards)
Produces raw `Problem:/Solution:`, `Example./Derivation:`, `Exercise:/Steps:`, `Task:/Work:` documents without ChatML markers or `<c>`/`<r>` tool tags:

```bash
./target/release/qedx-cli gen \
  --format textbook \
  --no-tir \
  --curriculum balanced \
  --domain mixed \
  --out-dir ./data/qedx_katman_a_2b \
  --target-tokens 2000000000 \
  --shard-tokens 50000000 \
  --compress zstd \
  --seed 2026 \
  --shard 0
```

Outputs in `./data/qedx_katman_a_2b/`:
- `shard_00000.txt.zst`, `shard_00001.txt.zst`, ...
- `manifest.json`

#### B. Tool-Calling / Reasoning Organ SFT (`chatml`, `--tir`, `hard` curriculum)
Emits `<|im_start|>user ... <|im_end|>\n<|im_start|>assistant ... <|im_end|>` conversations with inline `<c>...</c><r>...</r>` TIR calls and TIR error-recovery traces:

```bash
./target/release/qedx-cli gen \
  --format chatml \
  --tir \
  --curriculum hard \
  --domain mixed \
  --out-dir ./data/qedx_sft_tir \
  --target-tokens 250000000 \
  --shard-tokens 25000000 \
  --compress zstd \
  --seed 777
```

#### C. Structured JSONL Shards (for custom tokenization or filtering)

```bash
./target/release/qedx-cli gen \
  --format jsonl \
  --no-tir \
  --curriculum balanced \
  --domain mixed \
  --out-dir ./data/qedx_jsonl \
  --target-tokens 100000000 \
  --shard-tokens 25000000 \
  --compress zstd \
  --seed 42
```

#### D. Interactive Stdout Spot-Check

```bash
./target/release/qedx-cli gen --count 20 --seed 2026 --format textbook --no-tir --curriculum balanced
```

### 2.4 JSONL & `manifest.json` Schemas

Each line produced by `--format jsonl` (or `qedx.generate_samples(...)`) has schema:

```json
{
  "id": 0,
  "domain": "math",
  "family": "partial_fractions",
  "difficulty_tier": 4,
  "style": "direct_cot",
  "template_id": 0,
  "answer_style": "boxed",
  "approx_tokens": 94,
  "rule_tags": ["partial_fractions", "algebra"],
  "prompt": "Decompose into partial fractions: (5*k + 2) / (k^2 - 13*k + 42)",
  "response": "...\n\\boxed{-32/(k - 6) + 37/(k - 7)}",
  "final_answer": "-32/(k - 6) + 37/(k - 7)",
  "verified": true
}
```

Each streaming directory writes `manifest.json` (real observed 2M-token `--format textbook --no-tir --curriculum balanced` benchmark at **12.02M tok/s**):

```json
{
  "total_samples": 24167,
  "total_approx_tokens": 2000058,
  "elapsed_secs": 0.166,
  "tokens_per_sec": 12021626.3,
  "dedup_rejects": 2210,
  "quota_rejects": 0,
  "dedup_rejects_by_family": {"chem_balance_dense": 705, "phys_dimcheck": 169, "algebraic_equiv_judge": 147, "...": 0},
  "shards": ["shard_00000.txt.zst", "shard_00001.txt.zst"],
  "by_domain": {"chemistry": 3678, "math": 14564, "physics": 5925},
  "by_tier": {"tier_1": 1833, "tier_2": 8193, "tier_3": 8926, "tier_4": 4412, "tier_5": 803},
  "by_answer_style": {"boxed": 4394, "labeled": 9891, "natural": 9882},
  "by_style": {"backtrack": 531, "direct_cot": 20547, "multi_path": 1621, "proof_and_refutation": 1128, "unsolvable": 340},
  "by_family": {"phys_kinematics_energy": 1371, "chem_stoich_dense": 1015, "...": 0}
}
```

> **Large-Scale Dedup & Quota Behavior (`1B–2B` tokens)**: `QuotaTracker` maintains a 2-generation sliding window of 4M 64-bit prompt hashes (`2M` per generation) and logs per-family collisions in `dedup_rejects_by_family`. Finite-pool families (`chem_balance_dense` capped at `450`, `phys_dimcheck` capped at `300` when `est_samples > 10,000`) automatically freeze once exhausted so multi-million-sample runs never spin on finite reaction/equation pools.

---

## 3. Layer B: External Open STEM Dataset Filtering (`qedx-cli filter`)

Use `qedx-cli filter` to clean and score external natural-language STEM corpora (`.jsonl` or `.jsonl.zst`) with Rayon parallelism before adding them into Bit4's natural-language/STEM mix.

```bash
# Always audit the first 1,000 rows of any external dataset before a full multi-million-row pass:
./target/release/qedx-cli filter \
  --input ./data/external_stem.jsonl.zst \
  --out-pass /tmp/audit_pass.jsonl \
  --out-reject /tmp/audit_rej.jsonl \
  --prose-steps extract \
  --min-prm 0.85 \
  --reject-first-error \
  --max-records 1000

# Full streaming run once ParseFailure rate is verified low:
./target/release/qedx-cli filter \
  --input ./data/external_stem.jsonl.zst \
  --out-pass ./data/katman_b_pass.jsonl.zst \
  --out-reject ./data/katman_b_reject.jsonl.zst \
  --prose-steps extract \
  --min-prm 0.85 \
  --reject-first-error
```

### `--prose-steps` Modes (Handling FineMath / GSM8K Natural-Language Traces)
External open datasets commonly mix English explanations with equations (e.g. `"Subtract 4 from both sides to get 2*x = 6."`). Choose `--prose-steps`:
- **`extract` (default)**: Runs `extract_all_math_from_step` — strips Markdown step prefixes (`**Step 1:**`, `1.`, `- `), extracts GSM8K `<<expr=val>>` calculator tags (verifying constant equalities immediately), splits single-line chained `=>` derivations, extracts `$...$`/`\(...\)` LaTeX spans, splits prose connectors (`"to get"`/`"gives"`/`"therefore"`/`":"`), and isolates embedded `LHS = RHS` equations (rejecting plain English words). If `>= 2` symbolic steps are extracted, runs full 3-axis PRM verification; if a trace is pure prose (`< 2` extractable math steps), increments `prose_steps_skipped` and still enforces `AnswerMismatch` + `ConservationViolation` instead of dropping valid English reasoning as `ParseFailure`.
- **`strict`**: Passes raw `steps[i]` directly to `score_math_steps` (recommended for clean symbolic traces).
- **`skip`**: Skips step-level PRM and enforces only answer equivalence + chemistry conservation.

### Input JSONL Fields Recognized
`filter_dataset` inspects each JSON line for:
- `final_answer` (or fallback `answer`)
- `reference` (or fallback `ground_truth`) — optional; when present, triggers exact equivalence checking
- `domain` — optional; `"chemistry"` or `"->"` triggers reaction atom/charge conservation check
- `steps` — optional JSON array of step strings `["step0", "step1", ...]`; when `len >= 2`, runs `score_math_steps`

### Verification Gates & Rejection Reasons
1. **Answer Equivalence Gate**: If both `final_answer`/`answer` and `reference`/`ground_truth` exist, checks `is_equiv_qty_str(..., QtyTolerance::exact())` for unit quantities or `is_equiv_str` for symbolic expressions. Reject reason: `"AnswerMismatch"`.
2. **Chemistry Conservation Gate**: If reaction notation contains `"->"` (or `"chemistry"` domain with `"->"`), runs `score_chem_reaction_step`. Reject reason: `"ConservationViolation"`.
3. **3-Axis Process Reward Gate**: If `steps` has `>= 2` entries, runs `score_math_steps`:
   - If `--reject-first-error` is enabled and `first_error_step` is found, rejects with exact `PrmErrorKind` (`"AlgebraicMismatch"`, `"UnitMismatch"`, `"ConservationViolation"`, `"DomainDropped"`, `"ExtraneousRoot"`, `"ParseFailure"`, `"NoProgress"`).
   - If `overall_score < --min-prm`, rejects with `"LowPrmScore"`.
4. **Presence Check**: If neither `final_answer`/`answer` nor `steps` is present, rejects with `"MissingAnswerAndSteps"`.

Accepted records retain all original JSON fields plus `"qedx_prm_score": <0.0000..1.0000>`. Rejected records (if `--out-reject` is provided) append `"reject_reason": "<Reason>"`.

---

## 4. RLVR & PRM Verification in Bit4 Training Loops (`qedx-py`)

### 4.1 Complete Python API (`crates/py/python/qedx/__init__.py`)

| Function | Signature | Purpose & Typical Speed |
| --- | --- | --- |
| `is_equiv` | `(lhs: str, rhs: str, seed: int = 0) -> bool` | Pole check → canonical symbolic + bounded expansion → AST-boundary + seeded sign-aware Schwartz–Zippel probing (`seed > 0` randomizes probes per RLVR step) |
| `is_equiv_qty` | `(lhs: str, rhs: str, rel_tol=0.0, abs_tol=0.0, check_sig_figs=False) -> bool` | Unit conversion, derived SI algebra, affine temperature (`0 C == 32 F == 273.15 K`), and optional sig-fig discipline |
| `score_prm` | `(steps: list[str], problem: str \| None = None, reference: str \| None = None) -> dict` | Problem- & reference-grounded 3-axis PRM verifier; catches `OffTask` (score `0.0`) & `AnswerMismatch` (`<= 0.15`) anti-hack |
| `balance_reaction` | `(rxn: str) -> str` | Balances neutral or ionic reactions via exact RREF (`MnO4^- + ...`), raises `ValueError` on unbalanceable input |
| `diff` | `(expr: str, var: str = "x") -> str` | Exact symbolic derivative (`ParseMode::Lenient`) |
| `grad` | `(expr: str, vars: str = "x,y") -> str` | Exact multivariate gradient `[df/dx, df/dy, ...]` |
| `solve` | `(eq: str, var: str = "x") -> str` | Symbolic & radical/abs/parametric equation solver |
| `integrate` | `(expr: str, var: str = "x") -> str` | Symbolic indefinite integral (incl. inverse-trig, hyperbolic, `ln(x)`) |
| `limit` | `(expr: str, var: str = "x", point: str = "0") -> str` | Two-sided, one-sided (`0+`, `0-`), and transcendental limits |
| `stats` | `(values: list[float] \| str) -> dict` | Pure `no_std` summary statistics (`count`, `mean`, `median`, `q1`, `q3`, `min`, `max`, `variance_*`, `std_*`) |
| `linreg` | `(xs: list[float] \| str, ys: list[float] \| str) -> dict` | Ordinary least-squares linear regression (`slope`, `intercept`, `r`, `r_squared`, `rmse`) |
| `matrix_op` | `(op: str, matrix_a: str, extra_b: str = "") -> dict` | Matrix engine (`rref`, `det`, `inv`, `transpose`, `nullspace`, `eig`, `lu`, `qr`, `svd`, `lstsq`, `matmul`, `linsolve`) |
| `tir_exec` | `(cmd: str) -> str` | Stateful `<c>` Tool-Integrated Reasoning runtime (`a := 3; solve(...)`, `grad(...)`, `sys2(...)`, `ode2(...)`, `lu(...)`, `qr(...)`, `svd(...)`, `lstsq(...)`, `fft(...)`, `factorial`/`comb`/`perm`/`catalan`/`mod`, `sum`/`prod`, `stats`/`linreg`/`erf`/`normal_cdf`, `hessian`/`critical2d`, `limit(..., 0+)`, `cross(...)`, `lorentz(...)`, `rotation(...)`, `resistors(...)`, `photoelectric(...)`, `relativity(...)`, `bohr(...)`, `smiles(...)`, `faraday(...)`, `convert(...)`, `add(...)`, `balance_chem(...)`/`balance(...)`, etc.) |
| `generate_samples` | `(count=32, seed=42, shard_id=0, domain="mixed", curriculum="balanced", trace_mode="pure_cot", families=None) -> list[dict]` | In-memory batch synthesis (`easy\|pretrain\|balanced\|hard`, `pure_cot\|mixed\|tir`, optional `families=[...]`) using `qedx-gen` |
| `generate_stream` | `(out_dir, target_tokens=10M, shard_tokens=5M, ...) -> dict` | Parallel `O(1)` RAM `.zst` shard streaming directly from Python (returns manifest metrics) |
| `filter_dataset` | `(input_path, out_pass, out_reject=None, min_prm=0.85, ...) -> dict` | Layer-B `.jsonl[.zst]` verification & PRM filtering directly from Python |
| `mine_hard_examples` | `(failed_rules=None, failed_domains=None, count=32, seed=42, shard_id=0, curriculum="balanced", trace_mode="pure_cot", families=None) -> list[dict]` | Online Hard-Example Mining with optional strict `families=[...]` targeting |

### 4.2 PRM Scoring Contract (`score_prm`)

Given `steps = [s_0, s_1, ..., s_k]`, `score_math_steps` evaluates every adjacent transition `s_i -> s_{i+1}` along three axes:
- **`soundness`** (`0.0` or `1.0`): Algebraic equivalence (`is_equiv_expr`), relation root-set equivalence (catching `ExtraneousRoot` from unguarded squaring and `DomainDropped` from division by variables), or scalar equivalence for multi-variable equations.
- **`progress`** (`0.2` / `0.5` / `1.0`): AST node count reduction (`1.0` if shrunk, `0.5` if equal, `0.2` if expanded).
- **`bridgeability`** (`0.4`..`1.0`): Step jump size penalty based on `|ast_size(s_i) - ast_size(s_{i+1})|`.

`overall_score` formula:
- If `steps` contains `<c>...</c>` TIR blocks, **TIR-native PRM** activates automatically (even on 1 multi-line element): verifies (a) CAS command syntax & function allow-list, (b) non-empty `<r>` output or later recovery, (c) final `\boxed{}` consistency with `<r>` + reference. `OffTask` returns `0.0`; valid on-task `<c>` with wrong final answer is strictly capped at **`<= 0.02`**; valid complete TIR traces score `> 0.9`.
- Clean TIR training targets (`trace_mode="tir"`) always end cleanly with `</r>\n\boxed{...}` (never `</r>;` or trailing prose).
- If `first_error_step` is `Some(idx)` (`soundness < 0.5`): `overall_score = idx / num_transitions` (prefix credit).
- If all transitions are sound: `mean(transition_score)` where `PrmErrorKind::NoProgress` transitions (`x = x`, repeated steps) score **`0.0`** and real transitions score `0.7 * soundness + 0.2 * progress + 0.1 * bridgeability`.

Possible `error_kind` strings:
`"None"`, `"AlgebraicMismatch"`, `"UnitMismatch"`, `"ConservationViolation"`, `"DomainDropped"`, `"ExtraneousRoot"`, `"ParseFailure"`, `"NoProgress"`, `"OffTask"`, `"AnswerMismatch"`.

### 4.3 Example Bit4 RLVR Reward + Online Mining Loop (GRPO-Safe)

> **Critical anti-reward-hacking rules**:
> 1. **Never default `prm_score = 1.0` when `len(reasoning_steps) < 2`** — otherwise GRPO learns within ~50 updates to delete all intermediate reasoning steps to collect free `0.30` reward on wrong answers. Default is `0.0`.
> 2. **Cap partial PRM credit on wrong answers** (`min(0.15, 0.2 * effective_prm)`) so wrong guesses with a couple of plausible opening lines never rival correct answers.

```python
import qedx

def compute_bit4_reward(
    domain: str,
    model_answer: str,
    ground_truth: str,
    reasoning_steps: list[str] | None = None,
    problem: str | None = None,
) -> dict:
    # 1. Outcome reward (VR)
    if domain == "physics" or (" " in ground_truth and any(c.isalpha() for c in ground_truth)):
        try:
            outcome_ok = qedx.is_equiv_qty(model_answer, ground_truth, rel_tol=1e-4)
        except ValueError:
            outcome_ok = qedx.is_equiv(model_answer, ground_truth)
    else:
        outcome_ok = qedx.is_equiv(model_answer, ground_truth)

    # 2. Process reward shaping (PRM) — NEVER award free credit without >= 2 genuine steps
    effective_prm = 0.0
    first_err = None
    err_kind = "None"
    if reasoning_steps and len(reasoning_steps) >= 2:
        prm = qedx.score_prm(reasoning_steps, problem=problem, reference=ground_truth)
        first_err = prm["first_error_step"]
        if first_err is not None and first_err < len(prm["steps"]):
            err_kind = prm["steps"][first_err]["error_kind"]
        # Guard against padding / no-op transitions (already zeroed in qedx >= v0.5, reinforced here)
        has_real_progress = any(
            s["soundness"] >= 0.5 and s["progress"] > 0.2 and s["error_kind"] != "NoProgress"
            for s in prm["steps"]
        )
        if has_real_progress:
            effective_prm = float(prm["overall_score"])

    # 3. Anti-reward-hacking GRPO composite score in [0.0, 1.0]
    if outcome_ok:
        total_reward = 0.70 + 0.30 * effective_prm
    else:
        total_reward = min(0.15, 0.20 * effective_prm)

    return {
        "reward": total_reward,
        "outcome_ok": outcome_ok,
        "prm_score": effective_prm,
        "first_error_step": first_err,
        "error_kind": err_kind,
    }

# Closed-loop hard-example batch targeted at Bit4's weakest tags
hard_batch = qedx.mine_hard_examples(
    failed_rules={"partial_fractions": 5, "crt": 4, "backtrack": 3, "redox": 3},
    failed_domains={"chemistry": 3, "physics": 2},
    count=256,
    seed=9001,
    shard_id=1,
)
```

### 4.4 Stateful TIR Execution (`<c>...</c>` Sandbox)

When evaluating tool-using Bit4 rollouts, pass `<c>` commands sequentially (or semicolon-separated) to `qedx.tir_exec` or `qedx-cli tir`:

```bash
./target/release/qedx-cli tir "a := 4; solve(x^2 - a*x + 3 = 0, x); convert(216, km/h, m/s); balance(Fe + O2 -> Fe2O3)"

# v0.7 TIR commands: combinatorics, finite sums, stats/OLS, SVD/LSTSQ, one-sided limit & 2D critical points
./target/release/qedx-cli tir "comb(10, 3); sum(k^2, k, 1, 10); stats(2, 4, 4, 4, 5, 5, 7, 9); linreg([1, 2, 3, 4], [3, 5, 7, 9]); svd([[3, 0], [0, 4]]); lstsq([[1, 1], [1, 2], [1, 3]], [2, 3, 4]); limit(1/x, x, 0+); critical2d(x^3 - 3*x + y^2, x, y)"
```

Direct CLI subcommands added in `v0.7.0` include `factorial|comb|perm|catalan`, `sum|prod`, `stats|linreg`, `critical2d`, `matrix svd`, and `matrix lstsq`.

Structured errors are returned cleanly inside `<err code="...">...</err>` (never crashing or hallucinating), enabling Bit4 to self-correct inside `<c>` error-recovery episodes.

---

## 5. Recommended Bit4 Multi-Stage Training Recipe

| Stage | Source / Tool | Config | Objective |
| --- | --- | --- | --- |
| **1. Base Pretrain** | `qedx-cli gen` (Layer A) | `--format textbook --no-tir --curriculum balanced --target-tokens 2000000000` | High-entropy STEM calculation, equivalence intuition, `0-KV` dense arithmetic/calculus/physics/chem |
| **2. Open STEM Mix** | `qedx-cli filter` (Layer B) | `--min-prm 0.85 --reject-first-error` | Natural-language diversity vetted against `qedx-verify` (zero unverified derivations) |
| **3. SFT / Tool Organ** | `qedx-cli gen` (Layer A) | `--format chatml --tir --curriculum hard` | Teach ChatML format, `<c>...</c>` TIR invocation, and `<err>` recovery |
| **4. RLVR + PRM Loop** | `qedx` Python C-ABI | `is_equiv`, `is_equiv_qty`, `score_prm`, `mine_hard_examples` | Sub-millisecond outcome + step-level advantage estimation + adaptive hard-example mining |
| **5. Mastery Exam & Distillation** | `qedx.MasteryExamSession` | `drill_count=6`, `max_remediation_rounds=2` | Zero-leak deterministic coaching (`<= 35` words) + targeted zero-copy drills + single-turn context distillation |

---

## 6. Diagnostic Tutor, Mastery Exam & Context Distillation (Shared `lexq`/`qedx` Contract)

For Bit4 RLVR/GRPO loops where zero-`<think>` `0-KV` models need targeted error remediation without relying on an LLM teacher or leaking answers:

- **`qedx.diagnose_and_coach(problem_prompt, reference_answer, model_answer, steps=None, family="", domain="") -> dict`**:
  Deterministic `#![no_std]` Rust coach combining `is_equiv` / `is_equiv_qty` + 3-axis PRM `first_error_step`. Returns `{"needs_coaching", "error_kind", "first_error_step", "diagnosis", "rule_tip", "coach_prompt", "answer_leaked"}`. Enforces `answer_leaked == False`, zero `<think>` / `\boxed{}`, and `coach_prompt <= 35` words (`<= 25` words targeting the exact CAS command signature when `<c>` fails validation).
- **`qedx.generate_drill(family_or_rule, difficulty_tier=2, count=6, seed=42, exclude_prompt_fps=None, families=None) -> list[dict]`**:
  Generates `K ∈ 5..=10` (`PureCoT`, verified, zero-copy) untutored problems in the exact failed `(family/rule, difficulty_tier)` (or explicit `families=[...]` allow-list) while excluding all 64-bit `prompt_fingerprint(...)` hashes already seen.
- **`qedx.MasteryExamSession(problem, drill_count=6, max_remediation_rounds=2, seed=2026)`**:
  Unified `lexq`-compatible state machine & Context Distillation buffer:
  1. **Round 1 pass (untutored):** `+1.00` (`DONE` — strictly highest reward).
  2. **Round 1 fail:** `-0.25` → deterministic `coach_prompt` → Round 2 pass: `+0.75` (Round 2 of remediation: `+0.50`) or fail: `-0.50` (`DONE`).
  3. **Drill wave (`K ∈ 5..=10`):** Pass gives `+min(0.05, 0.35 / K)` (session drill bonus capped at `+0.35`, keeping any coached trajectory strictly `<= +0.85 < +1.00`); fail gives `-0.10` and opens remediation round 2 on that failed drill up to `max_remediation_rounds = 2`.
  4. **Context Distillation (`session.distill_records`):** Strips wrong attempts and coach messages, saving clean single-turn `(prompt, response)` pairs from coached recoveries and passed drills.
