# Bit4 Agent Guide: `qedx` STEM Verification, Dataset Synthesis (`qedx-gen v2`), and Layer-B PRM Filtering

This handbook is written for the **Bit4** model-training and RLVR orchestration agent. It documents the exact CLI commands, Python C-ABI bindings, JSONL/streaming schemas, Process Reward Model (PRM) scoring rules, and closed-loop hard-example mining interfaces provided by `qedx v0.5`.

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
| Equivalence & Arithmetic | 18% | `equiv_frac_decimal`, `prime_cancel_ratio`, `distributive_mental`, `radical_exponent_norm`, `algebraic_equiv_judge`, `stepgraph_simplify`, `exact_frac_chain` |
| Algebra & Equations | 16% | `poly_expand_factor`, `partial_fractions`, `factor_cancel_rational`, `linear_quadratic_cubic`, `complex_quadratic`, `nonlinear_elementary`, `inequality_interval` |
| Calculus & Numerics | 12% | `diff_dense`, `integrate_dense`, `definite_integral`, `limit_lhopital`, `taylor_dense`, `numeric_simpson_roots` |
| LinAlg, Number Theory & Proofs | 9% | `matrix_rref_solve`, `matrix_det_inv`, `matrix_eig_matmul`, `nt_crt_xgcd_dioph`, `combinatorics_prob`, `formal_proofs` |
| Physics & Units | 18% | `phys_kinematics_energy`, `phys_thermo`, `phys_waves_optics`, `phys_fluids_em`, `phys_ode`, `phys_units_dense`, `phys_dimcheck` |
| Chemistry | 15% | `chem_balance_dense`, `chem_stoich_dense`, `chem_ph_buffer_ksp`, `chem_thermo_kinetics` |
| Cross-Domain Chains | 6% | `cross_chem_to_gas` (Stoich → Ideal Gas), Chemistry → Calorimetry, RLC → Complex Roots, Unit → Calculus → Force |
| Adversarial & Negative Examples | 6% | `adv_distractor` (`unused:` trap quantities), unsolvable / `UnitMismatch` / empty solution sets, `adv_backtrack` (catch wrong step & recover), TIR error recovery |

Curriculum profiles (`--curriculum`):

| Profile | Tier 1 | Tier 2 | Tier 3 | Tier 4 | Tier 5 | Recommended Stage |
| --- | --- | --- | --- | --- | --- | --- |
| `pretrain` | 30% | 35% | 20% | 10% | 5% | Early base pretraining |
| `balanced` | 15% | 30% | 30% | 15% | 10% | Main 1B–2B token pretrain / mid-train |
| `hard` | 5% | 15% | 30% | 30% | 20% | Late mid-train / SFT / RLVR |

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

Each streaming directory writes `manifest.json`:

```json
{
  "total_samples": 24822,
  "total_approx_tokens": 2000060,
  "elapsed_secs": 0.357,
  "tokens_per_sec": 5598970.0,
  "dedup_rejects": 7484,
  "quota_rejects": 0,
  "shards": ["shard_00000.txt.zst", "shard_00001.txt.zst"],
  "by_domain": {"chemistry": 3741, "math": 14635, "physics": 6446},
  "by_tier": {"tier_1": 3180, "tier_2": 7291, "tier_3": 7689, "tier_4": 4388, "tier_5": 2274},
  "by_answer_style": {"boxed": 4512, "labeled": 10184, "natural": 10126},
  "by_style": {"backtrack": 489, "direct_cot": 21242, "...": 0},
  "by_family": {"partial_fractions": 742, "...": 0}
}
```

---

## 3. Layer B: External Open STEM Dataset Filtering (`qedx-cli filter`)

Use `qedx-cli filter` to clean and score external natural-language STEM corpora (`.jsonl` or `.jsonl.zst`) with Rayon parallelism before adding them into Bit4's natural-language/STEM mix.

```bash
./target/release/qedx-cli filter \
  --input ./data/external_stem.jsonl.zst \
  --out-pass ./data/katman_b_pass.jsonl.zst \
  --out-reject ./data/katman_b_reject.jsonl.zst \
  --min-prm 0.85 \
  --reject-first-error
```

Optional cap for quick audits: `--max-records 100000`.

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
| `is_equiv` | `(lhs: str, rhs: str) -> bool` | Exact canonical + bounded expansion + sign-aware Schwartz–Zippel symbolic/numerical equivalence (strips `\boxed{}`, LaTeX wrappers, `$...$`) |
| `is_equiv_qty` | `(lhs: str, rhs: str, rel_tol=0.0, abs_tol=0.0, check_sig_figs=False) -> bool` | Unit conversion, derived SI algebra, affine temperature (`0 C == 32 F == 273.15 K`), and optional sig-fig discipline |
| `score_prm` | `(steps: list[str]) -> dict` | 3-axis step-by-step Process Reward Verifier; returns `first_error_step`, `overall_score`, and per-transition scores |
| `balance_reaction` | `(rxn: str) -> str` | Balances neutral or ionic reactions via exact RREF (`MnO4^- + ...`), raises `ValueError` on unbalanceable input |
| `diff` | `(expr: str, var: str = "x") -> str` | Exact symbolic derivative (`ParseMode::Lenient`) |
| `tir_exec` | `(cmd: str) -> str` | Stateful `<c>` Tool-Integrated Reasoning runtime (`a := 3; solve(...)`, `eval(...)`, `convert(...)`, `balance(...)`, etc.) |
| `generate_samples` | `(count=32, seed=42, shard_id=0, domain="mixed") -> list[dict]` | In-memory batch synthesis using `qedx-gen v2` |
| `mine_hard_examples` | `(failed_rules=None, failed_domains=None, count=32, seed=42, shard_id=0) -> list[dict]` | Online Hard-Example Mining conditioned on RLVR failure telemetry |

### 4.2 PRM Scoring Contract (`score_prm`)

Given `steps = [s_0, s_1, ..., s_k]`, `score_math_steps` evaluates every adjacent transition `s_i -> s_{i+1}` along three axes:
- **`soundness`** (`0.0` or `1.0`): Algebraic equivalence (`is_equiv_expr`), relation root-set equivalence (catching `ExtraneousRoot` from unguarded squaring and `DomainDropped` from division by variables), or scalar equivalence for multi-variable equations.
- **`progress`** (`0.2` / `0.5` / `1.0`): AST node count reduction (`1.0` if shrunk, `0.5` if equal, `0.2` if expanded).
- **`bridgeability`** (`0.4`..`1.0`): Step jump size penalty based on `|ast_size(s_i) - ast_size(s_{i+1})|`.

`overall_score` formula:
- If `first_error_step` is `Some(idx)` (`soundness < 0.5`): `overall_score = idx / num_transitions` (prefix credit).
- If all transitions are sound: `mean(0.7 * soundness + 0.2 * progress + 0.1 * bridgeability)`.

Possible `error_kind` strings:
`"None"`, `"AlgebraicMismatch"`, `"UnitMismatch"`, `"ConservationViolation"`, `"DomainDropped"`, `"ExtraneousRoot"`, `"ParseFailure"`, `"NoProgress"`.

### 4.3 Example Bit4 RLVR Reward + Online Mining Loop

```python
import qedx

def compute_bit4_reward(
    domain: str,
    model_answer: str,
    ground_truth: str,
    reasoning_steps: list[str] | None = None,
) -> dict:
    # 1. Outcome reward (VR)
    if domain == "physics" or (" " in ground_truth and any(c.isalpha() for c in ground_truth)):
        try:
            outcome_ok = qedx.is_equiv_qty(model_answer, ground_truth, rel_tol=1e-4)
        except ValueError:
            outcome_ok = qedx.is_equiv(model_answer, ground_truth)
    else:
        outcome_ok = qedx.is_equiv(model_answer, ground_truth)

    outcome_reward = 1.0 if outcome_ok else 0.0

    # 2. Process reward shaping (PRM)
    prm_score = 1.0
    first_err = None
    err_kind = "None"
    if reasoning_steps and len(reasoning_steps) >= 2:
        prm = qedx.score_prm(reasoning_steps)
        prm_score = prm["overall_score"]
        first_err = prm["first_error_step"]
        if first_err is not None and first_err < len(prm["steps"]):
            err_kind = prm["steps"][first_err]["error_kind"]

    # Composite GRPO/PPO reward: reward correct final answer + valid reasoning prefix
    total_reward = 0.7 * outcome_reward + 0.3 * prm_score
    return {
        "reward": total_reward,
        "outcome_ok": outcome_ok,
        "prm_score": prm_score,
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
```

Structured errors are returned cleanly inside `<err code="...">...</err>` (never crashing or hallucinating), enabling Bit4 to self-correct inside `<c>` error-recovery episodes.

---

## 5. Recommended Bit4 Multi-Stage Training Recipe

| Stage | Source / Tool | Config | Objective |
| --- | --- | --- | --- |
| **1. Base Pretrain** | `qedx-cli gen` (Layer A) | `--format textbook --no-tir --curriculum balanced --target-tokens 2000000000` | High-entropy STEM calculation, equivalence intuition, `0-KV` dense arithmetic/calculus/physics/chem |
| **2. Open STEM Mix** | `qedx-cli filter` (Layer B) | `--min-prm 0.85 --reject-first-error` | Natural-language diversity vetted against `qedx-verify` (zero unverified derivations) |
| **3. SFT / Tool Organ** | `qedx-cli gen` (Layer A) | `--format chatml --tir --curriculum hard` | Teach ChatML format, `<c>...</c>` TIR invocation, and `<err>` recovery |
| **4. RLVR + PRM Loop** | `qedx` Python C-ABI | `is_equiv`, `is_equiv_qty`, `score_prm`, `mine_hard_examples` | Sub-millisecond outcome + step-level advantage estimation + adaptive hard-example mining |
