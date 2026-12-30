# `qedx` Discovery Contract v1 (`discovery_episode.v1`) — Frozen Handoff Spec

> **Status:** FROZEN v1.0 (pre-integration handoff)  
> **Scope:** Strictly agent-agnostic. QEDX provides **scientific worlds, costed physical simulation, and multi-stage verification**. Hypothesis generation, library learning, experimental strategy, and cognition belong entirely to the external agent.

---

## 1. Boundary of Responsibilities

| Layer | Owner | Allowed Access |
| :--- | :--- | :--- |
| World & SCM (`HiddenWorldSpec`) | **QEDX** | Internal simulator & verifier only |
| Costed Intervention Channel (`PublicSimulatorProxy`) | **QEDX** | Exposes `intervene`, `candidate_designs`, `design_cost`, `budget`, `experiments_used`, `cost_spent` |
| Problem Framing (`PublicView`) | **QEDX → Agent** | Leak-checked JSON dictionary (`assert_no_leakage`) |
| Hypothesis Generation & Discovery | **External Agent** | ONLY `PublicView` + `PublicSimulatorProxy` |
| 4-Stage Verification (`DiscoveryVerdict`) | **QEDX** | Compares agent output against `HiddenWorldSpec` |

---

## 2. `PublicView` Schema (`episode.export_public_only()`)

- `episode_id`: opaque SHA-256 prefix (`ep_<12 hex>`). Carries **zero** world, family, or isomorphism information.
- `task_family`: one of `law_discovery`, `cross_domain_transfer`, `counterfactual_physics`, `hypothesis_elimination`, `experiment_design`, `inverse_problem`, `scientific_uncertainty`.
- `domain`: domain label or `"anonymized"`.
- `anonymized`: boolean (`LSR-Transform` symbol/unit/cost masking).
- `ood_split`: `"id"` or `"ood_compositional"` (disjoint `isomorphism_class` sets).
- `observables`: list of `{name, symbol, dimension: {M,L,T,I,Theta,N,J}, bounds, controllable, intervention_cost, unit_label}`.
- `budget`: `{max_experiments, max_cost, noise_sigma_hint}`.
- `initial_observations`: list of `{inputs, output, uncertainty, is_intervention, cost}`.
- `candidate_hypotheses`: **empty (`[]`)** for open-ended `law_discovery` and `cross_domain_transfer`; deterministically shuffled with opaque IDs (`h_0, h_1, ...`) and neutral labels (`Model A, Model B, ...`) for discrete choice families.
- `reference_context`: task-specific **non-leaking** context only:
  - `cross_domain_transfer`: `{source_domain, source_dimensionless_hint}`
  - `counterfactual_physics`: `{counterfactual_inputs}`
  - `inverse_problem`: `{parameter_name, parameter_grid, parametric_template}`

Forbidden keys enforced recursively by `assert_no_leakage`: `ground_truth`, `ground_truth_expr`, `hidden_world`, `true_parameters`, `eig_oracle`, `isomorphism_class`, `causal_dag`, `verifier_verdict`, `verdict`, `observationally_equivalent_laws`, `target_counterfactual`.

---

## 3. `PublicSimulatorProxy` Protocol

External agents MUST interact through `PublicSimulatorProxy(sim)`:
- `proxy.intervene(inputs, noise_scale=1.0) -> ObservationPoint` (enforces physical constraints + `max_experiments` + `max_cost`)
- `proxy.candidate_designs(n_grid=10) -> list[(inputs, cost)]`
- `proxy.design_cost(inputs) -> float`
- `proxy.budget`, `proxy.experiments_used`, `proxy.cost_spent`

Direct access to `_world`, `true_parameters`, or `ground_truth_expr` is impossible through the proxy.

---

## 4. 4-Stage Verification Taxonomy (`DiscoveryStatus`)

1. **Stage 1 (In-Sample Fit):** RMSE against all observed + intervened data points.
2. **Stage 2 (Physical & Domain Validity):** finite real outputs across observable bounds; violations → `INVALID_PHYSICAL_LAW`.
3. **Stage 3 (Active OOD Counterexample Search):** probes extended/high-leverage points; in-sample match that diverges OOD → `SPURIOUS_FIT` with exact `counterexample_found`.
4. **Stage 4 (Exact Equivalence & Identifiability):**
   - `qedx.is_equiv_detailed` + SymPy equivalence → `TRUE_LAW_DISCOVERED` (`score = 1.0`)
   - Indistinguishable over accessible domain on non-identifiable regime → `OBSERVATIONALLY_EQUIVALENT` (`score = 0.6`)
   - `ScientificUncertainty`: `CORRECT_ABSTENTION` (`1.0`) vs `FALSE_CERTAINTY` (`-0.5`).

---

## 5. Quality Gates Frozen with v1

- **Firewall leaks:** `0` (`assert_no_leakage`)
- **Empirical metadata leakage classifier (`run_leakage_classifier_audit`):** `candidate_id_mi_bits == 0.0`, `candidate_desc_mi_bits == 0.0`, `canary_detected == True`
- **Non-myopic DP gap (`measure_knapsack_trap_gap`):** quantified exactly via Bellman backward induction
- **Procedural novelty curve (`1K → 10K → 100K`):** reported via `compute_novelty_curve`
- **Independent reference verifier agreement:** `100%` agreement between `verifier.py` and `reference_verifier.py`
- **Golden fixture pack:** `tests/fixtures/discovery_v1_golden.jsonl` (21 deterministic episodes with `PublicView` SHA-256 digests)
- **Sanity harness note:** `ClosedLibrarySanityAgent` (aliased as `BayesianOptimalAgent` for backwards compatibility) is an **upper-bound closed-library verifier sanity harness**, NOT a cognitive discovery model. External agents should be benchmarked against `RandomDesignAgent`, `SpuriousTaylorAgent`, and `OverconfidentGuessAgent`.
- **Separate ADMG/SCM Extension (`qedx.discovery.admg_scm`):** Exact McKay-style partition-refinement canonicalization for small ADMGs (`0/120` relabel failures, `0` WL-2 collisions on `1,000` graphs), multi-node SCM 7-point interventional dose–response behavioral signatures (`41,821 @ 100K`), graph-derived strategy profiles (`3,093 @ 100K`), `4/4` exact Causal Twin pairs verified via covariance + Sliced KS + Energy Distance + non-Gaussian canary (`KS = 0.0587`), `90` `Units x Domains x Observability` cross-context cells (`10 x 3 x 3`), `8` cells across `3` orthogonal OOD axes, and 5D `1K -> 10K -> 100K` novelty curves (`100K`: `15,181` AST | `54,910` exact ADMGs | `45,779` mechanisms | `41,821` 7-pt behaviors | `3,093` derived strategies).
- **Audit CLI:** `scripts/discovery_benchmark.py --seed 2026 --strict`
