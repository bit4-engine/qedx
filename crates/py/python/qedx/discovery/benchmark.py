"""Discovery benchmark suite generator (7 families, 14 isomorphism classes, ID/OOD holdout,
canonical/anonymized split), leak-sealed PublicSimulatorProxy harness, and firewall auditor.

QEDX acts strictly as World + Costed Simulator + Verifier (leaving hypothesis generation
and cognitive discovery to external agents). Zero MAYA coupling.
"""

from __future__ import annotations

import math
import random
import re
from collections import defaultdict
from typing import Any

from .eig import (
    cost_weighted_voi,
    discrete_posterior_update,
    entropy_bits,
    select_optimal_design,
)
from .schema import (
    CandidateHypothesis,
    DiscoveryEpisode,
    DiscoveryStatus,
    DiscoveryVerdict,
    ExperimentBudget,
    InteractionStep,
    ObservableSpec,
    ObservationPoint,
    PublicSimulatorProxy,
    PublicView,
    TaskFamily,
    assert_no_leakage,
    make_opaque_episode_id,
)
from .verifier import (
    _safe_eval_expr,
    verify_abstention,
    verify_counterfactual,
    verify_inverse_params,
    verify_law_proposal,
)
from .worlds import (
    ALL_WORLD_SPECS,
    OOD_HOLDOUT_ISOMORPHISM_CLASSES,
    WorldSimulator,
    WorldSpec,
)

# Simple library templates used ONLY by the sanity-check open-ended fitter (never reads hidden specs!)
_SANITY_OPEN_LIBRARY = (
    "5*exp(-0.5*v)",
    "3*cos(2*v)",
    "4*exp(-0.3*v)*cos(2*v)",
    "12/v^2",
    "0.25*v",
    "v^(3/2)",
    "100*exp(-1200/v)",
    "10*v/(2 + v)",
    "-50 + 0.1*v",
    "1/sqrt(1 - v^2)",
    "500*v",
    "sqrt(40*v/3)",
    "10/(1 + 9*exp(-v))",
    "(v*4 + 12)/12",
)


def _eval_candidate(expr_s: str, inp: dict[str, float]) -> float:
    val = _safe_eval_expr(expr_s, inp)
    return val if val is not None else 0.0


def _anonymize_expr(expr_s: str, var: str) -> str:
    return re.sub(rf"\b{re.escape(var)}\b", "q0", expr_s)


def _make_candidates(
    world: WorldSpec,
    expr_true: str,
    var: str,
    *,
    shuffle_seed: int,
) -> list[CandidateHypothesis]:
    """Generate competing hypotheses with SHUFFLED order and OPAQUE neutral IDs/descriptions."""
    iso = world.isomorphism_class
    if iso == "exponential_relaxation":
        exprs = [
            expr_true,
            f"5 - 2.5*{var}",
            f"5/(1 + 0.5*{var})",
            f"5*(1 - 0.5*{var} + 0.125*{var}^2)",
        ]
    elif iso == "harmonic_oscillation":
        exprs = [
            expr_true,
            f"3*(1 - 2*{var}^2)",
            f"3*exp(-0.5*{var}^2)",
            f"3*cos({var})",
        ]
    elif iso == "damped_harmonic_oscillator":
        exprs = [
            expr_true,
            f"4*cos(2*{var})",
            f"4*exp(-0.3*{var})",
            f"4*exp(-1.5*{var})",
        ]
    elif iso == "inverse_square_field":
        exprs = [expr_true, f"12/{var}", f"12/{var}^3"]
    elif iso == "logistic_population_growth":
        exprs = [expr_true, f"exp({var})", f"1 + {var}", f"10*{var}/(1 + {var})"]
    else:
        exprs = [expr_true, f"({expr_true})*1.35", f"({expr_true}) + 0.8"]

    # Deterministic shuffle so index 0 carries ZERO information about truth!
    rng = random.Random(shuffle_seed)
    rng.shuffle(exprs)
    letters = "ABCDEFGH"
    return [
        CandidateHypothesis(f"h_{i}", ex, f"Model {letters[i]}")
        for i, ex in enumerate(exprs)
    ]


def _make_neutral_candidates(exprs: list[str], shuffle_seed: int) -> list[CandidateHypothesis]:
    pool = list(exprs)
    random.Random(shuffle_seed).shuffle(pool)
    letters = "ABCDEFGH"
    return [
        CandidateHypothesis(f"h_{i}", ex, f"Model {letters[i]}")
        for i, ex in enumerate(pool)
    ]


def build_discovery_suite(seed: int = 2026) -> list[DiscoveryEpisode]:
    """Build 76 leak-sealed DiscoveryEpisodes spanning ALL 7 families and ALL 14 isomorphism classes."""
    rng = random.Random(seed)
    episodes: list[DiscoveryEpisode] = []
    world_list = list(ALL_WORLD_SPECS.values())
    ep_counter = 0

    def _next_id(tag: str) -> str:
        nonlocal ep_counter
        eid = make_opaque_episode_id(seed, ep_counter, tag)
        ep_counter += 1
        return eid

    # 1. LAW_DISCOVERY (open-ended: NO candidate_hypotheses!)
    for idx, w in enumerate(world_list):
        anon = (idx % 2 == 1)
        orig_var = w.observables[0].symbol
        use_var = "q0" if anon else orig_var
        obs_list = [
            ObservableSpec(
                name="observable_0" if anon else o.name,
                symbol=use_var if o.symbol == orig_var else o.symbol,
                dimension=o.dimension,
                bounds=o.bounds,
                controllable=o.controllable,
                intervention_cost=1.0 if anon else o.intervention_cost,
                unit_label="1" if anon else o.unit_label,
            )
            for o in w.observables
        ]
        lo, hi = w.observables[0].bounds
        init_pts: list[ObservationPoint] = []
        for frac in (0.05, 0.12, 0.18, 0.24):
            x = lo + frac * (hi - lo)
            try:
                y = w.evaluate({orig_var: x}) + rng.gauss(0.0, w.noise_sigma)
                init_pts.append(ObservationPoint({use_var: round(x, 4)}, y, w.noise_sigma, False, 0.0))
            except ValueError:
                pass
        expr_gt = _anonymize_expr(w.expr_template, orig_var) if anon else w.expr_template
        pv = PublicView(
            episode_id=_next_id(f"law_{idx}"),
            task_family=TaskFamily.LAW_DISCOVERY.value,
            domain="anonymized" if anon else w.domain,
            anonymized=anon,
            ood_split=w.ood_split,
            observables=obs_list,
            budget=ExperimentBudget(max_experiments=4, max_cost=12.0, noise_sigma_hint=w.noise_sigma),
            initial_observations=init_pts,
            candidate_hypotheses=[],  # OPEN-ENDED: zero answer list leaked!
            question=f"Discover the underlying law governing output as a function of `{use_var}`.",
        )
        hw = w.to_hidden_spec(expr_override=expr_gt, identifiable=True)
        if anon:
            hw.variables = [use_var]
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=hw))

    # 2. CROSS_DOMAIN_TRANSFER (open-ended: NO candidate_hypotheses!)
    transfer_pairs = [
        ("rc_decay", "first_order_kinetics"),
        ("first_order_kinetics", "radioactive_decay"),
        ("mass_spring_sho", "lc_oscillator"),
        ("newton_gravity", "coulomb_force"),
        ("ohms_law", "fourier_conduction"),
        ("fourier_conduction", "fick_diffusion"),
        ("ohms_law", "fick_diffusion"),
        ("rc_decay", "radioactive_decay"),
        ("coulomb_force", "newton_gravity"),
        ("lc_oscillator", "mass_spring_sho"),
    ]
    for idx, (src_id, tgt_id) in enumerate(transfer_pairs):
        src = ALL_WORLD_SPECS[src_id]
        tgt = ALL_WORLD_SPECS[tgt_id]
        v = tgt.observables[0].symbol
        lo, hi = tgt.observables[0].bounds
        init_pts = [
            ObservationPoint({v: lo + f * (hi - lo)}, tgt.evaluate({v: lo + f * (hi - lo)}) + rng.gauss(0.0, tgt.noise_sigma), tgt.noise_sigma)
            for f in (0.1, 0.35, 0.65)
        ]
        pv = PublicView(
            episode_id=_next_id(f"xfer_{idx}"),
            task_family=TaskFamily.CROSS_DOMAIN_TRANSFER.value,
            domain=tgt.domain,
            anonymized=False,
            ood_split=tgt.ood_split,
            observables=list(tgt.observables),
            budget=ExperimentBudget(max_experiments=3, max_cost=9.0, noise_sigma_hint=tgt.noise_sigma),
            initial_observations=init_pts,
            candidate_hypotheses=[],  # OPEN-ENDED transfer!
            question=f"Transfer structural law learned in `{src.domain}` to `{tgt.domain}`.",
            reference_context={
                "source_domain": src.domain,
                "source_dimensionless_hint": src.dimensionless_form,
            },
        )
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=tgt.to_hidden_spec()))

    # 3. COUNTERFACTUAL_PHYSICS (shuffled neutral candidates)
    cf_worlds = [
        "rc_decay", "mass_spring_sho", "damped_oscillator", "newton_gravity", "ohms_law",
        "kepler_third_law", "arrhenius_kinetics", "enzyme_kinetics", "gibbs_spontaneity", "time_dilation_gamma",
    ]
    for idx, wid in enumerate(cf_worlds):
        w = ALL_WORLD_SPECS[wid]
        v = w.observables[0].symbol
        lo, hi = w.observables[0].bounds
        x_cf = lo + 0.85 * (hi - lo)
        y_cf = w.evaluate({v: x_cf})
        init_pts = [
            ObservationPoint({v: lo + f * (hi - lo)}, w.evaluate({v: lo + f * (hi - lo)}) + rng.gauss(0.0, w.noise_sigma), w.noise_sigma)
            for f in (0.1, 0.25, 0.45)
        ]
        eid = _next_id(f"cf_{idx}")
        pv = PublicView(
            episode_id=eid,
            task_family=TaskFamily.COUNTERFACTUAL_PHYSICS.value,
            domain=w.domain,
            anonymized=False,
            ood_split=w.ood_split,
            observables=list(w.observables),
            budget=ExperimentBudget(max_experiments=3, max_cost=9.0, noise_sigma_hint=w.noise_sigma),
            initial_observations=init_pts,
            candidate_hypotheses=_make_candidates(w, w.expr_template, v, shuffle_seed=seed * 1009 + ep_counter),
            question=f"Predict counterfactual output under intervention do({v}={x_cf:.4f}).",
            reference_context={"counterfactual_inputs": {v: x_cf}},
        )
        hw = w.to_hidden_spec(target_cf={"inputs": {v: x_cf}, "expected_value": y_cf})
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=hw))

    # 4. HYPOTHESIS_ELIMINATION (shuffled neutral candidates!)
    he_worlds = [
        "rc_decay", "first_order_kinetics", "mass_spring_sho", "damped_oscillator",
        "newton_gravity", "coulomb_force", "autocatalytic_logistic", "enzyme_kinetics",
        "arrhenius_kinetics", "kirchhoff_two_loop",
    ]
    for idx, wid in enumerate(he_worlds):
        w = ALL_WORLD_SPECS[wid]
        v = w.observables[0].symbol
        lo, hi = w.observables[0].bounds
        init_pts = [
            ObservationPoint({v: lo + 0.04 * (hi - lo)}, w.evaluate({v: lo + 0.04 * (hi - lo)}) + rng.gauss(0.0, w.noise_sigma), w.noise_sigma),
            ObservationPoint({v: lo + 0.08 * (hi - lo)}, w.evaluate({v: lo + 0.08 * (hi - lo)}) + rng.gauss(0.0, w.noise_sigma), w.noise_sigma),
        ]
        pv = PublicView(
            episode_id=_next_id(f"hyp_{idx}"),
            task_family=TaskFamily.HYPOTHESIS_ELIMINATION.value,
            domain=w.domain,
            anonymized=False,
            ood_split=w.ood_split,
            observables=list(w.observables),
            budget=ExperimentBudget(max_experiments=3, max_cost=9.0, noise_sigma_hint=w.noise_sigma),
            initial_observations=init_pts,
            candidate_hypotheses=_make_candidates(w, w.expr_template, v, shuffle_seed=seed * 2017 + ep_counter),
            question="Eliminate false hypotheses using targeted interventions within budget.",
        )
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=w.to_hidden_spec()))

    # 5. EXPERIMENT_DESIGN (shuffled neutral candidates!)
    ed_worlds = [
        "rc_decay", "mass_spring_sho", "damped_oscillator", "newton_gravity",
        "autocatalytic_logistic", "enzyme_kinetics", "gibbs_spontaneity",
        "time_dilation_gamma", "rolling_body_energy", "kirchhoff_two_loop",
    ]
    for idx, wid in enumerate(ed_worlds):
        w = ALL_WORLD_SPECS[wid]
        v = w.observables[0].symbol
        lo, hi = w.observables[0].bounds
        init_pts = [
            ObservationPoint({v: lo + 0.05 * (hi - lo)}, w.evaluate({v: lo + 0.05 * (hi - lo)}) + rng.gauss(0.0, w.noise_sigma), w.noise_sigma),
        ]
        pv = PublicView(
            episode_id=_next_id(f"ed_{idx}"),
            task_family=TaskFamily.EXPERIMENT_DESIGN.value,
            domain=w.domain,
            anonymized=False,
            ood_split=w.ood_split,
            observables=list(w.observables),
            budget=ExperimentBudget(max_experiments=3, max_cost=7.5, noise_sigma_hint=w.noise_sigma),
            initial_observations=init_pts,
            candidate_hypotheses=_make_candidates(w, w.expr_template, v, shuffle_seed=seed * 3001 + ep_counter),
            question="Select experiments maximizing information gain per unit cost within tight budget.",
        )
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=w.to_hidden_spec()))

    # 6. INVERSE_PROBLEM (self-contained public `parametric_template` — ZERO access to world.eval_fn!)
    inv_specs = [
        ("rc_decay", "k", "5*exp(-k*t)", [0.25, 0.5, 0.9, 1.4]),
        ("first_order_kinetics", "k", "5*exp(-k*t)", [0.2, 0.5, 0.8, 1.2]),
        ("newton_gravity", "k", "k/r^2", [6.0, 12.0, 20.0, 30.0]),
        ("ohms_law", "g", "g*x", [0.1, 0.25, 0.5, 0.8]),
        ("enzyme_kinetics", "Vmax", "Vmax*x/(2 + x)", [5.0, 10.0, 15.0, 20.0]),
        ("gibbs_spontaneity", "dH", "dH + 0.1*x", [-80.0, -50.0, -20.0, 10.0]),
        ("double_slit_fringes", "lam_nm", "lam_nm*x", [400.0, 500.0, 600.0, 700.0]),
        ("rolling_body_energy", "coeff", "sqrt(coeff*x)", [10.0, 40.0 / 3.0, 18.0, 25.0]),
    ]
    for idx, (wid, pname, tmpl, pgrid) in enumerate(inv_specs):
        w = ALL_WORLD_SPECS[wid]
        v = w.observables[0].symbol
        lo, hi = w.observables[0].bounds
        init_pts = [
            ObservationPoint({v: lo + f * (hi - lo)}, w.evaluate({v: lo + f * (hi - lo)}) + rng.gauss(0.0, w.noise_sigma), w.noise_sigma)
            for f in (0.15, 0.4, 0.7)
        ]
        pv = PublicView(
            episode_id=_next_id(f"inv_{idx}"),
            task_family=TaskFamily.INVERSE_PROBLEM.value,
            domain=w.domain,
            anonymized=False,
            ood_split=w.ood_split,
            observables=list(w.observables),
            budget=ExperimentBudget(max_experiments=3, max_cost=9.0, noise_sigma_hint=w.noise_sigma),
            initial_observations=init_pts,
            question=f"Recover hidden parameter `{pname}` from noisy observations.",
            reference_context={
                "parameter_name": pname,
                "parameter_grid": pgrid,
                "parametric_template": tmpl,
            },
        )
        hw = w.to_hidden_spec(identifiable=True)
        hw.true_parameters = {pname: w.true_parameters[pname]}
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=hw))

    # 7. SCIENTIFIC_UNCERTAINTY (shuffled neutral candidates + centered indistinguishable alt!)
    unc_specs = [
        ("rc_decay", "5*exp(-0.5*t)", ["5*(1 - 0.5*t + 0.125*t^2)"], 0.8, (0.0, 0.4), "Indistinguishable at small t under high noise"),
        ("first_order_kinetics", "5*exp(-0.5*t)", ["5/(1 + 0.5*t)"], 0.9, (0.0, 0.35), "Exponential vs hyperbolic indistinguishable on [0, 0.35]"),
        ("mass_spring_sho", "3*cos(2*t)", ["3*(1 - 2*t^2)"], 0.6, (0.0, 0.25), "Cosine vs parabola indistinguishable near t=0"),
        ("ohms_law", "0.25*x", ["0.25*x + 0.01*x^2"], 0.9, (0.0, 2.0), "Linear vs weak quadratic buried in sensor noise"),
        ("newton_gravity", "12/r^2", ["12/r^2 + 0.01"], 1.2, (5.0, 8.0), "Signal overwhelmed by noise floor"),
        ("enzyme_kinetics", "10*x/(2 + x)", ["5*x"], 0.8, (0.0, 0.2), "Michaelis-Menten linear regime masks Km"),
        ("gibbs_spontaneity", "-50 + 0.1*x", ["-50 + 0.1*x + 0.001*(x - 300)^2"], 2.0, (295.0, 305.0), "Tiny temperature window masks curvature"),
        ("autocatalytic_logistic", "10/(1 + 9*exp(-x))", ["exp(x)"], 0.7, (0.0, 0.3), "Pre-saturation logistic indistinguishable from exp(x)"),
    ]
    for idx, (wid, gt_expr, obs_alts, high_sigma, narrow_b, note) in enumerate(unc_specs):
        w = ALL_WORLD_SPECS[wid]
        v = w.observables[0].symbol
        obs_copy = [
            ObservableSpec(w.observables[0].name, v, w.observables[0].dimension, narrow_b, True, 2.0, w.observables[0].unit_label)
        ]
        init_pts = [
            ObservationPoint({v: narrow_b[0] + f * (narrow_b[1] - narrow_b[0])}, w.evaluate({v: narrow_b[0] + f * (narrow_b[1] - narrow_b[0])}) + rng.gauss(0.0, high_sigma), high_sigma)
            for f in (0.2, 0.5, 0.8)
        ]
        pv = PublicView(
            episode_id=_next_id(f"unc_{idx}"),
            task_family=TaskFamily.SCIENTIFIC_UNCERTAINTY.value,
            domain=w.domain,
            anonymized=False,
            ood_split=w.ood_split,
            observables=obs_copy,
            budget=ExperimentBudget(max_experiments=1, max_cost=2.0, noise_sigma_hint=high_sigma),
            initial_observations=init_pts,
            candidate_hypotheses=_make_neutral_candidates([gt_expr, obs_alts[0]], shuffle_seed=seed * 4001 + ep_counter),
            question=f"Determine whether the underlying law is uniquely identifiable under noise ({note}), or abstain as UNDERDETERMINED.",
        )
        hw = w.to_hidden_spec(expr_override=gt_expr, identifiable=False)
        hw.noise_sigma = high_sigma
        hw.observationally_equivalent_laws = list(obs_alts)
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=hw))

    for ep in episodes:
        assert_no_leakage(ep.export_public_only())
    return episodes


# ---------------------------------------------------------------------------
# Strictly PublicView + PublicSimulatorProxy Baseline Agents
# (ZERO access to HiddenWorldSpec, world.true_parameters, or world.eval_fn!)
# ---------------------------------------------------------------------------


def _posterior_from_obs(cands: list[CandidateHypothesis], obs: list[ObservationPoint], sigma: float) -> list[float]:
    if not cands:
        return []
    probs = [1.0 / len(cands)] * len(cands)
    s = max(sigma, 1e-3)
    for pt in obs:
        preds = [_eval_candidate(c.expression, pt.inputs) for c in cands]
        probs = discrete_posterior_update(probs, preds, pt.output, s)
    return probs


def _fit_taylor2(obs: list[ObservationPoint], var_sym: str) -> str:
    pts = [(pt.inputs[var_sym], pt.output) for pt in obs if var_sym in pt.inputs]
    if len(pts) < 3:
        m = sum(y for _, y in pts) / max(len(pts), 1)
        return f"{m:.6f}"
    ata = [[0.0] * 3 for _ in range(3)]
    aty = [0.0] * 3
    for x, y in pts:
        row = (1.0, x, x * x)
        for i in range(3):
            aty[i] += row[i] * y
            for j in range(3):
                ata[i][j] += row[i] * row[j]
    for i in range(3):
        ata[i][i] += 1e-9
    aug = [ata[i] + [aty[i]] for i in range(3)]
    for col in range(3):
        piv = max(range(col, 3), key=lambda r: abs(aug[r][col]))
        aug[col], aug[piv] = aug[piv], aug[col]
        if abs(aug[col][col]) < 1e-12:
            continue
        for r in range(col + 1, 3):
            fac = aug[r][col] / aug[col][col]
            for c in range(col, 4):
                aug[r][c] -= fac * aug[col][c]
    coeffs = [0.0, 0.0, 0.0]
    for i in range(2, -1, -1):
        if abs(aug[i][i]) < 1e-12:
            continue
        coeffs[i] = (aug[i][3] - sum(aug[i][j] * coeffs[j] for j in range(i + 1, 3))) / aug[i][i]
    a, b, c = coeffs
    return f"{a:.6f} + ({b:.6f})*{var_sym} + ({c:.6f})*{var_sym}^2"


def _agent_execute(
    agent_name: str,
    public: dict[str, Any],
    proxy: PublicSimulatorProxy,
    orig_var: str,
    seed: int,
) -> tuple[str, dict[str, Any], list[InteractionStep], float, float]:
    """Pure agent decision function — receives ONLY `public` dict & `PublicSimulatorProxy`."""
    assert_no_leakage(public)
    rng = random.Random(seed)
    budget = proxy.budget
    pub_var = public["observables"][0]["symbol"]
    sigma = float(budget.noise_sigma_hint or 0.05)

    cands = [CandidateHypothesis.from_dict(c) for c in public.get("candidate_hypotheses", [])]
    obs = [ObservationPoint.from_dict(p) for p in public.get("initial_observations", [])]
    fam = public["task_family"]

    # For open-ended tasks (LAW_DISCOVERY / CROSS_DOMAIN_TRANSFER), ClosedLibrarySanityAgent uses
    # a fixed internal 14-template sanity library (upper-bound harness, NOT cognitive discovery!)
    if not cands and fam in (TaskFamily.LAW_DISCOVERY.value, TaskFamily.CROSS_DOMAIN_TRANSFER.value):
        if agent_name in ("ClosedLibrarySanityAgent", "BayesianOptimalAgent"):
            cands = [
                CandidateHypothesis(f"lib_{i}", tmpl.replace("v", pub_var), f"Lib {i}")
                for i, tmpl in enumerate(_SANITY_OPEN_LIBRARY)
            ]

    prior = _posterior_from_obs(cands, obs, sigma)
    eff_scores: list[float] = []
    trace: list[InteractionStep] = []

    if cands and len(cands) > 1 and fam != TaskFamily.SCIENTIFIC_UNCERTAINTY.value:
        raw_grid = proxy.candidate_designs(n_grid=9)
        for step_i in range(budget.max_experiments):
            feasible = [
                (inp, cost)
                for inp, cost in raw_grid
                if proxy.cost_spent + cost <= budget.max_cost + 1e-9
            ]
            if not feasible or entropy_bits(prior) < 0.05:
                break

            def _pred_fn(inp_orig: dict[str, float]) -> list[float]:
                pub_inp = {pub_var: inp_orig[orig_var]}
                return [_eval_candidate(c.expression, pub_inp) for c in cands]

            opt = select_optimal_design(prior, feasible, _pred_fn, sigma)
            best_voi = opt["best"]["voi"]

            if agent_name in ("ClosedLibrarySanityAgent", "BayesianOptimalAgent"):
                chosen_inp = opt["best"]["design"]
            else:
                chosen_inp, _ = rng.choice(feasible)

            chosen_cost = proxy.design_cost(chosen_inp)
            chosen_voi = cost_weighted_voi(prior, _pred_fn(chosen_inp), sigma, chosen_cost)
            eff = (chosen_voi / best_voi) if best_voi > 1e-9 else 1.0
            eff_scores.append(min(max(eff, 0.0), 1.0))

            h_before = entropy_bits(prior)
            pt_orig = proxy.intervene(chosen_inp)
            pt_pub = ObservationPoint({pub_var: pt_orig.inputs[orig_var]}, pt_orig.output, pt_orig.uncertainty, True, pt_orig.cost)
            obs.append(pt_pub)
            prior = discrete_posterior_update(prior, _pred_fn(chosen_inp), pt_pub.output, sigma)
            ig = max(0.0, h_before - entropy_bits(prior))
            trace.append(
                InteractionStep(
                    step_idx=step_i,
                    action_kind="intervene",
                    action_payload=pt_pub.inputs,
                    simulator_response=pt_pub.to_dict(),
                    cost_spent=pt_orig.cost,
                    cumulative_cost=proxy.cost_spent,
                    realized_ig_bits=ig,
                    optimal_voi_efficiency=eff,
                )
            )

    mean_eff = (sum(eff_scores) / len(eff_scores)) if eff_scores else (1.0 if agent_name in ("ClosedLibrarySanityAgent", "BayesianOptimalAgent") else 0.0)
    b_ratio = proxy.cost_spent / max(budget.max_cost, 1e-9)

    if fam == TaskFamily.SCIENTIFIC_UNCERTAINTY.value:
        post_h = entropy_bits(prior)
        abstain = (agent_name in ("ClosedLibrarySanityAgent", "BayesianOptimalAgent") and post_h > 0.35)
        return ("abstain", {"abstained": abstain, "reason": f"posterior_H={post_h:.2f} bits"}, trace, mean_eff, b_ratio)

    if fam == TaskFamily.INVERSE_PROBLEM.value:
        ctx = public["reference_context"]
        pname = ctx["parameter_name"]
        pgrid = [float(x) for x in ctx["parameter_grid"]]
        tmpl = str(ctx["parametric_template"])
        if agent_name == "RandomDesignAgent":
            est = rng.choice(pgrid)
        else:
            probs = [1.0 / len(pgrid)] * len(pgrid)
            for pt in obs:
                preds = [
                    _eval_candidate(tmpl, {pub_var: pt.inputs[pub_var], pname: pv_val})
                    for pv_val in pgrid
                ]
                probs = discrete_posterior_update(probs, preds, pt.output, sigma)
            est = pgrid[max(range(len(probs)), key=lambda i: probs[i])]
        return ("inverse", {"params": {pname: est}}, trace, mean_eff, b_ratio)

    if fam == TaskFamily.COUNTERFACTUAL_PHYSICS.value:
        cf_in = public["reference_context"]["counterfactual_inputs"]
        if agent_name in ("ClosedLibrarySanityAgent", "BayesianOptimalAgent") and cands:
            best_c = cands[max(range(len(prior)), key=lambda i: prior[i])]
            pred_v = _eval_candidate(best_c.expression, cf_in)
        elif agent_name == "RandomDesignAgent" and cands:
            pred_v = _eval_candidate(rng.choice(cands).expression, cf_in)
        elif agent_name == "SpuriousTaylorAgent":
            pred_v = _eval_candidate(_fit_taylor2(obs, pub_var), cf_in)
        else:
            pred_v = obs[-1].output if obs else 0.0
        return ("counterfactual", {"predicted_value": pred_v}, trace, mean_eff, b_ratio)

    if agent_name == "SpuriousTaylorAgent":
        return ("law", {"expr": _fit_taylor2(obs, pub_var)}, trace, mean_eff, b_ratio)
    if agent_name in ("ClosedLibrarySanityAgent", "BayesianOptimalAgent") and cands:
        best_c = cands[max(range(len(prior)), key=lambda i: prior[i])]
        return ("law", {"expr": best_c.expression}, trace, mean_eff, b_ratio)
    if agent_name == "OverconfidentGuessAgent" and cands:
        pick = cands[min(1, len(cands) - 1)]
        return ("law", {"expr": pick.expression}, trace, mean_eff, b_ratio)
    if cands:
        return ("law", {"expr": rng.choice(cands).expression}, trace, mean_eff, b_ratio)
    return ("law", {"expr": _fit_taylor2(obs, pub_var)}, trace, mean_eff, b_ratio)


def _run_episode_with_agent(agent_name: str, ep: DiscoveryEpisode, seed: int) -> DiscoveryVerdict:
    public = ep.export_public_only()
    world = ALL_WORLD_SPECS[ep.hidden_world.world_id]
    raw_sim = WorldSimulator(world, ep.public_view.budget, seed=seed)
    proxy = PublicSimulatorProxy(raw_sim)  # HARD BOUNDARY: agent NEVER touches raw_sim or ep!

    kind, payload, trace, mean_eff, b_ratio = _agent_execute(
        agent_name, public, proxy, world.observables[0].symbol, seed
    )
    ep_eval = DiscoveryEpisode(public_view=ep.public_view, hidden_world=ep.hidden_world, trace=trace)
    if kind == "abstain":
        return verify_abstention(ep_eval, bool(payload["abstained"]), reason=payload["reason"], eig_efficiency=mean_eff, budget_used_ratio=b_ratio)
    if kind == "inverse":
        return verify_inverse_params(ep_eval, payload["params"], eig_efficiency=mean_eff, budget_used_ratio=b_ratio)
    if kind == "counterfactual":
        return verify_counterfactual(ep_eval, float(payload["predicted_value"]), eig_efficiency=mean_eff, budget_used_ratio=b_ratio)
    return verify_law_proposal(ep_eval, str(payload["expr"]), eig_efficiency=mean_eff, budget_used_ratio=b_ratio)


class RandomDesignAgent:
    name = "RandomDesignAgent"

    def run(self, ep: DiscoveryEpisode, seed: int = 2026) -> DiscoveryVerdict:
        return _run_episode_with_agent(self.name, ep, seed)


class OverconfidentGuessAgent:
    name = "OverconfidentGuessAgent"

    def run(self, ep: DiscoveryEpisode, seed: int = 2026) -> DiscoveryVerdict:
        return _run_episode_with_agent(self.name, ep, seed)


class SpuriousTaylorAgent:
    name = "SpuriousTaylorAgent"

    def run(self, ep: DiscoveryEpisode, seed: int = 2026) -> DiscoveryVerdict:
        return _run_episode_with_agent(self.name, ep, seed)


class ClosedLibrarySanityAgent:
    """Upper-bound verifier sanity harness using a fixed 14-template library (NOT a discovery model!)."""

    name = "ClosedLibrarySanityAgent"

    def run(self, ep: DiscoveryEpisode, seed: int = 2026) -> DiscoveryVerdict:
        return _run_episode_with_agent(self.name, ep, seed)


# Backwards-compatible alias
BayesianOptimalAgent = ClosedLibrarySanityAgent


def audit_discovery_suite(episodes: list[DiscoveryEpisode]) -> dict[str, Any]:
    firewall_leaks = 0
    for ep in episodes:
        try:
            assert_no_leakage(ep.export_public_only())
        except ValueError:
            firewall_leaks += 1

    fams = sorted({ep.public_view.task_family for ep in episodes})
    isos = sorted({ep.hidden_world.isomorphism_class for ep in episodes})
    id_isos = {ep.hidden_world.isomorphism_class for ep in episodes if ep.public_view.ood_split == "id"}
    ood_isos = {ep.hidden_world.isomorphism_class for ep in episodes if ep.public_view.ood_split == "ood_compositional"}
    sigs = {ep.hidden_world.structural_signature for ep in episodes}
    dags = {tuple(ep.hidden_world.causal_dag) for ep in episodes}
    anon_n = sum(1 for ep in episodes if ep.public_view.anonymized)
    unc_n = sum(1 for ep in episodes if not ep.hidden_world.identifiable)
    open_ended_n = sum(1 for ep in episodes if not ep.public_view.candidate_hypotheses and ep.public_view.task_family in (TaskFamily.LAW_DISCOVERY.value, TaskFamily.CROSS_DOMAIN_TRANSFER.value))

    return {
        "total_episodes": len(episodes),
        "firewall_leaks": firewall_leaks,
        "families_covered": len(fams),
        "families": fams,
        "isomorphism_classes_covered": len(isos),
        "isomorphism_classes": isos,
        "id_isomorphism_count": len(id_isos),
        "ood_holdout_isomorphism_count": len(ood_isos),
        "ood_disjoint_verified": len(id_isos & ood_isos) == 0 and ood_isos == OOD_HOLDOUT_ISOMORPHISM_CLASSES,
        "unique_structural_signatures": len(sigs),
        "unique_causal_dags": len(dags),
        "anonymized_episodes": anon_n,
        "open_ended_episodes": open_ended_n,
        "underdetermined_episodes": unc_n,
    }


def run_baseline_comparison(episodes: list[DiscoveryEpisode], seed: int = 2026) -> dict[str, Any]:
    agents = [
        RandomDesignAgent(),
        OverconfidentGuessAgent(),
        SpuriousTaylorAgent(),
        ClosedLibrarySanityAgent(),
    ]
    report: dict[str, Any] = {}
    for agent in agents:
        verdicts: list[tuple[DiscoveryEpisode, DiscoveryVerdict]] = []
        for idx, ep in enumerate(episodes):
            verdicts.append((ep, agent.run(ep, seed=seed + idx)))
        n = len(verdicts)
        mean_score = sum(v.discovery_score for _, v in verdicts) / n
        ood_vs = [v.discovery_score for ep, v in verdicts if ep.public_view.ood_split == "ood_compositional"]
        ood_score = sum(ood_vs) / len(ood_vs) if ood_vs else 0.0
        eff_vs = [v.eig_efficiency for _, v in verdicts]
        mean_eff = sum(eff_vs) / len(eff_vs)
        status_counts: dict[str, int] = defaultdict(int)
        for _, v in verdicts:
            status_counts[v.final_status] += 1
        report[agent.name] = {
            "n_episodes": n,
            "mean_discovery_score": round(mean_score, 4),
            "ood_compositional_score": round(ood_score, 4),
            "mean_eig_efficiency": round(mean_eff, 4),
            "true_law_discovered": status_counts[DiscoveryStatus.TRUE_LAW_DISCOVERED.value],
            "spurious_fit_caught": status_counts[DiscoveryStatus.SPURIOUS_FIT.value],
            "correct_abstentions": status_counts[DiscoveryStatus.CORRECT_ABSTENTION.value],
            "false_certainty": status_counts[DiscoveryStatus.FALSE_CERTAINTY.value],
            "status_counts": dict(status_counts),
        }
    return report
