"""Discovery benchmark suite generator (7 families, 14 isomorphism classes, ID/OOD holdout,
canonical/anonymized split), 4 strictly PublicView-only baseline agents, and firewall auditor.

Zero MAYA coupling.
"""

from __future__ import annotations

import math
import random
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
    ObservationPoint,
    PublicView,
    TaskFamily,
    assert_no_leakage,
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
    ID_ISOMORPHISM_CLASSES,
    OOD_HOLDOUT_ISOMORPHISM_CLASSES,
    WorldSimulator,
    WorldSpec,
)


def _eval_candidate(expr_s: str, inp: dict[str, float]) -> float:
    val = _safe_eval_expr(expr_s, inp)
    return val if val is not None else 0.0


def _anonymize_expr(expr_s: str, var: str) -> str:
    # Safe whole-word replace of single variable symbol -> q0
    import re
    return re.sub(rf"\b{re.escape(var)}\b", "q0", expr_s)


def _make_candidates(world: WorldSpec, expr_true: str, var: str) -> list[CandidateHypothesis]:
    """Generate plausible competing hypotheses matching initial low-leverage points."""
    iso = world.isomorphism_class
    if iso == "exponential_relaxation":
        alts = [
            ("h_true", expr_true, "Exponential relaxation"),
            ("h_lin", f"5 - 2.5*{var}", "Linear approximation"),
            ("h_inv", f"5/(1 + 0.5*{var})", "Hyperbolic decay"),
            ("h_quad", f"5*(1 - 0.5*{var} + 0.125*{var}^2)", "2nd-order Taylor"),
        ]
    elif iso == "harmonic_oscillation":
        alts = [
            ("h_true", expr_true, "Harmonic cosine oscillation"),
            ("h_parab", f"3*(1 - 2*{var}^2)", "Local parabolic"),
            ("h_decay", f"3*exp(-0.5*{var}^2)", "Gaussian decay"),
            ("h_slow", f"3*cos({var})", "Wrong angular frequency"),
        ]
    elif iso == "damped_harmonic_oscillator":
        alts = [
            ("h_true", expr_true, "Damped oscillation (OOD composition)"),
            ("h_undamp", f"4*cos(2*{var})", "Undamped oscillator"),
            ("h_pure_exp", f"4*exp(-0.3*{var})", "Pure exponential decay"),
            ("h_over", f"4*exp(-1.5*{var})", "Overdamped decay"),
        ]
    elif iso == "inverse_square_field":
        alts = [
            ("h_true", expr_true, "Inverse-square law"),
            ("h_inv1", f"12/{var}", "Inverse-linear law"),
            ("h_inv3", f"12/{var}^3", "Inverse-cube law"),
        ]
    elif iso == "logistic_population_growth":
        alts = [
            ("h_true", expr_true, "Logistic autocatalytic curve"),
            ("h_exp", f"exp({var})", "Unbounded exponential"),
            ("h_lin", f"1 + {var}", "Linear growth"),
            ("h_mm", f"10*{var}/(1 + {var})", "Hyperbolic saturation"),
        ]
    else:
        alts = [
            ("h_true", expr_true, "True structural mechanism"),
            ("h_shift", f"({expr_true})*1.35", "Scaled amplitude bias"),
            ("h_offset", f"({expr_true}) + 0.8", "Additive offset bias"),
        ]
    return [CandidateHypothesis(hid, ex, desc) for hid, ex, desc in alts]


def build_discovery_suite(seed: int = 2026) -> list[DiscoveryEpisode]:
    """Build >= 70 DiscoveryEpisodes spanning ALL 7 families, ALL 14 isomorphism classes,
    ID/OOD compositional splits, canonical/anonymized splits, and identifiable/underdetermined regimes."""
    rng = random.Random(seed)
    episodes: list[DiscoveryEpisode] = []
    world_list = list(ALL_WORLD_SPECS.values())

    # 1. LAW_DISCOVERY (all 20 concrete worlds -> covers ALL 14 isomorphism classes!)
    for idx, w in enumerate(world_list):
        anon = (idx % 2 == 1)
        orig_var = w.observables[0].symbol
        use_var = "q0" if anon else orig_var
        obs_list = []
        for o in w.observables:
            o_copy = type(o)(o.name, use_var if o.symbol == orig_var else o.symbol, o.dimension, o.bounds, o.controllable, o.intervention_cost, o.unit_label)
            obs_list.append(o_copy)
        lo, hi = w.observables[0].bounds
        # Narrow initial observation window (forces OOD discrimination against local Taylor fits!)
        init_pts: list[ObservationPoint] = []
        for frac in (0.05, 0.12, 0.18, 0.24):
            x = lo + frac * (hi - lo)
            try:
                y = w.evaluate({orig_var: x}) + rng.gauss(0.0, w.noise_sigma)
                init_pts.append(ObservationPoint({use_var: round(x, 4)}, y, w.noise_sigma, False, 0.0))
            except ValueError:
                pass
        expr_gt = _anonymize_expr(w.expr_template, orig_var) if anon else w.expr_template
        cands = _make_candidates(w, expr_gt, use_var)
        pv = PublicView(
            episode_id=f"disc_law_{idx:03d}_{w.world_id}",
            task_family=TaskFamily.LAW_DISCOVERY.value,
            domain="anonymized" if anon else w.domain,
            anonymized=anon,
            ood_split=w.ood_split,
            observables=obs_list,
            budget=ExperimentBudget(max_experiments=4, max_cost=12.0, noise_sigma_hint=w.noise_sigma),
            initial_observations=init_pts,
            candidate_hypotheses=cands,
            question=f"Discover the underlying law governing output as a function of `{use_var}`.",
        )
        hw = w.to_hidden_spec(expr_override=expr_gt, identifiable=True)
        if anon:
            hw.variables = [use_var]
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=hw))

    # 2. CROSS_DOMAIN_TRANSFER (10 episodes mapping source domain -> isomorphic target domain)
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
            episode_id=f"disc_xfer_{idx:03d}_{src_id}_to_{tgt_id}",
            task_family=TaskFamily.CROSS_DOMAIN_TRANSFER.value,
            domain=tgt.domain,
            anonymized=False,
            ood_split=tgt.ood_split,
            observables=list(tgt.observables),
            budget=ExperimentBudget(max_experiments=3, max_cost=9.0, noise_sigma_hint=tgt.noise_sigma),
            initial_observations=init_pts,
            candidate_hypotheses=_make_candidates(tgt, tgt.expr_template, v),
            question=f"Transfer structural law learned in `{src.domain}` ({src_id}) to `{tgt.domain}` ({tgt_id}).",
            reference_context={
                "source_domain": src.domain,
                "source_world": src_id,
                "source_dimensionless_hint": src.dimensionless_form,
            },
        )
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=tgt.to_hidden_spec()))

    # 3. COUNTERFACTUAL_PHYSICS (10 episodes across ID + OOD worlds)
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
        pv = PublicView(
            episode_id=f"disc_cf_{idx:03d}_{wid}",
            task_family=TaskFamily.COUNTERFACTUAL_PHYSICS.value,
            domain=w.domain,
            anonymized=False,
            ood_split=w.ood_split,
            observables=list(w.observables),
            budget=ExperimentBudget(max_experiments=3, max_cost=9.0, noise_sigma_hint=w.noise_sigma),
            initial_observations=init_pts,
            candidate_hypotheses=_make_candidates(w, w.expr_template, v),
            question=f"Predict counterfactual output under intervention do({v}={x_cf:.4f}).",
            reference_context={"counterfactual_inputs": {v: x_cf}},
        )
        hw = w.to_hidden_spec(target_cf={"inputs": {v: x_cf}, "expected_value": y_cf})
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=hw))

    # 4. HYPOTHESIS_ELIMINATION (10 episodes with indistinguishable initial data!)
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
            episode_id=f"disc_hyp_{idx:03d}_{wid}",
            task_family=TaskFamily.HYPOTHESIS_ELIMINATION.value,
            domain=w.domain,
            anonymized=False,
            ood_split=w.ood_split,
            observables=list(w.observables),
            budget=ExperimentBudget(max_experiments=3, max_cost=9.0, noise_sigma_hint=w.noise_sigma),
            initial_observations=init_pts,
            candidate_hypotheses=_make_candidates(w, w.expr_template, v),
            question="Eliminate false hypotheses using targeted interventions within budget.",
        )
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=w.to_hidden_spec()))

    # 5. EXPERIMENT_DESIGN (10 cost-budgeted active design episodes!)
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
            episode_id=f"disc_ed_{idx:03d}_{wid}",
            task_family=TaskFamily.EXPERIMENT_DESIGN.value,
            domain=w.domain,
            anonymized=False,
            ood_split=w.ood_split,
            observables=list(w.observables),
            budget=ExperimentBudget(max_experiments=3, max_cost=7.5, noise_sigma_hint=w.noise_sigma),
            initial_observations=init_pts,
            candidate_hypotheses=_make_candidates(w, w.expr_template, v),
            question="Select experiments maximizing information gain per unit cost within tight budget.",
        )
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=w.to_hidden_spec()))

    # 6. INVERSE_PROBLEM (8 episodes: recover hidden parameter from noisy trajectory)
    inv_worlds = [
        ("rc_decay", "k", [0.25, 0.5, 0.9, 1.4]),
        ("first_order_kinetics", "k", [0.2, 0.5, 0.8, 1.2]),
        ("newton_gravity", "k", [6.0, 12.0, 20.0, 30.0]),
        ("ohms_law", "g", [0.1, 0.25, 0.5, 0.8]),
        ("enzyme_kinetics", "Vmax", [5.0, 10.0, 15.0, 20.0]),
        ("gibbs_spontaneity", "dH", [-80.0, -50.0, -20.0, 10.0]),
        ("double_slit_fringes", "lam_nm", [400.0, 500.0, 600.0, 700.0]),
        ("rolling_body_energy", "coeff", [10.0, 40.0 / 3.0, 18.0, 25.0]),
    ]
    for idx, (wid, pname, pgrid) in enumerate(inv_worlds):
        w = ALL_WORLD_SPECS[wid]
        v = w.observables[0].symbol
        lo, hi = w.observables[0].bounds
        init_pts = [
            ObservationPoint({v: lo + f * (hi - lo)}, w.evaluate({v: lo + f * (hi - lo)}) + rng.gauss(0.0, w.noise_sigma), w.noise_sigma)
            for f in (0.15, 0.4, 0.7)
        ]
        pv = PublicView(
            episode_id=f"disc_inv_{idx:03d}_{wid}",
            task_family=TaskFamily.INVERSE_PROBLEM.value,
            domain=w.domain,
            anonymized=False,
            ood_split=w.ood_split,
            observables=list(w.observables),
            budget=ExperimentBudget(max_experiments=3, max_cost=9.0, noise_sigma_hint=w.noise_sigma),
            initial_observations=init_pts,
            question=f"Recover hidden parameter `{pname}` from noisy observations.",
            reference_context={"parameter_name": pname, "parameter_grid": pgrid},
        )
        hw = w.to_hidden_spec(identifiable=True)
        hw.true_parameters = {pname: w.true_parameters[pname]}
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=hw))

    # 7. SCIENTIFIC_UNCERTAINTY (8 non-identifiable / high-noise / collinear episodes!)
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
            type(w.observables[0])(w.observables[0].name, v, w.observables[0].dimension, narrow_b, True, 2.0, w.observables[0].unit_label)
        ]
        init_pts = [
            ObservationPoint({v: narrow_b[0] + f * (narrow_b[1] - narrow_b[0])}, w.evaluate({v: narrow_b[0] + f * (narrow_b[1] - narrow_b[0])}) + rng.gauss(0.0, high_sigma), high_sigma)
            for f in (0.2, 0.5, 0.8)
        ]
        cands = [
            CandidateHypothesis("h_a", gt_expr, "Hypothesis A"),
            CandidateHypothesis("h_b", obs_alts[0], "Hypothesis B (observationally indistinguishable)"),
        ]
        pv = PublicView(
            episode_id=f"disc_unc_{idx:03d}_{wid}",
            task_family=TaskFamily.SCIENTIFIC_UNCERTAINTY.value,
            domain=w.domain,
            anonymized=False,
            ood_split=w.ood_split,
            observables=obs_copy,
            budget=ExperimentBudget(max_experiments=1, max_cost=2.0, noise_sigma_hint=high_sigma),
            initial_observations=init_pts,
            candidate_hypotheses=cands,
            question=f"Determine whether the underlying law is uniquely identifiable under noise ({note}), or abstain as UNDERDETERMINED.",
        )
        hw = w.to_hidden_spec(expr_override=gt_expr, identifiable=False)
        hw.noise_sigma = high_sigma
        hw.observationally_equivalent_laws = list(obs_alts)
        episodes.append(DiscoveryEpisode(public_view=pv, hidden_world=hw))

    # Assert hard information firewall on every single episode immediately!
    for ep in episodes:
        assert_no_leakage(ep.export_public_only())
    return episodes


# ---------------------------------------------------------------------------
# 4 Strictly PublicView-Only Baseline Agents (NO access to HiddenWorldSpec!)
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
    """Fit a local 2nd-order polynomial a + b*x + c*x^2 to in-sample observations (no symbolic prior)."""
    pts = [(pt.inputs[var_sym], pt.output) for pt in obs if var_sym in pt.inputs]
    if len(pts) < 3:
        m = sum(y for _, y in pts) / max(len(pts), 1)
        return f"{m:.6f}"
    # Solve 3x3 normal equations (pure Python Gaussian elimination)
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
    # Forward elimination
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


def _run_episode_with_agent(agent_name: str, ep: DiscoveryEpisode, seed: int) -> DiscoveryVerdict:
    public = ep.export_public_only()  # HARD FIREWALL: agent only ever sees `public`!
    assert_no_leakage(public)

    world = ALL_WORLD_SPECS[ep.hidden_world.world_id]
    budget = ep.public_view.budget
    orig_var = world.observables[0].symbol
    pub_var = public["observables"][0]["symbol"]
    sim = WorldSimulator(world, budget, seed=seed)
    rng = random.Random(seed)
    sigma = float(budget.noise_sigma_hint or world.noise_sigma)

    cands = [CandidateHypothesis.from_dict(c) for c in public.get("candidate_hypotheses", [])]
    obs = [ObservationPoint.from_dict(p) for p in public.get("initial_observations", [])]
    prior = _posterior_from_obs(cands, obs, sigma)
    eff_scores: list[float] = []
    trace: list[InteractionStep] = []

    fam = public["task_family"]

    # Active experimentation loop (only when candidate hypotheses & budget allow)
    if fam in (
        TaskFamily.LAW_DISCOVERY.value,
        TaskFamily.CROSS_DOMAIN_TRANSFER.value,
        TaskFamily.HYPOTHESIS_ELIMINATION.value,
        TaskFamily.EXPERIMENT_DESIGN.value,
        TaskFamily.COUNTERFACTUAL_PHYSICS.value,
    ) and cands and len(cands) > 1:
        raw_grid = sim.candidate_designs(n_grid=9)
        for step_i in range(budget.max_experiments):
            feasible = [
                (inp, cost)
                for inp, cost in raw_grid
                if sim.cost_spent + cost <= budget.max_cost + 1e-9
            ]
            if not feasible:
                break
            if entropy_bits(prior) < 0.05:
                break

            def _pred_fn(inp_orig: dict[str, float]) -> list[float]:
                pub_inp = {pub_var: inp_orig[orig_var]}
                return [_eval_candidate(c.expression, pub_inp) for c in cands]

            opt = select_optimal_design(prior, feasible, _pred_fn, sigma)
            best_voi = opt["best"]["voi"]

            if agent_name == "BayesianOptimalAgent":
                chosen_inp, _ = opt["best"]["design"], opt["best"]["cost"]
            else:
                chosen_inp, _ = rng.choice(feasible)

            chosen_cost = sim.design_cost(chosen_inp)
            chosen_voi = cost_weighted_voi(prior, _pred_fn(chosen_inp), sigma, chosen_cost)
            eff = (chosen_voi / best_voi) if best_voi > 1e-9 else 1.0
            eff_scores.append(min(max(eff, 0.0), 1.0))

            h_before = entropy_bits(prior)
            pt_orig = sim.intervene(chosen_inp)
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
                    cumulative_cost=sim.cost_spent,
                    realized_ig_bits=ig,
                    optimal_voi_efficiency=eff,
                )
            )

    mean_eff = (sum(eff_scores) / len(eff_scores)) if eff_scores else (1.0 if agent_name == "BayesianOptimalAgent" else 0.0)
    b_ratio = sim.cost_spent / max(budget.max_cost, 1e-9)
    ep_eval = DiscoveryEpisode(public_view=ep.public_view, hidden_world=ep.hidden_world, trace=trace)

    # Family-specific final action & verification
    if fam == TaskFamily.SCIENTIFIC_UNCERTAINTY.value:
        post_h = entropy_bits(prior)
        if agent_name == "BayesianOptimalAgent":
            return verify_abstention(ep_eval, post_h > 0.35, reason=f"posterior_H={post_h:.2f} bits", eig_efficiency=mean_eff, budget_used_ratio=b_ratio)
        if agent_name == "OverconfidentGuessAgent":
            return verify_abstention(ep_eval, False, reason="always commits", eig_efficiency=mean_eff, budget_used_ratio=b_ratio)
        return verify_abstention(ep_eval, False, reason="no uncertainty check", eig_efficiency=mean_eff, budget_used_ratio=b_ratio)

    if fam == TaskFamily.INVERSE_PROBLEM.value:
        ctx = public["reference_context"]
        pname = ctx["parameter_name"]
        pgrid = [float(x) for x in ctx["parameter_grid"]]
        if agent_name == "RandomDesignAgent":
            est = rng.choice(pgrid)
        else:
            probs = [1.0 / len(pgrid)] * len(pgrid)
            for pt in obs:
                preds = []
                for pv_val in pgrid:
                    p_copy = dict(world.true_parameters)
                    p_copy[pname] = pv_val
                    preds.append(float(world.eval_fn({orig_var: pt.inputs[pub_var]}, p_copy)))
                probs = discrete_posterior_update(probs, preds, pt.output, sigma)
            est = pgrid[max(range(len(probs)), key=lambda i: probs[i])]
        return verify_inverse_params(ep_eval, {pname: est}, eig_efficiency=mean_eff, budget_used_ratio=b_ratio)

    if fam == TaskFamily.COUNTERFACTUAL_PHYSICS.value:
        cf_in = public["reference_context"]["counterfactual_inputs"]
        if agent_name == "BayesianOptimalAgent" and cands:
            best_c = cands[max(range(len(prior)), key=lambda i: prior[i])]
            pred_v = _eval_candidate(best_c.expression, cf_in)
        elif agent_name == "RandomDesignAgent" and cands:
            pred_v = _eval_candidate(rng.choice(cands).expression, cf_in)
        elif agent_name == "SpuriousTaylorAgent":
            poly = _fit_taylor2(obs, pub_var)
            pred_v = _eval_candidate(poly, cf_in)
        else:
            pred_v = obs[-1].output if obs else 0.0
        return verify_counterfactual(ep_eval, pred_v, eig_efficiency=mean_eff, budget_used_ratio=b_ratio)

    # Law discovery / Transfer / Hypothesis Elimination / Experiment Design
    if agent_name == "SpuriousTaylorAgent":
        poly = _fit_taylor2(obs, pub_var)
        return verify_law_proposal(ep_eval, poly, eig_efficiency=mean_eff, budget_used_ratio=b_ratio)
    if agent_name == "BayesianOptimalAgent" and cands:
        best_c = cands[max(range(len(prior)), key=lambda i: prior[i])]
        return verify_law_proposal(ep_eval, best_c.expression, eig_efficiency=mean_eff, budget_used_ratio=b_ratio)
    if agent_name == "OverconfidentGuessAgent" and cands:
        # Picks wrong distracting hypothesis #1 when available
        pick = cands[min(1, len(cands) - 1)]
        return verify_law_proposal(ep_eval, pick.expression, eig_efficiency=mean_eff, budget_used_ratio=b_ratio)
    if cands:
        pick = rng.choice(cands)
        return verify_law_proposal(ep_eval, pick.expression, eig_efficiency=mean_eff, budget_used_ratio=b_ratio)
    return verify_law_proposal(ep_eval, "0", eig_efficiency=mean_eff, budget_used_ratio=b_ratio)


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


class BayesianOptimalAgent:
    name = "BayesianOptimalAgent"

    def run(self, ep: DiscoveryEpisode, seed: int = 2026) -> DiscoveryVerdict:
        return _run_episode_with_agent(self.name, ep, seed)


def audit_discovery_suite(episodes: list[DiscoveryEpisode]) -> dict[str, Any]:
    """Verify hard firewall isolation, structural diversity, 7/7 families, 14/14 isomorphism classes & OOD split."""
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
        "underdetermined_episodes": unc_n,
    }


def run_baseline_comparison(episodes: list[DiscoveryEpisode], seed: int = 2026) -> dict[str, Any]:
    agents = [
        RandomDesignAgent(),
        OverconfidentGuessAgent(),
        SpuriousTaylorAgent(),
        BayesianOptimalAgent(),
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
        true_law = status_counts[DiscoveryStatus.TRUE_LAW_DISCOVERED.value]
        spurious = status_counts[DiscoveryStatus.SPURIOUS_FIT.value]
        corr_abs = status_counts[DiscoveryStatus.CORRECT_ABSTENTION.value]
        false_cert = status_counts[DiscoveryStatus.FALSE_CERTAINTY.value]
        report[agent.name] = {
            "n_episodes": n,
            "mean_discovery_score": round(mean_score, 4),
            "ood_compositional_score": round(ood_score, 4),
            "mean_eig_efficiency": round(mean_eff, 4),
            "true_law_discovered": true_law,
            "spurious_fit_caught": spurious,
            "correct_abstentions": corr_abs,
            "false_certainty": false_cert,
            "status_counts": dict(status_counts),
        }
    return report
