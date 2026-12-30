"""14 distinct `isomorphism_class` scientific worlds with cross-domain pairs, OOD compositional
holdouts, symbol anonymization (`LSR-Transform`), and a costed physical-constraint simulator.

Zero MAYA coupling.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any, Callable

from .schema import (
    DimensionVec,
    ExperimentBudget,
    HiddenWorldSpec,
    ObservableSpec,
    ObservationPoint,
)

# Disjoint isomorphism-class split (OOD compositional holdouts NEVER appear in ID training!).
ID_ISOMORPHISM_CLASSES = frozenset(
    {
        "exponential_relaxation",
        "harmonic_oscillation",
        "inverse_square_field",
        "linear_flux_potential",
        "power_law_kepler",
        "arrhenius_activation",
        "michaelis_menten_saturation",
        "gibbs_affine_thermo",
        "relativistic_lorentz_factor",
        "interference_diffraction",
        "quadratic_energy_conservation",
    }
)

OOD_HOLDOUT_ISOMORPHISM_CLASSES = frozenset(
    {
        "damped_harmonic_oscillator",   # exponential_relaxation o harmonic_oscillation
        "logistic_population_growth",   # autocatalytic sigmoid composition
        "coupled_two_loop_linear",      # multi-loop coupled linear inverse system
    }
)

_DIM_1 = DimensionVec()
_DIM_L = DimensionVec(L=1)
_DIM_T = DimensionVec(T=1)
_DIM_M = DimensionVec(M=1)
_DIM_I = DimensionVec(I=1)
_DIM_THETA = DimensionVec(Theta=1)
_DIM_N = DimensionVec(N=1)
_DIM_V = DimensionVec(L=1, T=-1)
_DIM_F = DimensionVec(M=1, L=1, T=-2)
_DIM_E = DimensionVec(M=1, L=2, T=-2)
_DIM_VOLTAGE = DimensionVec(M=1, L=2, T=-3, I=-1)
_DIM_RES = DimensionVec(M=1, L=2, T=-3, I=-2)
_DIM_CONC = DimensionVec(N=1, L=-3)
_DIM_RATE = DimensionVec(T=-1)


@dataclass
class WorldSpec:
    world_id: str
    domain: str
    isomorphism_class: str
    ood_split: str  # "id" | "ood_compositional"
    expr_template: str
    dimensionless_form: str
    causal_dag: list[tuple[str, str]]
    physical_constraints: list[str]
    observables: list[ObservableSpec]
    true_parameters: dict[str, float]
    noise_sigma: float
    eval_fn: Callable[[dict[str, float], dict[str, float]], float]
    domain_check: Callable[[dict[str, float]], str | None] = field(
        default=lambda _inp: None
    )
    observationally_equivalent_laws: list[str] = field(default_factory=list)
    ood_probe_inputs: list[dict[str, float]] = field(default_factory=list)

    def var_names(self) -> list[str]:
        return [o.symbol for o in self.observables]

    def evaluate(self, inputs: dict[str, float]) -> float:
        err = self.domain_check(inputs)
        if err is not None:
            raise ValueError(f"physical constraint violation: {err}")
        return float(self.eval_fn(inputs, self.true_parameters))

    def to_hidden_spec(self, expr_override: str | None = None, identifiable: bool = True, target_cf: dict[str, Any] | None = None) -> HiddenWorldSpec:
        expr = expr_override or self.expr_template
        return HiddenWorldSpec(
            world_id=self.world_id,
            ground_truth_expr=expr,
            variables=self.var_names(),
            causal_dag=list(self.causal_dag),
            isomorphism_class=self.isomorphism_class,
            dimensionless_form=self.dimensionless_form,
            structural_signature=f"{self.isomorphism_class}|{self.dimensionless_form}",
            physical_constraints=list(self.physical_constraints),
            true_parameters=dict(self.true_parameters),
            noise_sigma=self.noise_sigma,
            identifiable=identifiable,
            observationally_equivalent_laws=list(self.observationally_equivalent_laws),
            target_counterfactual=target_cf,
        )


def _pos_check(*keys: str) -> Callable[[dict[str, float]], str | None]:
    def _chk(inp: dict[str, float]) -> str | None:
        for k in keys:
            if k in inp and inp[k] <= 0.0:
                return f"{k} must be strictly positive (got {inp[k]})"
        return None
    return _chk


def build_world_catalog() -> dict[str, WorldSpec]:
    """Return 20 concrete scientific worlds spanning ALL 14 distinct `isomorphism_class` kernels."""
    catalog: list[WorldSpec] = [
        # 1. exponential_relaxation (3 cross-domain isomorphic twins!)
        WorldSpec(
            world_id="rc_decay",
            domain="circuits",
            isomorphism_class="exponential_relaxation",
            ood_split="id",
            expr_template="5*exp(-0.5*t)",
            dimensionless_form="u = exp(-tau)",
            causal_dag=[("t", "V"), ("tau", "V")],
            physical_constraints=["t >= 0"],
            observables=[ObservableSpec("time", "t", _DIM_T, (0.0, 10.0), True, 1.0, "s")],
            true_parameters={"V0": 5.0, "k": 0.5},
            noise_sigma=0.05,
            eval_fn=lambda inp, p: p["V0"] * math.exp(-p["k"] * inp["t"]),
            domain_check=lambda inp: "t must be >= 0" if inp.get("t", 0.0) < 0.0 else None,
            ood_probe_inputs=[{"t": 4.0}, {"t": 8.0}, {"t": 12.0}],
        ),
        WorldSpec(
            world_id="first_order_kinetics",
            domain="chemistry",
            isomorphism_class="exponential_relaxation",
            ood_split="id",
            expr_template="5*exp(-0.5*t)",
            dimensionless_form="u = exp(-tau)",
            causal_dag=[("t", "C"), ("k", "C")],
            physical_constraints=["t >= 0", "C >= 0"],
            observables=[ObservableSpec("time", "t", _DIM_T, (0.0, 10.0), True, 1.2, "s")],
            true_parameters={"C0": 5.0, "k": 0.5},
            noise_sigma=0.05,
            eval_fn=lambda inp, p: p["C0"] * math.exp(-p["k"] * inp["t"]),
            domain_check=lambda inp: "t must be >= 0" if inp.get("t", 0.0) < 0.0 else None,
            ood_probe_inputs=[{"t": 4.0}, {"t": 8.0}, {"t": 12.0}],
        ),
        WorldSpec(
            world_id="radioactive_decay",
            domain="nuclear",
            isomorphism_class="exponential_relaxation",
            ood_split="id",
            expr_template="5*exp(-0.5*t)",
            dimensionless_form="u = exp(-tau)",
            causal_dag=[("t", "N"), ("lambda", "N")],
            physical_constraints=["t >= 0", "N >= 0"],
            observables=[ObservableSpec("time", "t", _DIM_T, (0.0, 10.0), True, 1.5, "s")],
            true_parameters={"N0": 5.0, "k": 0.5},
            noise_sigma=0.05,
            eval_fn=lambda inp, p: p["N0"] * math.exp(-p["k"] * inp["t"]),
            domain_check=lambda inp: "t must be >= 0" if inp.get("t", 0.0) < 0.0 else None,
            ood_probe_inputs=[{"t": 4.0}, {"t": 8.0}, {"t": 12.0}],
        ),
        # 2. harmonic_oscillation (2 cross-domain twins!)
        WorldSpec(
            world_id="mass_spring_sho",
            domain="mechanics",
            isomorphism_class="harmonic_oscillation",
            ood_split="id",
            expr_template="3*cos(2*t)",
            dimensionless_form="u = cos(omega*t)",
            causal_dag=[("t", "x"), ("omega", "x")],
            physical_constraints=["t >= 0"],
            observables=[ObservableSpec("time", "t", _DIM_T, (0.0, 6.0), True, 1.0, "s")],
            true_parameters={"A": 3.0, "omega": 2.0},
            noise_sigma=0.05,
            eval_fn=lambda inp, p: p["A"] * math.cos(p["omega"] * inp["t"]),
            ood_probe_inputs=[{"t": 1.57}, {"t": 3.14}, {"t": 5.0}],
        ),
        WorldSpec(
            world_id="lc_oscillator",
            domain="circuits",
            isomorphism_class="harmonic_oscillation",
            ood_split="id",
            expr_template="3*cos(2*t)",
            dimensionless_form="u = cos(omega*t)",
            causal_dag=[("t", "q"), ("omega", "q")],
            physical_constraints=["t >= 0"],
            observables=[ObservableSpec("time", "t", _DIM_T, (0.0, 6.0), True, 1.1, "s")],
            true_parameters={"Q0": 3.0, "omega": 2.0},
            noise_sigma=0.05,
            eval_fn=lambda inp, p: p["Q0"] * math.cos(p["omega"] * inp["t"]),
            ood_probe_inputs=[{"t": 1.57}, {"t": 3.14}, {"t": 5.0}],
        ),
        # 3. damped_harmonic_oscillator (OOD compositional holdout!)
        WorldSpec(
            world_id="damped_oscillator",
            domain="mechanics",
            isomorphism_class="damped_harmonic_oscillator",
            ood_split="ood_compositional",
            expr_template="4*exp(-0.3*t)*cos(2*t)",
            dimensionless_form="u = exp(-zeta*tau)*cos(tau)",
            causal_dag=[("t", "envelope"), ("t", "phase"), ("envelope", "x"), ("phase", "x")],
            physical_constraints=["t >= 0", "gamma >= 0"],
            observables=[ObservableSpec("time", "t", _DIM_T, (0.0, 8.0), True, 1.5, "s")],
            true_parameters={"A": 4.0, "gamma": 0.3, "omega": 2.0},
            noise_sigma=0.04,
            eval_fn=lambda inp, p: p["A"] * math.exp(-p["gamma"] * inp["t"]) * math.cos(p["omega"] * inp["t"]),
            ood_probe_inputs=[{"t": 2.5}, {"t": 5.0}, {"t": 8.0}],
        ),
        # 4. inverse_square_field (2 cross-domain twins!)
        WorldSpec(
            world_id="newton_gravity",
            domain="mechanics",
            isomorphism_class="inverse_square_field",
            ood_split="id",
            expr_template="12/r^2",
            dimensionless_form="F*r^2 = const",
            causal_dag=[("r", "F")],
            physical_constraints=["r > 0"],
            observables=[ObservableSpec("radius", "r", _DIM_L, (0.5, 10.0), True, 1.2, "m")],
            true_parameters={"k": 12.0},
            noise_sigma=0.05,
            eval_fn=lambda inp, p: p["k"] / (inp["r"] ** 2),
            domain_check=_pos_check("r"),
            ood_probe_inputs=[{"r": 0.6}, {"r": 5.0}, {"r": 12.0}],
        ),
        WorldSpec(
            world_id="coulomb_force",
            domain="electromagnetism",
            isomorphism_class="inverse_square_field",
            ood_split="id",
            expr_template="12/r^2",
            dimensionless_form="F*r^2 = const",
            causal_dag=[("r", "F")],
            physical_constraints=["r > 0"],
            observables=[ObservableSpec("distance", "r", _DIM_L, (0.5, 10.0), True, 1.3, "m")],
            true_parameters={"k": 12.0},
            noise_sigma=0.05,
            eval_fn=lambda inp, p: p["k"] / (inp["r"] ** 2),
            domain_check=_pos_check("r"),
            ood_probe_inputs=[{"r": 0.6}, {"r": 5.0}, {"r": 12.0}],
        ),
        # 5. linear_flux_potential (3 cross-domain twins!)
        WorldSpec(
            world_id="ohms_law",
            domain="circuits",
            isomorphism_class="linear_flux_potential",
            ood_split="id",
            expr_template="0.25*x",
            dimensionless_form="J/phi = const",
            causal_dag=[("x", "y")],
            physical_constraints=["R > 0"],
            observables=[ObservableSpec("voltage", "x", _DIM_VOLTAGE, (0.0, 20.0), True, 0.8, "V")],
            true_parameters={"g": 0.25},
            noise_sigma=0.04,
            eval_fn=lambda inp, p: p["g"] * inp["x"],
            ood_probe_inputs=[{"x": 15.0}, {"x": 30.0}, {"x": 50.0}],
        ),
        WorldSpec(
            world_id="fourier_conduction",
            domain="thermodynamics",
            isomorphism_class="linear_flux_potential",
            ood_split="id",
            expr_template="0.25*x",
            dimensionless_form="J/phi = const",
            causal_dag=[("x", "y")],
            physical_constraints=["k > 0"],
            observables=[ObservableSpec("temp_grad", "x", _DIM_THETA, (0.0, 20.0), True, 1.0, "K/m")],
            true_parameters={"k": 0.25},
            noise_sigma=0.04,
            eval_fn=lambda inp, p: p["k"] * inp["x"],
            ood_probe_inputs=[{"x": 15.0}, {"x": 30.0}, {"x": 50.0}],
        ),
        WorldSpec(
            world_id="fick_diffusion",
            domain="chemistry",
            isomorphism_class="linear_flux_potential",
            ood_split="id",
            expr_template="0.25*x",
            dimensionless_form="J/phi = const",
            causal_dag=[("x", "y")],
            physical_constraints=["D > 0"],
            observables=[ObservableSpec("conc_grad", "x", _DIM_CONC, (0.0, 20.0), True, 1.1, "mol/m^4")],
            true_parameters={"D": 0.25},
            noise_sigma=0.04,
            eval_fn=lambda inp, p: p["D"] * inp["x"],
            ood_probe_inputs=[{"x": 15.0}, {"x": 30.0}, {"x": 50.0}],
        ),
        # 6. power_law_kepler
        WorldSpec(
            world_id="kepler_third_law",
            domain="astrophysics",
            isomorphism_class="power_law_kepler",
            ood_split="id",
            expr_template="x^(3/2)",
            dimensionless_form="T^2 / a^3 = const",
            causal_dag=[("x", "T")],
            physical_constraints=["x > 0"],
            observables=[ObservableSpec("semi_major_axis", "x", _DIM_L, (0.5, 10.0), True, 1.5, "AU")],
            true_parameters={"c": 1.0},
            noise_sigma=0.05,
            eval_fn=lambda inp, p: p["c"] * (inp["x"] ** 1.5),
            domain_check=_pos_check("x"),
            ood_probe_inputs=[{"x": 9.0}, {"x": 16.0}],
        ),
        # 7. arrhenius_activation (2 cross-domain twins!)
        WorldSpec(
            world_id="arrhenius_kinetics",
            domain="chemistry",
            isomorphism_class="arrhenius_activation",
            ood_split="id",
            expr_template="100*exp(-1200/x)",
            dimensionless_form="ln(k) = ln(A) - u",
            causal_dag=[("x", "k")],
            physical_constraints=["x > 0"],
            observables=[ObservableSpec("temperature", "x", _DIM_THETA, (200.0, 800.0), True, 2.0, "K")],
            true_parameters={"A": 100.0, "Ea_R": 1200.0},
            noise_sigma=0.1,
            eval_fn=lambda inp, p: p["A"] * math.exp(-p["Ea_R"] / inp["x"]),
            domain_check=_pos_check("x"),
            ood_probe_inputs=[{"x": 250.0}, {"x": 1000.0}],
        ),
        # 8. michaelis_menten_saturation (2 cross-domain twins!)
        WorldSpec(
            world_id="enzyme_kinetics",
            domain="biochemistry",
            isomorphism_class="michaelis_menten_saturation",
            ood_split="id",
            expr_template="10*x/(2 + x)",
            dimensionless_form="v/Vmax = s/(1+s)",
            causal_dag=[("x", "v")],
            physical_constraints=["x >= 0", "Km > 0"],
            observables=[ObservableSpec("substrate", "x", _DIM_CONC, (0.0, 20.0), True, 1.0, "mM")],
            true_parameters={"Vmax": 10.0, "Km": 2.0},
            noise_sigma=0.05,
            eval_fn=lambda inp, p: p["Vmax"] * inp["x"] / (p["Km"] + inp["x"]),
            domain_check=lambda inp: "x must be >= 0" if inp.get("x", 0.0) < 0.0 else None,
            ood_probe_inputs=[{"x": 10.0}, {"x": 50.0}],
        ),
        # 9. gibbs_affine_thermo
        WorldSpec(
            world_id="gibbs_spontaneity",
            domain="thermodynamics",
            isomorphism_class="gibbs_affine_thermo",
            ood_split="id",
            expr_template="-50 + 0.1*x",
            dimensionless_form="dG/dH = 1 - T/T_eq",
            causal_dag=[("x", "dG")],
            physical_constraints=["x > 0"],
            observables=[ObservableSpec("temperature", "x", _DIM_THETA, (100.0, 900.0), True, 1.5, "K")],
            true_parameters={"dH": -50.0, "dS": -0.1},
            noise_sigma=0.1,
            eval_fn=lambda inp, p: p["dH"] - inp["x"] * p["dS"],
            domain_check=_pos_check("x"),
            ood_probe_inputs=[{"x": 500.0}, {"x": 1000.0}],
        ),
        # 10. relativistic_lorentz_factor
        WorldSpec(
            world_id="time_dilation_gamma",
            domain="relativity",
            isomorphism_class="relativistic_lorentz_factor",
            ood_split="id",
            expr_template="1/sqrt(1 - x^2)",
            dimensionless_form="gamma = (1 - beta^2)^(-1/2)",
            causal_dag=[("x", "gamma")],
            physical_constraints=["0 <= x < 1"],
            observables=[ObservableSpec("beta", "x", _DIM_1, (0.0, 0.96), True, 2.5, "v/c")],
            true_parameters={},
            noise_sigma=0.02,
            eval_fn=lambda inp, _p: 1.0 / math.sqrt(1.0 - inp["x"] ** 2),
            domain_check=lambda inp: "beta must satisfy 0 <= x < 1" if not (0.0 <= inp.get("x", 0.0) < 1.0) else None,
            ood_probe_inputs=[{"x": 0.8}, {"x": 0.95}],
        ),
        # 11. interference_diffraction
        WorldSpec(
            world_id="double_slit_fringes",
            domain="optics",
            isomorphism_class="interference_diffraction",
            ood_split="id",
            expr_template="500*x",
            dimensionless_form="dy / lambda = L / d",
            causal_dag=[("x", "dy")],
            physical_constraints=["x > 0"],
            observables=[ObservableSpec("ratio_L_d", "x", _DIM_1, (10.0, 200.0), True, 1.0, "1")],
            true_parameters={"lam_nm": 500.0},
            noise_sigma=5.0,
            eval_fn=lambda inp, p: p["lam_nm"] * inp["x"],
            domain_check=_pos_check("x"),
            ood_probe_inputs=[{"x": 300.0}, {"x": 500.0}],
        ),
        # 12. quadratic_energy_conservation
        WorldSpec(
            world_id="rolling_body_energy",
            domain="mechanics",
            isomorphism_class="quadratic_energy_conservation",
            ood_split="id",
            expr_template="sqrt(40*x/3)",
            dimensionless_form="v^2 / (g*h) = 4/3",
            causal_dag=[("x", "v")],
            physical_constraints=["x >= 0"],
            observables=[ObservableSpec("height", "x", _DIM_L, (0.5, 20.0), True, 1.0, "m")],
            true_parameters={"coeff": 40.0 / 3.0},
            noise_sigma=0.05,
            eval_fn=lambda inp, p: math.sqrt(p["coeff"] * inp["x"]),
            domain_check=lambda inp: "height must be >= 0" if inp.get("x", 0.0) < 0.0 else None,
            ood_probe_inputs=[{"x": 15.0}, {"x": 30.0}],
        ),
        # 13. logistic_population_growth (OOD compositional holdout!)
        WorldSpec(
            world_id="autocatalytic_logistic",
            domain="chemistry",
            isomorphism_class="logistic_population_growth",
            ood_split="ood_compositional",
            expr_template="10/(1 + 9*exp(-x))",
            dimensionless_form="u = 1 / (1 + c*exp(-tau))",
            causal_dag=[("x", "growth"), ("growth", "saturation"), ("saturation", "y")],
            physical_constraints=["x >= 0"],
            observables=[ObservableSpec("time", "x", _DIM_T, (0.0, 8.0), True, 1.6, "s")],
            true_parameters={"K": 10.0, "c": 9.0, "r": 1.0},
            noise_sigma=0.05,
            eval_fn=lambda inp, p: p["K"] / (1.0 + p["c"] * math.exp(-p["r"] * inp["x"])),
            ood_probe_inputs=[{"x": 3.0}, {"x": 6.0}, {"x": 10.0}],
        ),
        # 14. coupled_two_loop_linear (OOD compositional holdout!)
        WorldSpec(
            world_id="kirchhoff_two_loop",
            domain="circuits",
            isomorphism_class="coupled_two_loop_linear",
            ood_split="ood_compositional",
            expr_template="(x*4 + 12)/12",
            dimensionless_form="(R2+R3)*V1 + R3*V2 = det*I1",
            causal_dag=[("x", "I1"), ("V2", "I1"), ("R3", "I1")],
            physical_constraints=["R1 > 0", "R2 > 0", "R3 > 0"],
            observables=[ObservableSpec("source_v1", "x", _DIM_VOLTAGE, (1.0, 30.0), True, 1.4, "V")],
            true_parameters={"V2": 6.0, "R": 2.0},
            noise_sigma=0.04,
            eval_fn=lambda inp, p: (inp["x"] * (2.0 * p["R"]) + p["R"] * p["V2"]) / (3.0 * p["R"] * p["R"]),
            ood_probe_inputs=[{"x": 18.0}, {"x": 36.0}],
        ),
    ]
    return {w.world_id: w for w in catalog}


ALL_WORLD_SPECS = build_world_catalog()


class WorldSimulator:
    """Cost-budgeted deterministic physical simulator wrapping a `HiddenWorldSpec`."""

    def __init__(self, world: WorldSpec, budget: ExperimentBudget, seed: int = 2026) -> None:
        self._world = world
        self.budget = budget
        self._rng = random.Random(seed)
        self.experiments_used = 0
        self.cost_spent = 0.0
        self.history: list[ObservationPoint] = []

    def design_cost(self, inputs: dict[str, float]) -> float:
        base = 0.0
        for obs in self._world.observables:
            if obs.symbol in inputs:
                lo, hi = obs.bounds
                span = max(hi - lo, 1e-9)
                pos = abs(inputs[obs.symbol] - 0.5 * (lo + hi)) / span
                # Extreme-regime measurements cost more (realistic experimental economics!)
                base += obs.intervention_cost * (1.0 + 0.5 * pos)
        return round(max(base, 0.5), 4)

    def candidate_designs(self, n_grid: int = 10) -> list[tuple[dict[str, float], float]]:
        obs = self._world.observables[0]
        lo, hi = obs.bounds
        out: list[tuple[dict[str, float], float]] = []
        for i in range(n_grid):
            frac = i / max(n_grid - 1, 1)
            val = lo + frac * (hi - lo)
            inp = {obs.symbol: val}
            out.append((inp, self.design_cost(inp)))
        return out

    def intervene(self, inputs: dict[str, float], noise_scale: float = 1.0) -> ObservationPoint:
        if self.experiments_used >= self.budget.max_experiments:
            raise RuntimeError("experiment budget exhausted (max_experiments)")
        cost = self.design_cost(inputs)
        if self.cost_spent + cost > self.budget.max_cost + 1e-9:
            raise RuntimeError("experiment budget exhausted (max_cost)")
        y_true = self._world.evaluate(inputs)
        sigma = self._world.noise_sigma * max(noise_scale, 0.0)
        y_obs = y_true + (self._rng.gauss(0.0, sigma) if sigma > 0.0 else 0.0)
        pt = ObservationPoint(
            inputs=dict(inputs),
            output=y_obs,
            uncertainty=sigma,
            is_intervention=True,
            cost=cost,
        )
        self.experiments_used += 1
        self.cost_spent += cost
        self.history.append(pt)
        return pt

    def predict_noiseless(self, inputs: dict[str, float]) -> float:
        return self._world.evaluate(inputs)
