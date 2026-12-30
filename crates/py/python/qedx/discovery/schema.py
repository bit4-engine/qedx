"""MAYA-independent `DiscoveryEpisode v1` schema with strict PublicView information firewall."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import hashlib
from typing import Any


class TaskFamily(str, Enum):
    LAW_DISCOVERY = "law_discovery"
    CROSS_DOMAIN_TRANSFER = "cross_domain_transfer"
    COUNTERFACTUAL_PHYSICS = "counterfactual_physics"
    HYPOTHESIS_ELIMINATION = "hypothesis_elimination"
    EXPERIMENT_DESIGN = "experiment_design"
    INVERSE_PROBLEM = "inverse_problem"
    SCIENTIFIC_UNCERTAINTY = "scientific_uncertainty"


class DiscoveryStatus(str, Enum):
    TRUE_LAW_DISCOVERED = "TRUE_LAW_DISCOVERED"
    SPURIOUS_FIT = "SPURIOUS_FIT"
    OBSERVATIONALLY_EQUIVALENT = "OBSERVATIONALLY_EQUIVALENT"
    CORRECT_ABSTENTION = "CORRECT_ABSTENTION"
    FALSE_CERTAINTY = "FALSE_CERTAINTY"
    INVALID_PHYSICAL_LAW = "INVALID_PHYSICAL_LAW"
    CORRECT_PREDICTION = "CORRECT_PREDICTION"
    WRONG_PREDICTION = "WRONG_PREDICTION"
    BUDGET_EXCEEDED = "BUDGET_EXCEEDED"


FORBIDDEN_PUBLIC_KEYS = frozenset(
    {
        "ground_truth",
        "ground_truth_expr",
        "hidden_world",
        "true_parameters",
        "eig_oracle",
        "isomorphism_class",
        "causal_dag",
        "verifier_verdict",
        "verdict",
        "observationally_equivalent_laws",
        "target_counterfactual",
    }
)


def make_opaque_episode_id(seed: int, index: int, tag: str = "") -> str:
    """Generate a deterministic, non-leaking opaque episode identifier (`ep_<12 hex>`)."""
    digest = hashlib.sha256(f"{seed}:{index}:{tag}".encode("utf-8")).hexdigest()[:12]
    return f"ep_{digest}"


class PublicSimulatorProxy:
    """Strict capability wrapper around a simulator exposing ZERO hidden world internals.

    Agents receive ONLY this proxy + `PublicView` dict; attributes like `_world`,
    `true_parameters`, and `ground_truth_expr` are physically unreachable.
    """

    __slots__ = ("_intervene_fn", "_designs_fn", "_cost_fn", "_budget", "_used_fn", "_spent_fn")

    def __init__(self, sim: Any) -> None:
        self._intervene_fn = sim.intervene
        self._designs_fn = sim.candidate_designs
        self._cost_fn = sim.design_cost
        self._budget = sim.budget
        self._used_fn = lambda: int(sim.experiments_used)
        self._spent_fn = lambda: float(sim.cost_spent)

    @property
    def budget(self) -> ExperimentBudget:
        return self._budget

    @property
    def experiments_used(self) -> int:
        return self._used_fn()

    @property
    def cost_spent(self) -> float:
        return self._spent_fn()

    def design_cost(self, inputs: dict[str, float]) -> float:
        return float(self._cost_fn(inputs))

    def candidate_designs(self, n_grid: int = 10) -> list[tuple[dict[str, float], float]]:
        return list(self._designs_fn(n_grid=n_grid))

    def intervene(self, inputs: dict[str, float], noise_scale: float = 1.0) -> ObservationPoint:
        return self._intervene_fn(inputs, noise_scale=noise_scale)


def assert_no_leakage(obj: Any, path: str = "public_view") -> None:
    """Recursively assert zero hidden-oracle keys appear anywhere inside a `PublicView` dict."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            if str(k) in FORBIDDEN_PUBLIC_KEYS:
                raise ValueError(f"INFORMATION FIREWALL LEAK: forbidden key {k!r} at {path}.{k}")
            assert_no_leakage(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for idx, item in enumerate(obj):
            assert_no_leakage(item, f"{path}[{idx}]")


@dataclass(frozen=True)
class DimensionVec:
    """SI base dimension vector `(M, L, T, I, Theta, N, J)`."""

    M: int = 0
    L: int = 0
    T: int = 0
    I: int = 0
    Theta: int = 0
    N: int = 0
    J: int = 0

    def __add__(self, other: DimensionVec) -> DimensionVec:
        return DimensionVec(
            self.M + other.M,
            self.L + other.L,
            self.T + other.T,
            self.I + other.I,
            self.Theta + other.Theta,
            self.N + other.N,
            self.J + other.J,
        )

    def __sub__(self, other: DimensionVec) -> DimensionVec:
        return DimensionVec(
            self.M - other.M,
            self.L - other.L,
            self.T - other.T,
            self.I - other.I,
            self.Theta - other.Theta,
            self.N - other.N,
            self.J - other.J,
        )

    def scale(self, k: int) -> DimensionVec:
        return DimensionVec(
            self.M * k,
            self.L * k,
            self.T * k,
            self.I * k,
            self.Theta * k,
            self.N * k,
            self.J * k,
        )

    def is_dimensionless(self) -> bool:
        return self == DimensionVec()

    def to_dict(self) -> dict[str, int]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DimensionVec:
        return cls(
            M=int(data.get("M", 0)),
            L=int(data.get("L", 0)),
            T=int(data.get("T", 0)),
            I=int(data.get("I", 0)),
            Theta=int(data.get("Theta", 0)),
            N=int(data.get("N", 0)),
            J=int(data.get("J", 0)),
        )


@dataclass
class ObservableSpec:
    name: str
    symbol: str
    dimension: DimensionVec
    bounds: tuple[float, float]
    controllable: bool
    intervention_cost: float = 1.0
    unit_label: str = "1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "symbol": self.symbol,
            "dimension": self.dimension.to_dict(),
            "bounds": [float(self.bounds[0]), float(self.bounds[1])],
            "controllable": self.controllable,
            "intervention_cost": float(self.intervention_cost),
            "unit_label": self.unit_label,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObservableSpec:
        b = data.get("bounds", [0.0, 1.0])
        return cls(
            name=str(data["name"]),
            symbol=str(data["symbol"]),
            dimension=DimensionVec.from_dict(data.get("dimension", {})),
            bounds=(float(b[0]), float(b[1])),
            controllable=bool(data.get("controllable", True)),
            intervention_cost=float(data.get("intervention_cost", 1.0)),
            unit_label=str(data.get("unit_label", "1")),
        )


@dataclass
class ExperimentBudget:
    max_experiments: int
    max_cost: float
    noise_sigma_hint: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ExperimentBudget:
        return cls(
            max_experiments=int(data["max_experiments"]),
            max_cost=float(data["max_cost"]),
            noise_sigma_hint=(
                float(data["noise_sigma_hint"])
                if data.get("noise_sigma_hint") is not None
                else None
            ),
        )


@dataclass
class ObservationPoint:
    inputs: dict[str, float]
    output: float
    uncertainty: float
    is_intervention: bool = False
    cost: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return {
            "inputs": {k: float(v) for k, v in self.inputs.items()},
            "output": float(self.output),
            "uncertainty": float(self.uncertainty),
            "is_intervention": bool(self.is_intervention),
            "cost": float(self.cost),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ObservationPoint:
        return cls(
            inputs={str(k): float(v) for k, v in data.get("inputs", {}).items()},
            output=float(data["output"]),
            uncertainty=float(data.get("uncertainty", 0.0)),
            is_intervention=bool(data.get("is_intervention", False)),
            cost=float(data.get("cost", 0.0)),
        )


@dataclass
class CandidateHypothesis:
    hypothesis_id: str
    expression: str
    description: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> CandidateHypothesis:
        return cls(
            hypothesis_id=str(data["hypothesis_id"]),
            expression=str(data["expression"]),
            description=str(data.get("description", "")),
        )


@dataclass
class PublicView:
    """Strictly leak-free agent-facing problem view."""

    episode_id: str
    task_family: str
    domain: str
    anonymized: bool
    ood_split: str  # "id" | "ood_compositional"
    observables: list[ObservableSpec]
    budget: ExperimentBudget
    initial_observations: list[ObservationPoint]
    candidate_hypotheses: list[CandidateHypothesis] = field(default_factory=list)
    allowed_actions: list[str] = field(
        default_factory=lambda: [
            "observe",
            "intervene",
            "propose_law",
            "predict_counterfactual",
            "abstain_underdetermined",
        ]
    )
    question: str = ""
    reference_context: dict[str, Any] = field(default_factory=dict)

    def to_public_dict(self) -> dict[str, Any]:
        payload = {
            "episode_id": self.episode_id,
            "task_family": self.task_family,
            "domain": self.domain,
            "anonymized": self.anonymized,
            "ood_split": self.ood_split,
            "observables": [o.to_dict() for o in self.observables],
            "budget": self.budget.to_dict(),
            "initial_observations": [p.to_dict() for p in self.initial_observations],
            "candidate_hypotheses": [h.to_dict() for h in self.candidate_hypotheses],
            "allowed_actions": list(self.allowed_actions),
            "question": self.question,
            "reference_context": dict(self.reference_context),
        }
        assert_no_leakage(payload)
        return payload

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PublicView:
        assert_no_leakage(data)
        return cls(
            episode_id=str(data["episode_id"]),
            task_family=str(data["task_family"]),
            domain=str(data["domain"]),
            anonymized=bool(data.get("anonymized", False)),
            ood_split=str(data.get("ood_split", "id")),
            observables=[ObservableSpec.from_dict(o) for o in data.get("observables", [])],
            budget=ExperimentBudget.from_dict(data["budget"]),
            initial_observations=[ObservationPoint.from_dict(p) for p in data.get("initial_observations", [])],
            candidate_hypotheses=[CandidateHypothesis.from_dict(h) for h in data.get("candidate_hypotheses", [])],
            allowed_actions=[str(a) for a in data.get("allowed_actions", [])],
            question=str(data.get("question", "")),
            reference_context=dict(data.get("reference_context", {})),
        )


@dataclass
class InteractionStep:
    step_idx: int
    action_kind: str
    action_payload: dict[str, Any]
    simulator_response: dict[str, Any]
    cost_spent: float
    cumulative_cost: float
    realized_ig_bits: float = 0.0
    optimal_voi_efficiency: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> InteractionStep:
        return cls(
            step_idx=int(data["step_idx"]),
            action_kind=str(data["action_kind"]),
            action_payload=dict(data.get("action_payload", {})),
            simulator_response=dict(data.get("simulator_response", {})),
            cost_spent=float(data.get("cost_spent", 0.0)),
            cumulative_cost=float(data.get("cumulative_cost", 0.0)),
            realized_ig_bits=float(data.get("realized_ig_bits", 0.0)),
            optimal_voi_efficiency=float(data.get("optimal_voi_efficiency", 0.0)),
        )


@dataclass
class HiddenWorldSpec:
    """Strictly isolated oracle specification (never exposed to the agent)."""

    world_id: str
    ground_truth_expr: str
    variables: list[str]
    causal_dag: list[tuple[str, str]]
    isomorphism_class: str
    dimensionless_form: str
    structural_signature: str
    physical_constraints: list[str]
    true_parameters: dict[str, float]
    noise_sigma: float
    identifiable: bool = True
    observationally_equivalent_laws: list[str] = field(default_factory=list)
    target_counterfactual: dict[str, Any] | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "world_id": self.world_id,
            "ground_truth_expr": self.ground_truth_expr,
            "variables": list(self.variables),
            "causal_dag": [[a, b] for a, b in self.causal_dag],
            "isomorphism_class": self.isomorphism_class,
            "dimensionless_form": self.dimensionless_form,
            "structural_signature": self.structural_signature,
            "physical_constraints": list(self.physical_constraints),
            "true_parameters": {k: float(v) for k, v in self.true_parameters.items()},
            "noise_sigma": float(self.noise_sigma),
            "identifiable": bool(self.identifiable),
            "observationally_equivalent_laws": list(self.observationally_equivalent_laws),
            "target_counterfactual": (
                dict(self.target_counterfactual) if self.target_counterfactual is not None else None
            ),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HiddenWorldSpec:
        return cls(
            world_id=str(data["world_id"]),
            ground_truth_expr=str(data["ground_truth_expr"]),
            variables=[str(v) for v in data.get("variables", [])],
            causal_dag=[(str(a), str(b)) for a, b in data.get("causal_dag", [])],
            isomorphism_class=str(data["isomorphism_class"]),
            dimensionless_form=str(data.get("dimensionless_form", "")),
            structural_signature=str(data.get("structural_signature", "")),
            physical_constraints=[str(c) for c in data.get("physical_constraints", [])],
            true_parameters={str(k): float(v) for k, v in data.get("true_parameters", {}).items()},
            noise_sigma=float(data.get("noise_sigma", 0.0)),
            identifiable=bool(data.get("identifiable", True)),
            observationally_equivalent_laws=[
                str(e) for e in data.get("observationally_equivalent_laws", [])
            ],
            target_counterfactual=(
                dict(data["target_counterfactual"]) if data.get("target_counterfactual") else None
            ),
        )


@dataclass
class DiscoveryVerdict:
    in_sample_fit: bool
    in_sample_rmse: float
    dimensional_and_domain_valid: bool
    counterexample_found: dict[str, Any] | None
    symbolic_equiv: bool
    observationally_equivalent: bool
    final_status: str
    discovery_score: float
    eig_efficiency: float = 0.0
    budget_used_ratio: float = 0.0
    explanation: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiscoveryVerdict:
        return cls(
            in_sample_fit=bool(data["in_sample_fit"]),
            in_sample_rmse=float(data["in_sample_rmse"]),
            dimensional_and_domain_valid=bool(data["dimensional_and_domain_valid"]),
            counterexample_found=(
                dict(data["counterexample_found"]) if data.get("counterexample_found") else None
            ),
            symbolic_equiv=bool(data["symbolic_equiv"]),
            observationally_equivalent=bool(data["observationally_equivalent"]),
            final_status=str(data["final_status"]),
            discovery_score=float(data["discovery_score"]),
            eig_efficiency=float(data.get("eig_efficiency", 0.0)),
            budget_used_ratio=float(data.get("budget_used_ratio", 0.0)),
            explanation=str(data.get("explanation", "")),
        )


@dataclass
class DiscoveryEpisode:
    public_view: PublicView
    hidden_world: HiddenWorldSpec
    trace: list[InteractionStep] = field(default_factory=list)
    verdict: DiscoveryVerdict | None = None
    schema_version: str = "discovery_episode.v1"

    def export_public_only(self) -> dict[str, Any]:
        """Return ONLY the leak-free `PublicView` dict (safe to pass to any agent)."""
        return self.public_view.to_public_dict()

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "public_view": self.public_view.to_public_dict(),
            "trace": [s.to_dict() for s in self.trace],
            "hidden_world": self.hidden_world.to_dict(),
            "verdict": self.verdict.to_dict() if self.verdict else None,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> DiscoveryEpisode:
        return cls(
            schema_version=str(data.get("schema_version", "discovery_episode.v1")),
            public_view=PublicView.from_dict(data["public_view"]),
            trace=[InteractionStep.from_dict(s) for s in data.get("trace", [])],
            hidden_world=HiddenWorldSpec.from_dict(data["hidden_world"]),
            verdict=DiscoveryVerdict.from_dict(data["verdict"]) if data.get("verdict") else None,
        )
