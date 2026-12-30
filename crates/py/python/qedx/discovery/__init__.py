"""MAYA-independent Scientific Discovery, Active Experiment Design & Verification package (`discovery_episode.v1`).

Provides a hard information firewall between `PublicView` (observations, dimensions, budgets)
and `HiddenWorldSpec` (ground-truth SCM, isomorphism class, causal DAG, EIG oracle).
"""

from .benchmark import (
    BayesianOptimalAgent,
    OverconfidentGuessAgent,
    RandomDesignAgent,
    SpuriousTaylorAgent,
    audit_discovery_suite,
    build_discovery_suite,
    run_baseline_comparison,
)
from .eig import (
    continuous_eig_bits,
    continuous_grid_posterior_update,
    cost_weighted_voi,
    discrete_eig_bits,
    discrete_posterior_update,
    entropy_bits,
    select_optimal_design,
)
from .schema import (
    CandidateHypothesis,
    DimensionVec,
    DiscoveryEpisode,
    DiscoveryStatus,
    DiscoveryVerdict,
    ExperimentBudget,
    HiddenWorldSpec,
    InteractionStep,
    ObservableSpec,
    ObservationPoint,
    PublicView,
    TaskFamily,
    assert_no_leakage,
)
from .verifier import (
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
    build_world_catalog,
)

__all__ = [
    "ALL_WORLD_SPECS",
    "BayesianOptimalAgent",
    "CandidateHypothesis",
    "DimensionVec",
    "DiscoveryEpisode",
    "DiscoveryStatus",
    "DiscoveryVerdict",
    "ExperimentBudget",
    "HiddenWorldSpec",
    "ID_ISOMORPHISM_CLASSES",
    "InteractionStep",
    "OOD_HOLDOUT_ISOMORPHISM_CLASSES",
    "ObservableSpec",
    "ObservationPoint",
    "OverconfidentGuessAgent",
    "PublicView",
    "RandomDesignAgent",
    "SpuriousTaylorAgent",
    "TaskFamily",
    "WorldSimulator",
    "WorldSpec",
    "assert_no_leakage",
    "audit_discovery_suite",
    "build_discovery_suite",
    "build_world_catalog",
    "continuous_eig_bits",
    "continuous_grid_posterior_update",
    "cost_weighted_voi",
    "discrete_eig_bits",
    "discrete_posterior_update",
    "entropy_bits",
    "run_baseline_comparison",
    "select_optimal_design",
    "verify_abstention",
    "verify_counterfactual",
    "verify_inverse_params",
    "verify_law_proposal",
]
