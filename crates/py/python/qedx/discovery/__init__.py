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
    dp_optimal_sequential_eig,
    entropy_bits,
    measure_knapsack_trap_gap,
    measure_myopic_vs_dp_gap,
    myopic_sequential_eig,
    select_optimal_design,
)
from .leakage_audit import run_leakage_classifier_audit
from .procedural import compute_novelty_curve
from .reference_verifier import ref_verify_abstention, ref_verify_law_proposal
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
    PublicSimulatorProxy,
    PublicView,
    TaskFamily,
    assert_no_leakage,
    make_opaque_episode_id,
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
    "PublicSimulatorProxy",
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
    "compute_novelty_curve",
    "continuous_eig_bits",
    "continuous_grid_posterior_update",
    "cost_weighted_voi",
    "discrete_eig_bits",
    "discrete_posterior_update",
    "dp_optimal_sequential_eig",
    "entropy_bits",
    "make_opaque_episode_id",
    "measure_knapsack_trap_gap",
    "measure_myopic_vs_dp_gap",
    "myopic_sequential_eig",
    "ref_verify_abstention",
    "ref_verify_law_proposal",
    "run_baseline_comparison",
    "run_leakage_classifier_audit",
    "select_optimal_design",
    "verify_abstention",
    "verify_counterfactual",
    "verify_inverse_params",
    "verify_law_proposal",
]
