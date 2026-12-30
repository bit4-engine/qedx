"""MAYA-independent adversarial & metamorphic scientific verification audit package."""

from .ball_audit import format_ball_audit_markdown, run_ball64_mpmath_audit
from .episode import (
    MutationClass,
    OracleVote,
    ScientificEpisode,
    SutOutcome,
    VerdictKind,
)
from .novelty import (
    analyze_structural_novelty,
    discover_all_tir_verbs,
    extract_tir_verbs_from_episode,
    format_novelty_markdown,
    normalize_math_structure,
)
from .stats import clopper_pearson, format_scorecard_markdown, summarize_episodes, wilson_interval

__all__ = [
    "MutationClass",
    "OracleVote",
    "ScientificEpisode",
    "SutOutcome",
    "VerdictKind",
    "analyze_structural_novelty",
    "clopper_pearson",
    "discover_all_tir_verbs",
    "extract_tir_verbs_from_episode",
    "format_ball_audit_markdown",
    "format_novelty_markdown",
    "format_scorecard_markdown",
    "normalize_math_structure",
    "run_ball64_mpmath_audit",
    "summarize_episodes",
    "wilson_interval",
]
