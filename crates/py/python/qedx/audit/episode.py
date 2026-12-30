"""MAYA-independent ScientificEpisode schema for differential & metamorphic verification.

Designed as a clean, serializable foundation for future PhysicalWorldEpisode /
ScientificEpisode harnesses with strict separation between oracle votes,
mutation validity, SUT outcomes, and failure taxonomies.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any


class VerdictKind(str, Enum):
    TRUE_ACCEPT = "TRUE_ACCEPT"
    TRUE_REJECT = "TRUE_REJECT"
    FALSE_ACCEPT = "FALSE_ACCEPT"
    FALSE_REJECT = "FALSE_REJECT"
    INDETERMINATE = "INDETERMINATE"
    TIMEOUT = "TIMEOUT"
    UNSUPPORTED = "UNSUPPORTED"
    NUMERICAL_INSTABILITY = "NUMERICAL_INSTABILITY"
    ORACLE_DISAGREEMENT = "ORACLE_DISAGREEMENT"
    MUTATION_INVALID = "MUTATION_INVALID"


class MutationClass(str, Enum):
    INTERMEDIATE_STEP_CORRUPTION = "intermediate_step_corruption"
    DOMAIN_SHIFT = "domain_shift"
    HIDDEN_SINGULARITY = "hidden_singularity"
    NECESSARY_VS_SUFFICIENT = "necessary_vs_sufficient"
    SIGN_QUANTIFIER_DIRECTION = "sign_quantifier_direction"
    VALID_UNUSUAL_ALTERNATIVE = "valid_unusual_alternative"
    ENDPOINT_DECOUPLING = "endpoint_decoupling"
    PHYSICS_METAMORPHIC = "physics_metamorphic"
    CHEMISTRY_METAMORPHIC = "chemistry_metamorphic"


@dataclass
class OracleVote:
    """Single independent oracle verdict.

    `vote` must be one of:
      - `"valid"` / `"invalid"` (definitive mathematical verdict)
      - `"indeterminate"` / `"timeout"` / `"unsupported"` / `"numerical_instability"`
    """

    oracle: str
    vote: str
    detail: str = ""
    precision_note: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> OracleVote:
        return cls(
            oracle=str(data["oracle"]),
            vote=str(data["vote"]),
            detail=str(data.get("detail", "")),
            precision_note=str(data.get("precision_note", "")),
        )


@dataclass
class SutOutcome:
    """Observed response from the system under test (`qedx`, `qedx-tcb`, `LeanVerifier`).

    `status` must be one of:
      `"accept"`, `"reject"`, `"indeterminate"`, `"timeout"`, `"unsupported"`,
      `"numerical_instability"`, `"error"`.
    """

    status: str
    raw_output: str = ""
    error_kind: str = ""
    latency_ms: float = 0.0

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> SutOutcome:
        return cls(
            status=str(data["status"]),
            raw_output=str(data.get("raw_output", "")),
            error_kind=str(data.get("error_kind", "")),
            latency_ms=float(data.get("latency_ms", 0.0)),
        )


@dataclass
class ScientificEpisode:
    """Self-contained, domain-neutral adversarial verification record."""

    episode_id: str
    domain: str
    tool: str
    mutation_class: str
    world_state: dict[str, Any]
    transformation: str
    claim: dict[str, Any]
    expected_valid: bool | None
    mutation_verified: bool
    oracle_votes: list[OracleVote] = field(default_factory=list)
    sut_outcome: SutOutcome | None = None
    final_verdict: str = VerdictKind.INDETERMINATE.value
    shrunk_from: str | None = None
    notes: str = ""
    proof_strategy: str = ""
    physical_regime: str = ""
    structural_signature: str = ""
    reference_anchor: dict[str, Any] = field(default_factory=dict)
    tir_verbs_exercised: list[str] = field(default_factory=list)
    schema_version: str = "scientific_episode.v1"

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "episode_id": self.episode_id,
            "domain": self.domain,
            "tool": self.tool,
            "mutation_class": self.mutation_class,
            "world_state": self.world_state,
            "transformation": self.transformation,
            "claim": self.claim,
            "expected_valid": self.expected_valid,
            "mutation_verified": self.mutation_verified,
            "oracle_votes": [v.to_dict() for v in self.oracle_votes],
            "sut_outcome": self.sut_outcome.to_dict() if self.sut_outcome else None,
            "final_verdict": self.final_verdict,
            "shrunk_from": self.shrunk_from,
            "notes": self.notes,
            "proof_strategy": self.proof_strategy,
            "physical_regime": self.physical_regime,
            "structural_signature": self.structural_signature,
            "reference_anchor": self.reference_anchor,
            "tir_verbs_exercised": list(self.tir_verbs_exercised),
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ScientificEpisode:
        return cls(
            schema_version=str(data.get("schema_version", "scientific_episode.v1")),
            episode_id=str(data["episode_id"]),
            domain=str(data["domain"]),
            tool=str(data["tool"]),
            mutation_class=str(data["mutation_class"]),
            world_state=dict(data.get("world_state", {})),
            transformation=str(data.get("transformation", "")),
            claim=dict(data.get("claim", {})),
            expected_valid=data.get("expected_valid"),
            mutation_verified=bool(data.get("mutation_verified", False)),
            oracle_votes=[OracleVote.from_dict(v) for v in data.get("oracle_votes", [])],
            sut_outcome=SutOutcome.from_dict(data["sut_outcome"]) if data.get("sut_outcome") else None,
            final_verdict=str(data.get("final_verdict", VerdictKind.INDETERMINATE.value)),
            shrunk_from=data.get("shrunk_from"),
            notes=str(data.get("notes", "")),
            proof_strategy=str(data.get("proof_strategy", "")),
            physical_regime=str(data.get("physical_regime", "")),
            structural_signature=str(data.get("structural_signature", "")),
            reference_anchor=dict(data.get("reference_anchor", {})),
            tir_verbs_exercised=[str(v) for v in data.get("tir_verbs_exercised", [])],
        )
