"""Structural novelty, regime separation, live TIR-verb coverage & non-degeneracy analysis.

Pure stdlib (zero external dependencies) and 100% MAYA-independent.
"""

from __future__ import annotations

import re
from collections import defaultdict
from pathlib import Path
from typing import Any

from .episode import ScientificEpisode

# Reserved math / CAS / chemistry / proof keywords preserved during alpha-normalization.
_PRESERVED_IDENTIFIERS = frozenset(
    {
        # Elementary & special functions
        "sin",
        "cos",
        "tan",
        "sec",
        "csc",
        "cot",
        "asin",
        "acos",
        "atan",
        "sinh",
        "cosh",
        "tanh",
        "ln",
        "log",
        "exp",
        "sqrt",
        "abs",
        "erf",
        "pi",
        "e",
        "i",
        "oo",
        "inf",
        "nan",
        # CAS / PRM / TCB tokens
        "diff",
        "integrate",
        "nintegrate",
        "limit",
        "taylor",
        "solve",
        "solve_complex",
        "expand",
        "factor",
        "factor_int",
        "partial_fractions",
        "equiv",
        "eval",
        "eval_ball",
        "gcd",
        "mod",
        "crt",
        "is_prime",
        "comb",
        "perm",
        "factorial",
        "catalan",
        "det",
        "inv",
        "rref",
        "eig",
        "lu",
        "qr",
        "svd",
        "lstsq",
        "cross",
        "grad",
        "hessian",
        "critical2d",
        "ode",
        "ode2",
        "laplace",
        "inv_laplace",
        "pde_mode",
        "l2_inner",
        "series_test",
        "asymptotic",
        "lagrange2d",
        "euler_lagrange",
        "hamiltonian",
        "ito_sde",
        "contour_int",
        "residue",
        "groebner",
        "sylow",
        "betti_check",
        "su2_casimir",
        "commutator",
        "lie_bracket",
        "lie_su3_bracket",
        "ricci_2d",
        "ricci_metric",
        "einstein_metric",
        "minkowski",
        "dirac_tr4",
        "dirac_g5",
        "dirac_slash4",
        "wick_boson",
        "fock_ladder",
        "curl",
        "laplacian",
        "expm2",
        "jordan",
        "gram_schmidt2",
        "markov2",
        "bayes",
        "poisson",
        "binom_pmf",
        "geom_pmf",
        "normal_cdf",
        "stats",
        "linreg",
        "fft",
        "sum",
        "prod",
        "add",
        "sys2",
        "convert",
        "dimcheck",
        "phys",
        "lorentz",
        "relativity",
        "photoelectric",
        "bohr",
        "double_slit",
        "resistors",
        "kirchhoff2",
        "kepler_t2_ratio",
        "rolling_v2",
        "schwarzschild_z2",
        "inertia",
        "conic_e2",
        "triangle_area",
        "law_cosines_c2",
        "point_line_dist2",
        "point_plane_dist2",
        "rotation",
        "balance",
        "balance_chem",
        "gibbs",
        "faraday",
        "faraday_emf",
        "cell_emf",
        "ph_weak",
        "half_life",
        "colligative_dt",
        "eyring",
        "partition_z",
        "cfse_oct",
        "huckel",
        "secular2",
        "vsepr",
        "point_group",
        "ve_count",
        "ve_count_ext",
        "cat_step",
        "wh_cyclo",
        "wh_electro",
        "smiles",
        "smiles_react",
        "cip_stereo",
        "tcb_poly_eq",
        "tcb_sos",
        "tcb_deriv",
        "tcb_antideriv",
        "tcb_exactness",
        "tcb_lie_jacobi",
        "tcb_chain",
        "PolyRingEq",
        "Refl",
        "AddSame",
        "DiffEq",
        "theorem",
        "Nat",
        "by",
        "sorry",
        "rfl",
        "import",
        "attribute",
        "simp",
        "convergent",
        "divergent",
        "dG",
        "oxidative_addition",
        "reductive_elimination",
        "HBr",
        "HBr_ROOR",
        "PCC",
        "KMnO4",
        "NaBH4",
        "Br2_FeBr3",
    }
)

_NUM_RE = re.compile(r"(?<![A-Za-z_])\d+(?:\.\d+)?(?:[eE][+-]?\d+)?")
_IDENT_RE = re.compile(r"\b[A-Za-z_][A-Za-z0-9_]*\b")
_CMD_CALL_RE = re.compile(r"\b([a-z][a-z0-9_]*)\s*\(")
_TAG_CALL_RE = re.compile(r"<c>\s*([a-z][a-z0-9_]*)\s*\(")
_DEFAULT_REPO_ROOT = Path(__file__).resolve().parents[5]


def _normalize_smiles_skeleton(smiles: str) -> str:
    """Collapse SMILES atom ordering & ring digit numbering while keeping stereo/heteroatoms."""
    s = smiles.strip()
    # Preserve stereochemistry markers and heteroatom multiset, strip ring digits & branch order.
    stereo_tokens = sorted(re.findall(r"@@|@|/|\\", s))
    bonds = sorted(re.findall(r"[=#]", s))
    # Extract element tokens (two-letter halogens/metals first)
    atoms = sorted(re.findall(r"Cl|Br|Si|Fe|Mn|Cr|Na|[BCNOPSFIbcnops]", s))
    ring_count = len(re.findall(r"(?<!\^)\d", s)) // 2
    return (
        f"MOL[atoms={''.join(atoms)};bonds={''.join(bonds)};"
        f"rings={ring_count};stereo={''.join(stereo_tokens)}]"
    )


def normalize_math_structure(text: str) -> str:
    """Normalize numeric constants to `<N>` and free variables to `v0, v1, ...`.

    Preserves mathematical operators, CAS verb names, and TCB rule names so
    parametric variations like `(x^2 - 4)/(x - 2)` and `(x^2 - 81)/(x - 9)`
    collapse to the same canonical structural signature, while distinct
    algebraic topologies remain distinct.
    """
    s = str(text).strip()
    if not s:
        return ""
    s = re.sub(r"\s+", " ", s)
    # Replace numeric constants (outside identifiers) with <N>
    s = _NUM_RE.sub("<N>", s)
    var_map: dict[str, str] = {}

    def _alpha_var(m: re.Match[str]) -> str:
        tok = m.group(0)
        if tok == "N" or tok in _PRESERVED_IDENTIFIERS:
            return tok
        # Preserve chemical element formulas in reactions/species when uppercase single/pair
        if tok[0].isupper() and len(tok) <= 2 and tok.isalpha():
            return tok
        if tok not in var_map:
            var_map[tok] = f"v{len(var_map)}"
        return var_map[tok]

    return _IDENT_RE.sub(_alpha_var, s)


def _derive_episode_signature(ep: ScientificEpisode) -> str:
    """Compute a structural signature for an episode if not explicitly populated."""
    if ep.structural_signature:
        return ep.structural_signature

    claim = ep.claim or {}
    if "canonical_smiles" in ep.world_state and ("input_smiles" in claim or "expected_canonical" in claim):
        can = str(ep.world_state["canonical_smiles"])
        return f"{ep.domain}|{ep.tool}|{_normalize_smiles_skeleton(can)}"
    if "substrate" in ep.world_state and "reagent" in ep.world_state:
        sub_sk = _normalize_smiles_skeleton(str(claim.get("expected_canonical", ep.world_state["substrate"])))
        return f"{ep.domain}|{ep.tool}|{ep.world_state['reagent']}|{sub_sk}"
    if "lhs" in claim and "rhs" in claim:
        return (
            f"{ep.domain}|{ep.tool}|"
            f"{normalize_math_structure(claim['lhs'])}=={normalize_math_structure(claim['rhs'])}"
        )
    if "cmd" in claim:
        return f"{ep.domain}|{ep.tool}|{normalize_math_structure(claim['cmd'])}"
    if "cmd_orig" in claim:
        return f"{ep.domain}|{ep.tool}|{normalize_math_structure(claim['cmd_orig'])}"
    if "trace" in claim:
        return f"{ep.domain}|{ep.tool}|{normalize_math_structure(claim['trace'])}"
    if "steps" in claim:
        steps = claim["steps"]
        if isinstance(steps, list):
            rules = [str(st[2]) if isinstance(st, list) and len(st) >= 3 else str(st) for st in steps]
            return f"{ep.domain}|{ep.tool}|chain:{','.join(rules)}|eq={ep.world_state.get('equality_only')}"
    if "d_k" in claim and "d_kp1" in claim:
        dk = claim["d_k"]
        dkp1 = claim["d_kp1"]
        if isinstance(dk, list) and isinstance(dkp1, list):
            sh1 = (len(dk), len(dk[0]) if dk and isinstance(dk[0], list) else 0)
            sh2 = (len(dkp1), len(dkp1[0]) if dkp1 and isinstance(dkp1[0], list) else 0)
            return f"{ep.domain}|{ep.tool}|exactness:{sh1}x{sh2}:{ep.expected_valid}"
    if "dim" in claim:
        return f"{ep.domain}|{ep.tool}|dim={claim['dim']}:{ep.expected_valid}"
    if "header" in claim:
        return f"{ep.domain}|{ep.tool}|{normalize_math_structure(claim['header'])}|{ep.notes.split('|')[0].strip()}"
    if "case" in claim:
        return f"{ep.domain}|{ep.tool}|{normalize_math_structure(claim['case'])}"
    if "reaction" in ep.world_state:
        return f"{ep.domain}|{ep.tool}|{normalize_math_structure(ep.world_state['reaction'])}"
    if "R" in claim:
        return f"{ep.domain}|{ep.tool}|kirchhoff2_kvl"
    if "verts" in claim:
        return f"{ep.domain}|{ep.tool}|triangle_area_so2"
    return f"{ep.domain}|{ep.tool}|{ep.transformation}|{ep.mutation_class}"


def discover_all_tir_verbs(repo_root: Path | None = None) -> list[str]:
    """Dynamically parse all live TIR verb names from `tir.rs` and `grad_tir.rs`."""
    root = repo_root if repo_root is not None else _DEFAULT_REPO_ROOT
    tir_path = root / "crates" / "wasm" / "src" / "tir.rs"
    grad_path = root / "crates" / "wasm" / "src" / "grad_tir.rs"
    verbs: set[str] = set()
    if tir_path.exists():
        text = tir_path.read_text(encoding="utf-8")
        verbs.update(re.findall(r'strip_call\([^,]+,\s*"([a-zA-Z0-9_]+)"\)', text))
    if grad_path.exists():
        text = grad_path.read_text(encoding="utf-8")
        verbs.update(re.findall(r'"([a-zA-Z0-9_]+)"\s*=>\s*exec_', text))
    return sorted(verbs)


def extract_tir_verbs_from_episode(ep: ScientificEpisode, known_verbs: set[str] | None = None) -> set[str]:
    """Extract all TIR verbs exercised by an episode (explicit list + call parsing)."""
    found: set[str] = set(ep.tir_verbs_exercised)
    candidates: list[str] = []
    claim = ep.claim or {}
    for key in ("cmd", "cmd_orig", "cmd_boost", "case", "trace"):
        if key in claim and isinstance(claim[key], str):
            val = claim[key]
            candidates.extend(_TAG_CALL_RE.findall(val))
            candidates.extend(_CMD_CALL_RE.findall(val))
    # Map tool wrappers back to their base TIR verb when exact/prefixed
    candidates.append(ep.tool)
    if ep.tool.startswith("tir_"):
        candidates.append(ep.tool[4:])
    for cand in candidates:
        if known_verbs is None:
            found.add(cand)
        elif cand in known_verbs:
            found.add(cand)
    return {v for v in found if known_verbs is None or v in known_verbs}


def analyze_structural_novelty(
    episodes: list[ScientificEpisode],
    repo_root: Path | None = None,
) -> dict[str, Any]:
    """Compute structural novelty, proof/mutation topology diversity, regime separation,
    134-verb live TIR coverage, and non-trivial reference-anchor coverage."""
    all_verbs = discover_all_tir_verbs(repo_root)
    verb_set = set(all_verbs)

    sigs_all: set[str] = set()
    sigs_by_domain: dict[str, set[str]] = defaultdict(set)
    strategies: set[str] = set()
    mutation_topologies: set[tuple[str, str]] = set()
    covered_verbs: set[str] = set()
    distinct_regimes: set[str] = set()
    unit_reexpr_count = 0
    phys_chem_total = 0
    non_degenerate_anchors = 0
    non_zero_anchors = 0

    for ep in episodes:
        sig = _derive_episode_signature(ep)
        ep.structural_signature = sig
        sigs_all.add(sig)
        sigs_by_domain[ep.domain].add(sig)

        strat = ep.proof_strategy or ep.transformation or ep.tool
        strategies.add(strat)
        mutation_topologies.add((ep.mutation_class, strat))

        covered_verbs.update(extract_tir_verbs_from_episode(ep, known_verbs=verb_set or None))

        if ep.domain in ("physics", "chemistry"):
            phys_chem_total += 1
            regime = ep.physical_regime.strip()
            if regime == "unit_reexpression_only":
                unit_reexpr_count += 1
            elif regime:
                distinct_regimes.add(f"{ep.domain}:{regime}")

        anchor = ep.reference_anchor or {}
        if anchor and "value" in anchor:
            non_degenerate_anchors += 1
            val_s = str(anchor["value"]).strip()
            if val_s not in ("", "0", "0.0", "None", "null"):
                non_zero_anchors += 1

    uncovered_verbs = sorted(verb_set - covered_verbs) if verb_set else []
    uncovered_classification = {
        v: "uncovered_needs_oracle" for v in uncovered_verbs
    }
    total_verbs = len(all_verbs)
    cov_pct = (len(covered_verbs) / total_verbs * 100.0) if total_verbs > 0 else 0.0

    return {
        "total_episodes": len(episodes),
        "unique_math_structures": len(sigs_all),
        "unique_structures_by_domain": {d: len(sigs_by_domain[d]) for d in sorted(sigs_by_domain)},
        "dedup_ratio": (len(sigs_all) / len(episodes)) if episodes else 0.0,
        "unique_proof_strategies": len(strategies),
        "proof_strategies": sorted(strategies),
        "unique_mutation_topologies": len(mutation_topologies),
        "physics_chem_regimes": {
            "total_phys_chem_episodes": phys_chem_total,
            "distinct_physical_regimes": sorted(distinct_regimes),
            "distinct_regime_count": len(distinct_regimes),
            "unit_reexpression_episodes": unit_reexpr_count,
        },
        "tir_coverage": {
            "covered_count": len(covered_verbs),
            "total_tir_verbs": total_verbs,
            "coverage_pct": round(cov_pct, 2),
            "covered_verbs": sorted(covered_verbs),
            "uncovered_verbs": uncovered_verbs,
            "uncovered_classification": uncovered_classification,
        },
        "non_degeneracy": {
            "episodes_with_reference_anchor": non_degenerate_anchors,
            "episodes_with_nonzero_reference_anchor": non_zero_anchors,
            "anchor_coverage_pct": round((non_degenerate_anchors / len(episodes) * 100.0), 2)
            if episodes
            else 0.0,
        },
    }


def format_novelty_markdown(report: dict[str, Any]) -> str:
    """Format `analyze_structural_novelty(...)` output as concise Markdown."""
    pc = report["physics_chem_regimes"]
    cov = report["tir_coverage"]
    nd = report["non_degeneracy"]
    dom_str = ", ".join(f"`{k}`={v}" for k, v in report["unique_structures_by_domain"].items())
    lines = [
        "### Structural Novelty & Independent Oracle Coverage",
        "",
        f"- **Total episodes:** {report['total_episodes']}",
        f"- **Unique normalized structures:** {report['unique_math_structures']} "
        f"({report['dedup_ratio']*100:.1f}% unique) — {dom_str}",
        f"- **Unique proof strategies:** {report['unique_proof_strategies']}",
        f"- **Unique mutation topologies (`mutation_class x strategy`):** {report['unique_mutation_topologies']}",
        f"- **Physics/Chemistry regimes:** {pc['distinct_regime_count']} distinct physical/chemical regimes "
        f"vs {pc['unit_reexpression_episodes']} `unit_reexpression_only` episodes "
        f"(out of {pc['total_phys_chem_episodes']} phys/chem episodes)",
        f"- **Live TIR verb coverage:** **{cov['covered_count']} / {cov['total_tir_verbs']}** "
        f"(**{cov['coverage_pct']:.1f}%**) independently verified",
        f"- **Non-degeneracy reference anchors:** {nd['episodes_with_reference_anchor']} / "
        f"{report['total_episodes']} ({nd['anchor_coverage_pct']:.1f}%), "
        f"{nd['episodes_with_nonzero_reference_anchor']} strictly non-zero",
    ]
    return "\n".join(lines)
