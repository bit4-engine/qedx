"""Empirical `PublicView` Metadata Leakage Classifier (5-fold CV Naive Bayes + discrete MI).

Attempts to predict hidden `isomorphism_class` and hidden `true_candidate_idx` purely from
non-observational `PublicView` metadata (`episode_id`, candidate IDs/descriptions/counts,
observable symbols, unit labels, bounds, costs, budget). Includes a deliberate canary leak test
to prove the detector catches real metadata leaks immediately.

Pure stdlib, zero MAYA coupling.
"""

from __future__ import annotations

import math
import random
from collections import Counter, defaultdict
from typing import Any

from .schema import DiscoveryEpisode


def _extract_metadata_tokens(pub: dict[str, Any]) -> list[str]:
    toks: list[str] = []
    # episode_id char 3-grams
    eid = str(pub.get("episode_id", ""))
    toks.append(f"eid_len={len(eid)}")
    for i in range(max(0, len(eid) - 2)):
        toks.append(f"eid3:{eid[i:i+3]}")
    # observable metadata
    for idx, obs in enumerate(pub.get("observables", [])):
        toks.append(f"obs{idx}_sym={obs.get('symbol')}")
        toks.append(f"obs{idx}_unit={obs.get('unit_label')}")
        toks.append(f"obs{idx}_bounds={tuple(round(float(x), 3) for x in obs.get('bounds', []))}")
        toks.append(f"obs{idx}_cost={round(float(obs.get('intervention_cost', 0.0)), 3)}")
    # candidate metadata (NEVER expression text!)
    cands = pub.get("candidate_hypotheses", [])
    toks.append(f"ncands={len(cands)}")
    for idx, c in enumerate(cands):
        toks.append(f"cid{idx}={c.get('hypothesis_id')}")
        toks.append(f"cdesc{idx}={c.get('description')}")
    return toks


def _mutual_information_bits(xs: list[str], ys: list[str]) -> float:
    n = len(xs)
    if n == 0:
        return 0.0
    cx = Counter(xs)
    cy = Counter(ys)
    cxy = Counter(zip(xs, ys))
    mi = 0.0
    for (x, y), c in cxy.items():
        pxy = c / n
        px = cx[x] / n
        py = cy[y] / n
        mi += pxy * math.log2(pxy / (px * py))
    return max(0.0, mi)


def _cv_naive_bayes_accuracy(
    features: list[list[str]],
    labels: list[str],
    n_folds: int = 5,
    seed: int = 2026,
) -> float:
    n = len(labels)
    if n < 4 or len(set(labels)) <= 1:
        return 1.0 if n > 0 else 0.0
    rng = random.Random(seed)
    idxs = list(range(n))
    rng.shuffle(idxs)
    k = min(n_folds, n)
    folds = [idxs[i::k] for i in range(k)]
    classes = sorted(set(labels))
    correct = 0
    for fi in range(k):
        test_set = set(folds[fi])
        cls_cnt: dict[str, int] = Counter()
        tok_cnt: dict[str, Counter[str]] = defaultdict(Counter)
        vocab: set[str] = set()
        for i in range(n):
            if i in test_set:
                continue
            y = labels[i]
            cls_cnt[y] += 1
            for t in features[i]:
                tok_cnt[y][t] += 1
                vocab.add(t)
        total_tr = max(sum(cls_cnt.values()), 1)
        v_sz = max(len(vocab), 1)
        for i in folds[fi]:
            best_c = classes[0]
            best_lp = -1e18
            for c in classes:
                lp = math.log((cls_cnt[c] + 1.0) / (total_tr + len(classes)))
                denom = sum(tok_cnt[c].values()) + v_sz
                for t in features[i]:
                    lp += math.log((tok_cnt[c][t] + 1.0) / denom)
                if lp > best_lp:
                    best_lp = lp
                    best_c = c
            if best_c == labels[i]:
                correct += 1
    return correct / n


def _find_true_candidate_idx(ep: DiscoveryEpisode) -> str | None:
    gt = ep.hidden_world.ground_truth_expr.replace(" ", "")
    for idx, c in enumerate(ep.public_view.candidate_hypotheses):
        if c.expression.replace(" ", "") == gt:
            return str(idx)
    return None


def run_leakage_classifier_audit(episodes: list[DiscoveryEpisode], seed: int = 2026) -> dict[str, Any]:
    """Audit `PublicView` metadata for hidden `true_candidate_idx` and `isomorphism_class` leakage."""
    # 1. Candidate index leakage (must be at chance after shuffling + opaque IDs!)
    cand_feats: list[list[str]] = []
    cand_labels: list[str] = []
    cand_ids0: list[str] = []
    cand_descs0: list[str] = []
    for ep in episodes:
        t_idx = _find_true_candidate_idx(ep)
        if t_idx is None:
            continue
        pub = ep.export_public_only()
        cands = pub["candidate_hypotheses"]
        if len(cands) < 2:
            continue
        toks = [f"ncands={len(cands)}"]
        for i, c in enumerate(cands):
            toks.append(f"cid{i}={c['hypothesis_id']}")
            toks.append(f"cdesc{i}={c['description']}")
        cand_feats.append(toks)
        cand_labels.append(t_idx)
        cand_ids0.append(str(cands[0]["hypothesis_id"]))
        cand_descs0.append(str(cands[0]["description"]))

    cand_acc = _cv_naive_bayes_accuracy(cand_feats, cand_labels, seed=seed)
    cand_chance = (1.0 / len(set(cand_labels))) if cand_labels else 0.0
    cand_id_mi = _mutual_information_bits(cand_ids0, cand_labels)
    cand_desc_mi = _mutual_information_bits(cand_descs0, cand_labels)

    # 2. Anonymized episode metadata -> isomorphism_class leakage (should be near chance!)
    anon_feats: list[list[str]] = []
    anon_labels: list[str] = []
    anon_eids: list[str] = []
    for ep in episodes:
        if not ep.public_view.anonymized:
            continue
        pub = ep.export_public_only()
        anon_feats.append(_extract_metadata_tokens(pub))
        anon_labels.append(ep.hidden_world.isomorphism_class)
        anon_eids.append(pub["episode_id"])
    anon_acc = _cv_naive_bayes_accuracy(anon_feats, anon_labels, seed=seed)
    anon_chance = (1.0 / len(set(anon_labels))) if anon_labels else 0.0
    eid_mi = _mutual_information_bits([e[:8] for e in anon_eids], anon_labels)

    # 3. Deliberate Canary Leak Test (inject world_id into episode_id & put true at idx 0!)
    canary_feats: list[list[str]] = []
    canary_labels: list[str] = []
    for idx, ep in enumerate(episodes):
        if len(ep.public_view.candidate_hypotheses) < 2:
            continue
        # Deliberately leak answer into candidate_id="h_true" at index 0
        canary_feats.append([f"cid0=h_true", f"eid={ep.hidden_world.world_id}"])
        canary_labels.append("0")
        canary_feats.append([f"cid0=h_fake", f"eid=other_{idx}"])
        canary_labels.append("1")
    canary_acc = _cv_naive_bayes_accuracy(canary_feats, canary_labels, seed=seed)
    canary_detected = canary_acc >= 0.85

    passed = (
        cand_id_mi <= 1e-6
        and cand_desc_mi <= 1e-6
        and cand_acc <= cand_chance + 0.15
        and canary_detected
    )

    return {
        "candidate_idx_audit": {
            "n_episodes": len(cand_labels),
            "cv_accuracy": round(cand_acc, 4),
            "chance_baseline": round(cand_chance, 4),
            "candidate_id_mi_bits": round(cand_id_mi, 6),
            "candidate_desc_mi_bits": round(cand_desc_mi, 6),
        },
        "anonymized_metadata_audit": {
            "n_episodes": len(anon_labels),
            "cv_accuracy": round(anon_acc, 4),
            "chance_baseline": round(anon_chance, 4),
            "episode_id_prefix_mi_bits": round(eid_mi, 6),
        },
        "canary_leak_detector": {
            "injected_leak_cv_accuracy": round(canary_acc, 4),
            "canary_detected": canary_detected,
        },
        "passed": passed,
    }
