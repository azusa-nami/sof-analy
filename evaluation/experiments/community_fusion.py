"""Replay the 50k coarse fusion using saved BM25 and Qwen neighbor scores."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np

from so_dedup.metrics import load_labels


PATTERNS = {
    "bm25": (0,),
    "bm25_3_qwen_1": (0, 0, 1, 0),
    "bm25_1_qwen_1": (0, 1),
    "bm25_1_qwen_3": (1, 1, 0, 1),
    "bm25_first_1_qwen_3": (0, 1, 1, 1),
    "bm25_first_1_qwen_3_plus_qwen_top1": (0, 1, 1, 1),
    "qwen": (1,),
}
BASELINE = "bm25_3_qwen_1"
RESCUE_METHOD = "bm25_first_1_qwen_3_plus_qwen_top1"
BUDGETS = (5, 10, 20)


def community_pairs(path):
    with path.open(newline="") as handle:
        return {tuple(sorted((int(row["left_id"]), int(row["right_id"]))))
                for row in csv.DictReader(handle)}


def load_lexical(path, queries):
    with np.load(path) as data:
        ids = data["ids"]
        rows = np.searchsorted(ids, queries)
        if rows.max() >= len(ids) or not np.array_equal(ids[rows], queries):
            raise ValueError("BM25 cache is missing evaluation queries")
        return {
            query: {int(ids[doc]): float(score) for doc, score in zip(docs, scores, strict=True) if doc >= 0}
            for query, docs, scores in zip(queries, data["ranks"][rows], data["scores"][rows], strict=True)
        }


def load_dense(paths):
    rankings = {}
    for path in paths:
        with np.load(path) as data:
            for query, docs, scores in zip(data["query_ids"].tolist(), data["neighbors"].tolist(),
                                           data["scores"].tolist(), strict=True):
                rankings.setdefault(query, dict(zip(docs, scores, strict=True)))
    return rankings


def shortlist(lexical, dense, pattern, k):
    streams = iter(lexical), iter(dense)
    chosen = set()
    for position in range(k):
        branch = pattern[position % len(pattern)]
        doc = next((doc for doc in streams[branch] if doc not in chosen), None)
        if doc is None and len(pattern) > 1:
            doc = next((doc for doc in streams[1 - branch] if doc not in chosen), None)
        if doc is None:
            break
        chosen.add(doc)
    return chosen


def hits(labels, rankings):
    return {(a, b) for a, b in labels if b in rankings[a] or a in rankings[b]}


def candidates(name, k, lexical, dense, gate):
    ranked = {q: shortlist(lexical[q], dense[q], PATTERNS[name], k) for q in lexical}
    filtered = {
        q: {d for d in docs if lexical[q].get(d, -np.inf) >= gate["lexical_min"]
            or dense[q].get(d, -np.inf) >= gate["qwen_cosine_min"]}
        for q, docs in ranked.items()
    }
    if name == RESCUE_METHOD:
        for q, docs in filtered.items():
            top = next(iter(dense[q]), None)
            if top is not None:
                docs.add(top)
    return ranked, filtered


def evaluate(k, cohorts, lexical, dense, gate, baseline):
    report = {}
    for name in PATTERNS:
        ranked, gated = candidates(name, k, lexical, dense, gate)
        row = {"cohorts": {}}
        for cohort, labels in cohorts.items():
            found = hits(labels, ranked)
            passed = hits(labels, gated)
            reference = hits(labels, baseline)
            row["cohorts"][cohort] = {
                "positive_pairs": len(labels), "shortlist_hits": len(found), "gate_hits": len(passed),
                "gained_after_gate_vs_baseline": sorted(passed - reference),
                "lost_after_gate_vs_baseline": sorted(reference - passed),
            }
        for scope, labels in {"community": cohorts["community_total"], "all": set.union(*cohorts.values())}.items():
            queries = {q for pair in labels for q in pair}
            row[f"{scope}_query_triggered_unordered_calls"] = len({
                tuple(sorted((q, doc))) for q in queries for doc in gated[q]
            })
        report[name] = row
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run", type=Path, required=True)
    parser.add_argument("--lexical", type=Path, required=True)
    parser.add_argument("--gate", type=Path, required=True)
    parser.add_argument("--pilot-labels", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    original = community_pairs(args.run / "community.csv")
    later = community_pairs(args.run / "community-holdout.csv")
    cohorts = {
        "community_first": original,
        "community_later": later,
        "community_total": original | later,
        "pilot_test": {label.pair for label in load_labels(args.pilot_labels)
                       if label.split == "test" and label.duplicate},
    }
    queries = sorted({q for labels in cohorts.values() for pair in labels for q in pair})
    dense = load_dense([args.run / "qwen-neighbors.npz", args.run / "qwen-holdout-neighbors.npz"])
    if not set(queries).issubset(dense):
        raise ValueError("Qwen cache is missing evaluation queries")
    lexical = load_lexical(args.lexical, queries)
    gate = json.loads(args.gate.read_text())
    _, baseline = candidates(BASELINE, 10, lexical, dense, gate)
    report = {
        "metric": "An unordered known-positive pair is a hit if admitted from either query direction.",
        "cost_scope": "Deduplicated gated calls triggered by evaluation query IDs only.",
        "patterns": PATTERNS,
        "baseline": {"method": BASELINE, "shortlist_size": 10},
        "qwen_top1_bypasses_gate": RESCUE_METHOD,
        "gate": {name: gate[name] for name in ("lexical_min", "qwen_cosine_min")},
        "budgets": {k: evaluate(k, cohorts, lexical, dense, gate, baseline) for k in BUDGETS},
    }
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
