"""Replay bounded two-hop retrieval within a fixed reranker candidate budget."""

import argparse
import json
from pathlib import Path
import time

import numpy as np

from evaluation.experiments.gpu_representative_merge import load_vectors, save_npz
from so_dedup.metrics import write_json


def encode_pairs(ids, pairs):
    positions = np.searchsorted(ids, pairs)
    if np.any(positions >= len(ids)) or not np.array_equal(ids[positions], pairs):
        raise ValueError("Pair contains a question outside the corpus")
    if np.any(positions[:, 0] >= positions[:, 1]):
        raise ValueError("Pairs must be unordered edges stored in ascending ID order")
    return positions[:, 0] * len(ids) + positions[:, 1]


def evaluation_sets(ids, labels, giant):
    partitions = json.loads(labels.read_text())
    partitions["all_community"] = sum(partitions.values(), [])
    partitions["giant_group"] = json.loads(giant.read_text())["seen_largest_group"]
    return {name: encode_pairs(ids, np.asarray(pairs, dtype=np.int64)) for name, pairs in partitions.items()}


def membership(needles, sorted_keys):
    if not len(sorted_keys):
        return np.zeros(len(needles), dtype=bool)
    positions = np.searchsorted(sorted_keys, needles)
    return sorted_keys[np.minimum(positions, len(sorted_keys) - 1)] == needles


def dense_similarity(keys, ids, queries, documents):
    size = len(ids)
    scores = np.empty(len(keys), dtype=np.float32)
    for start in range(0, len(keys), 2048):
        stop = start + 2048
        left, right = np.divmod(keys[start:stop], size)
        forward = np.einsum("ij,ij->i", queries[left], documents[right])
        reverse = np.einsum("ij,ij->i", queries[right], documents[left])
        scores[start:stop] = np.maximum(forward, reverse)
    return scores


def lexical_similarity(keys, ids, ranks, scores):
    size = len(ids)
    evidence = np.empty(len(keys), dtype=np.float32)
    for start in range(0, len(keys), 16384):
        stop = start + 16384
        left, right = np.divmod(keys[start:stop], size)
        forward = np.where(ranks[left] == right[:, None], scores[left], -np.inf).max(axis=1)
        reverse = np.where(ranks[right] == left[:, None], scores[right], -np.inf).max(axis=1)
        evidence[start:stop] = np.maximum(forward, reverse)
    return evidence


def two_hop(keys, scores, size, neighbor_cap):
    left, right = np.divmod(keys, size)
    sources = np.concatenate((left, right))
    neighbors = np.concatenate((right, left))
    strengths = np.tile(scores, 2)
    order = np.lexsort((neighbors, -strengths, sources))
    sources, neighbors = sources[order], neighbors[order]
    degree = np.bincount(sources, minlength=size)
    row_start = np.cumsum(degree) - degree
    weight = 1 / np.log2(2.0 + degree)
    wedge_keys, wedge_weights = [], []
    for j in range(1, neighbor_cap):
        middles = np.flatnonzero(degree > j)
        other = neighbors[row_start[middles] + j]
        for i in range(j):
            first = neighbors[row_start[middles] + i]
            wedge_keys.append(np.minimum(first, other) * size + np.maximum(first, other))
            wedge_weights.append(weight[middles])
    keys = np.concatenate(wedge_keys)
    values = np.concatenate(wedge_weights)
    if not len(keys):
        return keys, values
    order = np.argsort(keys)
    keys, values = keys[order], values[order]
    starts = np.r_[0, np.flatnonzero(keys[1:] != keys[:-1]) + 1]
    return keys[starts], np.add.reduceat(values, starts)


def compare_sets(labels, reference, current):
    results = {}
    for name, gold in labels.items():
        before = membership(gold, reference)
        after = membership(gold, current)
        results[name] = {
            "positive_pairs": len(gold), "baseline_hits": int(before.sum()), "hits": int(after.sum()),
            "gained": int((after & ~before).sum()), "lost": int((before & ~after).sum()),
        }
    return results


def edge_keys(ids, path):
    with np.load(path) as graph:
        keys = encode_pairs(ids, graph["pairs"])
    if np.any(keys[1:] <= keys[:-1]):
        raise ValueError(f"Expected sorted, unique candidate pairs in {path}")
    return keys


def save_edges(path, keys, ids):
    left, right = np.divmod(keys, len(ids))
    save_npz(path, pairs=np.column_stack((ids[left], ids[right])))


def expand(args):
    start = time.monotonic()
    with np.load(args.lexical) as lexical:
        ids = lexical["ids"]
    original = edge_keys(ids, args.edges)
    calibration = json.loads(args.calibration.read_text())["calibrated"]
    lexical_min, embedding_min = calibration["lexical_min"], calibration["embedding_min"]
    print(f"Loading embeddings for {len(ids):,} questions", flush=True)
    queries, documents = load_vectors(args.queries, ids), load_vectors(args.documents, ids)
    if args.retained is None:
        with np.load(args.lexical) as lexical:
            lexical_evidence = lexical_similarity(original, ids, lexical["ranks"], lexical["scores"])
        dense_evidence = dense_similarity(original, ids, queries, documents)
        priority = np.maximum((lexical_evidence - lexical_min) / (1 - lexical_min),
                              (dense_evidence - embedding_min) / (1 - embedding_min))
        direct_order = np.lexsort((original, -priority))
    reserved_counts = [round(len(original) * fraction) for fraction in args.reserve]
    if any(not 0 < reserved < len(original) for reserved in reserved_counts):
        raise ValueError("The reserve must leave at least one direct edge and one two-hop slot")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.prepare_retained:
        kept = np.sort(original[direct_order[:-reserved_counts[0]]])
        save_edges(args.output / "retained-edges.npz", kept, ids)
        print(f"Retained {len(kept):,} direct candidates for reranking", flush=True)
        return

    score_keys = original
    if args.retained is not None:
        score_keys = edge_keys(ids, args.retained)
        if len(score_keys) != len(original) - reserved_counts[0] or not membership(score_keys, original).all():
            raise ValueError("Retained candidates must be the specified-size subset of the original graph")
    with np.load(args.scores) as existing:
        reranker = existing["scores"]
        if reranker.shape != score_keys.shape or not np.array_equal(score_keys, encode_pairs(ids, existing["pairs"])):
            raise ValueError("Reranker scores do not match the graph being scored")
    labels = evaluation_sets(ids, args.labels, args.giant)
    results = {}
    best = None
    for fraction, reserved in zip(args.reserve, reserved_counts, strict=True):
        kept = direct_order[:-reserved] if args.retained is None else np.arange(len(score_keys))
        strong = kept[reranker[kept] >= args.graph_threshold]
        expanded, graph_scores = two_hop(score_keys[strong], reranker[strong], len(ids), args.neighbor_cap)
        novel = ~membership(expanded, original)
        expanded, graph_scores = expanded[novel], graph_scores[novel]
        if len(expanded) < reserved:
            raise ValueError(f"Only {len(expanded)} new candidates for {reserved} reserved slots")
        pool = np.lexsort((expanded, -graph_scores))[:5 * reserved]
        pool_keys, pool_graph = expanded[pool], graph_scores[pool]
        replacements = {}
        if args.method != "graph_dense":
            replacements["graph"] = pool_keys[:reserved]
        if args.method != "graph":
            pool_dense = dense_similarity(pool_keys, ids, queries, documents)
            mixed = (pool_dense - embedding_min) / (1 - embedding_min) + .35 * np.log1p(pool_graph)
            mix_order = np.lexsort((pool_keys, -mixed))
            replacements["graph_dense"] = pool_keys[mix_order[:reserved]]
        kept_keys = score_keys[kept]
        for method, replacement in replacements.items():
            name = f"{fraction:g}-{method}"
            current = np.sort(np.concatenate((kept_keys, replacement)))
            results[name] = {
                "retained": len(kept_keys), "strong_graph_edges": len(strong), "reserved": reserved,
                "novel_reachable_pairs": len(expanded),
                "community": compare_sets(labels, original, current),
            }
            development_hits = results[name]["community"]["development"]["hits"]
            if best is None or (development_hits, -reserved) > best[0]:
                best = ((development_hits, -reserved), name, current)
            print(f"{name}: {development_hits:,} development hits, {len(expanded):,} novel reachable pairs", flush=True)
    _, selected, current = best
    save_edges(args.output / "candidate-edges.npz", current, ids)
    write_json(args.output / "candidate-evaluation.json", {
        "questions": len(ids), "fixed_candidate_budget": len(original), "graph_threshold": args.graph_threshold,
        "neighbor_cap_per_middle": args.neighbor_cap, "novel_rank_pool_multiple": 5,
        "selected": selected, "selected_on_development": selected if len(results) > 1 else None,
        "variants": results, "seconds": round(time.monotonic() - start, 3),
    })


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    for path in ("lexical", "edges", "queries", "documents", "calibration", "output"):
        parser.add_argument(f"--{path}", type=Path, required=True)
    for path in ("scores", "labels", "giant"):
        parser.add_argument(f"--{path}", type=Path)
    phases = parser.add_mutually_exclusive_group()
    phases.add_argument("--prepare-retained", action="store_true")
    phases.add_argument("--retained", type=Path)
    parser.add_argument("--method", choices=("graph", "graph_dense", "both"), default="both")
    parser.add_argument("--reserve", type=float, nargs="+", default=[.05, .10])
    parser.add_argument("--graph-threshold", type=float, default=.97)
    parser.add_argument("--neighbor-cap", type=int, default=8)
    args = parser.parse_args()
    if any(not 0 < fraction < 1 for fraction in args.reserve) or args.neighbor_cap < 2:
        parser.error("Reserve fractions must lie between 0 and 1, with at least two neighbors per middle node")
    if (args.prepare_retained or args.retained is not None) and len(args.reserve) != 1:
        parser.error("Specify one reserve when preparing or scoring retained candidates")
    if not args.prepare_retained and any(path is None for path in (args.scores, args.labels, args.giant)):
        parser.error("Two-hop expansion requires --scores, --labels, and --giant")
    expand(args)


if __name__ == "__main__":
    run()
