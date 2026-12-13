"""Build the calibrated unordered Top 5 graph from lexical and CUDA retrieval."""

import argparse
import json
from pathlib import Path
import time

import numpy as np
import torch

from evaluation.experiments.community_fusion import PATTERNS, RESCUE_METHOD, shortlist
from evaluation.experiments.gpu_representative_merge import load_vectors, save_npz
from so_dedup.metrics import write_json
from so_dedup.representative_merge import pair


def nearest(queries, documents, offsets):
    """Return exact Top 100 with ties broken by ascending document offset."""
    similarities = queries @ documents.T
    similarities[torch.arange(len(queries), device=queries.device), offsets] = -torch.inf
    limit = min(100, documents.shape[0] - 1)
    values, indices = torch.topk(similarities, k=limit + 1, dim=1)
    tied_boundary = values[:, limit - 1] == values[:, limit]
    order = torch.argsort(indices[:, :limit], dim=1, stable=True)
    ordered_ids = indices[:, :limit].gather(1, order)
    ordered_scores = values[:, :limit].gather(1, order)
    ordered_ids = ordered_ids.gather(1, torch.argsort(ordered_scores, dim=1, descending=True, stable=True))
    if tied_boundary.any():
        ordered_ids[tied_boundary] = torch.argsort(similarities[tied_boundary], dim=1, descending=True,
                                                   stable=True)[:, :limit]
    return ordered_ids.cpu().numpy(), similarities.gather(1, ordered_ids).cpu().numpy()


def run(args):
    start = time.monotonic()
    with np.load(args.lexical) as data:
        ids, lexical_ranks, lexical_scores = data["ids"], data["ranks"], data["scores"]
    if len(ids) < 2 or np.any(ids[:-1] >= ids[1:]) or lexical_ranks.shape != lexical_scores.shape:
        raise ValueError("Lexical rankings must use the sorted question manifest")
    if len(lexical_ranks) != len(ids) or np.any((lexical_ranks < -1) | (lexical_ranks >= len(ids))):
        raise ValueError("Lexical document offsets do not match the manifest")
    calibration = json.loads(args.calibration.read_text())["calibrated"]
    lexical_min, embedding_min = calibration["lexical_min"], calibration["embedding_min"]
    top1_margin = calibration["top1_margin"]
    vectors = torch.as_tensor(load_vectors(args.documents, ids), device=args.device)
    query_manifest = json.loads(args.queries.read_text())["shards"]
    candidates = set()
    offset = 0
    for name in query_manifest:
        with np.load(args.queries.parent / name) as data:
            block_ids, queries = data["ids"], data["vectors"]
        if not np.array_equal(block_ids, ids[offset:offset + len(queries)]):
            raise ValueError(f"Query vectors are misaligned: {name}")
        for left in range(0, len(queries), args.batch_size):
            q = torch.as_tensor(queries[left:left+args.batch_size], device=args.device)
            begin = offset + left
            positions = torch.arange(begin, begin + len(q), device=args.device)
            positions_found, scores_found = nearest(q, vectors, positions)
            for i, query in enumerate(ids[begin:begin + len(q)].tolist()):
                row = begin + i
                lexical = {int(ids[d]): float(s) for d, s in zip(lexical_ranks[row], lexical_scores[row], strict=True)
                           if d >= 0 and ids[d] != query}
                dense = dict(zip(ids[positions_found[i]].tolist(), scores_found[i].tolist(), strict=True))
                top1 = next(iter(dense))
                for candidate in shortlist(lexical, dense, PATTERNS[RESCUE_METHOD], 5):
                    dense_score = dense.get(candidate, -np.inf)
                    weight = top1_margin if candidate == top1 else 0.0
                    if lexical.get(candidate, -np.inf) >= lexical_min or dense_score + weight >= embedding_min:
                        candidates.add(pair(query, candidate))
        offset += len(queries)
        print(f"Retrieved {offset:,}/{len(ids):,} questions, {len(candidates):,} unordered edges", flush=True)
    if offset != len(ids) or len(candidates) > 5 * len(ids):
        raise ValueError("Incomplete query coverage or invalid Top 5 candidate count")
    args.output.mkdir(parents=True, exist_ok=True)
    save_npz(args.output / "candidate-edges.npz", pairs=np.asarray(sorted(candidates), dtype=np.int64).reshape(-1, 2))
    write_json(args.output / "candidate-report.json", {
        "questions": len(ids), "candidate_pairs": len(candidates), "candidate_pairs_per_question": len(candidates) / len(ids),
        "lexical_min": lexical_min, "embedding_min": embedding_min, "top1_margin": top1_margin,
        "seconds": round(time.monotonic() - start, 3),
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("lexical", "queries", "documents", "calibration", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=256)
    args = parser.parse_args()
    if not args.device.startswith("cuda:") or args.batch_size < 1:
        parser.error("CUDA retrieval requires a CUDA device and a positive batch size")
    run(args)


if __name__ == "__main__":
    main()
