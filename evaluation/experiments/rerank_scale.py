"""Evaluate Qwen retrieval and reranking against the fixed 50,000-question corpus."""

import argparse
import csv
import json
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from gpu_semantic import (
    DUPLICATE_PROMPT, QWEN_EMBEDDING_TASK, normalized_embeddings, progress, question_text,
)
from so_dedup.metrics import Label, classification, load_labels, recall_at_k, write_json


LIMIT = 100


def save_npz(path, **arrays):
    pending = path.with_name(path.stem + ".pending.npz")
    np.savez(pending, **arrays)
    pending.replace(path)


def load_corpus(path, manifest):
    names = ["question_id", "title", "tags", "body_html"]
    rows = pq.read_table(path, columns=names).to_pylist()
    ids = np.array([row["question_id"] for row in rows], dtype=np.int64)
    if not np.array_equal(ids, np.loadtxt(manifest, dtype=np.int64)):
        raise ValueError("Corpus ID order differs from the fixed manifest.")
    return rows, ids


def parameters(args):
    return {
        "device": "cpu" if len(args.devices) > 1 else args.devices[0],
        "local_files_only": True,
        "model_kwargs": {"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
    }


def encode(args, rows, ids):
    from sentence_transformers import SentenceTransformer

    start = time.monotonic()
    is_query = args.embedding_side == "query"
    cache_name = "instructed-embeddings.npy" if is_query else "raw-embeddings.npy"
    prompt = f"Instruct: {QWEN_EMBEDDING_TASK}\nQuery:" if is_query else ""
    cache = {}
    dimensions = None
    if args.pilot is not None:
        with np.load(args.pilot / "instructed-raw/neighbors.npz") as saved:
            cached_ids = saved["ids"]
        cached = np.load(args.pilot / cache_name, mmap_mode="r")
        if len(cached_ids) != len(cached):
            raise ValueError("Pilot embeddings and source IDs do not align.")
        dimensions = cached.shape[1]
        cache = {int(identifier): i for i, identifier in enumerate(cached_ids)}
    shards = []
    paths = args.output / ("query-shards" if is_query else "document-shards")
    paths.mkdir(exist_ok=True)
    configuration = {
        "model": str(args.embedding_model.resolve()), "max_tokens": args.embedding_max_tokens,
        "body_chars": 4000, "prompt": prompt,
    }
    setup = paths / "configuration.json"
    if setup.is_file():
        if json.loads(setup.read_text()) != configuration:
            raise ValueError(f"Embedding configuration differs from the existing shards in {paths}")
    else:
        if args.pilot is None and any(paths.glob("*.npz")):
            raise ValueError(f"Unversioned embedding shards already exist in {paths}")
        write_json(setup, configuration)
    model = None
    pool = None
    try:
        for left in range(0, len(ids), 8000):
            part_ids = ids[left:left + 8000]
            path = paths / f"{left:06d}.npz"
            shards.append(path)
            if path.exists():
                with np.load(path) as saved:
                    existing = saved["vectors"]
                    if not np.array_equal(saved["ids"], part_ids) or len(existing) != len(part_ids):
                        raise ValueError(f"Shard IDs differ from the manifest: {path}")
                    if dimensions is not None and dimensions != existing.shape[1]:
                        raise ValueError(f"Embedding dimension differs in shard {path}")
                    dimensions = existing.shape[1]
                continue
            reused = [(i, cache[int(identifier)]) for i, identifier in enumerate(part_ids) if int(identifier) in cache]
            missing = [i for i, identifier in enumerate(part_ids) if int(identifier) not in cache]
            if missing:
                if model is None:
                    model = SentenceTransformer(str(args.embedding_model), **parameters(args),
                                                processor_kwargs={"padding_side": "left"})
                    model.max_seq_length = args.embedding_max_tokens
                    pool = model.start_multi_process_pool(args.devices) if len(args.devices) > 1 else None
                texts = [(i, question_text(rows[left + i], 4000)) for i in missing]
                texts.sort(key=lambda item: len(item[1]))
                progress(f"Encoding {len(texts)} uncached {args.embedding_side}s for rows {left}–{left + len(part_ids) - 1}")
                embedded = model.encode(
                    [text for _, text in texts], prompt=prompt, normalize_embeddings=True,
                    batch_size=args.batch_size, pool=pool, chunk_size=192, show_progress_bar=True,
                )
                if dimensions is not None and dimensions != embedded.shape[1]:
                    raise ValueError("New embeddings differ from the existing vector dimension.")
                dimensions = embedded.shape[1]
            vectors = np.empty((len(part_ids), dimensions), dtype=np.float32)
            if reused:
                offsets, indices = zip(*reused, strict=True)
                vectors[list(offsets)] = cached[list(indices)]
            if missing:
                vectors[[i for i, _ in texts]] = normalized_embeddings(embedded, args.devices[0]).cpu().numpy()
            save_npz(path, ids=part_ids, vectors=vectors)
            progress(f"{args.embedding_side.capitalize()} vectors saved for {left + len(part_ids)}/{len(ids)} questions")
    finally:
        if pool is not None:
            model.stop_multi_process_pool(pool)
    write_json(args.output / ("queries.json" if is_query else "documents.json"), {
        "questions": len(ids), "cached": sum(int(identifier) in cache for identifier in ids),
        "dimensions": dimensions, "max_tokens": args.embedding_max_tokens, "body_chars": 4000,
        "shards": [str(path.relative_to(args.output)) for path in shards],
        "seconds": round(time.monotonic() - start, 3),
    })


def load_community(path):
    with path.open(newline="", encoding="utf-8") as handle:
        return [Label(int(row["left_id"]), int(row["right_id"]), True, "test", "postlinks", "")
                for row in csv.DictReader(handle)]


def evaluation_splits(args):
    labels = load_labels(args.labels)
    splits = {split: [label for label in labels if label.split == split] for split in ("dev", "test")}
    splits["community"] = load_community(args.community)
    return splits


def dense_ranking(args, rows, ids, query_ids):
    from sentence_transformers import SentenceTransformer

    with np.load(args.pilot / "instructed-raw/neighbors.npz") as saved:
        cached_ids = saved["ids"]
    cached = np.load(args.pilot / "instructed-embeddings.npy", mmap_mode="r")
    cache = {int(identifier): i for i, identifier in enumerate(cached_ids)}
    missing = [i for i, identifier in enumerate(query_ids) if identifier not in cache]
    queries = np.empty((len(query_ids), cached.shape[1]), dtype=np.float32)
    for i, identifier in enumerate(query_ids):
        if identifier in cache:
            queries[i] = cached[cache[identifier]]
    if missing:
        offsets = np.searchsorted(ids, [query_ids[i] for i in missing])
        model = SentenceTransformer(
            str(args.embedding_model), device=args.devices[0], local_files_only=True,
            model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
            processor_kwargs={"padding_side": "left"},
        )
        model.max_seq_length = 512
        texts = [question_text(rows[int(i)], 4000) for i in offsets]
        prompted = model.encode(
            texts, prompt=f"Instruct: {QWEN_EMBEDDING_TASK}\nQuery:",
            normalize_embeddings=True, batch_size=args.batch_size,
        )
        queries[missing] = normalized_embeddings(prompted, args.devices[0]).cpu().numpy()
        del model
    data = json.loads((args.output / "documents.json").read_text())
    pieces = []
    for name in data["shards"]:
        with np.load(args.output / name) as saved:
            pieces.append(saved["vectors"])
    query_tensor = torch.as_tensor(queries, device=args.devices[0])
    documents = torch.as_tensor(np.concatenate(pieces), device=args.devices[0])
    similarity = query_tensor @ documents.T
    similarity[np.arange(len(query_ids)), np.searchsorted(ids, query_ids)] = -torch.inf
    order = torch.argsort(similarity, dim=1, descending=True, stable=True)[:, :LIMIT]
    values = torch.gather(similarity, 1, order).cpu().tolist()
    neighbors = ids[order.cpu().numpy()].tolist()
    return neighbors, values


def rank(args, rows, ids):
    splits = evaluation_splits(args)
    query_ids = sorted({question for labels in splits.values() for label in labels for question in label.pair})
    if not set(query_ids) <= set(ids):
        raise ValueError("A labelled query is absent from the evaluation corpus.")
    neighbors, scores = dense_ranking(args, rows, ids, query_ids)
    save_npz(args.output / "qwen-neighbors.npz", query_ids=query_ids, neighbors=neighbors, scores=scores)
    progress(f"Saved Qwen ranking of {len(query_ids)} queries against {len(ids)} documents")


def fuse(first, second):
    rankings = {}
    for question in first:
        scores = {}
        for route in (first, second):
            for rank, candidate in enumerate(route[question], 1):
                scores[candidate] = scores.get(candidate, 0.0) + 1 / (60 + rank)
        rankings[question] = sorted(scores, key=lambda candidate: (-scores[candidate], candidate))[:LIMIT]
    return rankings


def score_candidates(args, rankings, rows, judged, membership_pairs):
    from sentence_transformers import CrossEncoder

    inputs = {(q, doc) for rank in rankings.values() for q, documents in rank.items() for doc in documents}
    eligible = {(left, right) for left, right in judged if (left, right) in inputs or (right, left) in inputs}
    for left, right in eligible:
        inputs.update(((left, right), (right, left)))
    for member, representative in membership_pairs:
        inputs.update(((member, representative), (representative, member)))
    cache_path = args.output / "reranker-scores.npz"
    scores = {}
    if cache_path.exists():
        with np.load(cache_path) as cached:
            scores = dict(zip(map(tuple, cached["pairs"].tolist()), cached["scores"].tolist(), strict=True))
    pairs = sorted(inputs - scores.keys())
    if not pairs:
        return scores, len(inputs)
    required = {identifier for pair in pairs for identifier in pair}
    texts = {row["question_id"]: question_text(row, 500) for row in rows if row["question_id"] in required}
    model = CrossEncoder(str(args.reranker_model), max_length=384, **parameters(args),
                         prompts={"duplicate": DUPLICATE_PROMPT}, default_prompt_name="duplicate")
    if len(args.devices) > 1:
        pool = model.start_multi_process_pool(args.devices)
    else:
        pool = None
    try:
        progress(f"Scoring {len(pairs)} new directed query/candidate pairs with the reranker")
        logits = model.predict(
            [(texts[left], texts[right]) for left, right in pairs],
            batch_size=args.batch_size, pool=pool, device=args.devices[0] if pool is None else None,
            activation_fn=torch.nn.Identity(), show_progress_bar=True,
        )
    finally:
        if pool is not None:
            model.stop_multi_process_pool(pool)
    if logits.shape != (len(pairs),) or not np.isfinite(logits).all():
        raise ValueError("Reranker returned invalid logits.")
    values = 1 / (1 + np.exp(-np.clip(logits.astype(np.float64), -80, 80)))
    scores.update(zip(pairs, values.tolist(), strict=True))
    save_npz(cache_path, pairs=np.asarray(list(scores), dtype=np.int64), scores=np.asarray(list(scores.values())))
    return scores, len(inputs)


def symmetric_score(scores, left, right):
    return (scores[left, right] + scores[right, left]) / 2


def cluster_review(splits, judged, representatives, scores):
    def membership(question):
        representative = representatives[question]
        return 1.0 if representative == question else symmetric_score(scores, question, representative)

    merged = {pair for pair in judged if representatives[pair[0]] == representatives[pair[1]]}
    reviewed = {(a, b): min(membership(a), membership(b)) for a, b in merged}
    return {
        "method": "Keep a member only if its symmetric reranker score with the existing representative passes.",
        "before": {split: classification(labels, lambda pair: pair in merged) for split, labels in splits.items()},
        "after": pair_report(splits, reviewed),
    }


def retrieval_report(labels, ranking):
    positives = [label for label in labels if label.duplicate]
    hits = [label.pair for label in positives
            if label.right in ranking[label.left] or label.left in ranking[label.right]]
    return {"candidate_hits": len(hits), "positive_pairs": len(positives), "hit_pairs": hits,
            "recall_at_10": recall_at_k(labels, ranking)}


def pair_report(splits, scores):
    dev = splits["dev"]
    test = splits["test"]
    options = []
    for threshold in {scores[label.pair] for label in dev if label.pair in scores}:
        result = classification(dev, lambda pair: scores.get(pair, -np.inf) >= threshold)
        if result["precision"] is not None and result["precision"] >= .85:
            options.append((result["recall"], result["precision"], threshold, result))
    if not options:
        return {"threshold": None, "development": None, "test": None, "community": None}
    _, _, threshold, development = max(options, key=lambda item: item[:3])
    return {
        "threshold": threshold, "development": development,
        "test": classification(test, lambda pair: scores.get(pair, -np.inf) >= threshold),
        "community": classification(splits["community"], lambda pair: scores.get(pair, -np.inf) >= threshold),
    }


def evaluate(args, rows, ids):
    start = time.monotonic()
    splits = evaluation_splits(args)
    judged = {label.pair for labels in splits.values() for label in labels}
    query_ids = sorted({identifier for pair in judged for identifier in pair})
    if not set(query_ids) <= set(ids):
        raise ValueError("A labelled query is absent from the evaluation corpus.")
    with np.load(args.bm25) as saved:
        if saved["query_ids"].tolist() != query_ids:
            raise ValueError("BM25 rankings do not cover exactly the requested evaluation queries.")
        bm25 = dict(zip(query_ids, [[q for q in row if q > 0] for row in saved["raw"].tolist()], strict=True))
        lexical = dict(zip(query_ids, [[q for q in row if q > 0] for row in saved["lexical"].tolist()], strict=True))
        lexical_scores = {
            pair: float(score) for pair, score in zip(map(tuple, saved["label_pairs"].tolist()),
                                                    saved["label_scores"], strict=True)
            if np.isfinite(score)
        }
        representatives = dict(zip(query_ids, saved["representative_ids"].tolist(), strict=True))
    rankings = {"bm25": bm25}
    baselines = {}
    if not args.bm25_only:
        with np.load(args.output / "qwen-neighbors.npz") as dense:
            if dense["query_ids"].tolist() != query_ids or dense["neighbors"].shape != (len(query_ids), LIMIT):
                raise ValueError("Qwen rankings are missing candidates for this evaluation.")
            neighbors, values = dense["neighbors"].tolist(), dense["scores"].tolist()
        rankings["qwen"] = dict(zip(query_ids, neighbors, strict=True))
        dense_scores = {
            (q, document): score
            for q, documents, scores in zip(query_ids, neighbors, values, strict=True)
            for document, score in zip(documents, scores, strict=True)
        }
        rankings["rrf"] = fuse(bm25, rankings["qwen"])
        baselines["qwen"] = pair_report(splits, {
            (a, b): max(dense_scores.get((a, b), -np.inf), dense_scores.get((b, a), -np.inf))
            for a, b in judged if (a, b) in dense_scores or (b, a) in dense_scores
        })
    membership_pairs = {(member, representative) for member, representative in representatives.items()
                        if member != representative}
    scores, count = score_candidates(args, rankings, rows, judged, membership_pairs)
    comparison = {
        "queries": len(query_ids), "corpus": len(ids), "candidate_limit": LIMIT,
        "scored_directed_pairs": count, "embedding_task": QWEN_EMBEDDING_TASK,
        "reranker_task": DUPLICATE_PROMPT, "reranker_max_tokens": 384,
        "bm25_lexical_ranker": {split: retrieval_report(labels, lexical) for split, labels in splits.items()},
        "bm25_lexical_pairs": pair_report(splits, lexical_scores),
        "direct_pairs_before_reranking": baselines,
        "bm25_complete_link_review": cluster_review(splits, judged, representatives, scores),
        "alternatives": {},
    }
    evaluated_scores = {}
    for method, rank in rankings.items():
        reranked = {q: sorted(candidates, key=lambda candidate: -scores[q, candidate])
                    for q, candidates in rank.items()}
        pair_scores = {
            (a, b): symmetric_score(scores, a, b) for a, b in judged
            if b in rank[a] or a in rank[b]
        }
        fit = pair_report(splits, pair_scores)
        comparison["alternatives"][method] = {
            "retrieval": {split: retrieval_report(labels, rank) for split, labels in splits.items()},
            "reranked": {split: retrieval_report(labels, reranked) for split, labels in splits.items()},
            "direct_pairs": fit,
        }
        evaluated_scores[method] = pair_scores
    comparison["seconds"] = round(time.monotonic() - start, 3)
    write_json(args.output / ("bm25-only.json" if args.bm25_only else "comparison.json"), comparison)
    write_json(args.output / ("bm25-only-pairs.json" if args.bm25_only else "judged-pairs.json"), [
        {"pair": pair, "scores": {name: values.get(pair) for name, values in evaluated_scores.items()},
         "lexical_score": lexical_scores.get(pair)}
        for pair in sorted(judged)
    ])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("encode", "rank", "evaluate"))
    parser.add_argument("--sample", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--pilot", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embedding-model", type=Path, required=True)
    parser.add_argument("--embedding-side", choices=("document", "query"), default="document")
    parser.add_argument("--embedding-max-tokens", type=int, default=512)
    parser.add_argument("--reranker-model", type=Path)
    parser.add_argument("--labels", type=Path)
    parser.add_argument("--community", type=Path)
    parser.add_argument("--bm25", type=Path)
    parser.add_argument("--bm25-only", action="store_true")
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.embedding_max_tokens < 1:
        parser.error("--embedding-max-tokens must be positive")
    if args.stage != "encode" and args.pilot is None:
        parser.error("--pilot is required for rank and evaluate")
    if args.stage == "encode" and args.pilot is not None and args.embedding_max_tokens != 512:
        parser.error("The pilot cache was encoded at 512 tokens. Omit --pilot for a different token limit.")
    args.output.mkdir(parents=True, exist_ok=True)
    rows, ids = load_corpus(args.sample, args.manifest)
    {"encode": encode, "rank": rank, "evaluate": evaluate}[args.stage](args, rows, ids)


if __name__ == "__main__":
    main()
