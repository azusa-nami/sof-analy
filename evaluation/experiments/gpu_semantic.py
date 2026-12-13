"""Evaluate local embedding retrieval and a Qwen reranker on the fixed pilot."""

import argparse
import time
from itertools import product
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch

from so_dedup.metrics import classification, load_labels, recall_at_k, write_json
from so_dedup.pair_probe import select_threshold
from so_dedup.text import body_text


DUPLICATE_PROMPT = (
    "Decide whether both Stack Overflow questions ask for the same technical task. "
    "Answer yes if one concrete solution would solve both questions under their stated "
    "constraints. Shared terms or technology alone are insufficient."
)

QWEN_EMBEDDING_TASK = (
    "Given a Stack Overflow question, retrieve questions that ask for the same technical "
    "task and can be solved by the same concrete answer under the stated constraints."
)


def progress(message):
    print(message, flush=True)


def load_pilot(path, manifest):
    columns = ["question_id", "title", "body_html", "tags"]
    rows = sorted(pq.read_table(path, columns=columns).to_pylist(), key=lambda row: row["question_id"])
    ids = [row["question_id"] for row in rows]
    expected = sorted(int(line) for line in manifest.read_text().splitlines() if line.strip())
    if ids != expected or len(set(ids)) != len(ids) or len(ids) < 2:
        raise ValueError("Input must contain each question in the fixed ID manifest exactly once.")
    return rows, ids


def question_text(row, body_limit):
    title = (row["title"] or "").strip()
    tags = " ".join(row["tags"] or [])
    body = body_text(row["body_html"])[:body_limit]
    return f"Title: {title}\nTags: {tags}\nBody: {body}"


def pair_key(left, right):
    return (min(left, right), max(left, right))


def candidate_pairs(ids, rankings, k):
    return {
        pair_key(question, int(neighbor))
        for question, neighbors in zip(ids, rankings, strict=True)
        for neighbor in neighbors[:k]
    }


def candidate_metrics(ids, rankings, k, splits):
    pairs = candidate_pairs(ids, rankings, k)
    neighbors = {question: answers[:k].tolist() for question, answers in zip(ids, rankings, strict=True)}
    result = {"unique_pairs": len(pairs)}
    for name, labels in splits.items():
        positives = [label for label in labels if label.duplicate]
        result[name] = {
            "positive_candidate_hits": sum(label.pair in pairs for label in positives),
            "positive_pairs": len(positives),
            "recall_at_k": recall_at_k(labels, neighbors, k),
        }
    return result


def normalized_embeddings(vectors, device):
    vectors = torch.as_tensor(vectors, dtype=torch.float32, device=device)
    if not torch.isfinite(vectors).all():
        raise ValueError("Embeddings contain non-finite values.")
    return torch.nn.functional.normalize(vectors)


def save_retrieval(output, queries, documents, ids, splits):
    k = min(50, len(ids) - 1)
    blocks = []
    for start_row in range(0, len(ids), 128):
        similarity = queries[start_row:start_row + 128] @ documents.T
        offsets = torch.arange(len(similarity), device=similarity.device)
        similarity[offsets, offsets + start_row] = -torch.inf
        blocks.append(torch.argsort(similarity, dim=1, descending=True, stable=True)[:, :k].cpu().numpy())
    rankings = np.asarray(ids, dtype=np.int64)[np.concatenate(blocks)]
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "neighbors.npz", ids=ids, rankings=rankings)
    return {
        str(cutoff): candidate_metrics(ids, rankings, cutoff, splits)
        for cutoff in sorted({min(choice, k) for choice in (5, 10, 20, 50)})
    }


def retrieve(args, rows, ids, splits):
    from sentence_transformers import SentenceTransformer

    start = time.monotonic()
    texts = [question_text(row, 4000) for row in rows]
    parallel = len(args.devices) > 1
    model = SentenceTransformer(
        str(args.embedding_model), device="cpu" if parallel else args.devices[0], local_files_only=True,
        model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
        processor_kwargs={"padding_side": "left"},
    )
    model.max_seq_length = 512
    pool = model.start_multi_process_pool(args.devices) if parallel else None
    parameters = dict(batch_size=args.batch_size, pool=pool, normalize_embeddings=True, show_progress_bar=True)
    try:
        if args.retrieval_mode == "qwen-instruction":
            retrieve_qwen(args, model, texts, parameters, ids, splits, start)
            return
        progress(f"Encoding {len(ids)} queries on {', '.join(args.devices)}")
        queries = model.encode_query(texts, **parameters)
        documents = queries
        if args.retrieval_mode == "query-passage":
            progress(f"Encoding {len(ids)} documents on {', '.join(args.devices)}")
            documents = model.encode_document(texts, **parameters)
    finally:
        if pool is not None:
            model.stop_multi_process_pool(pool)
    queries = normalized_embeddings(queries, args.devices[0])
    if args.retrieval_mode == "query-query":
        documents = queries
        np.save(args.output / "query-embeddings.npy", queries.cpu().numpy())
    else:
        documents = normalized_embeddings(documents, args.devices[0])
    candidate_k = save_retrieval(args.output, queries, documents, ids, splits)
    report = {
        "questions": len(ids), "dimensions": queries.shape[1], "embedding_max_tokens": model.max_seq_length,
        "embedding_model": args.embedding_model.name, "seconds": round(time.monotonic() - start, 3),
        "retrieval_mode": args.retrieval_mode,
        "candidate_k": candidate_k,
    }
    write_json(args.output / "retrieval.json", report)
    progress(f"Retrieval completed in {report['seconds']} seconds")


def retrieve_qwen(args, model, texts, parameters, ids, splits, start):
    task = args.embedding_task
    prompt = f"Instruct: {task}\nQuery:"
    progress(f"Encoding {len(ids)} Qwen questions without an instruction")
    raw = normalized_embeddings(model.encode(texts, prompt="", **parameters), args.devices[0])
    np.save(args.output / "raw-embeddings.npy", raw.cpu().numpy())
    progress(f"Encoding {len(ids)} Qwen questions with the duplicate retrieval instruction")
    instructed = normalized_embeddings(model.encode(texts, prompt=prompt, **parameters), args.devices[0])
    np.save(args.output / "instructed-embeddings.npy", instructed.cpu().numpy())
    modes = {
        "raw-raw": (raw, raw),
        "instructed-raw": (instructed, raw),
        "instructed-instructed": (instructed, instructed),
    }
    candidates = {
        mode: save_retrieval(args.output / mode, query_vectors, candidate_vectors, ids, splits)
        for mode, (query_vectors, candidate_vectors) in modes.items()
    }
    report = {
        "questions": len(ids), "dimensions": raw.shape[1], "embedding_max_tokens": model.max_seq_length,
        "embedding_model": args.embedding_model.name, "embedding_task": task,
        "seconds": round(time.monotonic() - start, 3), "candidate_k_by_mode": candidates,
    }
    write_json(args.output / "retrieval.json", report)
    progress(f"Qwen instruction comparison completed in {report['seconds']} seconds")


def complete_link(ids, scores, threshold, score_missing):
    groups = {question: {question} for question in ids}
    owner = {question: question for question in ids}
    seeds = sorted((pair for pair in scores if scores[pair] >= threshold), key=lambda pair: (-scores[pair], pair))
    for left, right in seeds:
        left_owner, right_owner = owner[left], owner[right]
        if left_owner == right_owner:
            continue
        between = [pair_key(a, b) for a, b in product(groups[left_owner], groups[right_owner])]
        if any(pair in scores and scores[pair] < threshold for pair in between):
            continue
        if score_missing is not None:
            score_missing(sorted(pair for pair in between if pair not in scores))
        if any(scores.get(pair, -1) < threshold for pair in between):
            continue
        groups[left_owner].update(groups[right_owner])
        for question in groups.pop(right_owner):
            owner[question] = left_owner
    return groups, owner


def rerank(args, rows, ids, splits):
    from sentence_transformers import CrossEncoder

    start = time.monotonic()
    with np.load(args.output / "neighbors.npz") as neighbors:
        if not np.array_equal(neighbors["ids"], ids):
            raise ValueError("Saved neighbors use a different corpus.")
        rankings = neighbors["rankings"]
    if not 1 <= args.rerank_k <= rankings.shape[1]:
        raise ValueError("Rerank K must fit within the saved candidate window.")
    pairs = sorted(candidate_pairs(ids, rankings, args.rerank_k))
    texts = {row["question_id"]: question_text(row, 500) for row in rows}
    model = CrossEncoder(
        str(args.reranker_model), device="cpu" if len(args.devices) > 1 else args.devices[0],
        max_length=384, local_files_only=True,
        model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
        prompts={"duplicate": DUPLICATE_PROMPT}, default_prompt_name="duplicate",
    )
    scores = {}

    def score(missing, pool=None, show_progress=False):
        if not missing:
            return
        inputs = [(texts[left], texts[right]) for left, right in missing]
        inputs.extend((texts[right], texts[left]) for left, right in missing)
        logits = model.predict(inputs, batch_size=args.batch_size, pool=pool,
                               device=args.devices[0] if pool is None else None,
                               activation_fn=torch.nn.Identity(), show_progress_bar=show_progress)
        if len(logits) != len(inputs) or not np.isfinite(logits).all():
            raise ValueError("Reranker returned invalid logits.")
        probabilities = 1 / (1 + np.exp(-np.clip(logits.astype(np.float64), -80, 80)))
        forward, backward = np.split(probabilities, 2)
        scores.update(zip(missing, ((forward + backward) / 2).tolist(), strict=True))

    progress(f"Reranking {len(pairs)} undirected candidate pairs on {', '.join(args.devices)}")
    pool = model.start_multi_process_pool(args.devices) if len(args.devices) > 1 else None
    try:
        score(pairs, pool, show_progress=True)
    finally:
        if pool is not None:
            model.stop_multi_process_pool(pool)
    progress(f"Candidate scores ready in {time.monotonic() - start:.1f} seconds")
    best, _ = select_threshold(splits["dev"], scores)
    cutoff = best["threshold"] if best else None
    direct = {name: classification(labels, lambda pair: scores.get(pair, -1) >= cutoff)
              for name, labels in splits.items()} if cutoff is not None else None
    neighbors = {question: [] for question in ids}
    for (left, right), value in scores.items():
        neighbors[left].append((-value, right))
        neighbors[right].append((-value, left))
    ranked = {question: [right for _, right in sorted(items)[:10]] for question, items in neighbors.items()}
    report = {
        "status": "pairs_scored", "questions": len(ids), "reranker_model": args.reranker_model.name,
        "rerank_k": args.rerank_k, "reranker_max_tokens": 384, "candidate_pairs": len(pairs),
        "candidate_selection": candidate_metrics(ids, rankings, args.rerank_k, splits),
        "reranked_recall_at_10": {name: recall_at_k(labels, ranked) for name, labels in splits.items()},
        "dev_threshold": cutoff, "direct_pairs": direct,
        "check_missing_cluster_pairs": not args.pre_scored_only,
        "pair_scoring_seconds": round(time.monotonic() - start, 3),
    }
    report_path = args.output / "rerank.json"
    write_json(report_path, report)
    clusters = None
    if cutoff is not None:
        groups, owner = complete_link(ids, scores, cutoff, None if args.pre_scored_only else score)
        clusters = {
            "count": len(groups), "largest_size": max(map(len, groups.values())),
            "multi_question_count": sum(len(group) > 1 for group in groups.values()),
            **{name: classification(labels, lambda pair: owner[pair[0]] == owner[pair[1]])
               for name, labels in splits.items()},
        }
    report.update(status="complete", clusters=clusters, extra_cluster_checks=len(scores) - len(pairs),
                  seconds=round(time.monotonic() - start, 3))
    write_json(report_path, report)
    progress(f"Reranking and clustering completed in {report['seconds']} seconds")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("retrieve", "rerank"))
    parser.add_argument("--questions", type=Path, required=True)
    parser.add_argument("--sample-ids", type=Path, default=Path("evaluation/sample-ids.txt"))
    parser.add_argument("--labels", type=Path, default=Path("evaluation/pilot_labels.csv"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--embedding-model", type=Path)
    parser.add_argument(
        "--retrieval-mode", choices=("query-passage", "query-query", "qwen-instruction"), default="query-passage"
    )
    parser.add_argument("--embedding-task", default=QWEN_EMBEDDING_TASK)
    parser.add_argument("--reranker-model", type=Path)
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--rerank-k", type=int, default=10)
    parser.add_argument("--pre-scored-only", action="store_true",
                        help="Require existing reranker scores for every pair in a proposed cluster")
    args = parser.parse_args()
    model_path = args.embedding_model if args.phase == "retrieve" else args.reranker_model
    if model_path is None or not model_path.is_dir() or args.batch_size < 1:
        parser.error("Provide an existing local model directory and a positive batch size.")
    rows, ids = load_pilot(args.questions, args.sample_ids)
    labels = load_labels(args.labels)
    if {identifier for label in labels for identifier in label.pair} - set(ids):
        parser.error("Labelled questions must be present in the fixed pilot.")
    splits = {name: [label for label in labels if label.split == name] for name in ("dev", "test")}
    args.output.mkdir(parents=True, exist_ok=True)
    (retrieve if args.phase == "retrieve" else rerank)(args, rows, ids, splits)


if __name__ == "__main__":
    main()
