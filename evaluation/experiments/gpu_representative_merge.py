"""Run representative clustering with a single machine's CUDA devices."""

import argparse
from contextlib import ExitStack
from dataclasses import asdict, replace
import json
from pathlib import Path
import time

import numpy as np
import pyarrow.parquet as pq
import torch

from evaluation.experiments.gpu_semantic import DUPLICATE_PROMPT, question_text
from so_dedup.metrics import write_json
from so_dedup.representative_merge import MergePolicy, merge_graph


def save_npz(path, **arrays):
    temporary = path.with_suffix(".pending.npz")
    np.savez(temporary, **arrays)
    temporary.replace(path)


def read_scores(path):
    with np.load(path) as data:
        pairs, scores = data["pairs"], data["scores"]
        if pairs.shape != (len(scores), 2) or not np.isfinite(scores).all():
            raise ValueError(f"Invalid score cache: {path}")
        return dict(zip(map(tuple, pairs.tolist()), scores.tolist(), strict=True))


def save_scores(path, scores):
    pairs = sorted(scores)
    save_npz(path, pairs=np.asarray(pairs, dtype=np.int64).reshape(-1, 2), scores=[scores[p] for p in pairs])


def load_vectors(manifest, ids):
    shards = json.loads(manifest.read_text())["shards"]
    vectors = None
    offset = 0
    for name in shards:
        path = manifest.parent / name
        with np.load(path) as data:
            current = data["ids"]
            block = data["vectors"]
            if not np.array_equal(current, ids[offset:offset + len(current)]) or len(current) != len(block):
                raise ValueError(f"Vector IDs differ from the question manifest: {path}")
            if vectors is None:
                vectors = np.empty((len(ids), block.shape[1]), dtype=block.dtype)
            vectors[offset:offset + len(current)] = block
            offset += len(current)
    if vectors is None or offset != len(ids):
        raise ValueError("Vector shards do not cover the full question manifest")
    return vectors


def reranker_configuration(args):
    return {
        "model": str(args.model.resolve()), "prompt": DUPLICATE_PROMPT,
        "body_chars": args.reranker_body_chars, "question_tokens": args.reranker_question_tokens,
        "pair_tokens": args.reranker_max_tokens,
    }


def reranker_texts(args):
    columns = ["question_id", "title", "body_html", "tags"]
    corpus = pq.ParquetFile(args.questions)
    tokenizer = None
    if args.reranker_question_tokens is not None:
        from tokenizers import Tokenizer

        tokenizer = Tokenizer.from_file(str(args.model / "tokenizer.json"))
        tokenizer.no_padding()
        tokenizer.enable_truncation(max_length=args.reranker_question_tokens)
    texts = {}
    for batch in corpus.iter_batches(batch_size=4096, columns=columns):
        rows = batch.to_pylist()
        block = [question_text(row, args.reranker_body_chars) for row in rows]
        if tokenizer is not None:
            encodings = tokenizer.encode_batch_fast(block, add_special_tokens=False)
            for i, encoding in enumerate(encodings):
                if encoding.overflowing:
                    block[i] = tokenizer.decode(encoding.ids, skip_special_tokens=False)
        texts.update(zip((row["question_id"] for row in rows), block, strict=True))
    return texts


class CachedGpuScorer:
    def __init__(self, args, cache, stack):
        self.args = args
        self.cache = cache
        self.stack = stack
        self.model = None
        self.pool = None
        self.inferences = 0
        self.checkpoints = args.output / "scores-by-batch"
        self.checkpoints.mkdir(exist_ok=True)
        paths = sorted(self.checkpoints.glob("batch-*.npz"))
        setup = args.output / "reranker-configuration.json"
        configuration = reranker_configuration(args)
        if setup.is_file():
            if json.loads(setup.read_text()) != configuration:
                raise ValueError(f"Reranker configuration differs from the cached scores in {args.output}")
        else:
            if paths and (args.reranker_body_chars, args.reranker_question_tokens, args.reranker_max_tokens) != (500, None, 384):
                raise ValueError(f"Unversioned reranker checkpoints already exist in {args.output}")
            write_json(setup, configuration)
        for path in paths:
            self.cache.update(read_scores(path))
        self.next_batch = max((int(path.stem.rsplit("-", 1)[-1]) for path in paths), default=-1) + 1

    def start_model(self):
        from sentence_transformers import CrossEncoder

        self.text = reranker_texts(self.args)
        self.model = CrossEncoder(
            str(self.args.model), max_length=self.args.reranker_max_tokens, local_files_only=True,
            device=self.args.devices[0], model_kwargs={"dtype": torch.bfloat16, "attn_implementation": "sdpa"},
            prompts={"duplicate": DUPLICATE_PROMPT}, default_prompt_name="duplicate",
        )
        if len(self.args.devices) > 1:
            self.pool = self.model.start_multi_process_pool(self.args.devices)
            self.stack.callback(self.model.stop_multi_process_pool, self.pool)

    def __call__(self, pairs):
        missing = [p for p in pairs if p not in self.cache]
        if missing:
            if self.model is None:
                self.start_model()
            missing.sort(key=lambda p: (len(self.text[p[0]]) + len(self.text[p[1]]), p))
            for offset in range(0, len(missing), 6000):
                block = missing[offset:offset + 6000]
                inputs = [(self.text[a], self.text[b]) for a, b in block]
                logits = self.model.predict(
                    inputs, batch_size=self.args.batch_size, pool=self.pool,
                    device=self.args.devices[0] if self.pool is None else None,
                    activation_fn=torch.nn.Identity(), show_progress_bar=False,
                )
                if logits.shape != (len(block),) or not np.isfinite(logits).all():
                    raise ValueError("Reranker returned invalid logits")
                values = 1 / (1 + np.exp(-np.clip(logits.astype(np.float64), -80, 80)))
                scored = dict(zip(block, values.tolist(), strict=True))
                save_scores(self.checkpoints / f"batch-{self.next_batch:06d}.npz", scored)
                self.next_batch += 1
                self.inferences += len(block)
                self.cache.update(scored)
                print(f"Saved {self.inferences:,} new GPU scores", flush=True)
        return {p: self.cache[p] for p in pairs}


def evaluate_policy(name, args, ids, vectors, scores, memo, scorer, policy, save_assignment=True):
    print(f"Running {name}", flush=True)
    start = time.monotonic()
    before = scorer.inferences

    def progress(round_id, queried, deferred):
        print(f"{name} round {round_id}: {queried:,} representative scores, {deferred:,} deferred", flush=True)

    forest, stats = merge_graph(ids, vectors, scores, memo, scorer, policy, progress)
    assignment = np.asarray(forest.assignment(ids), dtype=np.int64)
    if save_assignment:
        save_npz(args.output / f"{name}-clusters.npz", question_ids=ids, cluster_ids=assignment)
    if name == args.reference_mode and args.archive_clusters is not None:
        with np.load(args.archive_clusters) as archive:
            if not np.array_equal(archive["question_ids"], ids) or not np.array_equal(archive["cluster_ids"], assignment):
                raise ValueError("Comparison differs from the archived baseline")
    sizes = np.fromiter(forest.sizes.values(), dtype=np.int64)
    return {
        **stats, "policy": asdict(policy), "new_gpu_inferences": scorer.inferences - before,
        "largest_cluster": int(sizes.max(initial=1)), "multi_question_clusters": len(sizes),
        "total_clusters": len(ids) - len(forest.parents),
        "within_cluster_pairs": int((sizes * (sizes - 1) // 2).sum()),
        "seconds": round(time.monotonic() - start, 3),
    }


def run(args):
    start = time.monotonic()
    args.output.mkdir(parents=True, exist_ok=True)
    ids = np.loadtxt(args.ids, dtype=np.int64, ndmin=1)
    if len(ids) < 2 or np.any(ids[:-1] >= ids[1:]):
        raise ValueError("The question manifest must contain sorted unique IDs")
    cache = {}
    for path in args.score_cache:
        cache.update(read_scores(path))
    borrowed = {} if args.borrowed_scores is None else read_scores(args.borrowed_scores)

    with ExitStack() as stack:
        scorer = CachedGpuScorer(args, cache, stack)
        if args.candidate_edges is None:
            initial = read_scores(args.candidate_scores)
        else:
            with np.load(args.candidate_edges) as data:
                candidates = {tuple(p) for p in data["pairs"].tolist()}
            initial = scorer(candidates)
            save_scores(args.output / "candidate-scores.npz", initial)
        if not all(a < b for a, b in initial):
            raise ValueError("Candidate pairs must be unique, ascending-ID unordered edges")
        cache.update(initial)
        initial_inferences = scorer.inferences
        if args.score_candidates_only:
            write_json(args.output / "report.json", {
                "questions": len(ids), "candidate_pairs": len(initial),
                "new_candidate_gpu_inferences": initial_inferences, "reranker": reranker_configuration(args),
                "seconds": round(time.monotonic() - start, 3),
            })
            return
        vectors = load_vectors(args.documents, ids)
        memo = {**initial, **borrowed}
        base_policy = MergePolicy(representative_selection=args.representative_selection)
        modes = {"score_first": replace(base_policy, small_complete_link=args.small_complete_link)}
        warmup = None
        if args.compare or args.compare_small_link:
            capped = replace(base_policy, score_first=False, center_first=False, probe_budget=6000, round_limit=20)
            warmup = evaluate_policy("warmup", args, ids, vectors, initial, memo, scorer,
                                     replace(capped, representatives=1), save_assignment=False)
            if args.compare_small_link:
                modes = {
                    "uncapped_score_center_first": base_policy,
                    "small_complete_link": replace(base_policy, small_complete_link=True),
                }
            else:
                modes = {
                    "capped_overlap": capped,
                    "uncapped_overlap": replace(capped, probe_budget=None, round_limit=None),
                    "uncapped_score": replace(base_policy, center_first=False),
                    "uncapped_score_center_first": base_policy,
                }
        reports = {}
        for name, policy in modes.items():
            reports[name] = evaluate_policy(name, args, ids, vectors, initial, dict(memo), scorer, policy)
            write_json(args.output / "report.json", {
                "questions": len(ids), "candidate_pairs": len(initial), "new_candidate_gpu_inferences": initial_inferences,
                "reranker": reranker_configuration(args),
                "common_warmup": warmup, "results": reports,
                "seconds": round(time.monotonic() - start, 3),
            })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("questions", "ids", "documents", "model", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    candidates = parser.add_mutually_exclusive_group(required=True)
    candidates.add_argument("--candidate-edges", type=Path)
    candidates.add_argument("--candidate-scores", type=Path)
    parser.add_argument("--score-cache", type=Path, action="append", default=[])
    parser.add_argument("--borrowed-scores", type=Path)
    parser.add_argument("--archive-clusters", type=Path)
    parser.add_argument("--devices", nargs="+", default=["cuda:0"])
    parser.add_argument("--batch-size", type=int, default=48)
    parser.add_argument("--reranker-body-chars", type=int, default=500)
    parser.add_argument("--reranker-question-tokens", type=int)
    parser.add_argument("--reranker-max-tokens", type=int, default=384)
    parser.add_argument("--representative-selection", choices=("boundary", "median"), default="boundary")
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--compare", action="store_true")
    modes.add_argument("--compare-small-link", action="store_true")
    modes.add_argument("--small-complete-link", action="store_true")
    modes.add_argument("--score-candidates-only", action="store_true")
    args = parser.parse_args()
    if len(set(args.devices)) != len(args.devices) or any(not d.startswith("cuda:") for d in args.devices):
        parser.error("Supply distinct CUDA devices, such as cuda:0 cuda:1")
    if args.batch_size < 1:
        parser.error("Batch size must be positive")
    if args.reranker_body_chars < 1 or args.reranker_max_tokens < 1:
        parser.error("Reranker character and token limits must be positive")
    if args.reranker_question_tokens is not None and not 0 < 2 * args.reranker_question_tokens < args.reranker_max_tokens:
        parser.error("The pair token limit must have space for both question budgets and the template")
    if args.score_candidates_only and args.candidate_edges is None:
        parser.error("--score-candidates-only requires --candidate-edges")
    args.reference_mode = "score_first"
    if args.compare:
        args.reference_mode = "capped_overlap"
    elif args.compare_small_link:
        args.reference_mode = "uncapped_score_center_first"
    run(args)


if __name__ == "__main__":
    main()
