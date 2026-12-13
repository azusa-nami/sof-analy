"""Grow high-confidence seed clusters using a bounded set of representatives."""

from collections import Counter, defaultdict
from dataclasses import dataclass
from itertools import combinations

import numpy as np


SMALL_CLUSTER_SIZE = 3
MEDIAN_SAMPLE_SIZE = 32


@dataclass(frozen=True)
class MergePolicy:
    seed_threshold: float = 0.98
    proposal_threshold: float = 0.97
    merge_threshold: float = 0.99
    representatives: int = 2
    score_first: bool = True
    center_first: bool = True
    small_complete_link: bool = False
    probe_budget: int | None = None
    round_limit: int | None = None
    representative_selection: str = "boundary"


def pair(a, b):
    return (a, b) if a < b else (b, a)


def sample_order(question):
    # A fixed permutation of 64-bit IDs makes the bottom sample mergeable.
    return (int(question) * 0x9E3779B97F4A7C15) & ((1 << 64) - 1)


def choose_seeds(scores, threshold):
    high = sorted((p for p, score in scores.items() if score >= threshold), key=lambda p: (-scores[p], p))
    neighbors = defaultdict(set)
    for a, b in high:
        neighbors[a].add(b)
        neighbors[b].add(a)
    triangles = [(a, b, c) for a, b in high for c in neighbors[a] & neighbors[b] if b < c]

    def strength(triangle):
        values = [scores[p] for p in combinations(triangle, 2)]
        return -min(values), -sum(values), triangle

    occupied = set()
    groups = []
    for triangle in sorted(triangles, key=strength):
        if occupied.isdisjoint(triangle):
            occupied.update(triangle)
            groups.append(triangle)
    closest = {}
    for a, b in high:
        if a not in occupied and b not in occupied:
            closest.setdefault(a, b)
            closest.setdefault(b, a)
    groups.extend((a, b) for a, b in high if closest.get(a) == b and closest.get(b) == a)
    return groups


def order_proposals(scores, policy):
    neighbors = defaultdict(set)
    proposals = []
    for (a, b), score in scores.items():
        if score >= policy.proposal_threshold:
            neighbors[a].add(b)
            neighbors[b].add(a)
            proposals.append((a, b))

    def priority(edge):
        a, b = edge
        shared = len(neighbors[a] & neighbors[b])
        union = len(neighbors[a]) + len(neighbors[b]) - shared - 2
        overlap = shared / max(1, union)
        if policy.score_first:
            return -scores[edge], -overlap, edge
        return -overlap, -scores[edge], edge

    return sorted(proposals, key=priority)


class ClusterForest:
    def __init__(self, ids, vectors, track_small_clusters=False, representative_selection="boundary"):
        if len(ids) != len(vectors):
            raise ValueError("Question IDs and representative vectors must align")
        if representative_selection not in ("boundary", "median"):
            raise ValueError("Representative selection must be boundary or median")
        self.positions = {q: i for i, q in enumerate(ids)}
        self.vectors = vectors
        self.parents = {}
        self.sizes = {}
        self.sums = {}
        self.representatives = {}
        self.small_members = {} if track_small_clusters else None
        self.median_samples = {} if representative_selection == "median" else None

    def find(self, question):
        while question in self.parents:
            parent = self.parents[question]
            self.parents[question] = self.parents.get(parent, parent)
            question = parent
        return question

    def size(self, root):
        return self.sizes.get(root, 1)

    def reps(self, root):
        return self.representatives.get(root, (root,))

    def members_if_small(self, root):
        if self.small_members is None or self.size(root) > SMALL_CLUSTER_SIZE:
            return ()
        return self.small_members.get(root, (root,))

    def join(self, a, b):
        if self.size(a) < self.size(b) or (self.size(a) == self.size(b) and a > b):
            a, b = b, a
        options = tuple(sorted(set(self.reps(a) + self.reps(b))))
        vectors = self.vectors[[self.positions[q] for q in options]]
        total = self.sums.get(a, self.vectors[self.positions[a]]) + self.sums.get(b, self.vectors[self.positions[b]])
        center = int(np.argmax(vectors @ total))
        if self.median_samples is None:
            similarities = vectors @ vectors[center]
            similarities[center] = np.inf
            second = options[int(np.argmin(similarities))]
        else:
            second = self.median_representative(a, b, options[center], vectors[center])
        self.representatives[a] = (options[center], second)
        self.sums[a] = total
        size = self.size(a) + self.size(b)
        if self.small_members is not None:
            if size <= SMALL_CLUSTER_SIZE:
                self.small_members[a] = self.members_if_small(a) + self.members_if_small(b)
            else:
                self.small_members.pop(a, None)
            self.small_members.pop(b, None)
        self.sizes[a] = size
        self.parents[b] = a
        for values in (self.sizes, self.sums, self.representatives):
            values.pop(b, None)

    def median_representative(self, a, b, center, center_vector):
        members = self.median_samples.get(a, (a,)) + self.median_samples.pop(b, (b,))
        sample = tuple(sorted(members, key=sample_order)[:MEDIAN_SAMPLE_SIZE])
        self.median_samples[a] = sample
        eligible = [q for q in sample if q != center]
        vectors = self.vectors[[self.positions[q] for q in eligible]]
        similarities = np.einsum("ij,j->i", vectors, center_vector)
        by_distance = np.lexsort((eligible, -similarities))
        return eligible[by_distance[(len(eligible) - 1) // 2]]

    def assignment(self, ids):
        first = {}
        return [first.setdefault(self.find(q), q) for q in ids]


def fill_scores(memo, needed, score_pairs):
    if needed:
        scored = score_pairs(needed)
        if scored.keys() != needed:
            raise ValueError("The scorer must return exactly the requested pairs")
        memo.update(scored)


def verify_pending(queue, memo, score_pairs, policy):
    initial_missing = ({center for _, _, center, _ in queue if center not in memo}
                       if policy.center_first else set())
    fill_scores(memo, initial_missing, score_pairs)
    remaining = {p for _, _, center, pairs in queue
                 if not policy.center_first or memo[center] >= policy.merge_threshold
                 for p in pairs if p not in memo}
    fill_scores(memo, remaining, score_pairs)
    return len(initial_missing) + len(remaining)


def merge_graph(ids, vectors, scores, memo, score_pairs, policy, progress=None):
    """Mutate the known-score cache and return a forest plus exact scoring counts.

    Each distinct candidate edge can launch one set of representative checks.
    Deferring an edge because of an active merge does not issue any scores.
    """
    if policy.representatives not in (1, 2):
        raise ValueError("A cluster must use one or two representatives")
    forest = ClusterForest(ids, vectors, track_small_clusters=policy.small_complete_link,
                           representative_selection=policy.representative_selection)
    for group in choose_seeds(scores, policy.seed_threshold):
        for q in group[1:]:
            forest.join(forest.find(group[0]), q)
    pending = order_proposals(scores, policy)
    stats = Counter(proposals=len(pending))
    budgeted = set()
    while pending:
        stats["rounds"] += 1
        queue, deferred = [], []
        held = set()
        for u, v in pending:
            a, b = forest.find(u), forest.find(v)
            if a == b:
                continue
            if a in held or b in held:
                deferred.append((u, v))
                continue
            left, right = forest.reps(a)[:policy.representatives], forest.reps(b)[:policy.representatives]
            center = pair(left[0], right[0])
            small_left, small_right = forest.members_if_small(a), forest.members_if_small(b)
            if small_left and small_right:
                stats["small_complete_link_proposals"] += 1
                pairs = {pair(x, y) for x in small_left for y in small_right}
            else:
                pairs = {pair(x, y) for x in left for y in right}
            if any(p in scores and scores[p] < policy.merge_threshold for p in pairs):
                stats["blocked_known_score"] += 1
                continue
            if policy.probe_budget is not None:
                additional = {p for p in pairs if p not in scores}
                if len(budgeted) + len(additional - budgeted) > policy.probe_budget:
                    stats["skipped_budget"] += 1
                    continue
                budgeted.update(additional)
            if any(p in memo and memo[p] < policy.merge_threshold for p in pairs):
                stats["blocked_cached_probe"] += 1
                continue
            if all(p in memo for p in pairs):
                forest.join(a, b)
                stats["merges_without_wait"] += 1
                continue
            queue.append((a, b, center, pairs))
            held.update((a, b))

        queried = verify_pending(queue, memo, score_pairs, policy)
        stats["representative_scores_requested"] += queried
        for a, b, _, pairs in queue:
            if all(memo.get(p, -np.inf) >= policy.merge_threshold for p in pairs):
                forest.join(a, b)
                stats["merges_after_scoring"] += 1
            else:
                stats["blocked_new_score"] += 1
        if progress is not None:
            progress(stats["rounds"], queried, len(deferred))
        pending = deferred
        if policy.round_limit is not None and stats["rounds"] >= policy.round_limit:
            stats["proposals_remaining_at_round_limit"] = len(pending)
            break

    stats["extra_model_pairs_budgeted"] = len(budgeted)
    checks_per_proposal = policy.representatives ** 2
    bound = checks_per_proposal * stats["proposals"]
    bound += (SMALL_CLUSTER_SIZE ** 2 - checks_per_proposal) * stats["small_complete_link_proposals"]
    assert stats["representative_scores_requested"] <= bound
    return forest, dict(stats)
