# Meta: Software Engineer, Machine Learning RecSys

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

This loop is assembled from Meta's official hiring process page, Meta's official ML onsite and technical screen prep pages, Meta Engineering RecSys publications, and recent candidate reports for senior ML SWE loops. Because Meta adjusts exact coding and design mixes per role and level, confirm which rounds include CoderPad AI with your recruiter.

1. Recruiter screen (30 minutes, virtual). Reviews ML and recommendation systems background, target level, coding language preference, and exact onsite coding and design formats. AI: not relevant.
2. Technical phone screen (45 minutes, virtual). Two medium data structures and algorithms problems in CoderPad, typically with code execution off. AI: not allowed (confirm with recruiter if an AI-enabled screen applies).
3. Onsite classic coding (45 minutes, virtual). Two medium-to-hard algorithm problems in CoderPad without code execution; manual dry-run and edge-case verification are scored. Some candidates receive a second AI-enabled coding round instead. AI: not allowed.
4. Onsite AI-enabled coding (60 minutes, virtual). Multi-file unfamiliar project in CoderPad with runnable tests and Meta's built-in AI assistant (choice of Claude, ChatGPT, Gemini, or Meta models). Progressive phases: fix a bug, implement a feature, then extend or optimize. AI: Provided (CoderPad AI); outside AI tools are banned.
5. Onsite ML system design (45 minutes, virtual; typically one round at senior IC, two at staff). End-to-end production RecSys design covering retrieval, ranking, multi-task scoring, feature freshness, evaluation, and serving latency. Meta's hiring process FAQ states design interviews run in CoderPad with Mermaid Markdown and the built-in AI assistant, though some candidates report a standard virtual whiteboard. AI: Provided (CoderPad AI and Mermaid); outside AI tools are banned.
6. Onsite behavioral (45 minutes, virtual; internally called Jedi). Past-project questions scored on conflict resolution, continuous growth, ambiguity, driving results, and communication, carrying heavy weight in leveling. AI: not allowed.
7. Hiring committee and team matching (virtual). Committee calibrates hire and final level, followed by non-scored team-matching calls with RecSys hiring managers. AI: not relevant.

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | Merge top K ranked items from N sorted retrieval shards with deduplication... | Classic algorithm | Phone screen or onsite classic coding | Not allowed | Medium |
| [Q2](#q2) | Count contiguous user engagement windows whose net interaction score equals K... | Classic algorithm | Phone screen or onsite classic coding | Not allowed | Medium |
| [Q3](#q3) | Fix validation, implement mutual-neighbor scoring, and add recall@K in a repo... | Build | Onsite AI-enabled coding | Provided (CoderPad AI) | Medium |
| [Q4](#q4) | Three unit tests fail in this multi-file feature cache and scorer repo; fix... | Debug | Onsite AI-enabled coding | Provided (CoderPad AI) | Medium |
| [Q5](#q5) | Review AI-generated embedding lookup and negative-sampling code for defects... | Review | Onsite AI-enabled coding | Provided (CoderPad AI) | Medium |
| [Q6](#q6) | Optimize an O(N^2) feed diversity re-ranker to handle 5,000 candidates fast... | Optimize | Onsite AI-enabled coding | Provided (CoderPad AI) | Hard |
| [Q7](#q7) | Debug training-serving skew in a sequential event feature builder without run... | Debug | Onsite AI-enabled coding | Provided (CoderPad AI) | Medium |
| [Q8](#q8) | Design an end-to-end multi-stage Reels and Feed recommendation system at scale... | Design | Onsite ML system design | Provided (CoderPad AI and Mermaid) | Hard |
| [Q9](#q9) | Design a unified GPU retrieval architecture replacing a microservice ANN mesh... | Design | Onsite ML system design | Provided (CoderPad AI and Mermaid) | Hard |
| [Q10](#q10) | Serve an O(1T)-parameter LLM-scale ranking model within a 100ms latency budget... | Design | Onsite ML system design | Provided (CoderPad AI and Mermaid) | Hard |
| [Q11](#q11) | Design a foundation RecSys pre-training and knowledge-transfer pipeline... | Design | Onsite ML system design | Provided (CoderPad AI and Mermaid) | Hard |
| [Q12](#q12) | Design offline-to-online RecSys evaluation and implement weighted NE checks... | Concept plus code | Onsite ML system design | Provided (CoderPad AI and Mermaid) | Medium |
| [Q13](#q13) | Diagnose a 6% cold-start CTR drop after a model push from serving traces... | Trace debug | Onsite ML system design | Provided (CoderPad AI and Mermaid) | Hard |
| [Q14](#q14) | Integrate LLM semantic features into ranking with responsible AI guardrails... | Design | Onsite ML system design | Provided (CoderPad AI and Mermaid) | Medium |
| [Q15](#q15) | Tell me about catching a subtle defect in AI-generated ML code before shipping... | Behavioral | Onsite behavioral | Not allowed | Medium |

### Classic coding rounds (no AI)

<a id="q1"></a>

#### Q1. (Phone screen or onsite classic coding, no AI) Given N retrieval shards where each shard returns (score, item_id) pairs sorted in descending score order, implement merge_top_k_candidates(shards, k) returning the top k unique items by score, breaking score ties by smaller item_id.

Round: Phone screen or onsite classic coding. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Heaps, K-way merge.
Related practice: [Kth Largest Element in an Array](https://leetcode.com/problems/kth-largest-element-in-an-array/) (Medium), [Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/) (Medium).

<details>
<summary>Show answer</summary>

Task: Merge N descending-sorted candidate lists from parallel retrieval shards into a single top-k list of unique items, breaking ties by smaller item_id, using a frontier heap over the shard heads.

Spec of existing code: `shards` is a list of N lists of `(float, int)` tuples sorted by descending score, and duplicate `item_id` values can appear across different shards with different scores (the highest score wins because we pop highest first). `k` can be 0 or larger than the total number of unique items. Some shards may be empty.

What they grade: Choosing the right data structure for partial selection, handling duplicate item_ids cleanly, dry-running edge cases without code execution, and stating exact time and space complexity.

Approach: Concatenating all M candidates into one list, deduplicating into a dict, and sorting takes O(M log M) time and O(M) extra memory. With 20 shards returning 2,000 items each (M = 40,000) and k = 200, that sorts 99.5% of candidates you discard. Scanning the heads of all N shards on each of k steps takes O(kN) time, which slows down when N reaches hundreds of shards. A max-heap (using Python's min-heap with negated scores) holding at most one frontier element per non-empty shard runs in O(N + (k + d) log N) time and O(N + k) space, where d is the number of duplicate pops skipped. That frontier heap is the strongest choice whenever k << M. Pushing `(-score, item_id, shard_idx, pos)` orders by descending score and ascending `item_id` tie-breaking in one tuple.

Code:
```python
import heapq

def merge_top_k_candidates(shards, k):
    heap = [
        (-items[0][0], items[0][1], shard_idx, 0)
        for shard_idx, items in enumerate(shards)
        if items
    ]
    heapq.heapify(heap)
    seen = set()
    result = []
    while heap and len(result) < k:
        neg_score, item_id, shard_idx, pos = heapq.heappop(heap)
        if item_id not in seen:
            seen.add(item_id)
            result.append((-neg_score, item_id))
        nxt = pos + 1
        if nxt < len(shards[shard_idx]):
            n_score, n_id = shards[shard_idx][nxt]
            heapq.heappush(heap, (-n_score, n_id, shard_idx, nxt))
    return result

shards = [
    [(0.95, 10), (0.80, 20), (0.70, 30)],
    [(0.95, 5), (0.90, 10), (0.60, 40)],
    [],
    [(0.85, 25), (0.80, 15)],
]
assert merge_top_k_candidates(shards, 4) == [(0.95, 5), (0.95, 10), (0.85, 25), (0.80, 15)]
assert merge_top_k_candidates([], 5) == []
assert merge_top_k_candidates(shards, 0) == []
print("Q1 ok")
```

Verify: Trace duplicate `item_id = 10` appearing at 0.95 in shard 0 and 0.90 in shard 1 (only 0.95 is emitted), empty shard 2, `k = 0`, `k` exceeding unique items, and ties `(0.95, 5)` vs `(0.95, 10)`.

Pitfalls:
- Advance and push the next element from the popped shard even when `item_id` is already in `seen`, so duplicates keep the shard moving.
- Negate only `score` in Python's min-heap tuple `(-score, item_id)` so higher scores pop first and smaller `item_id` values win ties.

Follow-ups: How would you handle a shard whose score scale differs from another shard (score calibration before merging) or streaming shards where `next()` is an RPC iterator?

Why this is likely: Meta's official technical screen and ML onsite prep pages confirm classic 45-minute no-AI algorithm rounds in CoderPad without execution, and heap/top-K problems appear frequently in Meta's crowd-reported six-month LeetCode list (high confidence for format; medium for topic).

</details>

<a id="q2"></a>

#### Q2. (Phone screen or onsite classic coding, no AI) Given a user's chronological list of integer engagement scores (positive for clicks/shares, negative for hides/skips) and a target integer K, implement count_target_windows(scores, target) returning how many contiguous subarrays sum to K.

Round: Phone screen or onsite classic coding. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Prefix sums, hash maps.
Related practice: [Subarray Sum Equals K](https://leetcode.com/problems/subarray-sum-equals-k/) (Medium), [Longest Substring Without Repeating Characters](https://leetcode.com/problems/longest-substring-without-repeating-characters/) (Medium).

<details>
<summary>Show answer</summary>

Task: Count all contiguous windows in an integer engagement log (containing positive, zero, and negative values) whose sum equals `target` in linear time.

Spec of existing code: `scores` is a list of integers up to length 200,000, where entries can be negative (e.g., `-2` for "hide post"), zero, or positive. `target` is any integer. Return an integer count of contiguous slices `scores[i:j]` (`0 <= i < j <= len(scores)`) summing to `target`.

What they grade: Recognizing why sliding window fails with negative numbers, deriving the prefix-sum hash-map invariant, initializing `{0: 1}` accurately, and walking through zero-sum edge cases by hand.

Approach: Brute-forcing every start and end pair takes O(N^2) time, which times out on N = 200,000 (2 x 10^10 inner steps). A two-pointer sliding window runs in O(N) time only when every score is non-negative; negative hide penalties break monotonicity because shrinking the left pointer can raise the window sum. Keeping a running prefix sum `running` and a frequency map `prefix_counts` of prior prefix sums counts every valid window ending at index `r` via `prefix_counts[running - target]`. This runs in O(N) time and O(N) space and handles positive, zero, and negative scores cleanly, making it the right algorithm for this spec.

Code:
```python
from collections import defaultdict

def count_target_windows(scores, target):
    prefix_counts = defaultdict(int)
    prefix_counts[0] = 1
    running = 0
    total = 0
    for s in scores:
        running += s
        total += prefix_counts[running - target]
        prefix_counts[running] += 1
    return total

assert count_target_windows([2, -1, 2, -2, 3], 3) == 3
assert count_target_windows([0, 0, 0], 0) == 6
assert count_target_windows([-1, -1, 1], 0) == 1
print("Q2 ok")
```

Verify: Dry-run `[2, -1, 2, -2, 3]` with `target = 3` (matches `[2, -1, 2]`, `[2, -2, 3]`, `[3]`), all-zeros `[0, 0, 0]` with `target = 0` (6 subarrays), empty list (0), and negative target.

Pitfalls:
- Look up `prefix_counts[running - target]` before incrementing `prefix_counts[running]` so `target == 0` counts only non-empty subarrays.
- Initialize `prefix_counts[0] = 1` before the loop so valid subarrays starting at index 0 are included.

Follow-ups: What if the interviewer asks for the maximum window length summing to K, or restricts windows to at most W events?

Why this is likely: Meta's classic coding rounds heavily test hash-map and array/prefix-sum patterns in 45-minute no-AI sessions, and Subarray Sum Equals K is one of the highest-frequency Meta problems in recent six-month crowd-reported lists (high confidence for format; medium for topic).

</details>

### AI-enabled coding rounds (CoderPad with built-in AI assistant)

<a id="q3"></a>

#### Q3. (Onsite AI-enabled coding, CoderPad AI provided) You inherit a four-file friend_recs repo (models.py, validator.py, recommender.py, eval.py). Phase 1: fix the failing graph validator that misses self-loops. Phase 2: implement recommend_friends(adj, user, k) ranking second-degree neighbors by mutual-friend count. Phase 3: add recall_at_k(recommended, ground_truth, k).

Round: Onsite AI-enabled coding. AI policy: Provided (CoderPad AI). Type: Build. Difficulty: Medium. Topic: Multi-file graph recommendation, verification.

<details>
<summary>Show answer</summary>

Task: Orient in an unfamiliar four-file Python recommendation repository, fix a validation bug, implement deterministic mutual-neighbor recommendations, and add an offline recall@K metric while directing and auditing CoderPad's AI assistant.

Artifact (existing repo layout and failing validator):
```text
friend_recs/
  models.py       # Adjacency dict: {user_id: set[int]}
  validator.py    # validate_graph(adj): checks dict type, misses self-loops
  recommender.py  # recommend_friends(adj, user, k) stub
  eval.py         # recall_at_k(recommended, ground_truth, k) stub
  test_all.py     # 6 unit tests (2 failing on validation, 4 skipped)
```

What they grade: Reading the codebase before prompting, scoping prompts to clear contracts, auditing AI diffs line by line, running tests after each phase, and catching subtle AI mistakes.

Approach: Start by running `test_all.py` and reading all four files before opening the assistant chat so the data contract is clear. Fix `validate_graph` manually in Phase 1; candidates report Meta's AI often misses subtle validation bugs, and solving Phase 1 directly demonstrates independent debugging. For Phase 2, full adjacency matrix multiplication (O(V^3) or sparse matmul) does far more work than a single-user query needs. A two-hop neighborhood traversal counting mutual friends with `Counter` runs in O(sum of degrees of user's friends + C log C) time, where C is the candidate count, and fits online serving cleanly. Prompt the CoderPad assistant: "Implement `recommend_friends(adj, user, k)` using two-hop `Counter` over `adj[user]`, excluding `user` and direct friends, sorting by `(-mutual_count, user_id)`, and returning at most `k` IDs." Inspect the diff line by line. Wrong AI output caught and fixed: the assistant returned `Counter.most_common(k)`, which breaks ties by arbitrary insertion order when tests expect ascending `user_id`; replace it with `sorted(mutual_counts.items(), key=lambda x: (-x[1], x[0]))[:k]`.

Code:
```python
from collections import Counter

def validate_graph(adj):
    if not isinstance(adj, dict):
        raise ValueError("Graph must be a dict")
    for u, nbrs in adj.items():
        if not isinstance(nbrs, (set, list)):
            raise ValueError(f"Invalid neighbors for {u}")
        if u in nbrs:
            raise ValueError(f"Self-loop detected for {u}")

def recommend_friends(adj, user, k):
    validate_graph(adj)
    if user not in adj or k <= 0:
        return []
    direct = set(adj[user])
    mutual_counts = Counter()
    for friend in direct:
        for cand in adj.get(friend, ()):
            if cand != user and cand not in direct:
                mutual_counts[cand] += 1
    ranked = sorted(mutual_counts.items(), key=lambda x: (-x[1], x[0]))
    return [uid for uid, _ in ranked[:k]]

def recall_at_k(recommended, ground_truth, k):
    if not ground_truth:
        return 0.0
    hits = len(set(recommended[:k]) & set(ground_truth))
    return hits / len(ground_truth)

g = {1: {2, 3}, 2: {1, 4, 5}, 3: {1, 4, 6}, 4: {2, 3}, 5: {2}, 6: {3}}
recs = recommend_friends(g, 1, 2)
assert recs == [4, 5]
assert abs(recall_at_k(recs, {4, 6}, 2) - 0.5) < 1e-9
try:
    validate_graph({1: {1}})
    assert False
except ValueError:
    pass
print("Q3 ok")
```

Verify: Run tests covering self-loops, unknown user ID, `k = 0`, tied mutual counts (confirming `5` beats `6`), duplicate entries in `recommended`, and empty `ground_truth` (returning `0.0` without ZeroDivisionError).

Pitfalls:
- Sort explicitly by `(-mutual_count, user_id)` so ties resolve deterministically across Python runs.
- Read second-degree neighbors via `adj.get(friend, ())` so directed edges pointing to missing top-level keys stay safe.

Follow-ups: How would you weight mutual friends by Adamic-Adar (`1 / log(deg(friend))`) or avoid scanning high-degree celebrity nodes?

Why this is likely: Candidate reports from Meta's AI-enabled ML interviews specifically describe multi-file friend-recommendation repos with progressive validation, recommendation, and evaluation phases inside CoderPad (high confidence for CoderPad AI round format; medium confidence for specific task).

</details>

<a id="q4"></a>

#### Q4. (Onsite AI-enabled coding, CoderPad AI provided) Three unit tests fail in this multi-file RecSys feature cache and candidate scorer repo (cache.py, scorer.py, test_scorer.py). Reproduce the failures, fix the root causes, and verify with added edge-case tests.

Round: Onsite AI-enabled coding. AI policy: Provided (CoderPad AI). Type: Debug. Difficulty: Medium. Topic: Caching, state bugs, debugging.
Related practice: [LRU Cache](https://leetcode.com/problems/lru-cache/) (Medium).

<details>
<summary>Show answer</summary>

Task: Diagnose and fix three failing tests in a feature-caching scorer repo by isolating each root cause first and using the built-in AI for regression tests.

Artifact (failing codebase excerpt):
```python
# cache.py (buggy): get() does not refresh recency
class FeatureCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self._store = OrderedDict()
    def get(self, key):
        return self._store.get(key)
    def put(self, key, value):
        self._store[key] = value
        if len(self._store) > self.capacity:
            self._store.popitem(last=False)

# scorer.py (buggy): integer floor division + mutable default list
def score_candidates(candidates, weights, cache, history=[]):
    total_w = sum(weights.values())
    scored = []
    for cid, feats in candidates:
        val = cache.get(cid)
        if val is None:
            val = sum(feats.get(k, 0) * w for k, w in weights.items()) // total_w
            cache.put(cid, val)
        scored.append((cid, val))
        history.append(cid)
    return sorted(scored, key=lambda x: -x[1]), history
```

What they grade: Hypothesis-driven debugging, reproducing failures before editing, identifying all three independent bugs, verifying diffs, and writing regression tests.

Approach: Run `test_scorer.py` first to map each failure to its root cause. First, `FeatureCache.get` omits `move_to_end(key)` and `put` leaves existing keys in place, turning the LRU cache into a FIFO queue. Second, `// total_w` truncates float weighted scores to integers and collapses ranking order. Third, `history=[]` shares state across calls and leaks prior request IDs into later responses. For the cache implementation, a custom doubly-linked list plus dict matches `OrderedDict` on O(1) get/put complexity but adds pointer-handling surface area; `OrderedDict` runs in C under CPython and keeps the fix small and readable. Apply the three targeted fixes yourself, then prompt the CoderPad AI to generate parametrized regression tests for LRU eviction order, float scoring precision, and isolated call histories. Wrong AI output caught and fixed: the AI's suggested `put()` checked `len(self._store) >= self.capacity` before updating an existing key, evicting an unrelated entry on overwrite at full capacity; keep the eviction check after insertion and strictly `> self.capacity`.

Code:
```python
from collections import OrderedDict

class FeatureCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self._store = OrderedDict()

    def get(self, key):
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, key, value):
        if key in self._store:
            self._store.move_to_end(key)
        self._store[key] = value
        if len(self._store) > self.capacity:
            self._store.popitem(last=False)

def score_candidates(candidates, weights, cache, history=None):
    history = [] if history is None else list(history)
    total_w = sum(weights.values())
    if total_w <= 0:
        raise ValueError("weights must sum to positive")
    scored = []
    for cid, feats in candidates:
        cached = cache.get(cid)
        if cached is None:
            raw = sum(feats.get(k, 0.0) * w for k, w in weights.items())
            cached = raw / float(total_w)
            cache.put(cid, cached)
        scored.append((cid, cached))
        history.append(cid)
    scored.sort(key=lambda x: (-x[1], x[0]))
    return scored, history

fc = FeatureCache(2)
fc.put("a", 1.0)
fc.put("b", 2.0)
assert fc.get("a") == 1.0
fc.put("c", 3.0)
assert fc.get("b") is None and fc.get("a") == 1.0
res, h1 = score_candidates([("i1", {"ctr": 1, "cvr": 0}), ("i2", {"ctr": 3, "cvr": 0})], {"ctr": 1, "cvr": 1}, FeatureCache(4))
assert res == [("i2", 1.5), ("i1", 0.5)]
_, h2 = score_candidates([("i3", {"ctr": 2, "cvr": 0})], {"ctr": 1, "cvr": 1}, FeatureCache(4))
assert h1 == ["i1", "i2"] and h2 == ["i3"]
print("Q4 ok")
```

Verify: Test capacity=2 overwrite-then-insert, float division `(1 + 0) / 2 == 0.5`, zero total weight raising `ValueError`, and two consecutive calls confirming `history` does not leak across calls.

Pitfalls:
- Call `move_to_end(key)` on both `get()` hits and existing-key overwrites inside `put()`.
- Include a hash of `weights` in the cache key whenever experiments can vary scoring weights (worth raising as a follow-up).

Follow-ups: How would you add TTL expiration for feature freshness and thread safety for concurrent ranking workers?

Why this is likely: Meta's AI-enabled coding round starts with a bug-fixing phase on an existing multi-file codebase containing non-algorithmic defects like type/division errors and subtle state bugs (high confidence for CoderPad AI round format; medium confidence for phase details).

</details>

<a id="q5"></a>

#### Q5. (Onsite AI-enabled coding, CoderPad AI provided) The AI assistant generated this embedding lookup and negative-sampling batcher for a RecSys trainer. Review it like a PR: identify every defect, decide whether to approve or request changes, and provide the fixed implementation with tests.

Round: Onsite AI-enabled coding. AI policy: Provided (CoderPad AI). Type: Review. Difficulty: Medium. Topic: Code review, negative sampling, embeddings.

<details>
<summary>Show answer</summary>

Task: Audit AI-generated training-pipeline code containing four planted defects, reject the PR with concrete reasons, and write a verified replacement.

Artifact (AI-generated PR under review):
```python
import random, torch

class NegativeSampler:
    def __init__(self, num_items, table):
        self.num_items = num_items
        self.table = table  # torch.nn.EmbeddingBag or list of vectors

    def lookup_mean(self, item_ids):
        # Defect 1: hallucinated PyTorch API method
        # Defect 2: off-by-one modulo (len - 1) leaves last row unreachable or crashes on size 1
        idx = [i % (len(self.table) - 1) for i in item_ids]
        return self.table.lookup_pooled(idx, mode="mean")

    def sample_negatives(self, positive_ids, num_neg):
        # Defect 3: target leakage (does not exclude positive_ids) + duplicates allowed
        # Defect 4: global random state (non-reproducible / unsafe across worker threads)
        return [random.randint(0, self.num_items) for _ in range(num_neg)]
```

What they grade: Spotting hallucinated library APIs, off-by-one indexing bugs, ML-specific data leakage, concurrency/reproducibility issues, and giving a clear approve/reject decision.

Approach: Verdict: Request changes. Four defects block merging. First, `EmbeddingBag.lookup_pooled` is a hallucinated PyTorch API; real `nn.EmbeddingBag` takes `(input, offsets)` in `forward()` and sets `mode="mean"` at init. Second, `i % (len(self.table) - 1)` is an off-by-one hash bug that leaves the last row unreachable and raises `ZeroDivisionError` on a 1-row table, while `random.randint(0, self.num_items)` is inclusive on the upper bound and produces out-of-bounds ID `num_items`. Third, `sample_negatives` keeps `positive_ids` in the pool (false negatives corrupting contrastive/BCE loss) and permits duplicates. Fourth, mutating module-level `random` breaks reproducibility across multi-threaded data loaders. Pre-filtering `[i for i in range(num_items) if i not in pos_set]` takes O(num_items) time per batch and breaks down on 100M-item catalogs. Rejection sampling with an instance-local `random.Random(seed)` takes O(num_neg) expected sampling time when `num_neg << num_items` (plus O(num_neg log num_neg) when returning sorted IDs) and O(|positive_ids| + num_neg) extra space, which scales cleanly to production RecSys catalogs. Prompt the AI to rewrite the class using local `random.Random(seed)` and exact modulo `len(self.table)`, then check the diff to confirm it guards against infinite loops when `num_items - len(pos_set) < num_neg`. Wrong AI output caught and fixed: the AI called `random.sample(range(self.num_items), num_neg)` and filtered out `positive_ids` afterward, returning fewer than `num_neg` items; replace it with a bounded rejection loop that validates capacity upfront.

Code:
```python
import random

class FixedNegativeSampler:
    def __init__(self, num_items, table, seed=42):
        self.num_items = num_items
        self.table = table
        self.rng = random.Random(seed)

    def lookup_mean(self, item_ids):
        if not item_ids:
            return [0.0] * len(self.table[0])
        dim = len(self.table[0])
        acc = [0.0] * dim
        for iid in item_ids:
            row = self.table[iid % len(self.table)]
            for j in range(dim):
                acc[j] += row[j]
        return [v / len(item_ids) for v in acc]

    def sample_negatives(self, positive_ids, num_neg):
        pos_set = set(positive_ids)
        if self.num_items - len(pos_set) < num_neg:
            raise ValueError("Not enough negative candidates")
        negs = set()
        while len(negs) < num_neg:
            cand = self.rng.randrange(self.num_items)
            if cand not in pos_set and cand not in negs:
                negs.add(cand)
        return sorted(negs)

tbl = [[1.0, 2.0], [3.0, 4.0], [5.0, 6.0]]
sampler = FixedNegativeSampler(10, tbl, seed=7)
assert sampler.lookup_mean([0, 2]) == [3.0, 4.0]
negs = sampler.sample_negatives([1, 3, 5], 4)
assert len(negs) == 4 and not (set(negs) & {1, 3, 5})
print("Q5 ok")
```

Verify: Test empty `item_ids`, 1-row embedding table, `sample_negatives` disjointness from `positive_ids`, exact count `num_neg`, bounds `0 <= x < num_items`, deterministic repeatability with the same seed, and `ValueError` when too few negatives exist.

Pitfalls:
- Call `randrange(self.num_items)` so sampled IDs stay strictly below `num_items` (unlike `random.randint(0, N)`, which includes `N`).
- Note popularity-weighted sampling and logQ correction for in-batch negatives when follow-ups move to production retrieval scale.

Follow-ups: How do you correct for sampling bias when switching from uniform negatives to in-batch negatives in a two-tower retrieval model?

Why this is likely: Meta's hiring process page emphasizes reviewing and verifying AI-generated code in CoderPad, and candidate reports highlight catching hallucinated APIs and subtle ML pipeline bugs as a core grading axis (high confidence).

</details>

<a id="q6"></a>

#### Q6. (Onsite AI-enabled coding, CoderPad AI provided) This multi-file feed re-ranker (reranker.py, diversity.py) enforces a minimum author gap and a per-topic cap by rescanning all remaining candidates on every slot (O(K*N)). Optimize it to handle 5,000 candidates within 5ms while preserving exact greedy output.

Round: Onsite AI-enabled coding. AI policy: Provided (CoderPad AI). Type: Optimize. Difficulty: Hard. Topic: Priority queues, re-ranking, optimization.

<details>
<summary>Show answer</summary>

Task: Replace a quadratic greedy diversity re-ranker with a heap-plus-cooldown scheduler that runs in O(N log N) worst-case time while preserving identical selection order.

Artifact (existing slow re-ranker):
```python
# reranker.py (slow O(K * N) baseline)
def rerank_slow(candidates, k, min_author_gap=2, max_per_topic=2):
    pool = sorted(candidates, key=lambda x: (-x[0], x[1]))
    used, feed, last_author_pos, topic_counts = set(), [], {}, {}
    while len(feed) < k:
        picked = None
        for idx, (score, iid, author, topic) in enumerate(pool):
            if idx in used:
                continue
            if topic_counts.get(topic, 0) >= max_per_topic:
                continue
            if author in last_author_pos and len(feed) - last_author_pos[author] <= min_author_gap:
                continue
            picked = idx
            break
        if picked is None:
            break
        used.add(picked)
        score, iid, author, topic = pool[picked]
        last_author_pos[author] = len(feed)
        topic_counts[topic] = topic_counts.get(topic, 0) + 1
        feed.append((iid, author, topic, score))
    return feed
```

What they grade: Profiling the bottleneck, choosing an optimal data structure, proving behavioral equivalence with the baseline, and testing edge cases with the AI assistant.

Approach: Keeping a single sorted list and skipping consumed items via linked-list deletion still scans past blocked authors and capped topics, staying O(K * N) when top items share one prolific author or capped topic (up to 2.5M comparisons for N = 5,000, K = 500). Grouping candidates by author into sorted per-author lists and maintaining two heaps solves the bottleneck cleanly. A `ready` max-heap tracks each eligible author's current best item, and a `cooldown` min-heap keys waiting authors by `(unlock_pos, entry)`. At each feed position `pos`, move every author with `unlock_pos <= pos` from `cooldown` into `ready`, pop the highest-scoring ready item, advance that author immediately if its topic hit `max_per_topic`, or emit the item and push that author's next item into `cooldown` at `pos + min_author_gap + 1`. Because each item enters and leaves a heap at most once, runtime drops to O(N log N) (under 2ms in Python for N = 5,000) with predictable tail latency. Prompt the CoderPad AI to build a randomized differential test harness comparing `rerank_slow` against `rerank_with_diversity` across 200 random feeds. Wrong AI output caught and fixed: the AI scheduled cooldown unlock at `pos + min_author_gap`, violating the strict `<= min_author_gap` rule by one slot; update the unlock position to `pos + min_author_gap + 1` and verify against the differential fuzz tests.

Code:
```python
import heapq
from collections import Counter, defaultdict

def rerank_with_diversity(candidates, k, min_author_gap=2, max_per_topic=2):
    by_author = defaultdict(list)
    for score, item_id, author, topic in candidates:
        by_author[author].append((-score, item_id, author, topic))
    ready = []
    for author, lst in by_author.items():
        lst.sort()
        first = lst[0]
        heapq.heappush(ready, (first[0], first[1], author, first[3], 0))
    cooldown = []
    topic_counts = Counter()
    feed = []
    pos = 0
    while (ready or cooldown) and len(feed) < k:
        while cooldown and cooldown[0][0] <= pos:
            _, entry = heapq.heappop(cooldown)
            heapq.heappush(ready, entry)
        if not ready:
            break
        neg_s, item_id, author, topic, idx = heapq.heappop(ready)
        nxt_idx = idx + 1
        if topic_counts[topic] >= max_per_topic:
            if nxt_idx < len(by_author[author]):
                ns, nid, na, nt = by_author[author][nxt_idx]
                heapq.heappush(ready, (ns, nid, na, nt, nxt_idx))
            continue
        feed.append((item_id, author, topic, -neg_s))
        topic_counts[topic] += 1
        if nxt_idx < len(by_author[author]):
            ns, nid, na, nt = by_author[author][nxt_idx]
            heapq.heappush(cooldown, (pos + min_author_gap + 1, (ns, nid, na, nt, nxt_idx)))
        pos += 1
    return feed

cands = [
    (0.99, "p1", "a1", "sports"),
    (0.95, "p2", "a1", "sports"),
    (0.90, "p3", "a2", "sports"),
    (0.88, "p4", "a3", "sports"),
    (0.85, "p5", "a4", "music"),
    (0.80, "p6", "a1", "music"),
]
out_q6 = rerank_with_diversity(cands, 4, min_author_gap=2, max_per_topic=2)
assert [x[0] for x in out_q6] == ["p1", "p3", "p5", "p6"]
print("Q6 ok")
```

Verify: Confirm `p2` and `p4` are skipped (author cooldown and sports cap of 2), `a1` unlocks at index 3 (`p6`), and randomized differential tests match `rerank_slow` across `min_author_gap = 0, 1, 2` and `max_per_topic = 1, 2`.

Pitfalls:
- Re-insert an author's next item directly into `ready` when the popped item was skipped only for a topic cap, keeping their other topics eligible.
- Exit the loop with `if not ready: break` once `ready` empties, since `pos` cannot advance to unlock remaining `cooldown` entries.

Follow-ups: How would you soften hard constraints into a penalized objective (e.g., Determinantal Point Processes or submodular diversity) when strict caps return fewer than k items?

Why this is likely: Phase 3 of Meta's 60-minute AI-enabled coding round typically asks candidates to extend or optimize a working multi-file system under tighter latency constraints (high confidence).

</details>

<a id="q7"></a>

#### Q7. (Onsite AI-enabled coding, CoderPad AI provided) Read these two snippets from an offline training builder and an online feature server for sequential user events. Without running them first, identify all causes of training-serving skew, then write a single shared feature builder with unit tests.

Round: Onsite AI-enabled coding. AI policy: Provided (CoderPad AI). Type: Debug. Difficulty: Medium. Topic: Training-serving skew, sequence features.

<details>
<summary>Show answer</summary>

Task: Trace two diverging sequential feature pipelines by hand to diagnose three training-serving skew bugs, then unify them into one point-in-time-correct function.

Artifact (diverging offline vs. online code):
```python
# offline_builder.py (training)
def offline_seq(events, req_ts, window_sec=3600, max_len=4):
    # Bug 1: <= req_ts leaks current request/label event; Bug 2: unsorted input
    valid = [iid for ts, iid in events if req_ts - window_sec <= ts <= req_ts]
    recent = valid[-max_len:]
    # Bug 3: left-padding here vs right-padding online
    return [0] * (max_len - len(recent)) + recent

# online_server.py (serving)
def online_seq(events, req_ts_local, window_sec=3600, max_len=4):
    # Bug 4: local timezone timestamp vs UTC event timestamps; excludes cutoff
    valid = sorted((ts, iid) for ts, iid in events if req_ts_local - window_sec < ts < req_ts_local)
    recent = [iid for _, iid in valid[-max_len:]]
    return recent + [0] * (max_len - len(recent))
```

What they grade: Hand-tracing subtle data/ML pipeline bugs before touching the keyboard, recognizing label leakage and padding mismatches, and enforcing a single shared library for train and serve.

Approach: Hand-tracing both functions surfaces four skew causes. First, inclusive `ts <= req_ts` in offline training leaks events logged at the exact impression timestamp (including click outcomes at `req_ts`), inflating offline NE while failing online. Second, offline skips sorting, so out-of-order Kafka or log partitions corrupt positional embeddings. Third, offline left-pads `[0, 0, 11, 22]` while online right-pads `[11, 22, 0, 0]`, shifting attention masks and positional indices at serve time. Fourth, online compares `req_ts_local` against UTC event timestamps and uses strict `<` on the lower bound. Maintaining separate offline SQL/Spark and online C++/Python implementations with parity tests lets drift creep back whenever a feature changes. Compiling a single shared pure function or feature-transform spec executed identically in batch and online serving removes structural drift at the source. Write the shared contract yourself, then ask the CoderPad AI to generate boundary tests for exact `cutoff`, exact `req_ts`, unsorted events, and truncation beyond `max_len`. Wrong AI output caught and fixed: the AI sliced `valid[:max_len]` and kept the oldest events in the window; change it to `valid[-max_len:]` and assert that the newest events survive.

Code:
```python
def build_sequence_features(events, request_ts_utc, window_sec=3600, max_len=4):
    cutoff = request_ts_utc - window_sec
    valid = [
        (ts, item_id)
        for ts, item_id in events
        if cutoff <= ts < request_ts_utc
    ]
    valid.sort(key=lambda x: x[0])
    recent = [item_id for _, item_id in valid[-max_len:]]
    pad_len = max_len - len(recent)
    return recent + [0] * pad_len

ev = [(1200, 22), (1000, 11), (1500, 33), (1600, 44)]
assert build_sequence_features(ev, 1500, window_sec=600, max_len=4) == [11, 22, 0, 0]
assert build_sequence_features([(900, 1), (1000, 2), (1100, 3), (1200, 4), (1300, 5)], 1400, 600, 3) == [3, 4, 5]
print("Q7 ok")
```

Verify: Test out-of-order events, boundary event at `ts == cutoff` (included), boundary event at `ts == request_ts_utc` (excluded), empty event list (all zeros), and sequence longer than `max_len` (keeps newest).

Pitfalls:
- Pass integer epoch UTC seconds into both batch and online feature builders so timezones never skew window bounds.
- Return a companion attention mask (`[1, 1, 0, 0]`) alongside the padded sequence whenever item ID `0` can be a valid ID.

Follow-ups: How do you detect training-serving skew automatically in production when feature logs are sampled at 1%?

Why this is likely: Meta Engineering's sequence-learning RecSys posts emphasize event-based feature sequences and strict point-in-time parity, and debugging unfamiliar code for subtle semantic bugs is central to Meta's AI-enabled coding round (medium confidence).

</details>

### ML system design for RecSys at scale

<a id="q8"></a>

#### Q8. (Onsite ML system design, CoderPad AI and Mermaid) Design an end-to-end multi-stage recommendation system for Reels and Feed serving 2 billion daily active users under a 150ms end-to-end latency budget.

Round: Onsite ML system design. AI policy: Provided (CoderPad AI and Mermaid). Type: Design. Difficulty: Hard. Topic: Multi-stage RecSys architecture.

<details>
<summary>Show answer</summary>

Task: Architect a production social-feed recommendation funnel from corpus ingestion through multi-stage retrieval, pre-ranking, multi-task ranking, and final re-ranking with explicit latency and capacity numbers.

What they grade: Translating product goals into multi-task ML objectives, designing a staged funnel that fits strict latency and compute budgets, handling feature freshness and cold start, and quantifying system bottlenecks.

Approach: Frame the business goal as maximizing long-term user satisfaction (watch time, shares, comments, meaningful interactions) while suppressing negative feedback (hides, reports, clickbait). Split serving into four stages: (1) Multi-source Retrieval narrows 100M+ eligible items to ~5,000 candidates in 25ms using a mix of two-tower ANN (user/item embeddings), social-graph recall, creator-follow recall, and trending/exploration pools; (2) Pre-ranking (lightweight distillation model or compressed DLRM) scores 5,000 down to 500 in 20ms; (3) Heavy Multi-Task Ranking (DLRM/Wukong with sequential user-history attention) predicts calibrated probabilities for click, watch-time completion, like, share, comment, and hide on 500 items in 60ms, combining them via a learned value function `V = sum(w_t * p_t) - w_hide * p_hide`; (4) Re-ranking applies business rules, author/topic diversity, ad-slot pacing, and integrity filters in 15ms, leaving 30ms for network/orchestration overhead.

Numbers: 2B DAU x 10 feed refreshes/day = 20B requests/day (~230k avg QPS, ~600k peak QPS). Scoring 500 candidates per request at peak means 300M candidate evaluations/second. At ~1M candidates/sec per GPU host for heavy ranking, that requires 300 GPU hosts globally at peak, or ~400-500 GPU hosts across regions with headroom for failover and regional traffic spikes. Feature store reads must stay under 10ms p99 via sharded in-memory KV stores plus real-time streaming updates (Kafka/Flink) for sub-minute user session features.

Alternatives:
- Single-stage end-to-end neural ranker over the full catalog: infeasible at 100M items x 600k QPS without massive hardware cost.
- Pure collaborative filtering without content/multimodal towers: fails on cold-start Reels uploaded seconds ago. Multi-source retrieval plus multimodal content embeddings wins by combining behavioral accuracy with instant cold-start coverage.

Risks:
- Optimizing only short-term CTR causes clickbait inflation; mitigate with watch-time, negative-feedback penalties, and long-term retention holdout experiments.
- Selection bias from logging only impressed items; mitigate with 2-5% randomized exploration traffic and inverse propensity weighting.

Follow-ups: How do you prevent viral feedback loops from starving new creators, and how do you tune the multi-task value-model weights `w_t`?

Why this is likely: Meta's ML onsite prep guide and Blind/1point3acres E5 ML reports identify Feed/Reels/Ads multi-stage recommendation system design as the signature leveling round for RecSys SWEs (high confidence).

</details>

<a id="q9"></a>

#### Q9. (Onsite ML system design, CoderPad AI and Mermaid) Traditional RecSys retrieval stitches together separate user-tower, ANN index, eligibility-filter, and pre-ranking microservices. Design a unified GPU "Index as Model" retrieval architecture that collapses these stages into one model forward pass, including sharding and index freshness.

Round: Onsite ML system design. AI policy: Provided (CoderPad AI and Mermaid). Type: Design. Difficulty: Hard. Topic: Unified GPU retrieval, TorchRec, Index as Model.

<details>
<summary>Show answer</summary>

Task: Replace a fragmented CPU/microservice retrieval mesh with a single GPU-native PyTorch model that encapsulates item indices, eligibility filtering, ANN search, and multi-task pre-ranking while maintaining real-time freshness.

What they grade: Diagnosing structural microservice bottlenecks (serialization, version skew), designing GPU-parallel retrieval modules, sharding large sparse tables across memory tiers, and solving live index updates without downtime.

Approach: In a classic microservice retrieval mesh, every hop (orchestrator -> user tower -> ANN service -> eligibility filter -> scorer) incurs network serialization overhead and version skew (when user-tower v2 queries an index built on v1 embeddings). Under an Index-as-Model design (as in Meta's SilverTorch), express the entire retrieval stack as `nn.Module` submodules inside one deployable PyTorch artifact: (1) User Tower computes the query representation; (2) GPU-resident ANN / inverted-index tensor module performs parallel candidate search; (3) Bitmask/tensor Eligibility Filter masks out ineligible items (language, region, integrity policy) directly on GPU; (4) Lightweight Multi-Task Reranker scores 10x-100x more survivors than a microservice boundary allowed and returns a composite top-K list. Use TorchRec to shard massive sparse embedding tables across GPU HBM (hot items), host DRAM (warm items), and remote CPU RAM (long tail), overlapping sparse embedding lookups with dense compute. Treat index freshness as streaming weight updates: an ingestion pipeline computes embeddings for newly created content and applies asynchronous lock-free tensor row updates (double-buffered or atomic slot swaps) to the live GPU index without restarting serving replicas.

Numbers: Target sub-100ms retrieval budget over an 80M-100M item corpus. Eliminating 3-4 cross-service RPC hops saves 15-30ms of p99 latency and removes serialization bandwidth, enabling the GPU forward pass to evaluate 10,000+ candidates through a learned pre-ranker instead of 1,000 while cutting total cost of ownership by an order of magnitude compared to CPU meshes.

Alternatives:
- Keeping separate Faiss-GPU microservices with gRPC batching: speeds up ANN search alone but preserves network hops, siloes ML (PyTorch) vs. infra (C++) release cycles, and leaves user-model/index version skew unsolved.
- Brute-force exact inner-product scan on GPU: exact recall, but memory bandwidth saturates above ~10M items at high QPS. Unified hierarchical ANN + fused GPU scoring wins on throughput, freshness, and joint end-to-end training.

Risks:
- Memory fragmentation and hot-shard skew when viral items concentrate lookups on one GPU; mitigate with frequency-aware TorchRec sharding and hot-item replication across shards.
- Corrupted streaming updates degrading live recall; mitigate with shadow-index validation and atomic rollback pointers.

Follow-ups: How do you jointly train the ANN clustering/routing layer with the downstream multi-task scoring head without non-differentiable top-K gradients collapsing?

Why this is likely: Meta Engineering published SilverTorch ("Index as Model") as its core production retrieval architecture across apps, directly testing PyTorch/TorchRec co-design skills listed in the job description (high confidence).

</details>

<a id="q10"></a>

#### Q10. (Onsite ML system design, CoderPad AI and Mermaid) Design a serving architecture for an O(1T)-parameter LLM-scale RecSys ranking model that must score 1,000 candidates per request within a 100ms latency budget.

Round: Onsite ML system design. AI policy: Provided (CoderPad AI and Mermaid). Type: Design. Difficulty: Hard. Topic: LLM-scale RecSys inference, quantization, MoE.

<details>
<summary>Show answer</summary>

Task: Architect a hardware-aware inference stack that serves trillion-parameter ranking models at sub-100ms latency and sustainable GPU cost without degrading conversion quality.

What they grade: Breaking linear per-candidate compute scaling, managing trillion-parameter sparse/dense memory footprints across multi-GPU hosts, applying precision reduction safely, and routing compute adaptively.

Approach: Naive ranking evaluates the full user-history transformer independently for each of the 1,000 `(user, item)` pairs, spending 99.9% of compute repeating identical user-side attention. Four hardware-aware changes (mirroring Meta's Adaptive Ranking Model and Andromeda Retrieval MoE) bring that cost inside budget. First, Request-Oriented Computation Sharing runs the heavy user-sequence encoder once per request to produce compact user context tokens and broadcasts them in-kernel across all 1,000 candidate items, turning linear per-candidate cost into sub-linear scaling. Second, Mixture-of-Experts (MoE) Routing replaces a monolithic dense overarch with an item-aware gating network that activates only the top-K user and interaction experts per candidate, cutting active FLOPs while keeping total parameter capacity high. Third, Multi-Card Parameter Sharding partitions O(1T) sparse embedding tables across NVLink-connected GPUs (HBM plus host DRAM) via model parallelism while replicating dense layers for data-parallel throughput. Fourth, Selective Post-Training Quantization (PTQ) uses per-layer sensitivity profiling to apply FP8 quantization to precision-tolerant dense GEMM layers while keeping sensitive embedding lookups, gating routers, and final logit heads in BF16/FP16. On top of those four layers, adaptive request routing sends high-value or ambiguous requests to the heaviest model tier and low-intent requests to a lighter distilled tier.

Numbers: Suppose a 1,000-candidate request requires 10 GFLOPs for shared user encoding plus 0.2 GFLOPs per candidate interaction = 210 GFLOPs total (versus 10,000 GFLOPs without sharing, a ~48x reduction). At 35% MFU on an FP8-capable GPU with ~1,000 TFLOP/s peak FP8 compute (~350 TFLOP/s effective), raw compute takes ~0.6ms per request, leaving ~40-60ms for HBM embedding gathers, all-to-all communication, and dynamic batching inside the 100ms p99 SLA.

Alternatives:
- Blanket INT8/FP8 quantization across all layers: maximizes throughput but degrades subtle calibration and cross-feature interactions, costing 1-2% conversion lift.
- Pure offline distillation into a small MLP: meets latency easily but caps expressiveness on long real-time user sequences. Selective FP8 + request-level sharing + MoE wins by keeping LLM-scale reasoning online within budget.

Risks:
- Dynamic batching tail latency spikes under uneven request sizes; mitigate with timeout-bounded micro-batching and padded bucket sizes.
- MoE expert load imbalance stranding GPU SMs; mitigate with auxiliary load-balancing loss during training and capacity factors at serving.

Follow-ups: How do you measure whether selective FP8 quantization introduced calibration drift on rare advertiser segments before full rollout?

Why this is likely: Meta Engineering's Adaptive Ranking Model and Andromeda posts detail these exact techniques (request-oriented sharing, selective FP8, O(1T) multi-card serving, Retrieval MoE) for production RecSys (high confidence).

</details>

<a id="q11"></a>

#### Q11. (Onsite ML system design, CoderPad AI and Mermaid) Design a foundation RecSys pre-training and knowledge-transfer pipeline (GEM-style) that trains on multi-thousand-event user sequences across thousands of GPUs and transfers quality gains to latency-constrained downstream ranking models.

Round: Onsite ML system design. AI policy: Provided (CoderPad AI and Mermaid). Type: Design. Difficulty: Hard. Topic: Foundation RecSys models, distributed training, distillation.

<details>
<summary>Show answer</summary>

Task: Architect a large-scale foundation model training and post-training knowledge-transfer system that unifies organic and ads interactions and lifts downstream serving models that cannot run the foundation model directly online.

What they grade: Scaling RecSys architectures across thousands of GPUs, modeling both dense feature interactions and long behavioral sequences, designing effective knowledge transfer beyond naive logit distillation, and quantifying training ROI.

Approach: Split the system into three layers. First, Unified Architecture: separate non-sequence features (user/item attributes, multimodal creative embeddings) modeled via stackable cross-interaction blocks (e.g., Wukong factorization + cross-layer attention) from long offline behavioral sequences (thousands of organic views, clicks, and conversions) modeled via hierarchical/pyramid attention that reduces O(N^2) self-attention cost to O(M*N) for M summary tokens. Second, Multi-Dimensional Distributed Training: combine model-parallel sharding for massive sparse embedding tables (TorchRec with HBM/DRAM caching), tensor/pipeline parallelism for deep dense blocks, and data parallelism across thousands of GPUs, using custom fused kernels and activation checkpointing to maximize Model FLOPS Utilization (MFU). Third, Post-Training Knowledge Transfer: naive soft-label logit distillation loses rich intermediate representations and suffers from capacity gaps when the teacher is 10x-50x larger than the online student. Instead, combine (a) multi-task soft-target distillation with temperature scaling, (b) intermediate representation alignment (projecting teacher sequence summaries into student hidden space via cosine/MSE loss), and (c) offline teacher-generated dense user/item embeddings served via a low-latency feature store to downstream models.

Numbers: Training on 10B daily events with sequence length 2,000 across 2,048 GPUs requires careful storage compression (delta-encoded event logs and shared item-ID dictionaries) to keep I/O bandwidth under ~200 GB/s cluster-wide. Raising MFU from 25% to 36% reduces training wall-clock time by ~30%, shortening a 10-day foundation training run to ~7 days for weekly refreshes and freeing ~30% of cluster GPU-hours.

Alternatives:
- Training separate specialized models per surface (Feed, Reels, Stories, Ads) from scratch: simpler infra, but fragments sparse conversion signals and duplicates GPU spend.
- Serving the foundation model directly on every request: violates the 100ms serving SLA and GPU budget. Pre-training one shared foundation model and transferring via distillation plus offline embeddings wins on cross-surface generalization and ROI.

Risks:
- Teacher-student objective mismatch (teacher trained on delayed 7-day conversions while student trains on 1-day clicks); mitigate with time-aligned distillation windows and multi-head calibration.
- Stale offline teacher embeddings hurting real-time session responsiveness; mitigate by combining slow-moving teacher embeddings with real-time lightweight online sequence encoders.

Follow-ups: How do you decide when to invest extra GPU budget in scaling the foundation teacher versus increasing the capacity of the online student?

Why this is likely: Meta Engineering's Generative Ads Model (GEM) post highlights this exact three-part blueprint (scalable sequence/interaction architecture, multi-thousand-GPU training stack, and post-training knowledge transfer) for Meta RecSys teams (high confidence).

</details>

### RecSys evaluation, trace debugging, and LLM integration

<a id="q12"></a>

#### Q12. (Onsite ML system design, CoderPad AI and Mermaid) Design an offline-to-online evaluation and calibration framework for a multi-task RecSys ranker with position bias and delayed conversion feedback, and implement a weighted Normalized Entropy and calibration checker in Python.

Round: Onsite ML system design. AI policy: Provided (CoderPad AI and Mermaid). Type: Concept plus code. Difficulty: Medium. Topic: RecSys evaluation, calibration, delayed feedback.

<details>
<summary>Show answer</summary>

Task: Specify an end-to-end evaluation protocol bridging offline metrics and online A/B tests under position bias and delayed labels, and implement weighted Normalized Entropy (NE) and calibration checks.

What they grade: Choosing metrics tied to business outcomes alongside ordering metrics, diagnosing why AUC alone fails for bidding/value models, correcting position and delay bias, and writing numerically stable evaluation code.

Approach: In RecSys ranking and ads bidding, ROC-AUC measures only pairwise ordering and misses probability calibration; an over-confident model that doubles every predicted probability preserves AUC while distorting auction bids and multi-task value combinations. Pair AUC/PR-AUC with Normalized Entropy (NE: model log-loss divided by the entropy of the empirical base rate `p_bar`, where `NE < 1.0` beats a constant predictor and stays invariant to background CTR shifts) and Calibration (`sum(w_i * p_i) / sum(w_i * y_i)`, target `1.00 +/- 0.02` globally and across key slices like new items, surfaces, and geos). For offline replay, unweighted historical logs are fast to compute but reward models that mimic the old ranker's top-slot position bias. Inverse Propensity Weighting (IPW) or doubly-robust evaluation using small randomized logging buckets plus a position-feature tower zeroed out at serve time removes that bias while capping variance through propensity clipping, making it much more reliable when comparing structurally different rankers. For delayed conversions (e.g., 7-day purchase attribution), use importance-weighted delayed-feedback loss or wait-window slicing so recent unattributed impressions are scored accurately. Online, run user-randomized A/B tests with guardrail metrics (hide rate, p99 latency, creator diversity, calibration error) and an AA sanity check before scaling traffic.

Code:
```python
import math

def normalized_entropy_and_calibration(labels, preds, weights=None):
    eps = 1e-12
    n = len(labels)
    if weights is None:
        weights = [1.0] * n
    w_sum = sum(weights)
    p_bar = sum(w * y for w, y in zip(weights, labels)) / w_sum
    p_bar = min(max(p_bar, eps), 1.0 - eps)
    base_loss = -(p_bar * math.log(p_bar) + (1.0 - p_bar) * math.log(1.0 - p_bar))
    model_loss = 0.0
    pred_sum = 0.0
    label_sum = 0.0
    for y, p, w in zip(labels, preds, weights):
        p_c = min(max(p, eps), 1.0 - eps)
        model_loss += -w * (y * math.log(p_c) + (1.0 - y) * math.log(1.0 - p_c))
        pred_sum += w * p_c
        label_sum += w * y
    ne = (model_loss / w_sum) / base_loss
    calibration = pred_sum / max(label_sum, eps)
    return ne, calibration

ne, cal = normalized_entropy_and_calibration([1, 0, 1, 0], [0.8, 0.2, 0.7, 0.3])
assert ne < 0.75 and abs(cal - 1.0) < 1e-9
ne_const, cal_const = normalized_entropy_and_calibration([1, 0, 1, 0], [0.5, 0.5, 0.5, 0.5])
assert abs(ne_const - 1.0) < 1e-9 and abs(cal_const - 1.0) < 1e-9
print("Q12 ok")
```

Verify: Confirm a constant predictor at `p_bar` yields `NE == 1.0`, extreme predictions `0.0` or `1.0` do not produce `math.log(0)` errors, and slice-level calibration catches segment over-prediction even when global calibration is `1.0`.

Pitfalls:
- Track slice-level calibration on cold-start and mature items separately so +20% and -20% errors cannot cancel out in the global mean.
- Use cluster or ego-network randomization in social-graph A/B tests whenever creator-side feedback loops matter.

Follow-ups: How do you decide when an offline NE gain of 0.15% is statistically reliable enough to justify an online experiment slot?

Why this is likely: Recent Meta ML candidate reports note deeper interviewer probing on offline-to-online evaluation, calibration, and business-metric alignment during ML system design (high confidence).

</details>

<a id="q13"></a>

#### Q13. (Onsite ML system design, CoderPad AI and Mermaid) After deploying a new retrieval + ranking model push, online CTR drops 6% on cold-start items (<24h old) while offline Normalized Entropy improved 0.4%. Inspect this serving trace and rollout log, find the root causes, and design a release gate to catch them before 100% rollout.

Round: Onsite ML system design. AI policy: Provided (CoderPad AI and Mermaid). Type: Trace debug. Difficulty: Hard. Topic: Serving trace debugging, version skew, cold start.

<details>
<summary>Show answer</summary>

Task: Read a production serving trace and feature-version log to isolate why a model that won offline regressed cold-start CTR online, then design an automated deployment gate.

Artifact (serving trace and rollout log):
```text
req_id=88412 surface=reels user_id=99102 latency_ms=78
[retrieval] user_tower_ver=v42 item_index_ver=v41 ann_top_k=2000 recall_cold_items=41 (baseline=310)
[features]  item_id=770019283 age_min=18 sparse_hash_bucket=1048575 table_size=1048576 collision_rate=0.41
[features]  content_llm_emb=MISSING fallback=ZERO_VEC (async_backfill_lag_min=95)
[ranker]    model_ver=v42 pred_ctr=0.011 (cold_slice_cal=0.62, mature_slice_cal=1.01)
[offline]   eval_snapshot=7d_backfilled content_llm_emb_missing_rate=0.002 overall_ne=-0.004
```

What they grade: Reading operational traces systematically, connecting multiple interacting root causes to the observed metric drop, distinguishing offline backfill leakage from live serving latency, and designing concrete pre-rollout gates.

Approach: The trace exposes three compounding root causes behind the 6% cold-start CTR drop: (1) Index-model version skew: retrieval pushed `user_tower_ver=v42` while querying `item_index_ver=v41`, misaligning the dot-product embedding space and slashing cold-item recall from 310 to 41 candidates; (2) Async feature lag / offline backfill leakage: the new `v42` ranker relies heavily on `content_llm_emb`, which was 99.8% populated in the 7-day offline backfilled evaluation snapshot (`missing_rate=0.002`) but lags 95 minutes in production, feeding `ZERO_VEC` for items aged 18 minutes and collapsing cold-slice calibration to `0.62`; (3) Sparse embedding hash collisions: `collision_rate=0.41` on a 1M-bucket table forces new item IDs to collide with mature item embeddings, adding noisy gradients that hurt unseen items once the content embedding is missing.

Numbers: Recovering cold-item recall from 41 to ~310 by coupling index and user-tower versions atomically plus moving `content_llm_emb` generation onto the synchronous publish path (p99 < 2s per upload, ~500 uploads/sec = ~10 GPU encoders) eliminates the 95-minute blind window. Expanding the sparse table or adding compositional/double hashing reduces collision rate from 0.41 to <0.05.

Alternatives:
- Rolling back only the ranker to `v41` while leaving `user_tower_ver=v42`: fixes the zero-vector feature reliance but leaves retrieval embedding-space skew active.
- Adding a hard-coded +20% score boost to cold-start items: masks calibration error without fixing missing retrieval recall or misaligned vectors. Atomic versioned index+tower deployment plus synchronous content-embedding ingestion wins by fixing the root causes.

Risks:
- Synchronous LLM embedding generation on upload could slow creator publishing if GPU capacity spikes; mitigate with a fast distilled encoder (<200ms) on the upload critical path and async upgrade to the larger model.
- Release gates blocking legitimate launches if thresholds are too tight; mitigate with slice-aware shadow traffic parity checks (compare feature missingness, calibration, and version alignment on 1% live traffic before ramping).

Follow-ups: How would you prevent offline training datasets from silently using backfilled features that are unavailable at impression time?

Why this is likely: Meta's SilverTorch and Adaptive Ranking posts specifically call out user-tower/index version inconsistency and sparse embedding hash collisions as major production RecSys failure modes (high confidence).

</details>

<a id="q14"></a>

#### Q14. (Onsite ML system design, CoderPad AI and Mermaid) Design how to integrate LLM-derived semantic content representations into a production RecSys ranker while keeping serving latency under 100ms and enforcing responsible AI guardrails (bias mitigation and integrity filtering).

Round: Onsite ML system design. AI policy: Provided (CoderPad AI and Mermaid). Type: Design. Difficulty: Medium. Topic: LLM-in-RecSys, responsible AI, integrity.

<details>
<summary>Show answer</summary>

Task: Add LLM semantic understanding to a high-QPS recommendation pipeline within sub-100ms serving budgets, paired with auditable bias-mitigation and integrity controls.

What they grade: Decoupling heavy LLM inference from the online critical path, designing effective representation compression for tabular/RecSys rankers, and operationalizing responsible AI checks with measurable metrics.

Approach: Running a 70B LLM inline during a 100ms ranking request over 500 candidates is impossible (even a single forward pass exceeds the budget). Instead, split the architecture into an asynchronous content-intelligence pipeline and a lightweight online fusion layer. On content creation/edit (write path, ~1,000x lower QPS than reads), pass text, captions, transcripts, and keyframes through a multimodal LLM encoder to extract (a) a compressed 128-to-256-dim semantic embedding (via Matryoshka/projection head) stored in the item feature store, (b) structured semantic IDs / hierarchical interest tokens for inverted-index retrieval and sparse cross-features, and (c) calibrated integrity risk scores (hate speech, misinformation, policy violations). On the online read path, the ranker fetches the precomputed semantic embedding in <2ms, fuses it with behavioral sequence embeddings via gated cross-attention, and applies hard eligibility masks in retrieval/re-ranking for high-confidence policy violations plus demotion multipliers for borderline content. For bias mitigation, audit subgroup exposure and calibration error across creator size, language, and demographic-adjacent topic slices; apply counterfactual/fairness-constrained re-ranking or exposure floors for underrepresented cold-start creators so LLM popularity priors do not amplify dominant groups.

Numbers: Suppose 1,000 new items/second are uploaded globally. Batching 32 items on an 8B distilled multimodal encoder takes ~150ms/batch (~210 items/sec per GPU), needing ~8 GPUs globally with 1.5x headroom, versus >50,000 GPUs if run inline at 300M candidate evaluations/second. Storing 256-dim FP16 embeddings for 100M active items consumes ~51 GB RAM, fitting comfortably across a small sharded memory tier.

Alternatives:
- Fine-tuning a full generative LLM to output ranked item IDs directly per user request: strong semantic reasoning, but latency (>500ms) and hallucinated/stale item IDs make it unsuitable as a standalone primary ranker at billions of QPS.
- Using only bag-of-words or legacy TF-IDF tags: cheap, but misses nuance, sarcasm, and cross-lingual semantics. Precomputed LLM semantic embeddings + structured interest tokens fused into a fast neural ranker wins on both quality and cost.

Risks:
- LLM representation drift when upgrading from model v1 to v2 breaks downstream ranker weights; mitigate with versioned embedding namespaces and dual-write backfill before switching ranker consumption.
- Integrity false positives suppressing benign minority-language content; mitigate with multilingual red-team eval sets and human-in-the-loop appeal queues feeding back into calibration.

Follow-ups: How do you test whether adding LLM semantic features genuinely improves cold-start engagement versus merely memorizing signals already captured by collaborative filtering?

Why this is likely: The job description explicitly highlights hands-on LLM integration in production RecSys, responsible/ethical AI practices (risk assessment, bias mitigation), and Meta Engineering's recent posts emphasize LLM-derived semantic features in retrieval and ranking (high confidence).

</details>

### Behavioral (Jedi)

<a id="q15"></a>

#### Q15. (Onsite behavioral, no AI) Tell me about a time you used an AI coding or modeling assistant on a production ML or RecSys project, caught a subtle defect or hallucination in its output before it shipped, and drove alignment with your team on how to verify AI-assisted changes.

Round: Onsite behavioral. AI policy: Not allowed. Type: Behavioral. Difficulty: Medium. Topic: Technical leadership, AI verification, cross-functional alignment.

<details>
<summary>Show answer</summary>

Task: Deliver a concise, senior-level (E5) STAR story showing independent ownership, concrete verification of AI output, measurable production impact, and team-wide engineering maturity.

What they grade: Meta's behavioral rubric checks five axes: resolving conflict, growing continuously, embracing ambiguity, driving results, and communicating effectively. For senior IC leveling, interviewers look for scope beyond individual coding: turning a single caught bug into a repeatable team guardrail.

Approach: Structure the story in under four minutes with clear numbers and honest reflection. Situation: While refactoring a feature-hydration service for a recommendation ranker under a tight launch deadline, you used an AI coding assistant to generate batch-bucketing and fallback logic across multiple files. Task: Ship the latency optimization while preserving training-serving parity and calibration. Action: After the unit tests passed, you audited the full diff and spotted two subtle bugs the assistant introduced: a silent fallback to `0.0` in place of a sentinel missing-value indicator when Redis timed out, and an off-by-one window boundary that diverged from the offline Spark job. You wrote a shadow-traffic parity script comparing old and new feature distributions on 1% live traffic, caught a 3.4% calibration shift on cold-start items before rollout, fixed the sentinel handling, and partnered with two skeptical peers (who worried extra checks would slow velocity) to add a lightweight 30-second feature-parity check to CI. Result: The refactor cut p99 hydration latency by 18ms with zero calibration regression, and the CI parity gate caught two subsequent schema mismatches over the next quarter.

Pitfalls:
- Present a balanced workflow: explain how you used the AI to move faster, verified its diff against production invariants, and turned the catch into a team guardrail.
- Walk through how you resolved peer pushback and aligned stakeholders, which carries major weight for E5 leveling over E4.

Follow-ups: What pushback did you get when proposing the CI verification gate, and what would you do differently if you hit the same time pressure again?

Why this is likely: Meta's behavioral ("Jedi") round is a decisive E4 vs. E5 leveling signal, and this job listing explicitly values integrating AI tools to optimize workflows while maintaining high reliability, code reviews, testing, and monitoring (high confidence).

</details>

## Prep checklist

- [ ] Confirm with your recruiter whether your loop has 1 classic + 1 AI-enabled coding round or 2 AI-enabled rounds, and whether ML system design uses CoderPad Mermaid + AI.
- [ ] Complete Meta's Career Profile practice session in CoderPad to get fluent with the three-panel layout, test runner, model switcher, and manual copy-paste workflow.
- [ ] Practice solving two medium DSA problems in 40 minutes without code execution, prioritizing heaps, hash maps, prefix sums, trees, and graphs.
- [ ] Rehearse the three-phase AI-enabled coding workflow: orient in a multi-file repo first, debug Phase 1 independently, scope prompts cleanly, audit every diff, and write edge-case tests.
- [ ] Drill end-to-end RecSys ML system design for Feed, Reels, and Ads with back-of-the-envelope QPS, memory, GPU host counts, and sub-100ms latency budgets.
- [ ] Review Meta's modern RecSys architecture concepts: unified GPU retrieval (Index as Model / TorchRec), Retrieval MoE, request-oriented computation sharing, selective FP8, and foundation model distillation.
- [ ] Practice writing and debugging offline-to-online RecSys evaluation code: weighted Normalized Entropy, slice calibration, IPW debiasing, and delayed-feedback handling.
- [ ] Review common production RecSys failure modes: training-serving skew, index-model version mismatch, embedding hash collisions, and async feature lag on cold-start items.
- [ ] Prepare 5 structured STAR stories covering conflict resolution, driving technical direction across teams, ambiguity, catching AI/code defects, and measurable ML business impact.

## Sources

- Meta Careers Hiring Process and AI-Native Interview FAQ (official careers page, high confidence): https://www.metacareers.com/hiring-process/
- Meta Careers Preparing for Your Full Loop ML Interview (official prep page, high confidence): https://www.metacareers.com/ML-prep-onsite/
- Meta Careers Preparing for Your Technical Screen (official prep page, high confidence): https://www.metacareers.com/swe-prep-techscreen/
- Meta Engineering: Meta Andromeda Next-Gen Ads Retrieval Through Model-System Co-Design (company engineering blog, high confidence): https://engineering.fb.com/2026/10/28/ml-applications/meta-andromeda-next-gen-ads-retrieval-gpu-co-design/
- Meta Engineering: SilverTorch Index as Model Retrieval Paradigm (company engineering blog, high confidence): https://engineering.fb.com/2026/05/26/ml-applications/silvertorch-index-as-model-new-retrieval-paradigm-recommendation-systems/
- Meta Engineering: Meta Adaptive Ranking Model for LLM-Scale Serving (company engineering blog, high confidence): https://engineering.fb.com/2026/03/31/ml-applications/meta-adaptive-ranking-model-bending-the-inference-scaling-curve-to-serve-llm-scale-models-for-ads/
- Meta Engineering: Meta's Generative Ads Model (GEM) (company engineering blog, high confidence): https://engineering.fb.com/2025/11/10/ml-applications/metas-generative-ads-model-gem-the-central-brain-accelerating-ads-recommendation-ai-innovation/
- Meta Engineering: Sequence Learning for Personalized Ads Recommendations (company engineering blog, high confidence): https://engineering.fb.com/2024/11/19/data-infrastructure/sequence-learning-personalized-ads-recommendations
- 1Point3Acres Meta E5 Machine Learning Engineer Onsite Experience (candidate report, medium confidence): https://www.1point3acres.com/interview/thread/1162755
- 1Point3Acres Meta ML AI Interview on Friend Recommendation Algorithm (candidate report, medium confidence): https://www.1point3acres.com/interview/thread/1166671
- Blind AI Coding Interviews at Meta AI (candidate report, medium confidence): https://www.teamblind.com/post/ai-coding-interviews-at-meta-ai-6z001dax
- Hello Interview Meta AI-Enabled Coding Guide (prep synthesis, medium confidence): https://www.hellointerview.com/blog/meta-ai-enabled-coding
- PracHub Meta AI-Enabled Coding Interview Bank (prep synthesis, medium confidence): https://prachub.com/resources/meta-ai-coding-interview
- liquidslr/leetcode-company-wise-problems Meta 6-month list (crowd-reported LeetCode company tags, 6-month bucket, low confidence): https://github.com/liquidslr/leetcode-company-wise-problems/blob/main/Meta/3.%20Six%20Months.csv
