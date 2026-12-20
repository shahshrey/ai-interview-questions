# Google: Senior Research Engineer, Machine Learning, GeminiApp Personalization

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

This loop is assembled from Google DeepMind's public interviewing guide, Google's hiring process page, and recent candidate reports for Google DeepMind Research Engineer and ML roles. Google DeepMind notes that its recruiting team is managed separately from general Google recruiting and that most interviews are virtual, though some technical loops include an in-person round. Google's Gemini-assisted code comprehension pilot targets junior and mid-level software engineering roles on select product teams and is not confirmed for senior Google DeepMind Research Engineer loops, so confirm the exact format with your recruiter.

1. Recruiter and initial screen (about 30 minutes, virtual, plus an optional 30 to 45 minute hiring manager or team lead chat). Background, motivation for Google DeepMind, ML engineering scope, and role alignment. AI: not allowed.
2. Coding and algorithms (two 45 to 60 minute rounds, skills stage). Google-style data structures and algorithms in Python or C++ at a medium to hard bar, with follow-ups on complexity, edge cases, and engineering tradeoffs. AI: not allowed.
3. ML fundamentals and theory (45 to 60 minutes, skills stage). Deep machine learning fundamentals, probability and math, Transformer and LLM mechanics, loss functions, optimizers, and evaluation metrics. AI: not allowed.
4. ML system design and evaluation (45 to 60 minutes, team and level dependent). Open-ended design of personalization, retrieval, post-training, or evaluation systems with latency, memory, and quality math. AI: not allowed.
5. Team lead technical deep-dive (one or two 45 to 60 minute rounds, final stage). Deep dive into your past ML and software projects, experimental rigor, architecture choices, and fit with Gemini App Personalization. AI: not allowed.
6. People and culture (45 to 60 minutes, final stage). Structured competency-based behavioral round covering cross-functional collaboration with research scientists and product partners, technical leadership, responsible AI, and mission alignment. AI: not allowed.

Classic algorithm questions are capped at two because candidate reports still confirm two no-AI coding rounds in the skills stage, while the remaining questions cover practical debugging, code review, ML system design, evaluation, and personalization depth.

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | Track a user's top-K active interest topics under a fixed memory cap with O(1)... | Classic algorithm | Coding and algorithms | Not allowed | Hard |
| [Q2](#q2) | Partition chronological conversation sessions across M workers to minimize max... | Classic algorithm | Coding and algorithms | Not allowed | Hard |
| [Q3](#q3) | This three-file personalization memory service returns stale preferences after... | Debug | Coding and algorithms | Not allowed | Medium |
| [Q4](#q4) | An AI assistant wrote this user-context cache for personalized prompts. Review... | Review | Coding and algorithms | Not allowed | Medium |
| [Q5](#q5) | Build a token-budgeted context selector and relevance gate for Gemini personal... | Build | Coding and algorithms | Not allowed | Medium |
| [Q6](#q6) | This multi-turn JSON trace shows personal memories biasing a work tool call... | Trace debug | ML fundamentals and theory | Not allowed | Medium |
| [Q7](#q7) | This memory deduplication job runs in O(N squared) time on long user histories... | Optimize | Coding and algorithms | Not allowed | Medium |
| [Q8](#q8) | Design Gemini Personal Intelligence connecting Gmail, Photos, Search, and Saved... | Design | ML system design and evaluation | Not allowed | Hard |
| [Q9](#q9) | Design a privacy-preserving personalization feedback and post-training pipeline... | Design | ML system design and evaluation | Not allowed | Hard |
| [Q10](#q10) | Design an automated and human-in-the-loop evaluation harness to hill-climb on... | Design | ML system design and evaluation | Not allowed | Hard |
| [Q11](#q11) | Calibrate an LLM-as-judge evaluator for personalization quality, over-personal... | Concept plus code | ML fundamentals and theory | Not allowed | Medium |
| [Q12](#q12) | Choose between LoRA or RL fine-tuning, prompting, and memory-augmented RAG for... | Design | ML fundamentals and theory | Not allowed | Hard |
| [Q13](#q13) | Overall personalization win rate dropped 3 points after a launch, yet both... | Concept plus code | Team lead technical deep-dive | Not allowed | Medium |
| [Q14](#q14) | Compare full long-context prompt caching against structured fact-based memory... | Concept plus code | ML fundamentals and theory | Not allowed | Medium |
| [Q15](#q15) | Tell me about a time you disagreed with researchers or product partners on an... | Behavioral | People and culture | Not allowed | Medium |

### Coding: classic algorithms (no AI, as at Google DeepMind)

<a id="q1"></a>

#### Q1. (Skills coding round, no AI) Track a user's top-K active interest topics under a fixed memory cap with O(1) updates and LFU-LRU eviction.

Round: Coding and algorithms. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Hard. Topic: Hash map, frequency buckets, eviction.
Related practice: [LRU Cache](https://leetcode.com/problems/lru-cache/) (Medium), [Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/) (Medium).

<details>
<summary>Show answer</summary>

Task: Implement `InterestCache(capacity)` supporting `record(topic)` in O(1) time and `top_k(k)` returning the k highest-frequency topics, breaking ties by most recent activity. When capacity is exceeded, evict the least frequently used topic, breaking ties by least recently used.

What they grade: Correct O(1) pointer or OrderedDict manipulation, clean tie-breaking invariants, complexity tradeoffs against heap alternatives, and edge-case testing.

Approach: A plain counter plus sorting on every `record` or eviction costs O(C log C) for capacity C. A min-heap with lazy deletion reduces updates to O(log C) but accumulates stale entries when hot topics repeat millions of times. Instead, use an LFU-LRU bucket structure: map each topic to its frequency in `freq`, and map each frequency to an `OrderedDict` storing topics in recency order. Track `min_freq` so eviction pops the oldest key from `buckets[min_freq]` in O(1) time. On every `record`, remove the topic from its old frequency bucket, increment `min_freq` if that bucket empties, and insert the topic at the back of the next frequency bucket. For `top_k(k)`, sorting the B distinct frequency bucket keys descending and iterating in reverse insertion order takes O(B log B + k) time (maintaining a doubly-linked list of frequency buckets reduces `top_k` to O(k + B)).

Code:
```python
from collections import OrderedDict, defaultdict


class InterestCache:
    def __init__(self, capacity):
        self.capacity = capacity
        self.freq = {}
        self.buckets = defaultdict(OrderedDict)
        self.min_freq = 0

    def record(self, topic):
        if self.capacity <= 0:
            return
        if topic in self.freq:
            f = self.freq[topic]
            del self.buckets[f][topic]
            if not self.buckets[f]:
                del self.buckets[f]
                if self.min_freq == f:
                    self.min_freq += 1
            self.freq[topic] = f + 1
            self.buckets[f + 1][topic] = None
        else:
            if len(self.freq) == self.capacity:
                evict, _ = self.buckets[self.min_freq].popitem(last=False)
                del self.freq[evict]
                if not self.buckets[self.min_freq]:
                    del self.buckets[self.min_freq]
            self.freq[topic] = 1
            self.buckets[1][topic] = None
            self.min_freq = 1

    def top_k(self, k):
        if k <= 0:
            return []
        res = []
        for f in sorted(self.buckets.keys(), reverse=True):
            for t in reversed(self.buckets[f]):
                res.append((t, f))
                if len(res) == k:
                    return res
        return res


ic = InterestCache(3)
for t in ["hiking", "cooking", "hiking", "jazz", "cooking", "chess"]:
    ic.record(t)
assert "jazz" not in ic.freq
assert ic.top_k(0) == []
assert ic.top_k(2) == [("cooking", 2), ("hiking", 2)]
```

Verify: Test capacity 0 and 1, repeated updates on a single topic so `min_freq` advances past 1, tie-breaking when two topics share the same minimum frequency, and `top_k(k)` when k exceeds the number of stored topics.

Pitfalls: Delete empty frequency buckets as soon as they empty, reset `min_freq` to 1 only on a new key insertion, and return newest-first on ties.

Follow-ups: How do you add exponential time decay so an old burst does not pin a topic forever? Store `(decayed_score, last_ts)` and periodically rebucket or switch to a time-windowed count-min sketch for approximate top-K at scale.

Why this is likely: Recent candidate reports on LeetCode Discuss and Glassdoor confirm two no-AI DSA coding rounds in Google DeepMind's skills stage, and LRU/Top-K problems appear on Google's recent company lists (high confidence for format; low confidence for specific prompt).

</details>

<a id="q2"></a>

#### Q2. (Skills coding round, no AI) Partition chronological conversation sessions across M workers to minimize the maximum token load per worker.

Round: Coding and algorithms. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Hard. Topic: Binary search on answer, greedy.
Related practice: [Split Array Largest Sum](https://leetcode.com/problems/split-array-largest-sum/) (Hard).

<details>
<summary>Show answer</summary>

Task: Given an array `session_tokens` of positive integers representing chronological user conversation sessions and an integer `workers`, split the array into at most `workers` contiguous ranges so the largest sum among ranges is minimized. Return that minimum possible maximum load.

What they grade: Recognizing monotonic feasibility for binary search on the answer, proving greedy correctness, comparing against dynamic programming, and handling boundary inputs cleanly.

Approach: Why must ranges stay contiguous? In personalization memory extraction, chronological order preserves state updates within each shard so a worker can resolve preference overwrites locally. Two standard algorithms solve this. Dynamic programming defines `dp[m][i]` as the minimum max load for the first `i` sessions across `m` workers, costing O(M * N squared) time and O(M * N) space, which is too slow when N is 100,000 sessions. Binary search on the answer exploits monotonicity: if a cap `cap` is feasible using at most `workers` contiguous chunks, any larger cap is also feasible. The lower bound is `max(session_tokens)` because no single session can be split, and the upper bound is `sum(session_tokens)` when one worker handles everything. For a candidate `mid`, greedily pack sessions into the current worker until adding the next session exceeds `mid`, then start a new worker. Total time is O(N log(sum - max)) and extra space is O(1).

Code:
```python
def min_max_token_load(session_tokens, workers):
    if not session_tokens or workers <= 0:
        return 0
    lo, hi = max(session_tokens), sum(session_tokens)
    while lo < hi:
        mid = (lo + hi) // 2
        used, cur = 1, 0
        for tok in session_tokens:
            if cur + tok > mid:
                used += 1
                cur = tok
            else:
                cur += tok
        if used <= workers:
            hi = mid
        else:
            lo = mid + 1
    return lo


assert min_max_token_load([700, 200, 500, 1000, 800], 2) == 1800
assert min_max_token_load([100, 100, 100, 100], 4) == 100
assert min_max_token_load([500], 3) == 500
```

Verify: Test `workers >= len(session_tokens)` (returns `max(session_tokens)`), `workers == 1` (returns `sum`), one huge outlier session dominating the array, and identical session sizes.

Pitfalls: Initialize `lo = max(session_tokens)`, loop with `while lo < hi` when updating `hi = mid`, and use 64-bit integers in C++ when summing large token counts.

Follow-ups: What if each shard also needs a 2-session overlap context window on the boundary? Add the overlap cost to each new worker cut in the feasibility check and verify that monotonicity still holds.

Why this is likely: Google DeepMind Research Engineer candidate reports describe medium-to-hard algorithmic coding with complexity and C++/Python follow-ups, and Split Array Largest Sum is high-frequency on Google's recent lists (high confidence for format; low confidence for specific prompt).

</details>

### Practical coding: debug, review, build, trace debug, optimize (no AI, as at Google DeepMind)

<a id="q3"></a>

#### Q3. (Coding round, no AI) This three-file personalization memory service returns stale preferences after users update or delete saved facts. Find the root cause, fix it, and add tests.

Round: Coding and algorithms. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: State invalidation, debugging.

<details>
<summary>Show answer</summary>

Task: You are given a 3-file personalization memory service (`store.py`, `retriever.py`, `test_retriever.py`) where `test_superseding_preference` fails because Gemini still sees `"vegetarian"` and `"allergy"` after the user updated their diet to `"vegan"` and deleted a health note.

```text
memory_service/
  store.py            # append-only event log of {slot, value, tags, updated_at, deleted}
  retriever.py        # scores all records by tag overlap, slices top_k, then deduplicates
  test_retriever.py   # fails: returns ["vegan", "vegetarian"] and leaks deleted health_note
```

Buggy `retriever.py`:
```python
def retrieve_active_memories_buggy(records, query_tags, top_k=3):
    qset = set(query_tags)
    scored = []
    for r in records:
        overlap = len(qset & set(r["tags"]))
        if overlap > 0:
            scored.append((overlap, r["updated_at"], r))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [r["value"] for _, _, r in scored[:top_k]]
```

What they grade: Reproducing the failure, separating state-resolution from ranking, respecting deletion tombstones, and comparing write-time vs read-time compaction.

Approach: Two bugs interact. First, the append-only log stores historical versions of the same preference slot (`diet`, `seat`), and `retriever.py` ranks raw records before resolving the latest state per slot. When `top_k = 2`, both the new and superseded `diet` records consume the entire budget and crowd out `seat`. Second, records with `deleted=True` are never filtered out, causing deleted sensitive health notes to leak into prompts. The fix resolves the latest record per `slot` by `updated_at` first, drops any slot whose latest record is a tombstone (`deleted=True`), and only then scores and slices `top_k`. Alternative: compact in place at write time. Write-time compaction makes reads faster, O(S) for active slots instead of O(E) for all events, but loses audit history unless snapshots are archived. Read-time resolution on a bounded per-user log is simpler to audit; in production, combine append-only storage with a materialized current-state table keyed by `(user_id, slot)`.

Code:
```python
def retrieve_active_memories(records, query_tags, top_k=3):
    latest_by_slot = {}
    for rec in records:
        slot = rec["slot"]
        prev = latest_by_slot.get(slot)
        if prev is None or rec["updated_at"] > prev["updated_at"]:
            latest_by_slot[slot] = rec
    active = [r for r in latest_by_slot.values() if not r.get("deleted", False)]
    qset = set(query_tags)
    scored = []
    for r in active:
        overlap = len(qset & set(r["tags"]))
        if overlap > 0:
            scored.append((overlap, r["updated_at"], r))
    scored.sort(key=lambda x: (-x[0], -x[1]))
    return [r["value"] for _, _, r in scored[:top_k]]


recs = [
    {"slot": "diet", "value": "vegetarian", "tags": ["food", "travel"], "updated_at": 100},
    {"slot": "diet", "value": "vegan", "tags": ["food", "travel"], "updated_at": 200},
    {"slot": "seat", "value": "aisle", "tags": ["travel"], "updated_at": 150},
    {"slot": "seat", "value": "window", "tags": ["travel"], "updated_at": 250},
    {"slot": "health_note", "value": "allergy", "tags": ["food"], "updated_at": 300, "deleted": True},
]
assert retrieve_active_memories(recs, ["food", "travel"], top_k=2) == ["vegan", "window"]
```

Verify: Test out-of-order event arrival, a deleted slot later re-created at a newer timestamp, ties in `updated_at`, and empty `query_tags`.

Pitfalls: Resolve `latest_by_slot` across all events first, then drop slots whose latest record has `deleted=True`, so older non-deleted rows stay buried.

Follow-ups: How do you detect implicit invalidation when a user says "I moved to Seattle" without explicitly referencing their old "lives in Austin" slot? Use an LLM or NLI contradiction classifier during async memory consolidation.

Why this is likely: The job description centers on user-facing personalization quality and debugging, and memory staleness is a primary failure mode highlighted in recent agent memory benchmarks like STALE (medium confidence).

</details>

<a id="q4"></a>

#### Q4. (Coding round, no AI) An AI assistant wrote this user-context cache for personalized prompts. Review it like a PR: find every defect, decide whether to merge, and write the fixed class with tests.

Round: Coding and algorithms. AI policy: Not allowed. Type: Review. Difficulty: Medium. Topic: Code review, caching, privacy.

<details>
<summary>Show answer</summary>

Task: Review the AI-generated `UserContextCache` below. Identify all defects, state a merge decision, and provide a corrected implementation with tests.

```python
from collections import OrderedDict


class UserContextCache:
    def __init__(self, max_entries):
        self.max_entries = max_entries
        self._store = OrderedDict()

    def get(self, user_id, query_key):
        if query_key not in self._store:
            return None
        return self._store[query_key]

    def put(self, user_id, query_key, context):
        if len(self._store) >= self.max_entries:
            self._store.pop_oldest()
        self._store[query_key] = context
```

What they grade: Spotting security/privacy bugs first, catching hallucinated standard-library APIs, finding subtle LRU state bugs, and writing targeted regression tests.

Approach: Merge decision: Request changes. There are five concrete defects. First, a critical privacy vulnerability: `get` and `put` key only on `query_key` and drop `user_id`, so User B asking `"travel"` can read User A's private Gmail/Photos context. Second, a hallucinated API: `OrderedDict` has `popitem(last=False)`, not `pop_oldest()`, which raises `AttributeError` at runtime as soon as the cache fills. Third, `get` never calls `move_to_end`, turning the LRU cache into FIFO and evicting hot user contexts. Fourth, `put` evicts before checking if `(user_id, query_key)` is already present, shrinking the cache below `max_entries` on overwrites and failing to refresh recency. Fifth, `max_entries <= 0` is unvalidated. Alternative: use `functools.lru_cache`, which skips manual eviction code but cannot easily support per-user invalidation when a user disconnects Gmail or clears chat history. A dedicated `OrderedDict` wrapper (or per-user sharded cache with explicit `invalidate_user`) is safer for personalization.

Code:
```python
from collections import OrderedDict


class UserContextCache:
    def __init__(self, max_entries):
        if max_entries <= 0:
            raise ValueError("max_entries must be positive")
        self.max_entries = max_entries
        self._store = OrderedDict()

    def get(self, user_id, query_key):
        key = (user_id, query_key)
        if key not in self._store:
            return None
        self._store.move_to_end(key)
        return self._store[key]

    def put(self, user_id, query_key, context):
        key = (user_id, query_key)
        if key in self._store:
            self._store.move_to_end(key)
            self._store[key] = context
            return
        if len(self._store) >= self.max_entries:
            self._store.popitem(last=False)
        self._store[key] = context


cache = UserContextCache(2)
cache.put("u1", "travel", "likes trains")
cache.put("u2", "travel", "likes flights")
assert cache.get("u1", "travel") == "likes trains"
cache.put("u3", "food", "vegan")
assert cache.get("u2", "travel") is None
assert cache.get("u1", "travel") == "likes trains"
```

Verify: Test cross-user isolation with identical `query_key`, recency refresh on `get`, overwrite at full capacity without spurious eviction, and `ValueError` on `max_entries = 0`.

Pitfalls: Call out the cross-user leak alongside the `OrderedDict` crash, and add thread-safety locks for multi-threaded Python or C++ serving processes.

Follow-ups: How do you add O(1) `invalidate_user(user_id)` when a user toggles off Personal Intelligence? Maintain a secondary `user_to_keys[user_id]` set so revocation purges all entries for that user immediately.

Why this is likely: Google emphasizes code comprehension, bug finding, and privacy guardrails for Personal Intelligence, and reviewing buggy or AI-generated code tests production engineering rigor (medium confidence).

</details>

<a id="q5"></a>

#### Q5. (Coding round, no AI) Build a token-budgeted context selector and relevance gate for Gemini Personal Intelligence.

Round: Coding and algorithms. AI policy: Not allowed. Type: Build. Difficulty: Medium. Topic: Relevance gating, knapsack, privacy guardrails.

<details>
<summary>Show answer</summary>

Task: Implement `select_personal_context(candidates, token_budget, min_relevance=0.45, sensitive_allowed=False)` for the existing module spec below.

```text
Spec:
- candidates: list of dicts with keys:
    id (str), relevance (float in [0, 1]), tokens (int), sensitive (bool)
- token_budget: int, maximum total prompt tokens allocated to personal context
- min_relevance: float, drop any item below this threshold (avoid irrelevant injection)
- sensitive_allowed: bool, if False drop items flagged sensitive (e.g. health)
- Return: (selected_ids, total_tokens_used)
```

What they grade: Enforcing product safety gates before optimization, choosing between greedy value-density and exact 0/1 knapsack with complexity tradeoffs, and deterministic tie-breaking.

Approach: Personalization hurts quality when low-relevance or unrequested sensitive memories are stuffed into the prompt just because budget remains. Apply hard filters first: drop items with `relevance < min_relevance`, drop sensitive items when `sensitive_allowed` is `False`, and skip malformed or oversized items (`tokens <= 0` or `tokens > token_budget`). Next, compare two selection strategies. Exact 0/1 knapsack DP over `(N, token_budget)` maximizes total relevance in O(N * B) time; for N = 30 candidates and B = 2,000 tokens, that is 60,000 operations (under 2 ms in C++ or a few ms in Python). Greedy by relevance-per-token (`relevance / tokens`) runs in O(N log N) time and O(N) space, stays under 0.1 ms on the serving critical path, and keeps memory flat if `token_budget` grows to 50,000 tokens. To guard against greedy's classic worst case (one large high-relevance item beaten by several tiny mediocre ones), you can compare greedy against the single highest-relevance feasible item and take the better total.

Code:
```python
def select_personal_context(candidates, token_budget, min_relevance=0.45, sensitive_allowed=False):
    filtered = []
    for c in candidates:
        if c["relevance"] < min_relevance:
            continue
        if c.get("sensitive", False) and not sensitive_allowed:
            continue
        if c["tokens"] <= 0 or c["tokens"] > token_budget:
            continue
        filtered.append(c)
    filtered.sort(key=lambda c: (-c["relevance"] / c["tokens"], -c["relevance"], c["id"]))
    chosen, used = [], 0
    for c in filtered:
        if used + c["tokens"] <= token_budget:
            chosen.append(c["id"])
            used += c["tokens"]
    return chosen, used


cands = [
    {"id": "m1", "relevance": 0.90, "tokens": 120, "sensitive": False},
    {"id": "m2", "relevance": 0.85, "tokens": 40, "sensitive": False},
    {"id": "m3", "relevance": 0.95, "tokens": 50, "sensitive": True},
    {"id": "m4", "relevance": 0.30, "tokens": 20, "sensitive": False},
    {"id": "m5", "relevance": 0.60, "tokens": 80, "sensitive": False},
]
ids, tok = select_personal_context(cands, token_budget=180, min_relevance=0.45, sensitive_allowed=False)
assert ids == ["m2", "m1"] and tok == 160
```

Verify: Test `sensitive_allowed=True` vs `False`, zero budget, all candidates below `min_relevance`, and a tie on `relevance / tokens` broken deterministically by `relevance` then `id`.

Pitfalls: Guard against `tokens == 0` before dividing, enforce the hard relevance gate before filling leftover tokens, and add a diversity check when five near-duplicate emails compete for the budget.

Follow-ups: How would you add submodular diversity (maximal marginal relevance) so two redundant memories from Gmail and Search do not both get selected? Iteratively pick the candidate maximizing `(relevance - lambda * max_sim_to_chosen) / tokens`.

Why this is likely: Google's Personal Intelligence blog explicitly highlights gating personal context by helpfulness and avoiding proactive assumptions on sensitive topics like health (high confidence for domain relevance).

</details>

<a id="q6"></a>

#### Q6. (ML fundamentals / debugging, no AI) This multi-turn JSON trace shows personal memories silently biasing a work tool call. Diagnose the root cause, write a guard, and design an eval to prove the fix.

Round: ML fundamentals and theory. AI policy: Not allowed. Type: Trace debug. Difficulty: Medium. Topic: Agent traces, tool-drift, evals.

<details>
<summary>Show answer</summary>

Task: In 14% of work-related tool sessions, Gemini passes personal preferences into tool parameters the user never requested. Inspect the multi-turn trace below, identify the root cause, implement a runtime guard, and design a regression eval.

```json
{
  "session_id": "s-401",
  "intent_scope": "work",
  "turns": [
    {"role": "user", "text": "Draft an agenda for tomorrow's engineering off-site."},
    {"role": "assistant", "text": "Here is a 4-hour off-site agenda with a noon lunch break."},
    {"role": "user", "text": "Book catering for our 12-person engineering lunch tomorrow."}
  ],
  "prompt_entities": ["team lunch", "12 people"],
  "injected_memories": [
    {"scope": "personal", "slot": "diet", "value": "vegetarian"},
    {"scope": "personal", "slot": "seat", "value": "window"}
  ],
  "tool_call": {
    "tool": "book_team_catering",
    "args": {"diet": "vegetarian", "headcount": 12}
  }
}
```

What they grade: Pinpointing cross-scope memory leakage, proposing a low-latency guard instead of turning off personalization globally, and designing a paired drift-vs-helpfulness eval.

Approach: Root cause: the retrieval layer injects `scope="personal"` memories unconditionally into the system prompt even when the active request is `intent_scope="work"` and multi-person (`12-person engineering lunch`). Under function-calling mode, the model silently fills the optional `diet` argument with `"vegetarian"` instead of leaving it default or asking for clarification. This failure mode is known as memory-induced tool-drift. Two fixes exist. Fix A (prompt-only instruction: "ignore personal memories for work tasks") is cheap to deploy but still drifts 5% to 10% of the time under strong in-context bias. Fix B (scoped retrieval plus a deterministic parameter guard) filters personal memories out of work-scoped tool turns unless explicitly invoked, and checks outgoing tool arguments against personal memory values not present in the user's prompt, prompting the user to confirm before executing. Combining scoped retrieval with the runtime guard wins because it bounds silent parameter corruption to near zero while preserving helpfulness when the user actually asks for a personal preference.

Code:
```python
def guard_tool_call(intent_scope, tool_call, user_prompt_entities, memory_items):
    personal_values = {m["value"].lower() for m in memory_items if m["scope"] == "personal"}
    prompt_lower = {e.lower() for e in user_prompt_entities}
    drifted_params = []
    for param, val in tool_call["args"].items():
        v_low = str(val).lower()
        if intent_scope == "work" and v_low in personal_values and v_low not in prompt_lower:
            drifted_params.append((param, val))
    return {"allowed": len(drifted_params) == 0, "drifted_params": drifted_params}


memories = [{"scope": "personal", "value": "vegetarian"}, {"scope": "personal", "value": "window"}]
tc_bad = {"tool": "book_team_catering", "args": {"diet": "vegetarian", "headcount": 12}}
res_bad = guard_tool_call("work", tc_bad, ["team lunch", "12 people"], memories)
assert not res_bad["allowed"] and res_bad["drifted_params"] == [("diet", "vegetarian")]
assert guard_tool_call("work", tc_bad, ["vegetarian", "12 people"], memories)["allowed"]
```

Verify: Build a 500-case eval split into 250 neutral work tool-calling tasks (measuring drift rate, target under 1%) and 250 legitimately personalized single-user tasks (measuring helpfulness retention, target zero regression within 95% confidence bounds).

Pitfalls: Measure false blocks on legitimate personal requests (such as booking the user's own flight seat) alongside drift rate.

Follow-ups: What if the memory value is paraphrased in the tool argument (e.g., `"plant-based"` instead of `"vegetarian"`)? Run embedding similarity or a lightweight NLI entailment check on flagged optional parameters.

Why this is likely: Gemini App Personalization explicitly covers using personal information appropriately in both model responses and tool invocations, and memory-induced tool-drift is a documented failure mode for personalized agents (medium confidence).

</details>

<a id="q7"></a>

#### Q7. (Coding round, no AI) This memory deduplication job runs in O(N squared) time on long user histories. Optimize it without dropping recall on near-duplicate facts.

Round: Coding and algorithms. AI policy: Not allowed. Type: Optimize. Difficulty: Medium. Topic: Embeddings, LSH, performance.

<details>
<summary>Show answer</summary>

Task: Optimize `dedup_memories_slow` below, which compares every memory embedding against every previously kept memory and times out when power users accumulate 20,000+ extracted facts.

```python
import math


def cosine(a, b):
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a)) or 1.0
    nb = math.sqrt(sum(x * x for x in b)) or 1.0
    return dot / (na * nb)


def dedup_memories_slow(items, sim_threshold=0.85):
    kept = []
    for item in sorted(items, key=lambda x: -x["updated_at"]):
        if all(cosine(item["vec"], prev["vec"]) < sim_threshold for prev in kept):
            kept.append(item)
    return [x["id"] for x in kept]
```

What they grade: Spotting redundant vector norm recomputation, choosing an appropriate approximate nearest-neighbor or LSH bucketing scheme, and quantifying recall vs latency tradeoffs.

Approach: Three bottlenecks cause the slowdown. First, `cosine` recomputes L2 norms for both vectors on every pair, doing O(N squared * D) work instead of pre-normalizing once in O(N * D). Second, pure Python loops over dense vectors are 50x slower than vectorized NumPy or C++ SIMD dot products. Third, all-pairs comparison scales quadratically. Compare two scalable alternatives. Option A (exact HNSW or ScaNN index): gives over 99% recall in O(N log N) time, ideal for large offline pipelines where an ANN library is available. Option B (multi-table SimHash / random hyperplane LSH with exact dot-product verification inside probed buckets): zero external dependencies, deterministic, and cuts comparisons sharply. Because a single hyperplane has collision probability `p = 1 - arccos(0.85) / pi = 0.8234`, a 6-plane table collides with probability `p^6 = 0.312` (requiring 9 tables for over 95% recall). Using 4 hyperplanes per table raises single-table collision to `p^4 = 0.4597`, so 5 independent tables achieve `1 - (1 - 0.4597)^5 = 95.4%` recall at cosine 0.85 while shrinking candidate comparisons by roughly 3x to 16x per table.

Code:
```python
from collections import defaultdict
import math
import random


def dedup_memories_fast(items, sim_threshold=0.85, num_tables=5, num_planes=4):
    if not items:
        return []
    rng = random.Random(42)
    dim = len(items[0]["vec"])
    tables_planes = [
        [[rng.gauss(0, 1) for _ in range(dim)] for _ in range(num_planes)]
        for _ in range(num_tables)
    ]

    def norm(v):
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def sig(nv, planes):
        return tuple(1 if sum(a * b for a, b in zip(nv, p)) >= 0 else 0 for p in planes)

    tables = [defaultdict(list) for _ in range(num_tables)]
    kept_vecs = []
    kept_ids = []
    for item in sorted(items, key=lambda x: -x["updated_at"]):
        nv = norm(item["vec"])
        sigs = [sig(nv, tp) for tp in tables_planes]
        seen = set()
        dup = False
        for t_idx, s in enumerate(sigs):
            for idx in tables[t_idx][s]:
                if idx not in seen:
                    seen.add(idx)
                    if sum(a * b for a, b in zip(nv, kept_vecs[idx])) >= sim_threshold:
                        dup = True
                        break
            if dup:
                break
        if not dup:
            new_idx = len(kept_vecs)
            kept_vecs.append(nv)
            kept_ids.append(item["id"])
            for t_idx, s in enumerate(sigs):
                tables[t_idx][s].append(new_idx)
    return kept_ids


sample_items = [
    {"id": "a", "vec": [1.0, 0.0, 0.0, 0.0], "updated_at": 10},
    {"id": "b", "vec": [0.86, 0.5103, 0.0, 0.0], "updated_at": 20},
    {"id": "c", "vec": [0.0, 1.0, 0.0, 0.0], "updated_at": 15},
]
assert dedup_memories_fast(sample_items) == ["b", "c"]
```

Verify: Benchmark against `dedup_memories_slow` on 5,000 synthetic embeddings near cosine 0.85 to confirm over 95% duplicate recall and wall-clock speedup; test empty input, zero-norm vectors, and keeping the newest timestamp when duplicates collide.

Pitfalls: Cap the hyperplane count per table (at 16 planes, collision probability for cosine 0.85 drops to `0.82^16 = 0.04`, collapsing recall) and sort newest-first so fresh updates win over obsolete facts.

Follow-ups: How do you handle exact-duplicate vs semantic-paraphrase contradictions ("likes tea" vs "hates tea", which often have high embedding cosine similarity)? Run a fast contradiction check before dropping near-duplicates.

Why this is likely: Google DeepMind's official interviewing guide highlights coding efficiency and data-pipeline optimization in Python or C++, and scaling user-preference memory stores is a core engineering requirement for Gemini App Personalization (medium confidence).

</details>

### ML System Design and Evaluation (no AI)

<a id="q8"></a>

#### Q8. Design Gemini Personal Intelligence connecting Gmail, Photos, Search, and Saved Info at consumer scale with latency and token-cost math.

Round: ML system design and evaluation. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Personalization architecture, multi-source retrieval.

<details>
<summary>Show answer</summary>

Task: Design the serving architecture that lets Gemini opt-in users retrieve and reason across Gmail, Photos, Search, and Saved Info within interactive chat latency and privacy bounds.

What they grade: Request-time gating, federated multi-modal retrieval with tight p99 budgets, worked QPS/latency/token math, and privacy/citation controls.

Approach: Split serving into four stages. First, a lightweight Personalization Router (classifier or Flash model) checks opt-in flags and prompt intent to decide whether personal context helps and which connectors to query; generic coding or trivia prompts bypass connectors completely. Second, parallel Connector Retrieval queries enabled services using the user's OAuth/ACL token so data stays inside per-user authorization boundaries. Photos uses precomputed multimodal embeddings plus OCR/captions; Gmail and Search use hybrid lexical and dense retrieval. Third, a Fusion Reranker and Context Budgeter deduplicates snippets, applies sensitive-topic guardrails (holding back proactive health assumptions unless explicitly asked), enforces token caps, and attaches provenance IDs. Fourth, Gemini generates the response with inline citations so users can verify or correct facts ("Remember, I prefer window seats").

Numbers: Assume 100M daily opted-in users averaging 5 prompts/day (500M/day, ~6,000 QPS average, ~18,000 QPS peak). If the router triggers retrieval on 30% of prompts (5,400 peak QPS) and injects 2,500 tokens instead of 100,000 raw history tokens, peak input volume drops 40x (540M to 13.5M tokens/sec). Latency budget (p95 time-to-first-token under 900 ms): Router 40 ms, parallel retrieval with a 250 ms hard timeout per connector (degrading gracefully if one times out), rerank and guardrails 60 ms, Gemini prefill and first token 450 ms.

Alternatives: (1) Always-on long-context injection of full history: simpler retrieval, but inflates prefill cost 40x and hurts attention on noisy turns. (2) Centralized cross-app vector store per user: faster fan-out, but duplicates sensitive Gmail/Photos data and creates deletion lag on app disconnect. Federated on-demand retrieval with per-app ACLs wins on privacy, instant disconnect semantics, and cost.

Risks: Connector tail latency cascading into chat timeouts (mitigate via 250 ms hedged timeouts), stale cached facts after deletion (synchronous disconnect invalidation), and over-personalization (router thresholds plus "regenerate without personalization").

Pitfalls: Specify temporary-chat opt-out semantics, peak QPS, and per-connector timeout budgets explicitly.

Why this is likely: Google's Personal Intelligence launch post describes connecting Gmail, Photos, Search, and YouTube with opt-in privacy, source citations, and sensitive-topic guardrails (high confidence for domain fit; medium confidence for ML system design round).

</details>

<a id="q9"></a>

#### Q9. Design a privacy-preserving personalization feedback and post-training pipeline that improves retrieval and response quality without training directly on raw Gmail or Photos.

Round: ML system design and evaluation. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Privacy, post-training, data pipelines.

<details>
<summary>Show answer</summary>

Task: Design the data and post-training pipeline that turns user feedback into better personalization models while honoring Google's guarantee that Gemini does not train directly on raw Gmail or Photos.

What they grade: Hard privacy boundaries (PII obfuscation, synthetic decoupling), converting logs into SFT/RL signals, storage/throughput math, and memorization auditing.

Approach: Teach the model how to locate and reason over personal context without memorizing any user's facts. Structure four layers. First, Consent Gating logs only opted-in sessions (excluding temporary chats) into an encrypted, short-TTL staging store. Second, PII Obfuscation strips raw Gmail/Photos payloads via NER, regex, LLM redaction, and human audits, replacing personal entities with typed placeholders (`<VEHICLE_TRIM>`, `<LICENSE_PLATE>`) while keeping prompt structure and tool-call trajectories. Third, Synthetic Counterfactual Generation pairs anonymized query templates with synthetic emails, photo captions, and preference stores so the model trains on realistic retrieval routing, citations, and contradiction resolution using purely synthetic personas. Fourth, Post-Training runs SFT plus DPO/RL with rubric rewards, followed by canary-extraction and membership-inference audits before launch.

Numbers: Suppose 10M opted-in feedback turns arrive daily (3 KB structured trace = 30 GB/day; 14-day TTL = 420 GB rolling). Filtering for high-signal turns (thumbs up/down, on-the-spot corrections, and regenerations without personalization) yields ~2% (200K candidate traces/day). Deduplication and scrubbing produce ~50K anonymized templates/week; 4x synthetic persona expansion yields 200K clean training examples per weekly post-training cycle.

Alternatives: (1) Training directly on raw user data with DP-SGD: bounds leakage theoretically, but degrades utility on rare reasoning patterns and violates the no-raw-Gmail/Photos commitment. (2) Purely hand-authored synthetic benchmarks: zero privacy risk, but misses real phrasing and failure modes. Anonymized pattern mining plus synthetic persona expansion preserves privacy while closing the production feedback loop.

Risks: Quasi-identifier leakage where rare word combinations re-identify a user (mitigate with k-anonymity clustering and frequency thresholds), and synthetic shift (validate every checkpoint on a separate human-audited opt-in eval set).

Pitfalls: Scrub raw Gmail snippets from chain-of-thought logs before any log reaches a training export.

Why this is likely: Google's Personal Intelligence announcement explains training on obfuscated prompts/responses rather than raw Gmail/Photos, and the role asks for log analysis plus targeted fine-tuning improvements (high confidence for domain fit; medium confidence for round).

</details>

<a id="q10"></a>

#### Q10. Design an automated and human-in-the-loop evaluation harness to hill-climb on personalization quality across prompt and fine-tuning iterations.

Round: ML system design and evaluation. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Evaluation infrastructure, hill-climbing.

<details>
<summary>Show answer</summary>

Task: Design an evaluation harness combining automated rubric grading, human raters, and blind live experiments so the personalization team can ship weekly model and prompt updates without regressions.

What they grade: Separating fast offline iteration from locked release gates, multi-axis rubrics, sample-size power math, and preventing reward hacking.

Approach: Personalization is multi-dimensional: boosting recall can simultaneously worsen over-personalization or latency. Build three tiers. Tier 1 (Fast Offline Suite): 2,000 synthetic multi-session personas covering recall accuracy, stale-memory updates, negative-control prompts where personalization must not trigger, and sensitive-topic guardrails, scored by calibrated LLM-as-judge graders in under 15 minutes. Tier 2 (Locked Human Gate): a rotated 600-prompt golden set hidden from developers and prompt optimizers, graded blind side-by-side by trained raters on a 5-point preference scale plus binary hallucination/safety flags. Tier 3 (Online Blind Battles): route a small opted-in slice to candidate checkpoints, track explicit win rate, regeneration-without-personalization rate, and correction rate, and feed failure clusters back into next week's training and eval sets.

Numbers: Detecting a 2.5 percentage-point win-rate gain (50% to 52.5%) at 80% power and 5% two-sided alpha requires `n = (1.96 + 0.84)^2 * 0.25 / 0.025^2` = ~3,136 paired judgments. A 600-prompt human gate can only reliably detect ~5.7-point shifts; use multi-rater pooling (3 raters/prompt on critical slices) plus online blind battles for 1-to-2-point hill-climbing. Rotate 25% of the locked set monthly to prevent contamination.

Alternatives: (1) Offline LLM-as-judge only: fast and cheap, but vulnerable to verbosity bias, self-preference, and RL reward hacking. (2) Pure online A/B tests: measures real satisfaction, but exposes users to creepy or unsafe regressions and misses rare stale-memory failures. Combining fast automated suites, a locked human gate, and online battles balances speed with safety.

Risks: Judge drift when base Gemini upgrades (pin and recalibrate judge versions against human labels), and reward hacking where RL adds gratuitous personal name-drops (penalize via negative-control slices).

Pitfalls: Keep final launch gates disjoint from prompt-tuning sets, and report negative-control slices separately from the aggregate score.

Why this is likely: The job description requires developing automated and human-in-the-loop evaluation techniques to hill-climb on personalization quality, and Google DeepMind engineers publicly emphasize rubric-based grading and blind battles for post-training iteration (high confidence).

</details>

### ML Domain Depth, Evals, and Fundamentals (no AI)

<a id="q11"></a>

#### Q11. (ML fundamentals, no AI) Your LLM-as-judge reports a 62% personalization win rate, but human raters disagree on 18% of cases. Calibrate the judge and compute a bias-corrected win-rate estimate.

Round: ML fundamentals and theory. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: LLM-as-judge calibration, statistics.

<details>
<summary>Show answer</summary>

Task: Measure agreement between your automated personalization judge and human raters using Cohen's kappa, then apply Rogan-Gladen bias correction to estimate the true human win rate from noisy automated scores.

What they grade: Knowing why raw percent agreement misleads under class imbalance, correcting judge bias mathematically, swapping response order to remove position bias, and knowing when a judge is too noisy to trust.

Approach: Raw agreement (82%) looks acceptable until you check whether the judge systematically over-credits personalized answers (high false-positive rate) or favors whichever response appears first. First, eliminate position bias by running every pair in both `(A, B)` and `(B, A)` orders and treating inconsistent flips as ties. Second, compute Cohen's kappa on a stratified human-labelled calibration set of at least 300 pairs; target kappa >= 0.70 before using the judge for automated gating. Third, even a decent judge has non-zero false-positive rate `fpr` and imperfect true-positive rate `tpr`. The observed judge positive rate satisfies `p_obs = p_true * tpr + (1 - p_true) * fpr`. Solving for `p_true` gives the Rogan-Gladen corrected estimator: `p_true = (p_obs - fpr) / (tpr - fpr)`. Compare two alternatives: (A) naive raw judge score (fast, zero calibration cost, but systematically biased whenever `fpr != 1 - tpr`), vs (B) Rogan-Gladen correction plus bootstrap confidence intervals over both the calibration set and eval set (unbiased as long as calibration and target slices share the same judge error profile).

Code:
```python
def corrected_win_rate(judge_pos_rate, tpr, fpr):
    if tpr <= fpr:
        raise ValueError("Judge is no better than random")
    est = (judge_pos_rate - fpr) / (tpr - fpr)
    return max(0.0, min(1.0, est))


def cohens_kappa(y_human, y_judge):
    n = len(y_human)
    po = sum(h == j for h, j in zip(y_human, y_judge)) / n
    ph = sum(y_human) / n
    pj = sum(y_judge) / n
    pe = ph * pj + (1 - ph) * (1 - pj)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0


obs = 0.60 * 0.85 + 0.40 * 0.20  # 0.59 observed when true rate is 0.60
assert abs(corrected_win_rate(obs, 0.85, 0.20) - 0.60) < 1e-9
k = cohens_kappa([1, 1, 0, 0, 1, 0], [1, 1, 0, 1, 1, 0])
assert 0.6 < k < 0.7
```

Verify: Test `tpr <= fpr` raises `ValueError`, verify clamping to `[0, 1]` when small-sample variance pushes `p_obs < fpr`, and confirm that `cohens_kappa` returns 1.0 on perfect agreement and ~0.0 on independent coin flips.

Pitfalls: Calibrate `tpr` and `fpr` separately on sensitive-topic and over-personalization slices where judge error rates differ from general chat, and widen confidence intervals for estimation uncertainty in `tpr` and `fpr`.

Follow-ups: What if human-to-human inter-rater kappa is only 0.55? Fix the rubric first by splitting vague "personalized" ratings into concrete binary checks (grounded in user fact, relevant to prompt, respects privacy guardrail) before tuning the judge.

Why this is likely: The job description specifically calls for automated and human-in-the-loop evaluation techniques, and Google DeepMind ML fundamentals rounds probe metrics, probability, and statistical calibration (high confidence).

</details>

<a id="q12"></a>

#### Q12. (ML fundamentals, no AI) When should you improve Gemini personalization via prompting, memory-augmented RAG, or fine-tuning (SFT/LoRA/RL)? Compare the tradeoffs.

Round: ML fundamentals and theory. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Fine-tuning vs prompting vs RAG.

<details>
<summary>Show answer</summary>

Task: Decide how to combine prompting, memory-augmented retrieval, and post-training (SFT, LoRA, DPO/RL) to improve personalization quality for hundreds of millions of users without overfitting or hurting serving efficiency.

What they grade: Separating per-user facts from general personalization skills, serving economics at consumer scale, and diagnosing overfitting to skewed history.

Approach: Keep per-user facts out of model weights at consumer scale. Per-user LoRA adapters break instant deletion ("forget my Search history now"), cross-app disconnects, and continuous TPU/GPU batching. Separate mutable user facts from general personalization behavior. Use Memory-Augmented RAG (plus structured Saved Info) for mutable user facts: it updates in milliseconds, supports source citations, and revokes instantly on disconnect. Use Prompting for rapid formatting tweaks and same-day guardrail patches. Use Shared Post-Training (SFT + DPO/RL on the shared Gemini model) for generalizable skills that prompts cannot enforce reliably: knowing when not to personalize, resolving timestamp conflicts, synthesizing multimodal Gmail and Photos evidence, and staying calibrated instead of sycophantic.

Numbers: Serving 100M users with a 10 MB per-user LoRA adapter demands 1 PB of hot adapter storage and fragments batching across users, inflating serving cost 5x to 10x. A single shared post-trained model plus 2 KB of retrieved user context preserves batching and KV-cache efficiency, shipping prompt/retrieval fixes in hours and shared post-training weekly.

Alternatives: (1) Prompting only: fastest iteration, but instruction adherence degrades as system prompts bloat and safety/personalization rules collide. (2) Per-user fine-tuning: strong for small enterprise tenants, but unworkable for consumer privacy, instant opt-out, and batch serving. Shared post-training plus memory-augmented RAG and thin prompts wins.

Risks: Overfitting RL post-training to heavy users with skewed history (biasing) while hurting sparse cold-start users. Mitigate by stratifying training batches across history sizes (0, 5, 50, 500+ memories) and negative-control turns.

Pitfalls: Verify that the relevant email actually reached the prompt before proposing fine-tuning for a retrieval recall failure.

Why this is likely: The job description explicitly names proposing and implementing targeted quality improvements via fine-tuning or prompting, and Google DeepMind ML rounds probe practical modeling tradeoffs (high confidence).

</details>

<a id="q13"></a>

#### Q13. (Team lead deep-dive, no AI) Overall personalization win rate dropped 3 points after a launch, yet both cold-start and heavy-user cohorts improved. Diagnose how this happened and write the slice diagnostic.

Round: Team lead technical deep-dive. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Data analysis, Simpson's paradox, cohort slicing.

<details>
<summary>Show answer</summary>

Task: Investigate an apparent 3-point drop in overall personalization helpfulness after expanding Personal Intelligence to a broader user base, prove mathematically how mix shift causes Simpson's paradox, and outline the follow-up data checks to rule out a real regression.

What they grade: Cohort-first data analysis, spotting Simpson's paradox from traffic mix shifts, checking implicit rejection logs, and computing mix-adjusted (standardized) metrics before rolling back.

Approach: When a personalization feature rolls out to new users (for example, expanding from power subscribers to free-tier users), the proportion of cold-start users with sparse history jumps sharply. Because cold-start users naturally have a lower baseline personalization win rate (say 40% to 47%) than heavy users (80% to 85%), increasing the cold-start traffic share from 50% to 75% pulls the unweighted overall average down from 60% to 56.25% even though every single cohort improved. Before celebrating or rolling back, run three checks. First, compute cohort-sliced win rates and a mix-adjusted metric weighted by pre-launch cohort proportions. Second, check implicit negative signals per cohort: regeneration-without-personalization rate, immediate user corrections, session abandonment, and latency p95, because a model change could still hurt a sub-slice like mobile or non-English users. Third, verify logging parity so no cohort silently dropped events.

Code:
```python
from collections import defaultdict


def cohort_win_rates(logs):
    by_cohort = defaultdict(lambda: [0, 0])
    total = [0, 0]
    for row in logs:
        c = row["cohort"]
        win = 1 if row["helpful"] else 0
        by_cohort[c][0] += win
        by_cohort[c][1] += 1
        total[0] += win
        total[1] += 1
    out = {c: w / n for c, (w, n) in by_cohort.items()}
    out["overall"] = total[0] / total[1]
    return out


before = (
    [{"cohort": "cold_start", "helpful": i < 40} for i in range(100)]
    + [{"cohort": "heavy", "helpful": i < 80} for i in range(100)]
)
after = (
    [{"cohort": "cold_start", "helpful": i < 140} for i in range(300)]
    + [{"cohort": "heavy", "helpful": i < 85} for i in range(100)]
)
r_b, r_a = cohort_win_rates(before), cohort_win_rates(after)
assert r_a["cold_start"] > r_b["cold_start"] and r_a["heavy"] > r_b["heavy"]
assert r_a["overall"] < r_b["overall"]
```

Verify: Confirm `r_b["overall"] == 0.60`, `r_a["overall"] == 0.5625`, while `cold_start` rises from 0.40 to 0.467 and `heavy` rises from 0.80 to 0.85. Also test empty cohorts and single-cohort inputs.

Pitfalls: Use a randomized holdout to separate the launch from traffic shifts, and slice by connector health (such as Photos timeouts) alongside history length.

Follow-ups: How do you separate true cold-start quality gains from selection bias among users who manually opt in? Run a randomized experiment within the newly eligible tier and track both opt-in rate and intent-to-treat satisfaction.

Why this is likely: The job description specifically lists data analysis of user feedback, logs, and evaluation tasks to identify personalization quality issues, and team lead rounds probe analytical rigor on real product metrics (high confidence).

</details>

<a id="q14"></a>

#### Q14. (ML fundamentals, no AI) Gemini supports a 2-million-token context window. When does structured fact-based memory beat passing raw conversation history with KV-prefix caching? Show the math and code.

Round: ML fundamentals and theory. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Long-context vs memory, KV-cache math.

<details>
<summary>Show answer</summary>

Task: Model the cumulative token cost and latency tradeoff between (A) passing a user's full 100K-token interaction history into Gemini's long-context window with prefix caching, and (B) distilling interactions into structured facts and retrieving 2K tokens per turn.

What they grade: Concrete KV-cache and prefill cost math, understanding attention dilution over noisy histories, and identifying the break-even turn count where explicit memory wins.

Approach: A 2-million-token context window does not make stuffing raw history free. In transformer serving, prefill compute scales with prompt length (quadratic in attention unless chunked, linear in MLP layers), and KV-cache memory scales linearly with sequence length and layers: for a 64-layer model with 8 KV heads (GQA) and head dim 128 in BF16 (2 bytes), KV cache per token is `2 * 64 * 8 * 128 * 2 = 262 KB/token`, so 100K tokens consumes ~26 GB of HBM per active session. Prefix caching amortizes prefill across turns within a session: current Gemini API context caching prices cached input tokens at 0.10x (90% off) on Gemini 2.5 and 3 and 0.05x (95% off) on Gemini 4, versus 0.25x on legacy Gemini 1.5 and 2.0. Cache entries still expire between sessions and incur memory-bandwidth cost on every decode step. Fact-based memory pays a one-time extraction cost (~1.25x history tokens) plus ~2,000 retrieved tokens and ~500 incremental extraction tokens per turn. Alternative: hybrid two-tier memory keeps the current session's recent turns in KV-cached context and retrieves older cross-session facts from structured memory, winning for multi-session assistants by skipping 100K-token re-reads on new days while keeping verbatim active-turn detail.

Code:
```python
def breakeven_turn(history_tokens, retrieved_tokens, extract_per_turn, cache_cost_ratio=0.10):
    cum_lc = 0.0
    cum_mem = history_tokens * 1.25  # one-time initial extraction over history
    for turn in range(1, 200):
        cum_lc += history_tokens * (1.0 if turn == 1 else cache_cost_ratio)
        cum_mem += retrieved_tokens + extract_per_turn
        if cum_mem < cum_lc:
            return turn
    return None


assert breakeven_turn(100_000, 2_000, 500, cache_cost_ratio=0.10) == 5
assert breakeven_turn(100_000, 2_000, 500, cache_cost_ratio=0.05) == 13
assert breakeven_turn(100_000, 2_000, 500, cache_cost_ratio=0.25) == 3
```

Verify: Test break-even across cache hit ratios (0.05, 0.10, 0.25, and 1.0 when cross-session cache misses occur) and verify that for short histories (e.g., 4,000 tokens), raw long-context stays cheaper for many turns with zero extraction loss.

Pitfalls: Account for KV-cache HBM pressure and lost-in-the-middle recall degradation on conflicting preferences across 100K tokens alongside raw token counts.

Follow-ups: When does long-context beat structured memory even past the cost break-even? On holistic synthesis tasks ("summarize patterns across all my past trips") where lossy fact extraction misses subtle cross-document connections.

Why this is likely: The job description highlights Gemini's 2-million-token context window alongside scalable personalization, and Google DeepMind ML fundamentals rounds test LLM mechanics and quantitative tradeoffs (high confidence).

</details>

### People and Culture (no AI)

<a id="q15"></a>

#### Q15. (People and culture, no AI) Tell me about a time you partnered with researchers and product managers on a model launch with conflicting quality and privacy bars, and how you verify AI-assisted engineering work.

Round: People and culture. AI policy: Not allowed. Type: Behavioral. Difficulty: Medium. Topic: Cross-functional leadership, responsible AI, verification.

<details>
<summary>Show answer</summary>

Task: Share a concrete STAR story showing senior technical leadership across research and product stakeholders, privacy judgment, and disciplined verification of AI-assisted engineering work.

What they grade: Clear personal ownership, data-backed persuasion without authority, alignment with Google DeepMind's responsible AI values, and critical verification of AI tools.

Approach: Structure the story in STAR format with real numbers and a lasting process change.

Situation: Our personalization team prepared to launch a cross-session memory retriever. Research scientists wanted to ship after a 4.2-point offline gain; product managers wanted default opt-in to boost engagement; privacy reviewers flagged unverified handling of sensitive health mentions.

Task: Align all three groups on a launch bar and ship safely within the quarter without stalling research velocity.

Action: I built a 400-example adversarial slice for sensitive-topic inferences and stale-memory conflicts and ran candidate vs production side by side. The audit exposed unsolicited health assumptions on 9% of sensitive prompts. While building the eval parser, I used a coding assistant to scaffold the JSON diff script; before trusting it, I wrote unit tests on malformed traces and caught a fail-open bug where missing safety tags scored as safe. I proposed keeping connectors opt-in, adding a deterministic sensitive-topic guardrail, and gating launch on zero high-severity privacy leaks plus at least a 3-point win on non-sensitive queries.

Result: All three teams adopted the scorecard; the guardrail cut unsolicited sensitive assumptions from 9% to 0.4% while keeping a 3.8-point helpfulness win, and both the adversarial slice and parser tests became mandatory pre-launch gates.

Verify: Prepare your own numbers, name the exact concession you made, and explain what you would have done if the guardrail had erased the quality gain.

Pitfalls: State your own actions with "I", treat privacy reviewers as launch partners, and walk through the exact tests you ran on AI-generated code.

Follow-ups: Tell me about a time a researcher challenged your engineering design and changed your mind, or a launch you owned that regressed in production.

Why this is likely: Google DeepMind's official interviewing guide recommends STAR examples and highlights cross-disciplinary collaboration, intellectual honesty, and responsible AI in its final People and Culture round (high confidence).

</details>

## Prep checklist

- [ ] Solve 20 to 30 medium and hard coding problems in Python or C++ without AI or autocomplete, focusing on hash maps, heaps, binary search on answer, graphs, and intervals, while narrating complexity.
- [ ] Practice two code-debugging and PR-review drills on unfamiliar multi-file Python codebases, explicitly checking for state invalidation, off-by-one eviction, hallucinated APIs, and cross-user privacy leaks.
- [ ] Review Gemini Personal Intelligence capabilities and privacy guarantees: opt-in app connectors (Gmail, Photos, Search, YouTube), source citations, sensitive-topic guardrails, and obfuscated post-training.
- [ ] Be ready to sketch a 45-minute ML system design for multi-source personal retrieval, privacy-preserving post-training, and an automated plus human-in-the-loop eval harness with worked QPS, latency, and token math.
- [ ] Refresh LLM and ML fundamentals: attention and KV-cache memory math, LoRA vs full fine-tuning vs RAG, DPO/RL reward hacking, calibration, Cohen's kappa, and statistical power for side-by-side tests.
- [ ] Practice diagnosing product metric anomalies from logs, including Simpson's paradox, cold-start vs heavy-user slicing, and implicit rejection signals.
- [ ] Prepare two deep-dive walk-throughs of past ML systems you shipped end to end, covering architecture choices, failed experiments, evaluation metrics, and measurable user impact.
- [ ] Prepare three STAR behavioral stories covering cross-functional alignment with researchers and PMs, responsible AI or privacy judgment, and catching a subtle error in AI-generated code or model outputs.
- [ ] Ask your recruiter to confirm your exact round mix, whether an ML system design round is included, whether any round is in person, and whether AI tools are banned across all rounds.
- [ ] Read Google DeepMind's official interviewing guide and test your Google Meet audio, screen-sharing, and coding editor setup ahead of the skills rounds.

## Sources

- https://storage.googleapis.com/deepmind-media/DeepMind.com/Assets/Docs/interviewing-at-google-deepmind.pdf (official company interviewing guide, high confidence)
- https://deepmind.google/careers/ (official company careers page, high confidence)
- https://www.google.com/about/careers/applications/how-we-hire/ (official company hiring process page, high confidence)
- https://blog.google/innovation-and-ai/products/gemini-app/personal-intelligence (official company product blog, high confidence)
- https://blog.google/products/gemini/gemini-personalization (official company product blog, high confidence)
- https://blog.google/products-and-platforms/products/search/personal-intelligence-expansion (official company product blog, high confidence)
- https://www.youtube.com/watch?v=fTHByDwTxGM (official Google DeepMind engineer talk on post-training and evals, high confidence)
- https://www.glassdoor.com/Interview/Google-DeepMind-Research-Engineer-Interview-Questions-EI_IE1596815.0,15_KO16,33.htm (first-hand candidate reports, medium confidence)
- https://www.teamblind.com/post/deepmind-re-interviews-z8txzan3 (first-hand candidate report, medium confidence)
- https://www.1point3acres.com/interview/company/google-deepmind (first-hand candidate report index, medium confidence)
- https://arxiv.org/html/2603.26680v2 (AlpsBench LLM personalization evaluation benchmark, high confidence)
- https://arxiv.org/html/2605.06527v1 (STALE agent memory invalidation benchmark, high confidence)
- https://arxiv.org/html/2605.24941v2 (Memory-Induced Tool-Drift in LLM agents, high confidence)
- https://arxiv.org/html/2603.04814v1 (fact-based memory vs long-context cost-performance analysis, high confidence)
- https://placed.dev/guides/google-code-comprehension-round (secondary press synthesis on Google's Gemini pilot, medium confidence)
- https://github.com/liquidslr/leetcode-company-wise-problems/blob/main/Google/3.%20Six%20Months.csv (crowd-reported LeetCode company tags, six-month bucket, low confidence)
