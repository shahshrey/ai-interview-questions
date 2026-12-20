# Netflix: AI Software Engineer (L5) - Machine Learning

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

1. Recruiter screen (30 minutes, virtual): role alignment, level calibration, and Culture Memo expectations. AI: not allowed.
2. Technical phone screen (45 to 60 minutes, virtual): practical coding in Python or JVM (or a production PR review on a live feature pipeline), sometimes paired with a medium algorithm problem. AI: unknown (assume not allowed unless recruiter confirms).
3. Onsite Stage 1, coding and debugging (1 to 2 rounds, 45 to 60 minutes each, virtual): practical systems coding, data structures, concurrency, unit testing, and code review in CoderPad or a shared IDE. AI: unknown (assume not allowed unless recruiter confirms).
4. Onsite Stage 1, ML and LLM system design (1 to 2 rounds, 45 to 60 minutes each, virtual): end-to-end low-latency inference serving, hybrid personalization plus LLM pipelines, or agentic orchestration under strict latency and reliability budgets. AI: not allowed.
5. Onsite Stage 1, project deep dive and engineering partnership (45 minutes, virtual): walkthrough of a shipped ML or AI production system, trade-offs, operational incidents, and cross-functional partnership with research scientists. AI: not allowed.
6. Onsite Stage 2, Director and Culture Memo rounds (2 rounds, 45 minutes each, virtual): technical leadership, Informed Captain decision-making, candor, and hiring-bar calibration. AI: not allowed.

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
| --- | --- | --- | --- | --- | --- |
| [Q1](#q1) | Compute the minimum wall-clock time to finish N inference tasks across heterogeneo... | Classic algorithm | Phone screen | Not allowed | Medium |
| [Q2](#q2) | Plan parallel execution stages for an ML and LLM workflow DAG and detect cycles | Classic algorithm | Phone screen | Not allowed | Medium |
| [Q3](#q3) | Implement a thread-safe TTL and LRU feature cache with lazy and active eviction | Build | Coding onsite | Unknown | Medium |
| [Q4](#q4) | Build a dynamic token-budget micro-batcher for real-time LLM inference serving | Build | Coding onsite | Unknown | Hard |
| [Q5](#q5) | Build a live billboard ranker supporting score updates and non-repeat diversity | Build | Coding onsite | Unknown | Medium |
| [Q6](#q6) | Debug an async LLM inference router suffering from retry storms and semaphore leaks | Debug | Coding onsite | Unknown | Hard |
| [Q7](#q7) | Review an AI-generated feature-pipeline PR whose unit tests all pass | Review | Phone screen | Unknown | Hard |
| [Q8](#q8) | Diagnose a 4x P99 tail latency spike in an online agentic tool-calling trace | Trace debug | Coding onsite | Not allowed | Hard |
| [Q9](#q9) | Design a unified real-time ML and LLM model serving platform handling 1M RPS | Design | System design | Not allowed | Hard |
| [Q10](#q10) | Design a low-latency consumer recommender plus LLM experience within a 250ms budget | Design | System design | Not allowed | Hard |
| [Q11](#q11) | Design a multi-tenant GPU and CPU autoscaler for mixed prefill, decode, and ML load | Design | System design | Not allowed | Hard |
| [Q12](#q12) | Design an online agentic orchestration layer with sandboxing and tool budgets | Design | System design | Not allowed | Hard |
| [Q13](#q13) | Design and calibrate an LLM-as-a-Judge evaluation pipeline with regression gates | Concept plus code | System design | Not allowed | Medium |
| [Q14](#q14) | Size KV cache memory and decide when to disaggregate prefill and decode workers | Concept plus code | System design | Not allowed | Hard |
| [Q15](#q15) | Describe catching a subtle defect in AI-generated or production code as captain | Behavioral | Culture Memo | Not allowed | Medium |

### Algorithms and execution planning

<a id="q1"></a>

#### Q1. (Technical phone screen, no AI by default) You have M heterogeneous inference workers where worker i takes worker_times[i] milliseconds to score one item. Given total_tasks items, return the minimum wall-clock time in milliseconds to complete all items in parallel.

Round: Phone screen. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Binary search on answer.
Related practice: [Koko Eating Bananas](https://leetcode.com/problems/koko-eating-bananas/) (Medium)

<details>
<summary>Show answer</summary>

Task: find the smallest integer time T such that the sum of floor(T / worker_times[i]) over all workers is at least total_tasks, running faster than simulating each task completion.

What they grade: recognizing monotonicity in T, choosing tight binary search bounds without integer overflow, and stating time and space complexity accurately.

Approach: the number of tasks completed by time T is a monotonically non-decreasing function of T, which allows binary search over the answer space. Set the lower bound lo to 1 and the upper bound hi to min(worker_times) * total_tasks, the worst-case time when the single fastest worker handles every item alone. At each midpoint mid, compute completed = sum(mid // t for t in worker_times). When completed >= total_tasks, mid is feasible, so shrink hi = mid; otherwise raise lo = mid + 1.

A min-heap simulation is the obvious alternative. It pops the next finishing worker total_tasks times in O(total_tasks * log M) time, which takes over 60 million heap operations for 10 million tasks and 100 workers and times out. Binary search on the answer runs in O(M * log(min_t * total_tasks)) time and O(1) extra space. For M = 100, min_t = 2, and total_tasks = 10,000,000, it finishes in about 25 iterations (2,500 integer divisions), taking microseconds. That makes binary search the clear choice whenever total_tasks is large.

Code:

```python
def min_dispatch_time(worker_times, total_tasks):
    if total_tasks <= 0:
        return 0
    if not worker_times or any(t <= 0 for t in worker_times):
        raise ValueError("worker_times must be non-empty positive integers")
    lo, hi = 1, min(worker_times) * total_tasks
    while lo < hi:
        mid = (lo + hi) // 2
        if sum(mid // t for t in worker_times) >= total_tasks:
            hi = mid
        else:
            lo = mid + 1
    return lo

assert min_dispatch_time([2, 3, 5], 10) == 10
assert min_dispatch_time([4], 5) == 20
assert min_dispatch_time([1, 100], 10) == 10
assert min_dispatch_time([2, 3], 0) == 0
```

Verify: test zero tasks, a single worker, one fast worker dominating slow workers, and large total_tasks (10^9) to confirm there is no timeout or overflow.

Pitfalls: set hi to min(worker_times) * total_tasks to keep the search space tight, validate that every worker time is positive before dividing so ZeroDivisionError cannot happen, and update hi = mid on feasible midpoints so the minimum feasible time stays in bounds.

Follow-ups: what if each worker also has a cold-start warm-up delay before its first item, or what if tasks have different sizes (shifting the problem to weighted bin packing)?

Why this is likely: Thita Netflix interview reports and LeetCode Discuss describe medium algorithmic screens for backend and ML software roles, supported by the liquidslr Netflix (>6 months) problem list (medium confidence for round format, low confidence for specific problem tag).

</details>

<a id="q2"></a>

#### Q2. (Technical phone screen, no AI by default) An ML inference pipeline is defined by a list of stage names and directed dependency edges (u, v) meaning stage u must finish before stage v starts. Group the stages into the minimum number of parallel execution waves, or raise an error if the graph has a cycle.

Round: Phone screen. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Topological sort and DAG scheduling.
Related practice: [Course Schedule II](https://leetcode.com/problems/course-schedule-ii/) (Medium)

<details>
<summary>Show answer</summary>

Task: partition a directed graph of ML pipeline stages into ordered parallel waves where every node in wave k has all its prerequisites satisfied in waves 0 through k - 1, while detecting cycles and invalid edges.

What they grade: level-by-level Kahn's BFS implementation, deterministic ordering, cycle detection, and clear complexity analysis.

Approach: build an adjacency list and an in-degree map initialized to zero for every declared node, and verify that both endpoints of every edge exist. Seed a FIFO queue with all nodes whose in-degree is zero, sorted for deterministic output. Process the queue wave by wave by snapshotting the current queue length, popping that many nodes into the current stage, incrementing a visited counter, and decrementing each neighbor's in-degree. Push a neighbor into the queue for the next wave as soon as its in-degree hits zero. Once the queue drains, if visited is less than len(nodes), a cycle prevented remaining nodes from reaching zero in-degree, so raise a ValueError.

Comparing the two standard graph traversals clarifies why BFS fits here. DFS with three-color cycle detection and post-order reversal produces a valid linear order, yet extracting minimum parallel waves still requires a second longest-path DP pass over the DAG. Level-order Kahn's BFS handles cycle detection and minimum parallel depth in a single O(V + E) pass with O(V + E) space, and mirrors how a runtime scheduler dispatches ready tasks. On a 500-node DAG with 2,000 edges, Kahn's BFS finishes in under 1 millisecond.

Code:

```python
from collections import defaultdict, deque

def plan_workflow_stages(nodes, deps):
    adj = defaultdict(list)
    indeg = {n: 0 for n in nodes}
    for u, v in deps:
        if u not in indeg or v not in indeg:
            raise ValueError(f"unknown node in edge {(u, v)}")
        adj[u].append(v)
        indeg[v] += 1
    q = deque(sorted(n for n, d in indeg.items() if d == 0))
    stages = []
    visited = 0
    while q:
        stage = []
        for _ in range(len(q)):
            u = q.popleft()
            stage.append(u)
            visited += 1
            for v in adj[u]:
                indeg[v] -= 1
                if indeg[v] == 0:
                    q.append(v)
        stages.append(stage)
    if visited != len(nodes):
        raise ValueError("cycle detected in workflow DAG")
    return stages

stages = plan_workflow_stages(
    ["fetch_user", "fetch_catalog", "embed", "rank", "llm_rerank"],
    [("fetch_user", "embed"), ("fetch_catalog", "embed"), ("embed", "rank"), ("rank", "llm_rerank")],
)
assert stages == [["fetch_catalog", "fetch_user"], ["embed"], ["rank"], ["llm_rerank"]]
```

Verify: test a diamond dependency graph, disconnected components, an empty node list, duplicate edges, unknown node references, and a 2-node cycle.

Pitfalls: snapshot len(q) at the start of each wave so nodes from wave k + 1 stay out of wave k, track the visited count to catch cycles disconnected from zero-in-degree roots, and deduplicate edges up front if callers can pass duplicate pairs.

Follow-ups: if each stage has an execution duration in milliseconds and you have at most K workers, how do you schedule stages to minimize total makespan?

Why this is likely: DAG execution planning directly mirrors Netflix's ML pipeline and agentic workflow orchestration work, and Course Schedule II is a high-frequency Netflix graph problem (liquidslr Netflix list and Netflix TechBlog, medium confidence).

</details>

### Practical inference and systems coding

<a id="q3"></a>

#### Q3. Implement a thread-safe TTL and LRU feature cache with lazy and active eviction for an online inference service.

Round: Coding onsite. AI policy: Unknown. Type: Build. Difficulty: Medium. Topic: Concurrency and caching.
Related practice: [Cache With Time Limit](https://leetcode.com/problems/cache-with-time-limit/) (Medium), [LRU Cache](https://leetcode.com/problems/lru-cache/) (Medium)

Starting specification:

```text
Requirements for TTLLRUCache(capacity, clock=time.monotonic):
1. put(key, value, ttl_sec): insert or update key with an expiration timestamp.
   - If ttl_sec <= 0, delete key if present and return.
   - Updating an existing key refreshes both its recency and its TTL.
   - Never exceed capacity live entries; evict expired entries before evicting the LRU entry.
2. get(key): return value if key exists and is unexpired, else None.
   - Accessing a live key marks it most-recently-used.
   - Expired keys must never be returned even if not yet swept.
3. size(): return exact count of currently unexpired keys.
4. Thread safety: safe under concurrent get, put, and size calls.
5. Clock injection: accept a monotonic clock callable so unit tests run deterministically.
```

<details>
<summary>Show answer</summary>

Task: build an O(log N) thread-safe cache that enforces both per-key TTL expiration and bounded LRU capacity without returning stale values or leaking expired entries.

What they grade: clean separation of recency tracking and expiration tracking, monotonic clock usage, handling stale heap entries on key updates, and lock hygiene.

Approach: maintain an OrderedDict mapping key to (value, expires_at, version) for O(1) LRU ordering, paired with a min-heap of (expires_at, version, key) for active expiration sweeping. Increment a monotonic version counter on every put so that when a key is overwritten with a longer TTL, its older heap entry is ignored when popped later. On put and size, pop all heap entries with expires_at <= now and delete matching versions from the dictionary before checking capacity. On get, check expires_at <= now lazily and move live hits to the end of the OrderedDict. Guard state mutations with a re-entrant lock and inject time.monotonic so wall-clock NTP jumps cannot corrupt TTLs.

Scanning the full dictionary on every put is simpler to write, but it costs O(N) per write and stalls P99 latency once the cache holds 100,000 user vectors. A background reaper thread reduces write work, yet expired keys remain visible between ticks unless get also checks lazily, and thread shutdown adds lifecycle bugs. Pairing lazy checks on get with amortized O(log N) heap eviction on writes keeps latency predictable and deterministic.

Code:

```python
import heapq
import threading
import time
from collections import OrderedDict

class TTLLRUCache:
    def __init__(self, capacity, clock=time.monotonic):
        if capacity <= 0:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self.clock = clock
        self._data = OrderedDict()
        self._exp_heap = []
        self._version = 0
        self._lock = threading.RLock()

    def _evict_expired(self, now):
        while self._exp_heap and self._exp_heap[0][0] <= now:
            exp, ver, key = heapq.heappop(self._exp_heap)
            entry = self._data.get(key)
            if entry is not None and entry[2] == ver and entry[1] <= now:
                del self._data[key]

    def put(self, key, value, ttl_sec):
        if ttl_sec <= 0:
            with self._lock:
                self._data.pop(key, None)
            return
        with self._lock:
            now = self.clock()
            self._evict_expired(now)
            self._version += 1
            expires_at = now + ttl_sec
            if key in self._data:
                self._data.move_to_end(key)
            self._data[key] = (value, expires_at, self._version)
            heapq.heappush(self._exp_heap, (expires_at, self._version, key))
            while len(self._data) > self.capacity:
                self._data.popitem(last=False)

    def get(self, key):
        with self._lock:
            now = self.clock()
            entry = self._data.get(key)
            if entry is None:
                return None
            val, exp, _ = entry
            if exp <= now:
                del self._data[key]
                return None
            self._data.move_to_end(key)
            return val

    def size(self):
        with self._lock:
            self._evict_expired(self.clock())
            return len(self._data)

t_now = [0.0]
cache = TTLLRUCache(capacity=2, clock=lambda: t_now[0])
cache.put("u1", [0.1, 0.2], ttl_sec=5.0)
cache.put("u2", [0.3, 0.4], ttl_sec=10.0)
assert cache.get("u1") == [0.1, 0.2]
cache.put("u3", [0.5, 0.6], ttl_sec=10.0)
assert cache.get("u2") is None and cache.get("u1") == [0.1, 0.2]
t_now[0] = 6.0
assert cache.get("u1") is None
assert cache.size() == 1
```

Verify: test LRU eviction order after a get hit, overwriting a key with a shorter or longer TTL, zero or negative TTL deletion, boundary equality at expires_at == now, and concurrent writer/reader threads.

Pitfalls: read from time.monotonic() so wall-clock adjustments leave TTLs intact, verify the heap version before deleting a key from _data so refreshed entries survive, and compact _exp_heap whenever len(_exp_heap) > 4 * capacity under heavy overwrite churn.

Follow-ups: how would you reduce lock contention at 100,000 QPS on a 32-core host (sharded stripes by hash(key) % 64)?

Why this is likely: Cache With Time Limit is the top-ranked problem in the 6-month Netflix problem list, and low-latency feature caching is central to real-time inference serving (liquidslr Netflix 6-month list and role listing, medium confidence).

</details>

<a id="q4"></a>

#### Q4. Build a dynamic token-budget micro-batcher for a real-time LLM inference server.

Round: Coding onsite. AI policy: Unknown. Type: Build. Difficulty: Hard. Topic: LLM inference batching.

Starting specification:

```text
Requirements for TokenMicroBatcher(max_batch_size, max_tokens, max_wait_ms):
1. enqueue(req_id, tokens, now_ms) -> list[list[str]]:
   - Reject any single request with tokens > max_tokens by raising ValueError.
   - Preserve FIFO order across requests so no prompt starves indefinitely.
   - Return any batches immediately ready to dispatch at now_ms.
2. pop_ready_batches(now_ms) -> list[list[str]]:
   - A batch is ready to dispatch as soon as ANY of these conditions holds:
     a) It reaches max_batch_size requests,
     b) Adding the next queued request would exceed max_tokens,
     c) The oldest request in the batch has waited >= max_wait_ms.
   - Do not dispatch a partially filled batch early if none of (a), (b), or (c) holds.
3. Must support multiple ready batches draining in a single call when bursts arrive.
```

<details>
<summary>Show answer</summary>

Task: implement a FIFO micro-batching scheduler that packs incoming LLM requests under both request-count and token-budget ceilings while bounding tail queueing latency via max_wait_ms.

What they grade: handling all three flush triggers without dropping or reordering requests, avoiding head-of-line deadlock on oversized prompts, and discussing throughput versus P99 latency trade-offs.

Approach: store pending items as (req_id, tokens, arrival_ms) in a deque. In pop_ready_batches(now_ms), loop while the queue has items. Compute oldest_age = now_ms - queue[0][2], then collect a prefix while len(batch) < max_batch_size and tok_sum + tokens <= max_tokens. Mark the prefix full when it reaches max_batch_size or when the next queued request would push tok_sum above max_tokens. When the prefix is full or oldest_age >= max_wait_ms, pop those items from the left of the deque and emit their IDs as a ready batch; otherwise break and wait for more arrivals or the deadline tick.

Fixed-size request batching ignores token counts, which causes GPU out-of-memory errors when long prompts cluster together or wastes 60% of GPU compute when short prompts dominate. Out-of-order bin-packing such as best-fit decreasing lifts GPU utilization by 10 to 15% on bimodal prompt lengths, but it can starve long prompts during traffic spikes unless paired with an aging boost. FIFO token-budgeted batching wins when strict P99 latency SLAs (keeping queue wait under 15ms to 25ms) and predictable memory ceilings matter most.

Code:

```python
from collections import deque

class TokenMicroBatcher:
    def __init__(self, max_batch_size, max_tokens, max_wait_ms):
        self.max_batch_size = max_batch_size
        self.max_tokens = max_tokens
        self.max_wait_ms = max_wait_ms
        self._queue = deque()

    def enqueue(self, req_id, tokens, now_ms):
        if tokens > self.max_tokens:
            raise ValueError(f"request {req_id} exceeds max_tokens={self.max_tokens}")
        self._queue.append((req_id, tokens, now_ms))
        return self.pop_ready_batches(now_ms)

    def pop_ready_batches(self, now_ms):
        batches = []
        while self._queue:
            oldest_age = now_ms - self._queue[0][2]
            batch = []
            tok_sum = 0
            for req_id, tokens, arrival in self._queue:
                if len(batch) >= self.max_batch_size or tok_sum + tokens > self.max_tokens:
                    break
                batch.append((req_id, tokens, arrival))
                tok_sum += tokens
            full = (len(batch) == self.max_batch_size) or (
                len(batch) < len(self._queue) and tok_sum + self._queue[len(batch)][1] > self.max_tokens
            )
            if full or oldest_age >= self.max_wait_ms:
                for _ in range(len(batch)):
                    self._queue.popleft()
                batches.append([r[0] for r in batch])
            else:
                break
        return batches

b = TokenMicroBatcher(max_batch_size=3, max_tokens=100, max_wait_ms=20)
assert b.enqueue("r1", 40, 0) == []
assert b.enqueue("r2", 50, 5) == []
assert b.enqueue("r3", 30, 8) == [["r1", "r2"]]
assert b.pop_ready_batches(28) == [["r3"]]
```

Verify: test exact max_tokens fit, overflow triggering immediate flush of prior items, max_batch_size flush, deadline flush via pop_ready_batches, oversized request rejection, and burst enqueue draining multiple batches.

Pitfalls: flush the current prefix immediately when a newly arrived request overflows max_tokens so queued requests finish before timeout, and validate tokens <= max_tokens on enqueue to prevent an empty-batch loop.

Follow-ups: how does continuous (iteration-level) batching in vLLM change this scheduler when requests finish decode at different steps?

Why this is likely: the job listing highlights low-latency, high-throughput real-time inference serving and LLM serving runtimes, and Netflix's engineering blog details dynamic batching on Triton and vLLM (role listing and Netflix TechBlog, high confidence).

</details>

<a id="q5"></a>

#### Q5. Build a live homepage billboard ranker that supports real-time score updates and guarantees the same title is never served twice in a row.

Round: Coding onsite. AI policy: Unknown. Type: Build. Difficulty: Medium. Topic: Heaps and lazy deletion.
Related practice: [Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/) (Medium)

Starting specification:

```text
Requirements for BillboardRanker:
1. upsert(title_id: str, score: float) -> None:
   - Insert a new title or update the score of an existing title in O(log N) time.
   - Scores may increase or decrease dynamically as real-time engagement signals arrive.
2. next_title() -> str | None:
   - Return the highest-scoring title that is NOT equal to the immediately previous title returned.
   - If the ranker is empty, return None.
   - If only one title exists in the ranker, return that single title rather than failing.
   - Calling next_title() does not permanently remove the title from future eligibility.
3. Must handle 100,000+ updates cleanly without linear scans on every next_title() call.
```

<details>
<summary>Show answer</summary>

Task: maintain a dynamic max-priority structure over candidate titles with fast score upserts and an adjacent non-repeat constraint.

What they grade: handling mutable priorities in Python's heapq via versioned lazy invalidation, edge-case behavior with 0 or 1 titles, and memory compaction awareness under heavy update churn.

Approach: keep a dictionary _scores mapping title_id to (score, version), a monotonic integer counter _version, a max-heap simulated via (-score, version, title_id) tuples, and _last storing the most recently served title_id. On upsert, increment _version, overwrite _scores[title_id] = (score, _version), and push (-score, _version, title_id) onto the heap. Tracking a version guarantees that at most one heap entry per title is live even if a score repeats or oscillates back to an earlier value. Write _pop_valid() to pop from the heap until it finds an entry where _scores.get(tid) == (-neg_s, ver), discarding stale entries lazily. In next_title(), pop the top valid candidate (s1, v1, t1). If t1 != _last, push it back, set _last = t1, and return t1. If t1 == _last, pop a second valid candidate (s2, v2, t2); if none exists, push (s1, v1, t1) back and return t1; otherwise push both back, set _last = t2, and return t2.

Sorting the dictionary on each next_title() call costs O(N log N) and misses latency budgets at 50,000 titles. An indexed binary heap or balanced BST gives strict O(log N) updates with zero stale entries, at the cost of 80+ lines of error-prone index bookkeeping. Versioned lazy-deletion heapq delivers O(log N) amortized time in 35 lines and compacts in a single pass whenever len(_heap) > 4 * len(_scores).

Code:

```python
import heapq

class BillboardRanker:
    def __init__(self):
        self._scores = {}
        self._heap = []
        self._version = 0
        self._last = None

    def upsert(self, title_id, score):
        self._version += 1
        self._scores[title_id] = (score, self._version)
        heapq.heappush(self._heap, (-score, self._version, title_id))

    def _pop_valid(self):
        while self._heap:
            neg_s, ver, tid = heapq.heappop(self._heap)
            if self._scores.get(tid) == (-neg_s, ver):
                return -neg_s, ver, tid
        return None

    def next_title(self):
        first = self._pop_valid()
        if first is None:
            return None
        s1, v1, t1 = first
        if t1 != self._last:
            heapq.heappush(self._heap, (-s1, v1, t1))
            self._last = t1
            return t1
        second = self._pop_valid()
        if second is None:
            heapq.heappush(self._heap, (-s1, v1, t1))
            self._last = t1
            return t1
        s2, v2, t2 = second
        heapq.heappush(self._heap, (-s1, v1, t1))
        heapq.heappush(self._heap, (-s2, v2, t2))
        self._last = t2
        return t2

br = BillboardRanker()
br.upsert("t1", 9.5)
br.upsert("t2", 8.0)
assert br.next_title() == "t1"
assert br.next_title() == "t2"
br.upsert("t1", 5.0)
br.upsert("t1", 9.5)
assert br.next_title() == "t1"
assert br.next_title() == "t2"
br.upsert("t3", 10.0)
assert br.next_title() == "t3"
```

Verify: test empty ranker, single-title ranker, repeated upserts of the same title with identical or oscillating scores, and score drops that reorder the top two candidates.

Pitfalls: include the monotonic version in both _scores and heap tuples so repeated or oscillating scores leave only one live entry per title, and always push (s1, v1, t1) back before returning t2 so the top title stays eligible on the next call.

Follow-ups: how would you generalize the non-repeat rule to a sliding cooldown window of K consecutive serves or diversity across genres?

Why this is likely: candidate reports in TrueInterview's Netflix MLE study specifically cite practical personalization problems like homepage billboard ranking alongside unit testing (TrueInterview Netflix MLE study and role listing, medium confidence).

</details>

<a id="q6"></a>

#### Q6. Debug this async LLM inference router. Under a brief primary-GPU outage, it triggers a retry storm, leaks concurrency permits, and stays wedged after the primary recovers.

Round: Coding onsite. AI policy: Unknown. Type: Debug. Difficulty: Hard. Topic: Async reliability and circuit breakers.

Buggy code given to candidate:

```python
import asyncio, time

class BrokenRouter:
    def __init__(self, primary, fallback, max_inflight=4, failure_threshold=2, cooldown_sec=5.0):
        self.primary = primary
        self.fallback = fallback
        self.sem = asyncio.Semaphore(max_inflight)
        self.failure_threshold = failure_threshold
        self.cooldown_sec = cooldown_sec
        self.failures = 0
        self.open_until = 0.0

    async def generate(self, prompt, retries=3):
        if time.time() < self.open_until:
            return await self.fallback(prompt)
        for attempt in range(retries + 1):
            await self.sem.acquire()
            try:
                res = await self.primary(prompt)
                self.failures = 0
                self.sem.release()
                return res
            except Exception:
                self.failures += 1
                if self.failures >= self.failure_threshold:
                    self.open_until = time.time() + self.cooldown_sec
        return await self.fallback(prompt)
```

<details>
<summary>Show answer</summary>

Task: identify and fix the concurrency permit leak, retry-after-open storm, wall-clock drift, and half-open thundering herd in the async LLM router.

What they grade: spotting asyncio.CancelledError and exception permit leaks, bounding retries when the circuit opens, single-probe half-open recovery, and deterministic async unit tests.

Approach: four defects break this router under load. First, calling self.sem.acquire() manually and only releasing on the happy path leaks a permit on every exception or task cancellation; replacing it with async with self.sem guarantees release on all exit paths. Second, after self.failures hits failure_threshold and sets open_until, the loop keeps executing remaining retries immediately without breaking or backing off, multiplying load on a degraded GPU cluster by 4x; we must break immediately once the circuit opens and add exponential backoff on transient retries. Third, when open_until expires, all concurrent callers rush into the primary simultaneously (half-open thundering herd); adding a probe_inflight flag routes all callers except a single probe to fallback until that probe completes in a finally block. Fourth, switching from time.time() to an injectable monotonic clock prevents wall-clock jumps from sticking the breaker open.

Per-request hedged retries cut P99 latency during grey failures, yet they double GPU token burn and worsen overload during real outages. A circuit breaker with bounded retries and a single half-open probe keeps wasted GPU compute near zero during outages and recovers automatically once the primary is healthy.

Code:

```python
import asyncio
import time

class InferenceRouter:
    def __init__(self, primary, fallback, max_inflight=4, failure_threshold=2, cooldown_sec=1.0, clock=time.monotonic):
        self.primary = primary
        self.fallback = fallback
        self.sem = asyncio.Semaphore(max_inflight)
        self.failure_threshold = failure_threshold
        self.cooldown_sec = cooldown_sec
        self.clock = clock
        self.failures = 0
        self.open_until = 0.0
        self.probe_inflight = False

    async def generate(self, prompt, retries=1):
        now = self.clock()
        use_primary = True
        is_probe = False
        if now < self.open_until:
            use_primary = False
        elif self.open_until > 0.0:
            if self.probe_inflight:
                use_primary = False
            else:
                self.probe_inflight = True
                is_probe = True

        if not use_primary:
            return await self.fallback(prompt)

        try:
            for attempt in range(retries + 1):
                retry_delay = None
                circuit_opened = False
                async with self.sem:
                    try:
                        res = await self.primary(prompt)
                        self.failures = 0
                        self.open_until = 0.0
                        return res
                    except asyncio.CancelledError:
                        raise
                    except Exception:
                        self.failures += 1
                        if self.failures >= self.failure_threshold:
                            self.open_until = self.clock() + self.cooldown_sec
                            circuit_opened = True
                        elif attempt < retries:
                            retry_delay = 0.001 * (1 << attempt)
                if circuit_opened:
                    break
                if retry_delay is not None:
                    await asyncio.sleep(retry_delay)
            return await self.fallback(prompt)
        finally:
            if is_probe:
                self.probe_inflight = False

async def _self_test():
    calls = {"p": 0, "f": 0}
    t = [0.0]
    async def bad_primary(p):
        calls["p"] += 1
        raise RuntimeError("503")
    async def ok_fallback(p):
        calls["f"] += 1
        return f"fb:{p}"
    router = InferenceRouter(bad_primary, ok_fallback, max_inflight=1, failure_threshold=2, cooldown_sec=5.0, clock=lambda: t[0])
    assert await router.generate("hi", retries=1) == "fb:hi"
    assert calls["p"] == 2 and calls["f"] == 1
    assert await router.generate("hi2", retries=1) == "fb:hi2"
    assert calls["p"] == 2
    assert router.sem._value == 1

asyncio.run(_self_test())
```

Verify: test permit count after exceptions and task cancellation, verify primary is skipped immediately once open_until is set, verify only one probe runs after cooldown expires, and confirm normal traffic resumes once the probe succeeds.

Pitfalls: catch Exception (and re-raise asyncio.CancelledError) so upstream request timeouts cancel tasks properly, and run backoff sleeps outside async with self.sem so concurrency permits stay available to other callers.

Follow-ups: how would you share circuit-breaker state or adaptive concurrency limits (like Netflix's gradient concurrency limiter) across 50 stateless inference gateway replicas?

Why this is likely: Netflix's engineering blog emphasizes resilient model serving, circuit breaking, and adaptive routing, and debugging production concurrency bugs is a staple of L5 backend/ML coding rounds (Netflix TechBlog and role listing, medium confidence).

</details>

<a id="q7"></a>

#### Q7. Review this AI-generated PR for a real-time feature aggregation and cache-warming module. All existing unit tests pass. Identify every production defect and write the fixed version.

Round: Phone screen. AI policy: Unknown. Type: Review. Difficulty: Hard. Topic: Production PR review and AI code defects.

AI-generated PR diff given to candidate:

```python
from collections import defaultdict

def aggregate_recent_plays(events, now_ts, window_sec=3600):
    cutoff = now_ts - window_sec
    counts = defaultdict(int)
    for ev in events:
        if ev["ts"] >= cutoff:
            counts[ev["user_id"]] += 1
    return dict(counts)

def warm_feature_cache(redis_client, user_id, features, event_ts, ttl_sec=300):
    key = f"feat:v1:{user_id}"
    redis_client.set_with_ttl(key, {"features": features, "event_ts": event_ts}, ttl_sec)
    return True
```

<details>
<summary>Show answer</summary>

Task: audit an AI-generated feature-pipeline PR whose mocked unit tests pass, find all four planted production defects, and deliver a safe, tested fix.

What they grade: catching hallucinated library APIs that mocks hide, spotting off-by-one and future-timestamp leakage in point-in-time feature windows, identifying key-injection risks, and preventing out-of-order event clobbering.

Approach: the PR passes unit tests only because the test suite used a MagicMock for redis_client and happy-path timestamps. Four real defects will break production. First, redis_client.set_with_ttl is a hallucinated redis-py method (the real method is set(key, json.dumps(payload), ex=ttl_sec) because redis-py rejects raw Python dicts unless serialized to str or bytes, or a Lua script via eval), which an unspec'd mock accepts without complaint. Second, aggregate_recent_plays checks ev["ts"] >= cutoff with no upper bound on now_ts. That leaks future events (ev["ts"] > now_ts) during backfills, and using >= on a half-open window (cutoff, now_ts] double-counts boundary events across adjacent windows, creating training-serving skew. Third, interpolating an unvalidated user_id into f"feat:v1:{user_id}" allows cache key collisions or namespace injection if user_id contains colons, wildcards, or control characters. Fourth, overwriting the cache unconditionally lets a delayed Kafka partition replay with an older event_ts clobber fresher features, so writes must check existing event_ts atomically (via a Redis Lua compare-and-set script in production, or a conditional guard in the store wrapper).

Client-side read-modify-write without WATCH/MULTI leaves a race window when concurrent consumers update the same user. An atomic server-side compare-and-set (a Redis Lua script checking incoming event_ts >= stored event_ts) removes the race in one round trip (under 0.5ms on local VPC Redis) and is the right choice for multi-consumer Kafka warmers.

Code:

```python
from collections import defaultdict

def aggregate_recent_plays(events, now_ts, window_sec=3600):
    cutoff = now_ts - window_sec
    counts = defaultdict(int)
    for ev in events:
        if cutoff < ev["ts"] <= now_ts:
            counts[ev["user_id"]] += 1
    return dict(counts)

def warm_cache_safe(store, user_id, features, event_ts, ttl_sec=300):
    if not isinstance(user_id, str) or not user_id.isalnum():
        raise ValueError("invalid user_id")
    key = f"feat:v1:{user_id}"
    existing = store.get(key)
    if existing is not None and existing["event_ts"] > event_ts:
        return False
    store[key] = {"features": features, "event_ts": event_ts, "ttl_sec": ttl_sec}
    return True

store = {}
assert aggregate_recent_plays(
    [{"user_id": "u1", "ts": 100}, {"user_id": "u1", "ts": 400}, {"user_id": "u1", "ts": 500}],
    now_ts=400,
    window_sec=300,
) == {"u1": 1}
assert warm_cache_safe(store, "u1", {"plays": 5}, event_ts=200) is True
assert warm_cache_safe(store, "u1", {"plays": 2}, event_ts=150) is False
assert store["feat:v1:u1"]["features"]["plays"] == 5
```

Verify: replace MagicMock with a spec-enforced mock (autospec=True) or fake Redis integration test, test exact boundary timestamps (ts == cutoff and ts == now_ts), future timestamps, malformed user_ids, and out-of-order event_ts arrivals.

Pitfalls: inspect client method signatures against the real library (using autospec=True in mocks) rather than trusting green CI alone, and enforce identical half-open window bounds (cutoff, now_ts] across Spark offline jobs and online caches.

Follow-ups: how would you implement the atomic timestamp check in Redis so two concurrent Flink workers cannot interleave get and set?

Why this is likely: a recent Netflix Applied GenAI ML candidate report specifically described a technical screen reviewing a feature-pipeline PR whose unit tests all passed, with hidden logic and concurrency bugs (1Point3Acres Netflix report, medium confidence).

</details>

### Agentic trace debugging

<a id="q8"></a>

#### Q8. An online consumer AI agent saw P99 latency jump from 1.1s to 4.8s after a prompt and tool update, with zero 5xx errors in dashboards. Inspect the execution trace, identify the root causes, and write an automated trace auditor to catch them in CI.

Round: Coding onsite. AI policy: Not allowed. Type: Trace debug. Difficulty: Hard. Topic: Agentic observability and tail latency.

Production trace snippet:

```json
[
  {"step": 1, "tool": "llm_call", "prompt_tokens": 3200, "cached_prefix_tokens": 0, "latency_ms": 410},
  {"step": 2, "tool": "fetch_watch_history", "args": {"user_id": "u42"}, "downstream_status": "timeout", "returned_to_llm": [], "latency_ms": 800},
  {"step": 3, "tool": "llm_call", "prompt_tokens": 3350, "cached_prefix_tokens": 0, "latency_ms": 430},
  {"step": 4, "tool": "fetch_watch_history", "args": {"user_id": "u42"}, "downstream_status": "timeout", "returned_to_llm": [], "latency_ms": 800},
  {"step": 5, "tool": "llm_call", "prompt_tokens": 3510, "cached_prefix_tokens": 0, "latency_ms": 445},
  {"step": 6, "tool": "fetch_watch_history", "args": {"user_id": "u42"}, "downstream_status": "timeout", "returned_to_llm": [], "latency_ms": 800},
  {"step": 7, "tool": "llm_call", "prompt_tokens": 3680, "cached_prefix_tokens": 0, "latency_ms": 470}
]
```

<details>
<summary>Show answer</summary>

Task: diagnose why P99 latency quadrupled with zero 5xx errors from the structured execution trace, propose runtime fixes, and write a trace auditor to fail builds on these regressions.

What they grade: reading multi-step LLM traces quantitatively, connecting silent error swallowing to retry loops, spotting KV prefix-cache misses, and designing guardrails that fail gracefully within a latency budget.

Approach: three compounding bugs appear in the trace. First, fetch_watch_history timed out after 800ms, yet the tool wrapper swallowed the timeout and returned an empty list [] to the LLM. Because the model cannot tell a new user with no watch history apart from a backend failure, it retries the exact same call three times (2,400ms wasted) while dashboards still report 200 OK. Second, the orchestrator lacks a duplicate-tool-call guard and a tight step or wall-clock budget, allowing 7 steps totaling 4,155ms. Third, every llm_call shows cached_prefix_tokens = 0 despite a growing 3,200+ token prompt. A dynamic timestamp or request ID at the top of the system prompt busted KV prefix caching, forcing a full ~430ms prefill on every turn instead of a ~40ms cached prefill.

Raising a hard 500 error on the first timeout protects P99 latency, but it degrades the user experience whenever an optional personalization signal lags. Returning a structured typed error payload ({"status": "unavailable", "retryable": false}) paired with a per-turn latency budget and a static system-prompt prefix lets the model degrade gracefully in 1 to 2 turns (under 900ms total) while logging a degraded_tool metric. Structured error payloads plus prefix stabilization handle both reliability and latency.

Code:

```python
def audit_agent_trace(trace, max_steps=6):
    findings = []
    seen_calls = {}
    for ev in trace:
        if ev.get("tool") == "llm_call" and ev.get("cached_prefix_tokens", 0) == 0 and ev.get("prompt_tokens", 0) > 2000:
            findings.append(f"step {ev['step']}: prefix cache miss ({ev['prompt_tokens']} tokens re-prefilled)")
        if ev.get("tool") != "llm_call":
            sig = (ev.get("tool"), tuple(sorted(ev.get("args", {}).items())))
            seen_calls[sig] = seen_calls.get(sig, 0) + 1
            if seen_calls[sig] == 2:
                findings.append(f"step {ev['step']}: repeated identical tool call {sig[0]}")
            if ev.get("downstream_status") == "timeout" and ev.get("returned_to_llm") == []:
                findings.append(f"step {ev['step']}: timeout swallowed as empty list")
    if len(trace) > max_steps:
        findings.append(f"trace exceeded max_steps={max_steps} ({len(trace)} steps)")
    return findings

sample_trace = [
    {"step": 1, "tool": "llm_call", "prompt_tokens": 3200, "cached_prefix_tokens": 0, "latency_ms": 410},
    {"step": 2, "tool": "fetch_watch_history", "args": {"user_id": "u42"}, "downstream_status": "timeout", "returned_to_llm": [], "latency_ms": 800},
    {"step": 3, "tool": "llm_call", "prompt_tokens": 3350, "cached_prefix_tokens": 0, "latency_ms": 430},
    {"step": 4, "tool": "fetch_watch_history", "args": {"user_id": "u42"}, "downstream_status": "timeout", "returned_to_llm": [], "latency_ms": 800},
]
issues = audit_agent_trace(sample_trace, max_steps=3)
assert len(issues) == 6
assert any("prefix cache miss" in x for x in issues)
assert any("timeout swallowed" in x for x in issues)
assert any("repeated identical tool call" in x for x in issues)
```

Verify: run the auditor on healthy traces (confirming 0 findings), traces with a single non-repeated tool timeout, and traces with valid prefix cache hits.

Pitfalls: alert on degraded_tool counters and step-count P99 alongside HTTP 5xx so semantic degradation stays visible, and verify tokenizer boundary alignment after moving dynamic fields out of the system prompt so prefix cache blocks actually hit.

Follow-ups: how would you propagate a shared deadline across the LLM server and downstream gRPC tool calls so a late tool call cancels cleanly?

Why this is likely: the role explicitly covers online agentic infrastructure, low-latency LLM serving, and diagnosing subtle production regressions (role listing and Netflix TechBlog on agentic workflows, high confidence).

</details>

### ML and LLM systems design

<a id="q9"></a>

#### Q9. Design a unified real-time ML and LLM model serving platform capable of handling 1,000,000 RPS across classical rankers and generative models.

Round: System design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Unified inference platform.

<details>
<summary>Show answer</summary>

Task: architect a multi-tenant inference serving platform that supports both ultra-low-latency tabular/deep ranking models (under 10ms P99) and heavier GPU LLM workloads (under 300ms TTFT) under one control plane.

What they grade: clear separation of control plane and data plane, quantitative capacity math, deployment safety (shadowing, canarying, rollback), and knowing when to embed small models in-process to skip a network hop.

Approach: split the platform into three layers. First, a unified Model Registry and Control Plane packages models as immutable artifacts (ONNX, TorchScript, TensorRT-LLM, or vLLM configs) with declared SLA tiers, hardware profiles, and rollout policies. Second, a hybrid Data Plane provides two execution modes. Small CPU models needing sub-5ms P99 latency run via an in-process SDK (JNI/C++ runtime embedded in caller services), while large transformers and shared models run on a remote serving tier (gRPC gateways fronting Triton/vLLM GPU pools). Third, a Router and Telemetry layer handles prefix-aware LLM routing, dynamic micro-batching, per-tenant rate limits, and structured inference logging for replay and drift checks.

Numbers: at 1,000,000 RPS, assume 95% (950,000 RPS) are classical or deep rankers averaging 2ms on CPU and 5% (50,000 RPS) are LLM calls. At 2,500 RPS per CPU worker (60% target utilization), 950,000 RPS takes ~380 CPU replicas, or runs embedded in caller fleets with zero network hop. For 50,000 LLM RPS, an 8B model on an H100 sustaining 120 RPS with continuous batching needs ~420 H100 GPUs plus 20% failover headroom (~500 GPUs across 3 AWS regions).

Alternatives: routing 100% of models over remote gRPC simplifies governance but adds 2 to 5ms serialization and network overhead, breaking 1M RPS ranker budgets. Embedding every model in-process fails for 70B LLMs needing multi-GPU tensor parallelism. A unified control plane over both in-process CPU execution and remote GPU pools wins on latency and efficiency.

Risks: isolate noisy-neighbor GPU OOMs with per-tenant token budgets and dedicated SLA tiers. Catch feature-schema skew on rollout using typed Protobuf contracts and shadow diffing before shifting 1% canary load. Cut 30s+ cold starts by staging weights on local NVMe caches alongside warm standby pools.

Follow-ups: how do you run shadow traffic safely for non-deterministic LLMs without doubling GPU cost?

Why this is likely: Netflix's engineering blog published a dedicated architecture series on unified model serving at 1M RPS and in-house LLM serving with Triton and vLLM, matching the listing's core responsibilities (Netflix TechBlog and role listing, high confidence).

</details>

<a id="q10"></a>

#### Q10. Design a low-latency hybrid consumer experience combining a personalized recommender with an LLM response under a strict 250ms end-to-end budget.

Round: System design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Hybrid recommender and LLM serving.

<details>
<summary>Show answer</summary>

Task: design an end-to-end online architecture that serves personalized candidate rankings enriched by an LLM (for example, conversational discovery or personalized rationale) within 250ms perceived latency.

What they grade: realistic latency budgeting, deciding what is precomputed offline versus computed online, streaming TTFT optimization, and graceful degradation when the LLM tier slows down.

Approach: parallelize independent stages to fit the 250ms budget. On request arrival, run user-context hydration (online feature store and session events, 15ms) in parallel with candidate retrieval (ANN vector search and rule filters returning 500 candidates, 25ms). Score the 500 candidates with a fast ranker (30ms) to pick the top 15 titles. That leaves ~180ms for the LLM tier, which is too tight for full autoregressive decoding of 150 tokens from a huge model. Decouple ranking from generation by returning the ranked carousel at ~75ms while an 8B distilled model streams its first token (TTFT <= 120ms via KV prefix caching), or pre-generate static item summaries offline and use the online LLM for lightweight query parsing and top-10 reranking.

Numbers: the end-to-end budget totals 200ms P50 and ~245ms P95, split across edge and auth (15ms), parallel feature fetch and ANN retrieval (30ms), a deep ranker on 500 items (30ms), LLM prompt assembly and TTFT on an 8B FP8 model with an 80% prefix cache hit (110ms), and serialization (15ms). Offline precomputation of title summaries shrinks online prompts from 2,400 to 450 tokens, cutting prefill compute over 5x.

Alternatives: calling a 70B+ LLM synchronously to retrieve and rank from raw metadata takes 800 to 2,000ms and costs 20x more, missing the 250ms SLA. Pure classical ranking hits 50ms but fails on open-ended natural-language queries. A two-stage hybrid (fast classical ranker plus compact streaming LLM and offline enrichment) wins on quality and latency.

Risks: filter stale offline summaries through an online availability check after retrieval, ground every generated recommendation with constrained decoding or catalog-ID validation, and enforce a 180ms timeout on the LLM call so page render falls back to the ranked list during tail spikes.

Follow-ups: how do you keep user-level real-time play/skip events fresh in the ranking features within 5 seconds without overloading the feature store?

Why this is likely: the listing emphasizes leveraging LLMs to elevate consumer-facing experiences alongside real-time inference at scale, and Netflix's TechBlog details foundation models for personalized recommendations (role listing and Netflix TechBlog, high confidence).

</details>

<a id="q11"></a>

#### Q11. Design a multi-tenant GPU and CPU autoscaler and compute scheduler for mixed LLM prefill, autoregressive decode, and classical ML inference traffic.

Round: System design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: GPU scheduling and autoscaling.

<details>
<summary>Show answer</summary>

Task: design an autoscaling and scheduling system that maximizes GPU utilization across heterogeneous workloads while protecting P99 TTFT and inter-token latency (ITL) during diurnal traffic peaks.

What they grade: understanding why CPU/GPU utilization metrics alone fail for LLMs, choosing queue-depth and KV-cache-pressure signals, handling multi-minute GPU cold starts, and isolating workloads by bottleneck.

Approach: isolate pools into compute-bound prefill, memory-bandwidth-bound decode, and classical ML tiers. Drive scaling from leading saturation signals: pending token queue depth, KV cache block utilization, and P95 TTFT and ITL headroom. Pair reactive scale-out (triggering when KV utilization crosses 75% or queue wait exceeds 20ms) with predictive diurnal scaling 20 minutes ahead of prime-time peaks so GPUs are warm before demand hits. Speed up cold starts via local NVMe weight caches, slim images, and a small warm standby buffer.

Numbers: pulling 140GB weights over a 10 Gbps link takes ~125s plus ~30s for CUDA graph capture (~2.5 minutes). If load jumps 30% in 60s during a live event, reactive scaling alone drops requests. Pre-staging weights on NVMe (6 GB/s) cuts load time to ~25s, and predictive scaling 15 minutes ahead absorbs the ramp without SLA breaches.

Alternatives: scaling on average GPU SM utilization fails because decode saturates HBM bandwidth and KV cache at 35% SM utilization, causing queueing while the autoscaler thinks nodes are idle. Over-provisioning peak capacity 24/7 wastes 40 to 60% of GPU spend. Predictive plus KV-pressure autoscaling with isolated pools wins on cost and tail latency.

Risks: dampen autoscaler thrashing with asymmetric cooldowns (30s scale-up and 10m scale-down), preserve prefix-cache hit rates across scale-out using consistent-hashing prefix-aware routing, and catch GPU XID faults early with active health probes that trigger automated cordon and drain.

Follow-ups: how would you backfill idle off-peak inference GPUs with offline batch embedding or evaluation jobs without hurting live traffic when evening demand returns?

Why this is likely: the listing calls out distributed computing, serving optimization, and inference acceleration at web scale, and Netflix's TechBlog highlights Triton/vLLM scaling challenges across mixed workloads (role listing and Netflix TechBlog, high confidence).

</details>

<a id="q12"></a>

#### Q12. Design an online agentic orchestration infrastructure with OS-level sandboxing, per-agent identity, tool-call budgets, and end-to-end telemetry.

Round: System design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Agentic infrastructure.

<details>
<summary>Show answer</summary>

Task: architect a production runtime for autonomous multi-step AI agents that execute code or call internal APIs safely, stay within cost and latency budgets, and support full replay and auditing.

What they grade: security isolation boundaries, least-privilege identity, bounded execution loops, actor-critic verification patterns, and deterministic observability.

Approach: build around four components. First, a stateful Orchestrator runs a bounded plan-act-verify loop with hard caps on steps, wall-clock time, token spend, and duplicate tool calls, plus a critic verifier before high-impact mutations. Second, a Sandboxed Execution Tier runs model-generated code in Firecracker microVMs or gVisor containers with read-only filesystems, cgroups limits, and default-deny egress through an allowlisted proxy. Third, an Identity and Policy Gateway mints short-lived OAuth/mTLS tokens scoped to the intersection of user and agent permissions (replacing static root keys), requiring human approval for destructive actions. Fourth, OpenTelemetry spans capture prompts, KV hits, tool payloads, and policy decisions for deterministic replay.

Numbers: warm-pooled microVM snapshots resume in 50 to 120ms with ~5 MiB overhead, packing 100+ isolated sandboxes per 64-core host. Capping sessions at 6 steps, 4,000 tokens per turn, and 15s wall-clock bounds worst-case cost and stops tool loops.

Alternatives: running generated code in a Python subprocess with AST filters is fast (5ms) but can be escaped via dynamic imports, risking lateral movement. Dedicated full VMs per request add 10 to 30s boot latency. Warm-pooled microVMs with scoped per-request identity win on security and latency.

Risks: defend against prompt injection in tool outputs by separating data from instructions, validating tool arguments against JSON schemas, and enforcing egress policies. Record full tool outputs in telemetry so CI replays agent trajectories deterministically.

Follow-ups: how do you decide which tool calls can be safely parallelized inside a single agent turn versus serialized?

Why this is likely: the job listing explicitly lists agentic orchestration and online agentic infrastructure as key areas, and Netflix's TechBlog published work on multi-agent actor-critic workflows with sandboxed execution (role listing and Netflix TechBlog, high confidence).

</details>

### Evaluation and inference internals

<a id="q13"></a>

#### Q13. Design and calibrate an LLM-as-a-Judge evaluation pipeline to gate prompt, retrieval, and model changes before production rollout. Include a working check for human agreement and position bias.

Round: System design. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: LLM evaluation and calibration.

<details>
<summary>Show answer</summary>

Task: design an automated evaluation pipeline using LLM judges that stays aligned with human experts, detects judge bias, and enforces statistical regression gates in CI/CD.

What they grade: rubric decomposition, human golden-set calibration (Cohen's kappa, not just raw accuracy), mitigating position and verbosity biases, and treating judge prompts as versioned artifacts.

Approach: calibrate every LLM judge against a stratified human-labeled golden set (300 to 500 examples covering common queries, edge cases, and safety or hallucination traps) before deployment. Use binary or 3-point atomic rubric checks (groundedness, completeness, policy compliance) with short evidence citations in place of vague 1-to-10 holistic scores. For pairwise A/B comparisons, run every pair in both orders (A then B, and B then A) to measure position bias; mark inconsistent flips as ties or route them to human audit. Measure Cohen's kappa (chance-corrected agreement) against human labels, because imbalanced classes (for example, a 95% pass rate) make an always-pass judge look 95% accurate while having kappa = 0.0. Ship changes only when the calibrated judge hits kappa >= 0.70 on the golden set, position consistency >= 0.90, and no statistically significant regression on any critical slice.

Pure human evaluation for every prompt or model tweak delivers gold-standard accuracy, but it takes days and costs too much to run on every PR. Uncalibrated LLM judges or surface metrics like BLEU and ROUGE are fast, yet they drift when models grow more verbose or stylistically similar to the judge. Calibrated, bias-checked LLM judges backed by periodic human audits balance iteration speed and reliability.

Code:

```python
def cohens_kappa(y_true, y_pred):
    n = len(y_true)
    if n == 0 or n != len(y_pred):
        raise ValueError("mismatched non-empty lists required")
    p_o = sum(a == b for a, b in zip(y_true, y_pred)) / n
    labels = set(y_true) | set(y_pred)
    p_e = sum((y_true.count(c) / n) * (y_pred.count(c) / n) for c in labels)
    return 1.0 if p_e == 1.0 else (p_o - p_e) / (1.0 - p_e)

def position_consistency(ab_votes, ba_votes):
    flip = {"A": "B", "B": "A", "tie": "tie"}
    consistent = sum(a == flip[b] for a, b in zip(ab_votes, ba_votes))
    return consistent / len(ab_votes)

k = cohens_kappa([1, 1, 0, 0, 1, 0, 1, 0], [1, 1, 0, 0, 1, 1, 1, 0])
assert 0.70 < k < 0.80
assert position_consistency(["A", "B", "tie", "A"], ["B", "A", "tie", "A"]) == 0.75
```

Verify: test an always-pass judge on a 90/10 imbalanced dataset (confirm kappa == 0.0), test perfect agreement (kappa == 1.0), and test a judge that always picks slot A (position_consistency == 0.0).

Pitfalls: pick a different model family for the judge than the generator to reduce self-preference bias, and isolate the golden evaluation set from prompt few-shot examples so calibration stays valid.

Follow-ups: how do you detect judge drift over time if the underlying judge model version is updated or traffic distribution shifts?

Why this is likely: Netflix's engineering blog published a detailed post on building trustworthy LLM-as-a-Judge pipelines with calibration and bias controls, and eval design is a core AI/ML engineering skill (Netflix TechBlog, high confidence).

</details>

<a id="q14"></a>

#### Q14. Compute exact KV cache memory per token for a 70B-class GQA transformer, determine maximum concurrent sequences on 2x 80GB GPUs, and explain when to disaggregate prefill and decode workers.

Round: System design. AI policy: Not allowed. Type: Concept plus code. Difficulty: Hard. Topic: LLM inference internals and sizing.

<details>
<summary>Show answer</summary>

Task: derive the KV cache memory formula, compute exact concurrency headroom under tensor parallelism, and analyze when prefill-decode disaggregation beats colocated continuous batching.

What they grade: exact first-principles memory math (including GQA KV heads vs query heads), recognizing memory-capacity vs compute bottlenecks, and quantitative reasoning on TTFT vs ITL interference.

Approach: for each token, the KV cache stores both Keys and Values (factor of 2) across all transformer layers, using the number of key-value heads under Grouped-Query Attention, times head_dim, times bytes_per_elem. For a 70B-class GQA model with 80 layers, 8 KV heads, head_dim = 128, and FP16 (2 bytes), each token consumes 2 * 80 * 8 * 128 * 2 = 327,680 bytes (320 KiB/token). At a 4,096-token context length, one sequence needs 1.25 GiB of KV cache. On 2x 80GB GPUs (160 GiB total) with 140 GiB in FP16 weights and 8 GiB reserved for activations and CUDA graphs, only 12 GiB remains for KV cache, capping concurrency at floor(12 / 1.25) = 9 full-length sequences. Quantizing weights to FP8 (70 GiB) frees 70 GiB more for KV cache, raising capacity from 9 to 65 concurrent sequences (over 7x higher throughput).

Colocated continuous batching (vLLM or TensorRT-LLM with chunked prefill) is simpler to operate and skips cross-node KV transfer, which makes it the better fit for short prompts (under 1,000 tokens) or moderate traffic. Disaggregated prefill and decode places compute-bound prefill on dedicated replicas and streams KV cache blocks over RDMA/NVLink to memory-bandwidth-bound decode replicas. When long prompts (8k+ tokens) arrive alongside active decode streams, colocated prefill stalls decode ITL by 100ms+; disaggregation isolates TTFT and ITL independently and wins at large scale with long contexts.

Code:

```python
def kv_cache_bytes_per_token(num_layers, num_kv_heads, head_dim, bytes_per_elem=2):
    return 2 * num_layers * num_kv_heads * head_dim * bytes_per_elem

def max_concurrent_seqs(gpu_mem_gb, model_weights_gb, overhead_gb, seq_len, num_layers, num_kv_heads, head_dim, bytes_per_elem=2):
    avail_bytes = (gpu_mem_gb - model_weights_gb - overhead_gb) * (1 << 30)
    per_seq = kv_cache_bytes_per_token(num_layers, num_kv_heads, head_dim, bytes_per_elem) * seq_len
    return max(0, int(avail_bytes // per_seq))

bpt = kv_cache_bytes_per_token(80, 8, 128, 2)
assert bpt == 327680
assert max_concurrent_seqs(160, 140, 8, 4096, 80, 8, 128, 2) == 9
assert max_concurrent_seqs(160, 70, 8, 4096, 80, 8, 128, 2) == 65
```

Verify: check FP8 KV cache (bytes_per_elem=1 doubles concurrency), verify zero concurrency when weights plus overhead exceed GPU memory, and verify MHA vs GQA head-count sensitivity.

Pitfalls: multiply by KV heads (8) on GQA models rather than query heads (64), which overestimates memory by 8x, and reserve explicit headroom for activations and CUDA graphs so traffic bursts stay inside GPU memory.

Follow-ups: how does PagedAttention eliminate internal KV cache fragmentation, and how does KV block sharing work with system-prompt prefix caching?

Why this is likely: the listing calls out LLM serving runtimes and inference acceleration, and Netflix's engineering blog covers Triton and vLLM optimization for in-house LLM serving (role listing and Netflix TechBlog, high confidence).

</details>

### Culture Memo and AI judgment

<a id="q15"></a>

#### Q15. Tell me about a time you caught a subtle defect in an AI-generated code change or production ML system, owned the decision as the Informed Captain, and changed team practice so it would not recur.

Round: Culture Memo. AI policy: Not allowed. Type: Behavioral. Difficulty: Medium. Topic: Informed Captain and AI verification.

<details>
<summary>Show answer</summary>

Task: deliver a concrete, candid STAR story showing independent judgment, high technical bar, direct feedback, and durable engineering process improvement without waiting for committee sign-off.

What they grade: ownership under Netflix's Informed Captain model (seeking dissenting context, making the call, owning the outcome), rigorous verification of AI-assisted work, and non-defensive candor.

Approach: structure the answer with concrete facts and numbers. Situation: while migrating a real-time ranking feature pipeline to a new async client, a teammate (or I) used an AI coding assistant to generate the retry and timeout wrapper. The PR passed all unit tests and looked clean in review. Task: ship the migration while holding P99 serving latency flat and preserving feature freshness. Action: before merging, I ran a 15-minute shadow replay against 100,000 production requests and inspected tail-latency histograms. P99 spiked from 18ms to 95ms because the generated code defaulted to an unbounded connection pool and swallowed timeout exceptions as empty feature vectors, degrading model quality with no alerts. I gathered quick input from the on-call SRE and research partner, then as Informed Captain blocked the rollout, replaced the wrapper with a bounded semaphore and explicit degraded-feature metrics, and gave direct, respectful feedback to the author. Result: the fixed migration shipped two days later with P99 latency flat at 17ms and zero silent fallbacks. Afterward, I added a mandatory shadow-diff check and autospec mock linting to the team's PR template so every error path gets exercised before merge.

Pitfalls: anchor the story in concrete numbers, own the verification gap directly, and show how you gathered context and made the technical call yourself as Informed Captain.

Follow-ups: what dissenting feedback did you seek before blocking the rollout, and how did you avoid slowing down the team's velocity with the new PR check?

Why this is likely: Netflix's Culture Memo and Director/Hiring Manager rounds heavily weight Informed Captain decision-making, candor, and engineering judgment on high-impact systems (Netflix Culture Memo and candidate guides, high confidence).

</details>

## Prep checklist

- [ ] Solve 15 to 20 medium algorithmic problems in a plain Python or JVM editor (autocomplete off), focusing on binary search on answer, topological sort, heaps, and sliding windows.
- [ ] Build from scratch a thread-safe TTL plus LRU cache and a token-budget micro-batcher, writing deterministic unit tests with injected monotonic clocks.
- [ ] Review 3 unfamiliar pull requests or AI-generated snippets to spot hallucinated APIs, boundary skew, unvalidated keys, and concurrency races.
- [ ] Practice reading multi-step JSON agent traces to spot swallowed timeouts, retry loops, and KV prefix cache misses.
- [ ] Review Netflix TechBlog posts on unified model serving at 1M RPS, in-house LLM serving with Triton and vLLM, and LLM-as-a-Judge evaluation.
- [ ] Practice deriving KV cache memory, GPU throughput, and P99 latency budgets on paper for 8B and 70B GQA models.
- [ ] Prepare two 45-minute system designs covering a unified real-time ML/LLM serving platform and an online agentic orchestration layer with sandboxing and tool budgets.
- [ ] Review Cohen's kappa, position-bias swap testing, and statistical regression gating for automated LLM evaluation pipelines.
- [ ] Read the Netflix Culture Memo and prepare 3 candid stories covering Informed Captain judgment, cross-functional disagreement with research partners, and a production incident you owned.
- [ ] Confirm with your recruiter which coding language is expected, whether the technical screen is live coding or a PR review, and whether AI tools are permitted in any round.

## Sources

- https://jobs.netflix.com/culture
- https://jobs.netflix.com/careers/engineering
- https://netflixtechblog.com/demystifying-interviewing-for-backend-engineers-netflix-aceb26a83495
- https://netflixtechblog.com/in-house-llm-serving-at-netflix-a5a8e799ea2c
- https://netflixtechblog.com/inference-in-netflixs-model-serving-from-classical-ml-to-llms-28ba6b9b08f1
- https://netflixtechblog.com/the-lifecycle-of-llm-as-a-judge-building-aligning-and-monitoring-at-scale-c95bd8283508
- https://netflixtechblog.com/foundation-model-for-personalized-recommendation-1a0bd8e02d39
- https://netflixtechblog.com/a-human-augmenting-agentic-workflow-for-causal-inference-4623f0a9c5af
- https://netflixtechblog.com/state-of-routing-in-model-serving-16e22fe18741
- https://www.glassdoor.com/Interview/Netflix-Machine-Learning-Engineer-Interview-Questions-EI_IE11891.0,7_KO8,33.htm
- https://trueinterview.io/study/netflix-machine-learning-engineer-interview-process
- https://thita.ai/interviews/netflix/senior
- https://www.1point3acres.com/interview/company/netflix
- https://www.1point3acres.com/interview/thread/1192051
- https://www.1point3acres.com/interview/thread/1195302
- https://prepare.sh/articles/netflix-interview-process-2026
- https://github.com/liquidslr/leetcode-company-wise-problems/blob/main/Netflix/3.%20Six%20Months.csv (crowd-reported LeetCode company tags, 6 months, low confidence)
