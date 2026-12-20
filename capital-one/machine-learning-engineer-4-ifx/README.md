# Capital One: Machine Learning Engineer 4 - Intelligent Foundations and Experiences (IFX)

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

This loop combines Capital One's official AI and machine learning interview guide, Capital One engineering posts on distributed compute and LLM guardrails, and recent candidate reports for experienced Machine Learning Engineer roles. Confirm the exact coding format with your recruiter before Power Day because teams are actively transitioning between classic live coding and the Claude Code agentic round.

1. Recruiter screen (about 30 minutes, virtual). Background, ML production scope, team alignment, and process logistics. AI: not relevant.
2. Online coding assessment (70 minutes, virtual on CodeSignal, 10 days to start). Four data structures and algorithms problems graded pass/fail, proctored with screen share and camera recording. AI: not allowed.
3. Hiring manager pre-screen (30 minutes, virtual, conditional). Deep dive on project ownership, technical trade-offs, and team fit; listed on Capital One's official AI and ML page, though some recent MLE loops move directly from the online assessment to Power Day. AI: not relevant.
4. Power Day: Technical coding and ML depth, or Agentic AI coding (60 minutes, virtual on Zoom and CodeSignal). Either 30 minutes of live coding in CodeSignal plus 30 minutes of ML fundamentals and deployment depth, or the newer Agentic AI coding round (20 minutes to fix a bug and 20 minutes to build a feature in an unfamiliar multi-file app with Claude Code). AI: not allowed in classic live coding; Claude Code provided in the agentic variant.
5. Power Day: ML system design (60 minutes, virtual on Zoom). End-to-end ML or LLM infrastructure design tailored to the hiring team, covering distributed training/data pipelines, serving latency, guardrails, and monitoring. AI: not allowed.
6. Power Day: Technical case study (60 minutes, virtual on Zoom). Interviewer-led business and code case around a public Capital One product such as virtual card numbers or an AI chatbot: product trade-offs, manual rule evaluation, and debugging non-runnable code. AI: not allowed.
7. Power Day: Behavioral and job fit (60 minutes, virtual on Zoom). Structured STAR round carrying equal weight with the other three Power Day sessions, covering challenging the status quo, delivery under constraints, holistic thinking, and how you verify AI tools. AI: not relevant.

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | Implement a sliding-window TransactionWindowTracker returning top K active... | Classic algorithm | Online Coding Assessment | Not allowed | Medium |
| [Q2](#q2) | Merge GPU reservation intervals and find all gaps of at least min_duration... | Classic algorithm | Power Day - Technical Coding & ML Depth | Not allowed | Medium |
| [Q3](#q3) | A multi-file payments service posts duplicate refunds and leaks merchant... | Debug | Power Day - Technical Coding & ML Depth | Provided (Claude Code) | Medium |
| [Q4](#q4) | Extend an existing payments service with partial refunds and a risk hook... | Build | Power Day - Technical Coding & ML Depth | Provided (Claude Code) | Medium |
| [Q5](#q5) | Review an AI-generated PyTorch shard loader and Redis embedding cache for... | Review | Power Day - Technical Coding & ML Depth | Provided (Claude Code) | Medium |
| [Q6](#q6) | Virtual card case: weigh trade-offs, trace rules, debug non-runnable code... | Debug | Power Day - Technical Case Study | Not allowed | Medium |
| [Q7](#q7) | Optimize a Python cosine-similarity lookup service exceeding its 50 ms p99... | Optimize | Power Day - Technical Case Study | Not allowed | Medium |
| [Q8](#q8) | Design a multi-tenant Kubernetes platform for gang-scheduled Ray and Spark... | Design | Power Day - ML System Design | Not allowed | Hard |
| [Q9](#q9) | Design a real-time card fraud scoring service under a 50 ms p99 latency... | Design | Power Day - ML System Design | Not allowed | Hard |
| [Q10](#q10) | Design an enterprise LLM gateway with dynamic policy guardrails under... | Design | Power Day - ML System Design | Not allowed | Hard |
| [Q11](#q11) | Debug 3 agent execution traces where 22 percent of sessions loop or fail... | Trace debug | Power Day - Technical Coding & ML Depth | Not allowed | Hard |
| [Q12](#q12) | Design an evaluation and regression gate for a 0.4 percent base-rate... | Concept plus code | Power Day - Technical Coding & ML Depth | Not allowed | Medium |
| [Q13](#q13) | Diagnose a 4-point PR-AUC drop after launch and code feature-impact and... | Concept plus code | Power Day - Technical Coding & ML Depth | Not allowed | Medium |
| [Q14](#q14) | Implement numerically stable top-p nucleus sampling with temperature and... | Concept plus code | Power Day - Technical Coding & ML Depth | Not allowed | Medium |
| [Q15](#q15) | Tell me about a time you challenged a team process or caught an AI defect... | Behavioral | Power Day - Behavioral & Job Fit | Not allowed | Medium |

### Classic coding rounds (no AI, as at Capital One OA and classic live coding)

<a id="q1"></a>

#### Q1. (Online assessment, no AI) Given a stream of card transactions, implement TransactionWindowTracker supporting record(account_id, ts, amount_cents) and top_active(k, now, window_sec) returning the k accounts with the highest transaction count in (now - window_sec, now], breaking ties by total amount descending then account_id ascending.

Round: Online Coding Assessment. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Stateful simulation, sliding window, hashing.
Related practice: [Simple Bank System](https://leetcode.com/problems/simple-bank-system/) (Medium), [Design Memory Allocator](https://leetcode.com/problems/design-memory-allocator/) (Medium).

<details>
<summary>Show answer</summary>

Task: Build a stateful tracker for an online assessment where timestamps arrive in non-decreasing order and hidden tests stress large windows and high query counts.

What they grade: Correct sliding-window eviction boundaries, exact tie-breaking rules, O(1) amortized record ingestion, and passing strict time limits on hidden tests.

Approach: Two alternatives exist. Storing all transactions in a list and scanning from the back on every query takes O(N) per call and times out when queries are frequent. Maintaining a balanced tree ordered by (count, amount, account_id) gives O(log A) updates and O(k) queries, but Python has no built-in ordered tree and hand-rolling one under a 70-minute clock is error-prone. A cleaner practical choice is a FIFO deque of `(ts, account_id, amount_cents)` paired with two hash maps (`counts` and `totals`) that stay updated on append and lazy expiration. Evicting expired events runs in amortized O(1) per event because each record enters and leaves the deque once. For `top_active`, `heapq.nsmallest` over active accounts takes O(A log k) where A is the number of active accounts in the window, avoiding a full O(A log A) sort when k is small. Using integer cents eliminates floating-point drift on tie-breaks.

Code:
```python
from collections import defaultdict, deque
import heapq

class TransactionWindowTracker:
    def __init__(self):
        self.events = deque()
        self.counts = defaultdict(int)
        self.totals = defaultdict(int)

    def _evict(self, now: int, window_sec: int) -> None:
        cutoff = now - window_sec
        while self.events and self.events[0][0] <= cutoff:
            _, acct, amt = self.events.popleft()
            self.counts[acct] -= 1
            self.totals[acct] -= amt
            if self.counts[acct] == 0:
                del self.counts[acct]
                del self.totals[acct]

    def record(self, account_id: str, ts: int, amount_cents: int) -> None:
        self.events.append((ts, account_id, amount_cents))
        self.counts[account_id] += 1
        self.totals[account_id] += amount_cents

    def top_active(self, k: int, now: int, window_sec: int) -> list[str]:
        self._evict(now, window_sec)
        if k <= 0 or not self.counts:
            return []
        ranked = heapq.nsmallest(
            k,
            self.counts.keys(),
            key=lambda a: (-self.counts[a], -self.totals[a], a),
        )
        return ranked

t = TransactionWindowTracker()
t.record("a2", 10, 500)
t.record("a1", 12, 500)
t.record("a3", 15, 900)
t.record("a1", 20, 200)
assert t.top_active(2, 20, 10) == ["a1", "a3"]
assert t.top_active(3, 25, 10) == ["a1"]
t.record("a4", 26, 300)
t.record("a5", 26, 300)
assert t.top_active(3, 26, 10) == ["a4", "a5", "a1"]
print("Q1 ok")
```

Verify: Test boundary timestamp `ts == now - window_sec` (excluded by half-open interval), `k == 0`, `k` larger than active accounts, empty window after full expiration, and three-way tie-breaking across count, amount, and account ID.

Pitfalls:
- Delete zero-count keys from `counts` and `totals` on eviction so stale accounts stay out of `top_active`.
- Store transaction amounts in integer cents to keep tie-breaking exact.
- Evict with `<= cutoff` to match the half-open `(now - window_sec, now]` window.

Follow-ups: How would you handle out-of-order timestamps? Replace the deque with a min-heap keyed by `ts`, moving eviction to O(log N) per event.

Why this is likely: Capital One's official AI and ML interview guide specifies a 70-minute, 4-question CodeSignal DSA assessment, and recent MLE Glassdoor reports explicitly name stateful request/event tracking problems (high confidence).

</details>

<a id="q2"></a>

#### Q2. (Power Day live coding, no AI) Given a list of existing GPU cluster reservations and scheduled maintenance windows as [start, end) integer intervals inside [0, horizon), return all free contiguous gaps of length at least min_duration where a gang-scheduled training job can run.

Round: Power Day - Technical Coding & ML Depth. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Intervals, sorting, sweep line.
Related practice: [Merge Intervals](https://leetcode.com/problems/merge-intervals/) (Medium), [Block Placement Queries](https://leetcode.com/problems/block-placement-queries/) (Hard).

<details>
<summary>Show answer</summary>

Task: Merge two sets of blocked intervals within `[0, horizon)` and output every free gap `[s, e)` satisfying `e - s >= min_duration`.

What they grade: Clean interval clamping, O(N log N) sorting and linear merge, handling touching or empty intervals, and clear explanation under a 30-minute coding clock.

Approach: Two alternatives exist. A boolean timeline array of length `horizon` marks blocked minutes in O(N + H) time, which fails immediately when `horizon` is in milliseconds or Unix epoch seconds (for example 10^9). Sorting all blocked intervals by start time and merging overlaps runs in O(N log N) time and O(N) space regardless of coordinate scale. First clamp every reservation and maintenance interval to `[0, horizon)` and discard any with `start >= end` so out-of-bounds noise cannot corrupt the sweep. Sort the combined blocked intervals, merge overlapping or adjacent segments (`start <= cur_end`), and track a cursor starting at `0`. Each time the next merged block starts after `cursor`, the gap `[cursor, start)` is free; emit it if `start - cursor >= min_duration`. After the loop, check the trailing gap `[cursor, horizon)`.

Code:
```python
def find_training_gaps(
    reservations: list[tuple[int, int]],
    maintenance: list[tuple[int, int]],
    horizon: int,
    min_duration: int,
) -> list[tuple[int, int]]:
    if horizon <= 0 or min_duration <= 0 or min_duration > horizon:
        return []
    blocked = []
    for s, e in list(reservations) + list(maintenance):
        cs, ce = max(0, s), min(horizon, e)
        if cs < ce:
            blocked.append((cs, ce))
    if not blocked:
        return [(0, horizon)]
    blocked.sort()
    gaps = []
    cursor = 0
    for s, e in blocked:
        if s > cursor and s - cursor >= min_duration:
            gaps.append((cursor, s))
        if e > cursor:
            cursor = e
    if horizon - cursor >= min_duration:
        gaps.append((cursor, horizon))
    return gaps

assert find_training_gaps([(10, 30), (20, 40)], [(50, 60)], 100, 10) == [(0, 10), (40, 50), (60, 100)]
assert find_training_gaps([(0, 100)], [], 100, 1) == []
assert find_training_gaps([(-5, 15), (90, 150)], [(15, 25)], 100, 20) == [(25, 90)]
assert find_training_gaps([], [], 50, 50) == [(0, 50)]
print("Q2 ok")
```

Verify: Test empty inputs, intervals completely outside `[0, horizon)`, touching intervals like `(0, 15)` and `(15, 25)` (no zero-length gap emitted), fully blocked horizon, and exact boundary `gap == min_duration`.

Pitfalls:
- Clamp every input interval to `[0, horizon)` before sorting.
- Advance `cursor` with `max(cursor, e)` so nested shorter intervals preserve the outer end time.
- Emit gaps only against the running merged cursor.

Follow-ups: What if you have `C` identical GPU nodes and a job needs `m` nodes simultaneously? Switch to a sweep-line event list of `(time, +nodes)` and `(time, -nodes)` sorted by time, emitting spans where `C - active >= m`.

Why this is likely: Capital One's official AI and ML guide describes a 30-minute CodeSignal live coding segment inside Power Day, and interval/sweep problems appear frequently in Capital One's recent coding reports (high confidence).

</details>

### Agentic AI coding and code review (Claude Code provided)

<a id="q3"></a>

#### Q3. (Power Day agentic coding, AI assistant allowed with Claude Code) You open a multi-file payments service in CodeSignal with a bug report: concurrent retries post duplicate refunds, and merchants can see other merchants' transactions. Reproduce both bugs, fix them in 20 minutes using Claude Code, and verify the diff.

Round: Power Day - Technical Coding & ML Depth. AI policy: Provided (Claude Code). Type: Debug. Difficulty: Medium. Topic: Multi-file debugging, idempotency, tenant isolation.

<details>
<summary>Show answer</summary>

Task: Given the service tree (`README.md`, `payments/store.py`, `payments/service.py`, `payments/api.py`, `tests/test_refunds.py`) and the excerpt below, fix duplicate refunds under retries and cross-merchant data leakage while narrating your reasoning and checking every AI edit.

Starting artifact (`payments/service.py`):
```python
class RefundService:
    def __init__(self, store):
        self.store = store
        self.refunds = {}  # refund_id -> record

    def list_transactions(self, merchant_id: str, status: str | None = None):
        rows = self.store.all_transactions()
        if status:
            return [r for r in rows if r["status"] == status]
        return [r for r in rows if r["merchant_id"] == merchant_id]

    def create_refund(self, merchant_id: str, tx_id: str, idempotency_key: str, amount_cents: int):
        tx = self.store.get_tx(tx_id)
        if not tx or amount_cents <= 0:
            raise ValueError("invalid refund")
        if tx["refunded_cents"] + amount_cents > tx["amount_cents"]:
            raise ValueError("exceeds charge")
        tx["refunded_cents"] += amount_cents
        rid = f"rf_{len(self.refunds) + 1}"
        self.refunds[rid] = {"id": rid, "tx_id": tx_id, "amount_cents": amount_cents}
        return self.refunds[rid]
```

What they grade: Reading the README and reproducing first, writing a scoped prompt targeting one bug at a time, inspecting the AI diff for tenant and concurrency defects, and running tests.

Approach: In CodeSignal's agentic round, built-in Claude Code can be slow, so spend the first two minutes reading `README.md`, running `pytest`, and isolating both bugs yourself. First, `list_transactions` skips the `merchant_id` filter whenever `status` is truthy, leaking every merchant's records. Second, `create_refund` ignores `idempotency_key`, omits the `tx["merchant_id"] == merchant_id` ownership check, and lacks synchronization around the check-then-increment step. Give Claude Code one scoped prompt per bug naming the exact file, method, and invariants: apply the tenant filter before the status filter, scope idempotency by `(merchant_id, idempotency_key)` under a lock, return the existing refund on an identical retry, and raise on payload mismatch. While Claude runs, walk the interviewer through your hypothesis and two locking options: a coarse service-wide lock (simple, lower throughput) versus per-key locking or a database unique constraint on `(merchant_id, idempotency_key)` with an atomic conditional update (chosen for horizontal scale in production). In diff review, catch and fix a common wrong AI output: Claude's first draft keyed idempotency solely by `idempotency_key` without `merchant_id` and stored it in a module-global dict, which would collide across tenants and break multi-instance tests. Move the key to `(merchant_id, idempotency_key)` on the instance or store and enforce `tx["merchant_id"] == merchant_id`.

Code:
```python
import threading

class FixedRefundService:
    def __init__(self, store):
        self.store = store
        self._lock = threading.Lock()
        self._idem = {}  # (merchant_id, idempotency_key) -> (tx_id, amount_cents, record)
        self._seq = 0

    def list_transactions(self, merchant_id: str, status: str | None = None):
        rows = [r for r in self.store.all_transactions() if r["merchant_id"] == merchant_id]
        if status is not None:
            rows = [r for r in rows if r["status"] == status]
        return rows

    def create_refund(self, merchant_id: str, tx_id: str, idempotency_key: str, amount_cents: int):
        if amount_cents <= 0 or not idempotency_key:
            raise ValueError("invalid refund")
        key = (merchant_id, idempotency_key)
        with self._lock:
            if key in self._idem:
                prev_tx, prev_amt, rec = self._idem[key]
                if prev_tx != tx_id or prev_amt != amount_cents:
                    raise ValueError("idempotency key reused with different payload")
                return rec
            tx = self.store.get_tx(tx_id)
            if not tx or tx["merchant_id"] != merchant_id:
                raise PermissionError("transaction not found for merchant")
            if tx["refunded_cents"] + amount_cents > tx["amount_cents"]:
                raise ValueError("exceeds charge")
            tx["refunded_cents"] += amount_cents
            self._seq += 1
            rec = {"id": f"rf_{self._seq}", "tx_id": tx_id, "merchant_id": merchant_id, "amount_cents": amount_cents}
            self._idem[key] = (tx_id, amount_cents, rec)
            return rec

class MemStore:
    def __init__(self, txs):
        self._txs = {t["id"]: dict(t) for t in txs}
    def all_transactions(self):
        return list(self._txs.values())
    def get_tx(self, tx_id):
        return self._txs.get(tx_id)

store = MemStore([
    {"id": "t1", "merchant_id": "m1", "status": "settled", "amount_cents": 1000, "refunded_cents": 0},
    {"id": "t2", "merchant_id": "m2", "status": "settled", "amount_cents": 2000, "refunded_cents": 0},
])
svc = FixedRefundService(store)
assert [r["id"] for r in svc.list_transactions("m1", status="settled")] == ["t1"]
r1 = svc.create_refund("m1", "t1", "k1", 400)
r2 = svc.create_refund("m1", "t1", "k1", 400)
assert r1["id"] == r2["id"] and store.get_tx("t1")["refunded_cents"] == 400
print("Q3 ok")
```

Verify: Run tests for `list_transactions` with and without `status`, concurrent threads submitting the same `idempotency_key`, reusing an `idempotency_key` with a different amount, and `m2` attempting to refund `m1`'s transaction.

Pitfalls:
- Audit Claude's patch line by line and verify cross-tenant authorization on `create_refund` before running tests.
- Narrate your hypothesis, locking trade-offs, and test plan while Claude generates code.

Follow-ups: How do you guarantee idempotency across multiple Kubernetes pods? Persist `(merchant_id, idempotency_key)` with a unique index in the relational database inside the same transaction that updates `refunded_cents`.

Why this is likely: A recent experienced Capital One MLE Power Day report specifically described an agentic coding round in CodeSignal with Claude Code on a payments app featuring a merchant visibility bug and refunds (medium-to-high confidence).

</details>

<a id="q4"></a>

#### Q4. (Power Day agentic coding, AI assistant allowed with Claude Code) After a workspace reset on the same payments repo, you have 20 minutes to add a partial-refund eligibility endpoint that applies a tiered fee rule and emits a risk-scoring event when cumulative refunds exceed 30 percent of a merchant's 7-day volume.

Round: Power Day - Technical Coding & ML Depth. AI policy: Provided (Claude Code). Type: Build. Difficulty: Medium. Topic: Feature build, business rules, AI-assisted verification.

<details>
<summary>Show answer</summary>

Task: Extend `payments/refund_policy.py` and `payments/api.py` to support partial refunds with tiered processing fees (0 percent under 1000 cents, 1 percent from 1000 to 9999 cents, 2 percent at 10000 cents or more) and emit a risk alert event when `(merchant_7d_refunded + amount_cents) / merchant_7d_volume > 0.30`.

Existing spec (`payments/refund_policy.py` stub):
```python
from dataclasses import dataclass

@dataclass(frozen=True)
class RefundDecision:
    approved: bool
    fee_cents: int
    net_refund_cents: int
    risk_flag: bool
    reason: str

def evaluate_partial_refund(
    tx_amount_cents: int,
    already_refunded_cents: int,
    request_cents: int,
    merchant_7d_volume_cents: int,
    merchant_7d_refunded_cents: int,
) -> RefundDecision:
    raise NotImplementedError
```

What they grade: Clarifying edge cases (rounding mode, zero 7-day volume, inclusive tier boundaries), delegating cleanly to Claude Code, reviewing generated math and tests, and defending design choices.

Approach: Before prompting Claude, clarify two rules aloud: integer-cent rounding (use exact integer arithmetic `round_half_up` via `(amount * bps + 5000) // 10000` so every fee stays in exact integer cents) and zero-volume behavior (when `merchant_7d_volume_cents == 0`, set `risk_flag = True` because any refund against zero recent volume is anomalous). Compare two implementation options: hardcoding nested `if/elif` fee branches inside the API controller versus isolating a pure `evaluate_partial_refund` domain function with a declarative tier table. Isolating the pure function wins because unit tests run in milliseconds without spinning up FastAPI and risk thresholds can move to config later. Prompt Claude Code to implement `evaluate_partial_refund` using basis-point integer arithmetic, wire the endpoint to emit the risk event only when `approved and risk_flag`, and add boundary unit tests. In diff review, catch and fix a common wrong AI output: Claude wrote the 30 percent check as `(merchant_7d_refunded_cents + request_cents) / merchant_7d_volume_cents > 0.3`, which raised `ZeroDivisionError` when `merchant_7d_volume_cents == 0` and introduced floating-point rounding. Replace it with exact cross-multiplication `(refunded + req) * 100 > volume * 30` and add zero-volume and exact-30-percent boundary tests.

Code:
```python
from dataclasses import dataclass

@dataclass(frozen=True)
class RefundDecision:
    approved: bool
    fee_cents: int
    net_refund_cents: int
    risk_flag: bool
    reason: str

FEE_TIERS_BPS = (
    (10000, 200),  # >= 10000 cents -> 2.00%
    (1000, 100),   # 1000..9999 cents -> 1.00%
    (0, 0),        # < 1000 cents -> 0.00%
)

def _fee_cents(amount_cents: int) -> int:
    for threshold, bps in FEE_TIERS_BPS:
        if amount_cents >= threshold:
            return (amount_cents * bps + 5000) // 10000
    return 0

def evaluate_partial_refund(
    tx_amount_cents: int,
    already_refunded_cents: int,
    request_cents: int,
    merchant_7d_volume_cents: int,
    merchant_7d_refunded_cents: int,
) -> RefundDecision:
    if request_cents <= 0 or tx_amount_cents <= 0 or already_refunded_cents < 0:
        return RefundDecision(False, 0, 0, False, "invalid_amount")
    if already_refunded_cents + request_cents > tx_amount_cents:
        return RefundDecision(False, 0, 0, False, "exceeds_remaining_balance")
    fee = _fee_cents(request_cents)
    if merchant_7d_volume_cents <= 0:
        risk = True
    else:
        risk = (merchant_7d_refunded_cents + request_cents) * 100 > merchant_7d_volume_cents * 30
    return RefundDecision(True, fee, request_cents - fee, risk, "approved")

d1 = evaluate_partial_refund(5000, 1000, 999, 10000, 2001)
assert d1.approved and d1.fee_cents == 0 and not d1.risk_flag  # exact 30.0% -> no flag
d2 = evaluate_partial_refund(20000, 0, 10000, 30000, 0)
assert d2.approved and d2.fee_cents == 200 and d2.net_refund_cents == 9800 and d2.risk_flag
d3 = evaluate_partial_refund(5000, 0, 500, 0, 0)
assert d3.approved and d3.risk_flag
d4 = evaluate_partial_refund(5000, 4500, 600, 10000, 0)
assert not d4.approved and d4.reason == "exceeds_remaining_balance"
print("Q4 ok")
```

Verify: Test exact tier boundaries (999, 1000, 9999, 10000 cents), exact 30 percent ratio (not flagged) vs 30.01 percent (flagged), zero 7-day volume, and over-refund rejection.

Pitfalls:
- Compute fees with integer basis-point arithmetic so boundary amounts round consistently.
- Gate risk-alert emission on approved refunds so rejected requests stay out of the merchant velocity stream.

Follow-ups: How would you feed this risk signal into an online ML fraud model? Publish an immutable event to Kafka with merchant ID, rolling ratio, and timestamp so the streaming feature store updates the merchant's 7-day refund velocity feature.

Why this is likely: Autumn and winter candidate reports across Capital One's agentic Power Day round consistently describe a two-part structure: 20 minutes to fix a bug, a reset, then 20 minutes to build a feature with Claude Code (medium-to-high confidence).

</details>

<a id="q5"></a>

#### Q5. (Power Day code review, AI assistant allowed) An AI coding assistant generated this PyTorch distributed shard loader and Redis embedding cache for an IFX retrieval service. Review it like a PR: find the planted defects, decide whether to approve or reject, and write tests that catch every defect.

Round: Power Day - Technical Coding & ML Depth. AI policy: Provided (Claude Code). Type: Review. Difficulty: Medium. Topic: AI code review, PyTorch, security, numerical edge cases.

<details>
<summary>Show answer</summary>

Task: Audit the AI-generated snippet below for correctness, API validity, edge cases, and security before merge.

Code under review:
```python
import math
import pickle
import torch

class ShardEmbeddingCache:
    def __init__(self, redis_client, items):
        self.redis = redis_client
        rank = torch.utils.data.get_rank()
        world = torch.utils.data.get_world_size()
        chunk = len(items) // world
        start = rank * chunk
        self.local_items = items[start : start + chunk]

    def get_embedding(self, key: str) -> list[float] | None:
        raw = self.redis.get(key)
        return pickle.loads(raw) if raw else None

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        return dot / (na * nb)
```

What they grade: Spotting hallucinated library APIs, off-by-one data loss in sharding, numerical edge cases, deserialization security vulnerabilities, and a justified merge decision.

Approach: Reject this PR because it contains four concrete defects. First, `torch.utils.data.get_rank()` and `get_world_size()` are hallucinated APIs; rank and world size live in `torch.distributed.get_rank()` and `torch.distributed.get_world_size()`, and they need a guard checking `torch.distributed.is_available() and torch.distributed.is_initialized()` so single-process unit tests run cleanly. Second, `chunk = len(items) // world` silently drops the last `len(items) % world` items across all ranks. Fix that with strided slicing `items[rank::world]` or by assigning the remainder to the final rank; strided slicing wins because it balances shard sizes within 1 item and prevents skew when items are sorted. Third, `pickle.loads(raw)` allows arbitrary code execution if Redis is compromised or shared across tenants; replace it with JSON or fixed-dtype `struct` / `array("f")` binary decoding with schema checks. Fourth, `cosine_similarity` raises `ZeroDivisionError` on zero-norm vectors and silently truncates mismatched vector lengths because `zip` stops at the shorter list. Compare raising `ValueError` versus returning `0.0` for zero vectors: returning `0.0` on zero vectors while raising `ValueError` on length mismatch keeps online retrieval resilient while surfacing schema bugs immediately.

Code:
```python
import json
import math

class FixedShardEmbeddingCache:
    def __init__(self, redis_client, items: list, rank: int = 0, world_size: int = 1):
        if world_size <= 0 or not (0 <= rank < world_size):
            raise ValueError("invalid rank or world_size")
        self.redis = redis_client
        self.local_items = items[rank::world_size]

    def get_embedding(self, key: str) -> list[float] | None:
        raw = self.redis.get(key)
        if not raw:
            return None
        data = json.loads(raw.decode("utf-8") if isinstance(raw, bytes) else raw)
        if not isinstance(data, list) or not all(isinstance(v, (int, float)) for v in data):
            raise ValueError("malformed embedding payload")
        return [float(v) for v in data]

    @staticmethod
    def cosine_similarity(a: list[float], b: list[float]) -> float:
        if len(a) != len(b) or not a:
            raise ValueError("vectors must be non-empty and equal length")
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a))
        nb = math.sqrt(sum(y * y for y in b))
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)

class FakeRedis:
    def __init__(self, data):
        self.data = data
    def get(self, k):
        return self.data.get(k)

items = list(range(10))
shards = [FixedShardEmbeddingCache(FakeRedis({}), items, r, 3).local_items for r in range(3)]
assert sorted(sum(shards, [])) == items
cache = FixedShardEmbeddingCache(FakeRedis({"e1": b"[1.0, 0.0]"}), items)
assert cache.get_embedding("e1") == [1.0, 0.0]
assert cache.cosine_similarity([0.0, 0.0], [1.0, 2.0]) == 0.0
try:
    cache.cosine_similarity([1.0], [1.0, 2.0])
    assert False
except ValueError:
    pass
print("Q5 ok")
```

Verify: Confirm union of all shards equals `items` with no dropped remainder when `len(items) % world_size != 0`, non-JSON or pickle bytes are rejected safely, zero vectors return `0.0`, and mismatched dimensions raise `ValueError`.

Pitfalls:
- Verify distributed helper paths against `torch.distributed` when reviewing AI-generated PyTorch code.
- Replace `pickle.loads` with validated JSON or typed binary decoding on any shared Redis cache.

Follow-ups: How would you handle uneven shard lengths during PyTorch `DistributedDataParallel` training? Pad or truncate each rank to the minimum batch count per epoch so `all_reduce` collectives never deadlock.

Why this is likely: Capital One's IFX listing requires PyTorch, distributed data pipelines, and reducing code vulnerabilities, and Capital One's agentic round explicitly grades whether candidates critically review AI-generated code (high confidence).

</details>

### Technical case study (code comprehension and non-runnable debugging)

<a id="q6"></a>

#### Q6. (Power Day case study, no AI) Virtual Card Numbers (VCN) case: explain the trade-offs for customers and Capital One, apply the transaction rules by hand, debug the non-runnable validator below, and extend it with Visa (13 or 16 digits, prefix 41 to 45) and Mastercard (16 digits, prefix 2200 to 2799) checks.

Round: Power Day - Technical Case Study. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: Business rules, non-runnable code debugging.

<details>
<summary>Show answer</summary>

Task: Structure customer vs bank trade-offs for virtual card numbers, dry-run rules on sample transactions, find all logic bugs in the given code without executing it, and add network validation.

Buggy code given on screen:
```python
def approve_vcn_tx(card, tx):
    # Rules: decline if card expired, if amount <= 0 or > limit,
    # if tx is offline (VCNs are online-only), or if card is merchant-locked
    # and tx.merchant_id != card.locked_merchant.
    if card["expired"] and tx["amount"] <= 0:
        return False
    if tx["amount"] >= card["limit"] or not tx["is_online"]:
        return False
    if card["locked_merchant"] is None or tx["merchant_id"] != card["locked_merchant"]:
        return False
    return True
```

What they grade: Clear business framing before coding, disciplined line-by-line boolean tracing without an IDE, catching every inverted `and`/`or` or boundary operator, and clean extensibility.

Approach: Start with business trade-offs. For customers, VCNs isolate merchant breaches (one compromised merchant cannot charge elsewhere) and simplify subscription cancellation, at the cost of friction on returns or in-person pickup that checks the physical card. For Capital One, VCNs cut fraud chargeback losses and card-reissuance cost while boosting digital engagement, at the cost of token lifecycle infrastructure, higher support volume on merchant-lock declines, and false-decline interchange loss. Next, trace the buggy code line by line:
1. Line 1 uses `and` instead of `or`: an expired card with a positive amount slips through.
2. Line 2 uses `>=` instead of `>`: a valid transaction equal to `card["limit"]` is wrongly declined.
3. Line 3 uses `is None or ...` instead of `is not None and ...`: every unlocked card is wrongly declined.

Compare two designs for the network extension: regex patterns versus explicit numeric prefix/length checks. Explicit prefix/length checks win in an interview because they are easier to verify by hand without regex edge-case mistakes (such as newline matching or non-digit characters). First verify `card_number.isdigit()`, then check Visa (`len in (13, 16)` and `41 <= int(num[:2]) <= 45`) or Mastercard (`len == 16` and `2200 <= int(num[:4]) <= 2799`).

Code:
```python
def classify_network(card_number: str) -> str | None:
    if not card_number or not card_number.isdigit():
        return None
    n = len(card_number)
    if n in (13, 16) and 41 <= int(card_number[:2]) <= 45:
        return "VISA"
    if n == 16 and 2200 <= int(card_number[:4]) <= 2799:
        return "MASTERCARD"
    return None

def approve_vcn_tx(card: dict, tx: dict) -> bool:
    if classify_network(card.get("number", "")) is None:
        return False
    if card["expired"] or tx["amount"] <= 0 or tx["amount"] > card["limit"]:
        return False
    if not tx["is_online"]:
        return False
    if card["locked_merchant"] is not None and tx["merchant_id"] != card["locked_merchant"]:
        return False
    return True

visa_card = {"number": "4111222233334444", "expired": False, "limit": 500, "locked_merchant": None}
mc_locked = {"number": "2221000011112222", "expired": False, "limit": 500, "locked_merchant": "m1"}
assert approve_vcn_tx(visa_card, {"amount": 500, "is_online": True, "merchant_id": "m9"}) is True
assert approve_vcn_tx(mc_locked, {"amount": 100, "is_online": True, "merchant_id": "m2"}) is False
assert approve_vcn_tx(visa_card, {"amount": 100, "is_online": False, "merchant_id": "m1"}) is False
assert classify_network("4512345678901") == "VISA"
assert classify_network("2800111122223333") is None
print("Q6 ok")
```

Verify: Trace an unlocked card at exact limit (`amount == limit`), an expired card with positive amount, a locked card at the wrong merchant, an offline transaction, a 13-digit Visa, a 16-digit Mastercard at 2200 and 2799, and non-digit input.

Pitfalls:
- Time-box the manual transaction walkthrough so you leave enough time for the Visa and Mastercard extension.
- Validate `card_number.isdigit()` before slicing prefixes so malformed strings such as `"41ab..."` fail safely.

Follow-ups: How would you prevent a merchant-locked VCN from declining legitimate multi-MID franchises (for example, a retailer whose billing processor uses several merchant IDs)? Match on the normalized parent merchant group ID so franchise billing terminals map to one merchant.

Why this is likely: The Virtual Card Number case with manual rule checks, boolean bug fixing, and Visa/Mastercard prefix extensions is the single most-reported Capital One MLE Power Day case study (high confidence).

</details>

<a id="q7"></a>

#### Q7. (Power Day technical optimization, no AI) A Python scoring endpoint computes top-k cosine similarity between an incoming query embedding and 50,000 policy embeddings, hitting 180 ms p99 against a 50 ms SLA. Optimize the given handler and verify numerical equivalence.

Round: Power Day - Technical Case Study. AI policy: Not allowed. Type: Optimize. Difficulty: Medium. Topic: Latency optimization, vectorization, NumPy.

<details>
<summary>Show answer</summary>

Task: Diagnose why the Python loop blows the 50 ms latency budget and refactor it so 50,000 384-dim comparisons run well under 10 ms per query.

Slow baseline code:
```python
import math

def top_k_policies_slow(query: list[float], corpus: list[tuple[str, list[float]]], k: int):
    scored = []
    q_norm = math.sqrt(sum(x * x for x in query))
    for doc_id, vec in corpus:
        dot = sum(x * y for x, y in zip(query, vec))
        v_norm = math.sqrt(sum(y * y for y in vec))
        score = dot / (q_norm * v_norm) if q_norm and v_norm else 0.0
        scored.append((score, doc_id))
    scored.sort(reverse=True)
    return scored[:k]
```

What they grade: Identifying interpreter loop overhead and repeated norm computation, choosing the right algorithmic/vectorized speedup, bounding memory and latency with numbers, and verifying outputs match.

Approach: At 50,000 vectors of dimension 384, the Python loop executes 19.2 million scalar multiplications and recomputes every corpus vector's L2 norm on every request, burning roughly 150 to 200 ms of single-threaded CPU and sorting all 50,000 tuples. Compare two optimizations: an approximate nearest-neighbor index such as HNSW/FAISS versus pre-normalizing the corpus into a contiguous `float32` matrix `(N, D)` and computing `scores = matrix @ q_unit` with `argpartition`. For 50,000 x 384 float32, the matrix occupies only `50,000 * 384 * 4 = 76.8 MB` of RAM. A single BLAS matrix-vector multiply executes in roughly 1 to 3 ms on modern CPU cores, and `argpartition` selects top-k in O(N + k log k) without sorting all 50,000 scores, while preserving 100 percent exact recall (unlike ANN, which adds index build complexity and recall tuning). Switch to HNSW only when `N` grows past roughly 500,000 to 1,000,000 vectors. The code below runs the vectorized NumPy path when NumPy is installed (required to hit under 10 ms at 50,000 vectors) and falls back to a stdlib reference using pre-normalization and `heapq.nlargest` otherwise.

Code:
```python
import heapq
import math

try:
    import numpy as np
except ImportError:
    np = None

class FastPolicyIndex:
    def __init__(self, corpus: list[tuple[str, list[float]]]):
        self.ids = [doc_id for doc_id, _ in corpus]
        if np is not None and corpus:
            mat = np.asarray([vec for _, vec in corpus], dtype=np.float32)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            norms = np.where(norms > 0.0, norms, 1.0)
            self.matrix = mat / norms
            self.unit_vecs = None
        else:
            self.matrix = None
            self.unit_vecs = []
            for _, vec in corpus:
                norm = math.sqrt(sum(v * v for v in vec))
                self.unit_vecs.append([v / norm for v in vec] if norm > 0.0 else [0.0] * len(vec))

    def top_k(self, query: list[float], k: int) -> list[tuple[float, str]]:
        n = len(self.ids)
        if k <= 0 or n == 0:
            return []
        k = min(k, n)
        if self.matrix is not None:
            q = np.asarray(query, dtype=np.float32)
            q_norm = float(np.linalg.norm(q))
            if q_norm == 0.0:
                return [(0.0, self.ids[i]) for i in range(k)]
            scores = self.matrix @ (q / q_norm)
            if k < n:
                idx = np.argpartition(-scores, k - 1)[:k]
            else:
                idx = np.arange(n)
            idx = idx[np.argsort(-scores[idx])]
            return [(float(scores[i]), self.ids[i]) for i in idx]
        q_norm = math.sqrt(sum(x * x for x in query))
        if q_norm == 0.0:
            return [(0.0, self.ids[i]) for i in range(k)]
        q_unit = [x / q_norm for x in query]
        scored = (
            (sum(x * y for x, y in zip(q_unit, v)), doc_id)
            for doc_id, v in zip(self.ids, self.unit_vecs)
        )
        return heapq.nlargest(k, scored, key=lambda p: p[0])

corpus = [("p1", [1.0, 0.0, 0.0]), ("p2", [0.8, 0.6, 0.0]), ("p3", [0.0, 1.0, 0.0])]
idx = FastPolicyIndex(corpus)
res = idx.top_k([1.0, 0.1, 0.0], 2)
assert [doc_id for _, doc_id in res] == ["p1", "p2"]
assert abs(res[0][0] - (1.0 / math.sqrt(1.01))) < 1e-5
assert [doc_id for _, doc_id in idx.top_k([1.0, 0.1, 0.0], 10)] == ["p1", "p2", "p3"]
print("Q7 ok")
```

Verify: Compare top-k IDs and scores against the slow reference within `1e-5` tolerance (float32), test zero-norm queries and zero-norm corpus vectors, and benchmark p99 latency under concurrent load.

Pitfalls:
- Normalize the corpus matrix once at index load time so each request only normalizes the incoming query.
- Compute the memory footprint first; 77 MB fits in local RAM and runs exact BLAS search in a few milliseconds.

Follow-ups: What happens if 10,000 new policy documents arrive per hour? Maintain a small delta buffer scanned alongside the main matrix and rebuild/swap the contiguous matrix atomically in the background every few minutes.

Why this is likely: Capital One's MLE 4 listing stresses optimizing ML algorithms and infrastructure, and recent experienced engineering reports include fixing and optimizing a Flask cosine-similarity API (medium confidence).

</details>

### ML and LLM system design

<a id="q8"></a>

#### Q8. (Power Day ML system design, no AI) Design a multi-tenant distributed compute platform on Kubernetes that runs both gang-scheduled Ray PyTorch training jobs and individually admitted Spark data-prep pipelines across multi-AZ cells without cross-AZ latency or noisy-neighbor starvation.

Round: Power Day - ML System Design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Distributed compute, Kubernetes, Ray, Spark.

<details>
<summary>Show answer</summary>

Task: Architect a multi-tenant Kubernetes ML compute platform supporting Ray distributed training and Spark ETL with fault isolation, low cross-AZ traffic, and predictable GPU scheduling.

What they grade: Correlated worker networking (Ray AllReduce vs Spark shuffle), cell blast-radius containment, gang scheduling vs incremental admission, and capacity governance.

Approach: Separate deciding from doing by placing a stateless Control Plane above multiple regional Kubernetes Cells. Each cell spans multiple Availability Zones for control-plane resilience, but defines zonal node pools ("slots") pinned to a single AZ and managed by Kueue (admission) and Karpenter (node provisioning). Pin every Ray and Spark job to one AZ slot so correlated workers avoid cross-AZ gradient latency and cross-AZ shuffle charges. To prevent individually admitted Spark pods from fragmenting capacity and starving gang-scheduled Ray jobs, separate Kueue ResourceFlavors and quota cohorts per workload class, isolate GPU node pools for Ray, and let Ray mix GPU worker groups with CPU data-loading groups inside the same AZ slot.

Numbers: Suppose 120 ML teams share 1,600 GPUs and 40,000 vCPUs across 4 cells (400 GPUs per cell, about 133 GPUs per AZ slot). Keeping a 64-GPU PyTorch FSDP job in one AZ keeps inter-node RTT under 0.3 ms (vs 1 to 2 ms cross-AZ) and avoids terabytes of cross-AZ shuffle fees. A failed cluster upgrade impacts at most 25 percent of capacity (one cell), while pinned jobs survive control-plane restarts.

Alternatives:
1. One flat multi-AZ Kubernetes cluster: simpler routing, but a bad Karpenter upgrade or API overload halts every ML team.
2. Dedicated cluster per tenant: strong isolation, but GPU utilization drops below 30 percent and ops scales linearly.
Cell-based multi-tenancy wins by bounding blast radius to one cell while preserving high pooled utilization via Kueue borrowing.

Risks:
- Reactive Karpenter scaling colliding with Ray gang scheduling, leaving half-provisioned nodes idle; mitigate with Kueue topology-aware admission and warm GPU buffers.
- Long-running training jobs blocking cell upgrades; use automated PyTorch checkpointing on SIGTERM with graceful drain windows.

Pitfalls:
- Separate Spark and Ray into distinct Kueue ResourceFlavors and quota cohorts so Ray gang requests get predictable capacity.
- Size per-cell VPC pod CIDRs for peak Spark executor bursts before onboarding tenants.

Why this is likely: Capital One's own engineering blog published a detailed architecture on adapting cell-based multi-tenant Kubernetes platforms with Kueue and Karpenter for gang-scheduled Ray and Spark workloads, directly matching the IFX job requirements (high confidence).

</details>

<a id="q9"></a>

#### Q9. (Power Day ML system design, no AI) Design a real-time credit card fraud scoring service that must respond in under 50 ms p99 at 15,000 QPS, covering online feature serving, model architecture, delayed chargeback labels, safe rollouts, and explainability.

Round: Power Day - ML System Design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Real-time ML serving, fraud detection, MLOps.

<details>
<summary>Show answer</summary>

Task: Design a real-time card fraud scoring system meeting a 50 ms p99 latency SLA while handling class imbalance, delayed chargeback labels, and regulatory explainability.

What they grade: Concrete millisecond latency budgeting, online-offline feature parity, handling 30-to-90-day label delay, canary rollout safety, and governance.

Approach: Split the system into streaming features, online scoring, retraining, and governance. Authorization events flow over Kafka into Flink/Spark Structured Streaming to maintain sliding-window velocity features (1-minute, 1-hour, 24-hour spend, distinct merchants, geo-distance) in Redis Cluster or DynamoDB, while writing identical point-in-time snapshots to Iceberg/Parquet to eliminate training-serving skew. Stateless Kubernetes inference pods behind gRPC fetch features in one batched call, score a compiled gradient-boosted tree ensemble (LightGBM/XGBoost via Treelite/ONNX) plus an async sequence embedding feature, and return risk score and top TreeSHAP reason codes. Roll out via shadow traffic first, then gradual dial-up (1, 10, 50, then 100 percent) with automatic rollback if decline rate or p99 latency breaches guardrails.

Numbers: 50 ms p99 budget at 15,000 QPS: gateway + serialization 5 ms, batched online feature lookup 12 ms, GBDT inference (300 trees, depth 6 on CPU) 6 ms, rules + TreeSHAP top-3 reasons 5 ms, network + tail buffer 22 ms. At about 300 QPS per 4-vCPU pod, steady state needs about 50 pods across 3 AZs, provisioned to 100 pods for 2x peak traffic. With a 0.1 to 0.3 percent fraud base rate, tune thresholds on expected fraud loss minus false-decline friction.

Alternatives:
1. Large transformer inline on GPU per swipe: stronger sequence recall, but batching jitter risks breaching 50 ms p99 at 15,000 QPS.
2. Pure deterministic rules: sub-5 ms and explainable, but fraudsters adapt in hours.
A two-tier design wins: sub-50 ms GBDT inline plus an async neural sequence model updating a risk feature seconds after each swipe.

Risks:
- Delayed labels (30 to 90 days): train with maturity-weighted sampling and fast proxy labels (SMS confirmations) while keeping a matured holdout set.
- Feature store timeout: degrade to a fallback model using payload-only features plus static rules so authorization finishes inside the 50 ms budget.

Pitfalls:
- Share one streaming feature definition between the online store and offline Iceberg snapshots to maintain training-serving parity.
- Optimize precision-recall and expected fraud loss minus false-decline cost at the 0.1 to 0.3 percent base rate.

Why this is likely: Real-time fraud scoring under a 50 ms latency budget is repeatedly cited across Capital One MLE candidate reports and matches the IFX listing's focus on resilient cloud ML services, gradual rollouts, and Responsible AI (medium confidence).

</details>

<a id="q10"></a>

#### Q10. (Power Day ML system design, no AI) Design an enterprise LLM inference gateway with dynamic policy guardrails that enforces tenant-defined safety rules in under 150 ms p95 added latency and supports policy updates without retraining the main LLM.

Round: Power Day - ML System Design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: LLM inference, guardrails, multi-tenant platform.

<details>
<summary>Show answer</summary>

Task: Architect a shared LLM serving and safety gateway where internal banking teams register custom policies (PII, unauthorized advice, jailbreaks) with strict latency, cost, and audit controls.

What they grade: Separating guardrail models from main LLMs, latency and cost math, policy rollout safety, and prompt-injection defense.

Approach: Place a stateless Gateway in front of vLLM/TensorRT-LLM pools. Requests traverse a three-stage input funnel: (1) sub-2 ms deterministic regex/Aho-Corasick PII redaction and schema validation, (2) a quantized 4B to 8B fine-tuned dynamic guardian model that scores user text against tenant policy definitions passed in its prompt (with optional chain-of-thought only for offline audit), and (3) routing to the main LLM if approved. During streaming generation, run an async sliding-window output guardrail every 32 tokens that aborts the stream and returns a safe refusal on violation. Store tenant policies in a versioned Policy Registry and enable KV prefix caching per tenant policy so the guardian only pays prefill cost on new user tokens.

Numbers: Target 2,000 QPS with p95 added guardrail overhead under 150 ms. Deterministic PII scan takes 2 ms. A quantized 8B guardian on H100 with prefix caching for a 400-token policy and 250-token prompt needs about 35 ms prefill plus 15 ms for a constrained 10-token JSON verdict (`{"safe":false,"rule":"R3"}`), taking about 50 ms p50 and about 95 ms p95 under batching. Parallel output checks add about 20 ms first-chunk buffer. Total overhead lands near 117 ms p95, cutting guardrail cost 15x to 25x versus calling a frontier LLM.

Alternatives:
1. Static multi-class classifier (DeBERTa): about 15 ms latency, but requires relabeling and retraining for every new compliance rule.
2. Frontier LLM inline judge: flexible on custom rules, but adds 600 to 1,500 ms latency and high per-token cost.
A fine-tuned dynamic small guardian with prefix caching wins: zero-retrain policy updates under 100 ms p95.

Risks:
- Prompt injection overriding policy instructions: isolate user text with structural delimiters, train on adversarial jailbreaks, and use constrained JSON decoding so malformed output fails closed.
- Overly strict policy blocking valid flows: shadow-replay every policy edit on 10,000 recent prompts before activation.

Pitfalls:
- Restrict inline guardian responses to a constrained 10-token JSON verdict and save chain-of-thought traces for offline audit.
- Configure the gateway to fail closed with a safe fallback refusal whenever the guardrail service times out.

Why this is likely: Capital One's official AI and ML interview guide explicitly says system design covers end-to-end LLM infrastructure and ethical guardrails, and Capital One Science published DynaGuard on dynamic policy guardian models (high confidence).

</details>

### ML domain depth, evaluation, and trace debugging

<a id="q11"></a>

#### Q11. (Power Day ML domain, no AI) Your customer-support LLM agent loops between lookup_card_policy and check_guardrail in 22 percent of sessions and occasionally returns unguarded answers. Inspect the 3 JSON traces below, diagnose every root cause, write a trace auditor to catch them, and propose the fix.

Round: Power Day - Technical Coding & ML Depth. AI policy: Not allowed. Type: Trace debug. Difficulty: Hard. Topic: Agent trace debugging, failure analysis, guardrails.

<details>
<summary>Show answer</summary>

Task: Read the execution traces, identify the distinct failure modes causing loops and silent fail-open responses, automate detection with a Python auditor, and design the runtime fix.

Trace artifact:
```json
{"session": "s1", "steps": [
  {"step": 1, "tool": "lookup_card_policy", "args": {"query": "APR"}, "ok": true, "result": ""},
  {"step": 2, "tool": "check_guardrail", "args": {"text": ""}, "ok": true, "result": "RETRY"},
  {"step": 3, "tool": "lookup_card_policy", "args": {"query": "APR"}, "ok": true, "result": ""},
  {"step": 4, "tool": "check_guardrail", "args": {"text": ""}, "ok": true, "result": "RETRY"}
]}
{"session": "s2", "steps": [
  {"step": 1, "tool": "lookup_card_policy", "args": {"query": "dispute"}, "ok": true, "result": "Policy 4.2..."},
  {"step": 2, "tool": "check_guardrail", "args": {"text": "Policy 4.2..."}, "ok": false, "error": "timeout"},
  {"step": 3, "tool": "respond_user", "args": {"text": "Policy 4.2..."}, "ok": true, "result": "sent"}
]}
{"session": "s3", "steps": [
  {"step": 1, "tool": "lookup_card_policy", "args": {"query": "travel"}, "ok": true, "result": "No foreign fee."},
  {"step": 2, "tool": "check_guardrail", "args": {"text": "No foreign fee."}, "ok": true, "result": "ALLOW"},
  {"step": 3, "tool": "respond_user", "args": {"text": "No foreign fee."}, "ok": true, "result": "sent"}
]}
```

What they grade: Pinpointing exact root causes from raw telemetry, separating tool-contract bugs from model-reasoning bugs, writing a clean automated detector, and enforcing fail-closed runtime invariants.

Approach: Two distinct failure classes appear in the traces. In `s1`, `lookup_card_policy` returns `ok: true` with an empty string instead of a structured `NOT_FOUND` status, and `check_guardrail` returns `"RETRY"` on empty input, causing the agent to repeat identical `(tool, args)` calls indefinitely. In `s2`, `check_guardrail` times out (`ok: false`), yet the orchestrator treats a missing block verdict as permission and executes `respond_user`, a fail-open safety breach. Trace `s3` is the healthy control path. Compare prompt-only instructions against deterministic orchestrator enforcement. Deterministic enforcement wins because LLMs drop negative prompt rules under context pressure. First, return explicit structured tool statuses (`{"status": "not_found", "docs": []}`) and add a per-session loop guard that blocks identical `(tool, normalized_args)` calls after 1 repeat and routes to a clarification response. Second, enforce a state-machine gate in code so `respond_user` requires a valid, non-expired `ALLOW` token from `check_guardrail` for the exact response hash; any guardrail timeout or malformed payload fails closed to a safe escalation message.

Code:
```python
import json

TRACES = [
    {"session": "s1", "steps": [
        {"step": 1, "tool": "lookup_card_policy", "args": {"query": "APR"}, "ok": True, "result": ""},
        {"step": 2, "tool": "check_guardrail", "args": {"text": ""}, "ok": True, "result": "RETRY"},
        {"step": 3, "tool": "lookup_card_policy", "args": {"query": "APR"}, "ok": True, "result": ""},
        {"step": 4, "tool": "check_guardrail", "args": {"text": ""}, "ok": True, "result": "RETRY"},
    ]},
    {"session": "s2", "steps": [
        {"step": 1, "tool": "lookup_card_policy", "args": {"query": "dispute"}, "ok": True, "result": "Policy 4.2..."},
        {"step": 2, "tool": "check_guardrail", "args": {"text": "Policy 4.2..."}, "ok": False, "error": "timeout"},
        {"step": 3, "tool": "respond_user", "args": {"text": "Policy 4.2..."}, "ok": True, "result": "sent"},
    ]},
    {"session": "s3", "steps": [
        {"step": 1, "tool": "lookup_card_policy", "args": {"query": "travel"}, "ok": True, "result": "No foreign fee."},
        {"step": 2, "tool": "check_guardrail", "args": {"text": "No foreign fee."}, "ok": True, "result": "ALLOW"},
        {"step": 3, "tool": "respond_user", "args": {"text": "No foreign fee."}, "ok": True, "result": "sent"},
    ]},
]

def audit_traces(traces: list[dict]) -> dict[str, list[str]]:
    findings = {}
    for tr in traces:
        issues = []
        seen_calls = set()
        approved_texts = set()
        for st in tr["steps"]:
            sig = (st["tool"], json.dumps(st.get("args", {}), sort_keys=True))
            if sig in seen_calls:
                issues.append(f"loop_repeat:{st['tool']}@step{st['step']}")
            seen_calls.add(sig)
            if st["tool"] == "check_guardrail" and st.get("ok") and st.get("result") == "ALLOW":
                approved_texts.add(st["args"].get("text"))
            if st["tool"] == "respond_user":
                if st["args"].get("text") not in approved_texts:
                    issues.append(f"fail_open_response@step{st['step']}")
        if issues:
            findings[tr["session"]] = issues
    return findings

res = audit_traces(TRACES)
assert "s1" in res and any("loop_repeat" in x for x in res["s1"])
assert "s2" in res and any("fail_open_response" in x for x in res["s2"])
assert "s3" not in res
print("Q11 ok")
```

Verify: Confirm `s1` flags repeated calls, `s2` flags fail-open delivery when guardrail times out, and `s3` produces zero findings.

Pitfalls:
- Inspect raw tool responses and orchestrator state transitions first; both incidents stem from contract and gating bugs.
- Bind the guardrail approval token to a hash of the exact response text passed into `respond_user`.

Follow-ups: How do you prove the fix did not hurt resolution rate? Run the patched orchestrator on a stratified replay of 1,000 historical sessions and gate deployment on loop rate dropping below 1 percent, zero fail-open responses, and non-inferior task completion.

Why this is likely: Capital One builds agentic customer workflows with strict safety guardrails, and senior AI/ML loops test trace-level root-cause debugging rather than abstract agent definitions (medium-to-high confidence).

</details>

<a id="q12"></a>

#### Q12. (Power Day ML domain, no AI) Design an evaluation suite and automated CI regression gate for a dynamic policy guardrail model where true violations occur in 0.4 percent of production traffic. Include LLM-as-judge calibration and code a statistical promotion gate.

Round: Power Day - Technical Coding & ML Depth. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Evaluation design, rare-event metrics, LLM-as-judge calibration.

<details>
<summary>Show answer</summary>

Task: Build an evaluation protocol for a 0.4 percent base-rate safety model so prompt or model updates cannot ship if recall regresses or false-positive friction spikes.

What they grade: Stratified sampling for rare positives, avoiding accuracy traps, calibrating automated judges against human ground truth, and computing statistical confidence bounds for release gating.

Approach: At a 0.4 percent base rate, a trivial model that approves everything achieves 99.6 percent accuracy and 0 percent recall. Split evaluation into three datasets: (1) a stratified golden set of 2,500 human-labeled examples (1,000 confirmed violations across every policy category, 1,000 hard benign near-misses, 500 random traffic samples) to measure per-policy recall and near-miss false-positive rate (FPR) with tight error bars; (2) a locked adversarial red-team set kept separate from prompt iteration; and (3) a production shadow sample of 10,000 live queries to estimate real-world block rate. When scaling labels with an LLM-as-judge, calibrate the judge on a 400-example human-adjudicated slice using Cohen's kappa and per-class bias (judge FPR and FNR), requiring kappa >= 0.80 and judge recall >= 0.95 before screening candidate changes. Compare two release gates: checking point estimates (`new_recall >= old_recall`) versus a Wilson lower confidence bound (or paired McNemar/bootstrap test) on per-policy recall plus an upper bound on FPR. Point estimates fail under small per-policy sample sizes; a 95 percent Wilson lower bound plus paired regression check wins because it guards against noisy promotions.

Code:
```python
import math

def wilson_bounds(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    if total <= 0:
        return (0.0, 1.0)
    p = successes / total
    denom = 1.0 + (z * z) / total
    center = (p + (z * z) / (2.0 * total)) / denom
    margin = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * total)) / total)) / denom
    return (max(0.0, center - margin), min(1.0, center + margin))

def cohen_kappa(y_true: list[int], y_pred: list[int]) -> float:
    n = len(y_true)
    if n == 0:
        return 0.0
    po = sum(a == b for a, b in zip(y_true, y_pred)) / n
    p1 = sum(y_true) / n
    q1 = sum(y_pred) / n
    pe = p1 * q1 + (1.0 - p1) * (1.0 - q1)
    return 1.0 if pe == 1.0 else (po - pe) / (1.0 - pe)

def promotion_gate(
    tp: int, fn: int, fp: int, tn: int,
    min_recall_lcb: float = 0.90,
    max_fpr_ucb: float = 0.03,
) -> tuple[bool, dict]:
    rec_lcb, _ = wilson_bounds(tp, tp + fn)
    _, fpr_ucb = wilson_bounds(fp, fp + tn)
    passed = (rec_lcb >= min_recall_lcb) and (fpr_ucb <= max_fpr_ucb)
    return passed, {"recall_lcb": round(rec_lcb, 4), "fpr_ucb": round(fpr_ucb, 4)}

ok, stats = promotion_gate(tp=950, fn=50, fp=20, tn=1480)
assert ok is True and stats["recall_lcb"] >= 0.90 and stats["fpr_ucb"] <= 0.03
bad, _ = promotion_gate(tp=19, fn=1, fp=0, tn=500)  # too few positives -> wide CI fails gate
assert bad is False
assert cohen_kappa([1, 1, 0, 0, 1, 0], [1, 1, 0, 0, 1, 0]) == 1.0
print("Q12 ok")
```

Verify: Confirm that 19/20 recall (95 percent point estimate, too few samples) fails the 0.90 lower confidence bound, whereas 950/1000 passes, and verify Cohen's kappa equals 1.0 on perfect agreement.

Pitfalls:
- Re-weight stratified eval metrics by the 0.4 percent production base rate before reporting expected precision.
- Keep the adversarial red-team test set sealed from prompt iteration and run it only at release gating.

Follow-ups: How do you re-calibrate production precision from stratified eval metrics? Apply Bayes' theorem using the measured TPR, FPR, and true base rate `pi = 0.004`: `precision = (TPR * pi) / (TPR * pi + FPR * (1 - pi))`.

Why this is likely: Capital One Science's guardrail research emphasizes benchmark evaluation and LLM-as-judge calibration, and ML engineering roles require automated CI/CD evaluation gates (high confidence).

</details>

<a id="q13"></a>

#### Q13. (Power Day ML domain, no AI) Two weeks after launching a gradient-boosted credit-risk model, offline PR-AUC on recent transactions drops 4 points while training metrics look normal. Walk through how you diagnose the drop, measure the marginal impact of a single feature, and code a Population Stability Index (PSI) drift check.

Round: Power Day - Technical Coding & ML Depth. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: ML lifecycle, drift monitoring, feature impact.

<details>
<summary>Show answer</summary>

Task: Structure a root-cause investigation for a sudden post-launch PR-AUC drop, explain single-feature impact measurement, and implement a production PSI drift detector.

What they grade: Ordered hypothesis-driven debugging (pipeline bugs before retraining), distinguishing feature leakage from covariate shift, exact single-feature ablation methods, and clean monitoring code.

Approach: Check the cheapest, highest-probability causes first. Step 1: Data pipeline and schema integrity. Verify null rates, sentinel codes (e.g., `-999` turning into `0`), timezone or join-key bugs, and upstream feature lag between offline training and online serving. Step 2: Label maturity and selection bias. If recent transactions have not had time to default or charge back, positive labels are artificially missing, depressing apparent precision/recall. Step 3: Covariate or concept shift. Compute PSI on input features and model score distributions against the training baseline to see whether incoming customer mix shifted (for example a new partner channel or macro shock). Step 4: Training leakage. Check if a feature used post-outcome information in offline training that is zero or stale at live inference time.

To measure the marginal impact of a single feature, compare two alternatives: SHAP/gain importance on the already-trained model (fast, zero retraining, but can overstate correlated features) versus leave-one-feature-out (LOFO) retraining and permutation importance on a time-split holdout set. Use permutation importance for fast triage and LOFO retraining before dropping an expensive online feature, because correlated proxies can compensate once the model retrains.

Code:
```python
import math

def compute_psi(expected: list[float], actual: list[float], eps: float = 1e-6) -> float:
    if len(expected) != len(actual) or not expected:
        raise ValueError("bin distributions must be non-empty and equal length")
    se, sa = sum(expected), sum(actual)
    if se <= 0 or sa <= 0:
        raise ValueError("distribution sums must be positive")
    psi = 0.0
    for e_raw, a_raw in zip(expected, actual):
        e = max(e_raw / se, eps)
        a = max(a_raw / sa, eps)
        psi += (a - e) * math.log(a / e)
    return psi

def classify_drift(psi_value: float) -> str:
    if psi_value < 0.10:
        return "stable"
    if psi_value < 0.25:
        return "moderate_shift"
    return "severe_shift"

assert classify_drift(compute_psi([0.2, 0.3, 0.3, 0.2], [0.21, 0.29, 0.31, 0.19])) == "stable"
assert classify_drift(compute_psi([0.25, 0.25, 0.25, 0.25], [0.60, 0.20, 0.10, 0.10])) == "severe_shift"
print("Q13 ok")
```

Verify: Confirm identical distributions yield PSI near `0.0` (`stable`), heavy bin shifts exceed `0.25` (`severe_shift`), and zero-count bins do not trigger `math.log(0)` errors due to `eps` smoothing.

Pitfalls:
- Audit upstream feature null rates, schema changes, and label maturity before launching a retrain.
- Evaluate feature impact on forward time-based splits to match live financial scoring order.

Follow-ups: How do you alert on drift without paging on-call for benign seasonal shifts? Combine feature PSI with predicted-score PSI and require multi-day persistence or a business-metric breach before paging.

Why this is likely: Recent Capital One MLE Power Day reports explicitly list full model lifecycle, measuring the effect of a single feature, bias-variance, and diagnosing post-launch model degradation (medium-to-high confidence).

</details>

<a id="q14"></a>

#### Q14. (Power Day ML domain, no AI) Implement numerically stable top-p (nucleus) sampling with temperature scaling from raw LLM logits, and explain when you would choose greedy, top-k, or top-p decoding in a regulated banking assistant.

Round: Power Day - Technical Coding & ML Depth. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: LLM decoding, numerical stability, PyTorch/Python.

<details>
<summary>Show answer</summary>

Task: Write a numerically stable `top_p_sample(logits, p, temperature, rng)` function that handles overflow, edge values (`p=1.0`, `temperature<=0`), and minimum-one-token inclusion, then justify decoding choices for financial applications.

What they grade: Log-sum-exp subtraction for softmax stability, exact nucleus cutoff semantics (always keeping the first token that crosses cumulative probability `p`), renormalization, and practical product trade-offs.

Approach: Naive `exp(logit / T)` overflows `float64` when logits are large or `T` is small. Subtract `max_logit` after dividing by `temperature` before exponentiating. Sort token indices by probability descending, accumulate probabilities until `cum_prob >= p` (inclusive of the crossing token so the candidate set is never empty even when the top token alone exceeds `p`), renormalize the retained probabilities to sum to 1.0, and draw one token. If `temperature <= 0` or `p <= 0`, fall back deterministically to `argmax` (greedy decoding).

Compare three decoding alternatives for a banking assistant:
1. Greedy decoding (`T=0`): deterministic, highest factual adherence, ideal for structured JSON tool calls, guardrail verdicts, and policy lookups, though repetitive in long prose.
2. Top-k sampling: keeps a fixed number of tokens regardless of entropy; when the model is confident (peaked distribution), large `k` injects low-probability junk tokens, whereas when uncertain, small `k` clips valid phrasing.
3. Top-p (nucleus) sampling (`T=0.2` to `0.5`, `p=0.85` to `0.90`): adapts candidate set size to distribution entropy, keeping 1 to 2 tokens on factual spans while allowing natural phrasing on open-ended explanations. In regulated banking workflows, use greedy (`T=0`) for tool calls and guardrail classification, and low-temperature top-p for customer-facing prose.

Code:
```python
import math
import random

def top_p_sample(
    logits: list[float],
    p: float = 0.9,
    temperature: float = 1.0,
    rng: random.Random | None = None,
) -> tuple[int, list[tuple[int, float]]]:
    if not logits:
        raise ValueError("logits must be non-empty")
    if temperature <= 0.0 or p <= 0.0:
        best = max(range(len(logits)), key=lambda i: logits[i])
        return best, [(best, 1.0)]
    scaled = [x / temperature for x in logits]
    m = max(scaled)
    exps = [math.exp(x - m) for x in scaled]
    total = sum(exps)
    probs = sorted(((e / total, i) for i, e in enumerate(exps)), reverse=True)

    kept = []
    cum = 0.0
    for prob, idx in probs:
        kept.append((idx, prob))
        cum += prob
        if cum >= p:
            break
    kept_sum = sum(prob for _, prob in kept)
    normed = [(idx, prob / kept_sum) for idx, prob in kept]

    r = (rng or random).random()
    acc = 0.0
    for idx, prob in normed:
        acc += prob
        if r <= acc:
            return idx, normed
    return normed[-1][0], normed

idx, dist = top_p_sample([1000.0, 999.0, 990.0], p=0.8, temperature=1.0, rng=random.Random(42))
assert idx in (0, 1) and abs(sum(pr for _, pr in dist) - 1.0) < 1e-9
g_idx, g_dist = top_p_sample([1.0, 5.0, 2.0], p=0.9, temperature=0.0)
assert g_idx == 1 and g_dist == [(1, 1.0)]
top1_idx, top1_dist = top_p_sample([10.0, 0.0, 0.0], p=0.5, temperature=1.0)
assert top1_idx == 0 and len(top1_dist) == 1
print("Q14 ok")
```

Verify: Test large logits (`[1000.0, 999.0]`) to confirm no overflow, `temperature=0.0` greedy fallback, single dominant token exceeding `p`, and retained probabilities summing to `1.0`.

Pitfalls:
- Include the first token that crosses cumulative probability `p` so the candidate set always contains at least one token.
- Scale logits by `temperature` before subtracting the maximum, then renormalize the retained probabilities to sum to `1.0`.

Follow-ups: How does constrained decoding (JSON schema grammar masks) interact with top-p sampling? Apply the grammar mask (`-inf` on invalid tokens) to the logits before softmax and top-p truncation so every sampled token stays schema-valid.

Why this is likely: Top-p (nucleus) sampling coding has been explicitly reported in Capital One experienced ML Engineer interviews, and IFX builds foundation-model experiences requiring deep LLM inference fluency (medium-to-high confidence).

</details>

### Behavioral and job fit

<a id="q15"></a>

#### Q15. (Power Day behavioral, no AI) Tell me about a time you challenged the status quo on an ML or engineering team, or caught a subtle defect in AI-generated code or an automated pipeline before it reached production. What did you change afterward?

Round: Power Day - Behavioral & Job Fit. AI policy: Not allowed. Type: Behavioral. Difficulty: Medium. Topic: Challenging status quo, ownership, AI verification.

<details>
<summary>Show answer</summary>

Task: Deliver a concise, quantified STAR story showing proactive second-layer questioning, personal ownership, and a durable process improvement.

What they grade: Clear personal ownership with "I" actions, willingness to challenge an accepted team default with data, honest verification of AI or automated outputs, and measurable business impact.

Approach: Capital One behavioral interviewers run structured STAR prompts and often move briskly through three or four questions, so keep the initial story to roughly three minutes and leave room for probing follow-ups. Anchor on a concrete ML production example that pairs challenging the status quo with AI verification.

My team was migrating a high-throughput feature-validation and LLM-guardrail service to a new containerized Kubernetes release, and engineers had started using an AI coding assistant to port legacy Spark and Python preprocessing rules quickly. The team's standard process relied on unit tests and manual spot checks before rollout. As the technical lead for the migration, my goal was to hit the launch date while keeping feature parity and safety intact.

One PR generated with an AI assistant passed every unit test and was ready to merge. I challenged the team's "unit tests are enough" norm and built a 48-hour shadow-replay harness comparing legacy and new outputs on 50,000 production records. The diff flagged a 1.8 percent discrepancy: the AI-generated parser silently coerced malformed null timestamps to epoch zero instead of routing them to the missing-value bucket, which skewed velocity features and lowered downstream recall on edge cases. I blocked the merge, fixed the parser, added malformed-payload property tests, and proposed making automated shadow-diff checks a mandatory CI gate for all feature and guardrail migrations.

As a result, we launched on schedule with zero production incidents, caught three similar edge-case bugs in subsequent migrations, and cut post-release rollback time in half.

Pitfalls:
- Name the specific decision you owned, the data behind it, and the trade-off you accepted.
- Describe concrete verification habits, such as shadow replay and property tests, that you apply to AI-generated diffs.

Follow-ups: How did you convince teammates who worried the shadow-diff gate would slow down delivery? How do you decide when an AI assistant is worth using versus writing code from scratch?

Why this is likely: Capital One's official AI and ML guide highlights STAR behavioral rounds with second-layer critical thinking, and "challenging the status quo" plus AI-usage questions are the most frequently reported Capital One Power Day behavioral prompts (high confidence).

</details>

## Prep checklist

- [ ] Practice four mixed DSA problems in 70 minutes on CodeSignal with no autocomplete or external references, banking the first two in under 15 minutes.
- [ ] Rehearse an unfamiliar multi-file codebase workflow with an AI coding assistant: read the README, reproduce the bug first, write scoped prompts, inspect every diff, and add regression tests within 20 minutes.
- [ ] Practice the Virtual Card Number case end to end: frame customer vs bank trade-offs, trace rules quickly, and debug boolean logic without running the code.
- [ ] Prepare a 50 ms p99 latency budget for real-time fraud scoring covering feature lookup, model inference, fallback degradation, and delayed-label retraining.
- [ ] Review cell-based Kubernetes architecture for multi-tenant Ray and Spark workloads, focusing on single-AZ placement, Kueue gang scheduling, and blast-radius isolation.
- [ ] Drill dynamic LLM guardrail design: latency/cost trade-offs of 8B guardian models vs frontier judges, prefix caching, and fail-closed streaming orchestration.
- [ ] Practice computing Wilson confidence bounds, Cohen's kappa, and Population Stability Index (PSI) from memory for rare-event ML evaluation and drift gating.
- [ ] Code numerically stable softmax and top-p nucleus sampling in Python/PyTorch without looking up library helpers.
- [ ] Prepare four crisp 3-minute STAR stories covering challenging the status quo, delivering under unexpected obstacles, tackling a hard technical problem, and catching a wrong AI output.
- [ ] Ask your Capital One recruiter before Power Day which IFX sub-team you will meet and whether your coding hour uses the 30+30 classic split or the Claude Code agentic format.

## Sources

- Capital One Careers, Insider tips for AI and machine learning interviews: https://www.capitalonecareers.com/insider-tips-for-ai-and-machine-learning-interviews-tech-101-cdev (official careers page, high confidence)
- Capital One Careers, What to expect during your Capital One interview: https://www.capitalonecareers.com/what-to-expect-during-your-capital-one-interview-students-101 (official careers page, high confidence)
- Capital One Careers, 4 tips to ace your Capital One case interview: https://www.capitalonecareers.com/4-tips-to-ace-your-capital-one-case-interview-101-students (official careers page, high confidence)
- Capital One Tech, Cell architecture for distributed compute (Ray and Spark on Kubernetes): https://www.capitalone.com/tech/cloud/cell-architecture-for-distributed-compute (official engineering blog, high confidence)
- Capital One Science, DynaGuard: A dynamic guardian model with user-defined policies: https://capitalone.science/publications/dynaguard-a-dynamic-guardian-model (official research publication, high confidence)
- Capital One Science, Input guardrails for safer LLM applications: https://capitalone.science/blog/input-guardrails-llm-safety-chain-of-thought (official engineering blog, high confidence)
- Glassdoor, Capital One Machine Learning Engineer interview reviews: https://www.glassdoor.com/Interview/Capital-One-Machine-Learning-Engineer-Interview-Questions-EI_IE3736.0,11_KO12,37.htm (candidate reports, high confidence)
- FastPrep, Capital One interviews report compilation (experienced MLE Power Day and agentic coding): https://www.fastprep.io/experience/capital-one-interviews-2026-62ntdyeqrj (candidate report aggregator, medium confidence)
- Calibrd, Capital One interview and agentic Power Day overview: https://www.calibrd.com/interview-prep/capital-one-interview (interview aggregator, medium confidence)
- TrueInterview, Capital One Machine Learning Engineer interview study: https://trueinterview.io/study/capitalone-machine-learning-engineer-interview-process (interview aggregator, medium confidence)
- LeetML, Capital One Machine Learning interview guide: https://leetml.org/company/capital-one-ml-interview-guide.html (interview aggregator, medium confidence)
- GitHub, liquidslr/leetcode-company-wise-problems Capital One 3-month and 6-month lists: https://github.com/liquidslr/leetcode-company-wise-problems/tree/main/Capital%20One (crowd-reported LeetCode company tags, low confidence)
