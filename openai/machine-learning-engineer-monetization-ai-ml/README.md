# OpenAI: Machine Learning Engineer, Monetization AI/ML

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

OpenAI's hiring process is decentralized and varies by team. Because this posting's title is Machine Learning Engineer, Monetization AI/ML while the description also refers to a Research Engineer in the Monetization Group, expect a hybrid of OpenAI's ML Engineer and Research Engineer loops. Confirm exact round formats and tool rules with your recruiter.

1. Intro and recruiter screen (about 30 minutes, virtual). Background, motivations for OpenAI, team fit, and logistics; recruiting sends prep materials specifying round formats and tool rules. AI: Not allowed.
2. Technical screens: general coding and ML coding (typically two 60-minute virtual sessions back to back with no break). Round 1 is progressive multi-part coding in CoderPad using the standard library; Round 2 is ML coding in a notebook with NumPy or PyTorch. AI: Not allowed.
3. Onsite general coding and refactoring (one or two 60-minute sessions, virtual by default). Build a stateful in-memory system across progressive requirements, or refactor roughly 100 to 120 lines of convoluted working code while keeping tests green. AI: Allowed in some SWE coding rounds with screen-sharing and narration, prohibited in standard-library RE/MLE rounds; confirm per round.
4. Onsite ML coding and PyTorch or NumPy debugging (one or two 60 to 75 minute notebook sessions). Repair a minimal causal transformer with planted bugs and add a KV cache, write custom backward passes, or improve a classifier on noisy labels. AI: Not allowed.
5. Onsite ML and LLM system design (about 60 minutes, whiteboard or shared doc). Architecture discussion covering retrieval, agent harnesses, serving latency, per-stage evaluation metrics, and team-specific ML systems such as ChatGPT's conversational ad stack. AI: Not allowed.
6. Onsite research, applied math, and statistics (about 60 minutes, optional depending on track). Probability derivations, estimator coding, or applied statistics for experiment rigor and evaluation confidence intervals. AI: Not allowed.
7. Onsite project walkthrough, presentation, and behavioral or hiring manager chats (one to three sessions of 30 to 60 minutes). Present one technically challenging project in detail (scale, formal evaluation, end-to-end ownership) plus conflict resolution and mission alignment. AI: Not allowed.

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | Implement an advertiser credit ledger with expiring grants and out-of-order spends. | Classic algorithm | Technical screens | Not allowed | Medium |
| [Q2](#q2) | Compute minimum turns to clear a 2D ad-slot cooldown grid via multi-source BFS. | Classic algorithm | Technical screens | Not allowed | Medium |
| [Q3](#q3) | Extend a multi-file stateful ad session store with turn history, cooldowns, and TTLs. | Build | Onsite general coding | Allowed | Medium |
| [Q4](#q4) | Review AI-generated ad-eligibility and advertiser deduplication code with four bugs. | Review | Onsite general coding | Allowed | Medium |
| [Q5](#q5) | Fix planted bugs in a minimal causal attention decoder and add an exact KV cache. | Debug | Onsite ML coding | Not allowed | Hard |
| [Q6](#q6) | Implement vectorized L2 1-NN ad retrieval and rewrite it as a neural forward pass. | Build | Technical screens | Not allowed | Medium |
| [Q7](#q7) | Derive and code numerically stable weighted BCE-with-logits forward and backward. | Concept plus code | Onsite ML coding | Not allowed | Hard |
| [Q8](#q8) | Diagnose latency timeouts and duplicate tool-call loops in ads orchestrator traces. | Trace debug | Onsite ML design | Not allowed | Medium |
| [Q9](#q9) | Design ChatGPT's stateful, answer-independent conversational ad stack under tight SLA. | Design | Onsite ML design | Not allowed | Hard |
| [Q10](#q10) | Design multi-index ANN ad retrieval, multi-turn query rewriting, and auction ranking. | Design | Onsite ML design | Not allowed | Hard |
| [Q11](#q11) | Design privacy-controlled ad logging and delivery-versus-impression attribution. | Design | Onsite ML design | Not allowed | Hard |
| [Q12](#q12) | Distill a frontier reasoning teacher into a fast ads orchestrator via SFT and RL. | Design | Onsite ML design | Not allowed | Hard |
| [Q13](#q13) | Build an offline/online eval harness and calibrate a frontier LLM judge on user hides. | Concept plus code | Onsite ML design | Not allowed | Medium |
| [Q14](#q14) | Measure incremental user trust vs revenue lift with cluster bootstrap CIs. | Concept plus code | Onsite applied stats | Not allowed | Medium |
| [Q15](#q15) | Tell me about a high-ownership ML project, its evals, and an AI bug you caught. | Behavioral | Onsite behavioral | Not allowed | Medium |

### General coding: progressive stateful builds (no AI, CoderPad screen)

<a id="q1"></a>

#### Q1. (Technical screen, no AI) Advertisers receive promotional ad credits with an issue timestamp, TTL, and amount, while ad spend events can arrive out of order. Implement CreditLedger with grant(ts, ttl, amount), spend(ts, amount), and balance_at(query_ts) so spends always consume the earliest-expiring active grant first.

Round: Technical screens. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Event replay, sorting, state management.
Related practice: [Design Authentication Manager](https://leetcode.com/problems/design-authentication-manager/) (Medium), [Design Memory Allocator](https://leetcode.com/problems/design-memory-allocator/) (Medium).

<details>
<summary>Show answer</summary>

Task: Build an in-memory credit ledger that handles expiring grants, out-of-order spend arrivals, earliest-expiration consumption, and point-in-time balance queries, returning -1 if any spend up to query_ts overdraws available active credits.

What they grade: Clean data modeling that survives progressive follow-up rules, exact boundary handling at expiration timestamps, and clear tradeoff analysis between eager mutation and deterministic replay.

Approach: Two design alternatives exist. Alternative 1 mutates grant balances eagerly on every spend call using a min-heap keyed by expiration time. Eager mutation is O(log G) per spend when events arrive strictly in order, but out-of-order spends break it because a late-arriving spend with an earlier timestamp can retroactively consume credits that a later spend already used. Alternative 2 stores immutable grant and spend logs and replays events up to query_ts in timestamp order, sorting eligible grants by expiration timestamp ascending. Replay costs O(S * G + G log G + S log S) per query (or O((G + S) log(G + S)) with a sweep-line min-heap over active grants) and handles arbitrary out-of-order arrivals cleanly with zero rollback bugs. For 10,000 events per advertiser, a sweep-line replay finishes in under 5 ms. Start with the clean immutable replay in Part 1, then swap in a heap-backed sweep line if Part 3 scales queries to millions.

Code:
```python
class CreditLedger:
    def __init__(self):
        self.grants = []  # (grant_ts, exp_ts, amount)
        self.spends = []  # (spend_ts, amount)

    def grant(self, ts, ttl, amount):
        self.grants.append((ts, ts + ttl, amount))

    def spend(self, ts, amount):
        self.spends.append((ts, amount))

    def balance_at(self, query_ts):
        active = [[g_ts, e_ts, amt] for g_ts, e_ts, amt in self.grants if g_ts <= query_ts]
        active.sort(key=lambda x: (x[1], x[0]))
        spends = sorted(s for s in self.spends if s[0] <= query_ts)
        for s_ts, need in spends:
            for g in active:
                if need == 0:
                    break
                if g[0] <= s_ts < g[1] and g[2] > 0:
                    take = min(g[2], need)
                    g[2] -= take
                    need -= take
            if need > 0:
                return -1
        return sum(g[2] for g in active if g[1] > query_ts)

led = CreditLedger()
led.grant(10, 50, 100)
led.grant(20, 20, 40)   # expires at 40
led.spend(25, 30)       # uses earliest-expiring grant (exp 40)
assert led.balance_at(30) == 110
assert led.balance_at(45) == 100
led.spend(15, 50)       # out-of-order spend before ts=20
assert led.balance_at(45) == 50
led.spend(50, 60)
assert led.balance_at(55) == -1
print("Q1 ok")
```

Verify: Test exact expiration boundary (spend at ts == exp_ts must not use that grant), out-of-order spend before a later grant, tie-breaking grants with identical expiration timestamps, and overdraft detection.

Pitfalls: Copy grant amounts into a temporary list during balance_at so queries leave self.grants untouched; use a strict `<` check on expiration so credits expire right at exp_ts; enforce `grant_ts <= s_ts` so early spends only draw from already-issued grants.

Follow-ups: Add partial refunds that restore the original grant's expiration timestamp, or snapshot caching every K events to speed up repeated historical queries.

Why this is likely: OpenAI general coding screens frequently use progressive multi-part credit-balance and timestamp-replay problems in CoderPad without AI (candidate reports on Exponent and TensorTonic, medium confidence).

</details>

<a id="q2"></a>

#### Q2. (Technical screen, no AI) Given a 2D grid of conversation topics where 0 is blocked (sensitive), 1 is eligible, and 2 is a freshly seeded ad placement whose cooldown signal propagates to 4-directional neighbors each turn, return the minimum turns until all eligible cells are reached, or -1 if any remain unreachable.

Round: Technical screens. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Multi-source BFS, grid simulation.
Related practice: [Rotting Oranges](https://leetcode.com/problems/rotting-oranges/) (Medium).

<details>
<summary>Show answer</summary>

Task: Simulate synchronous wave propagation across an R x C grid from all initially active cells (value 2) to eligible cells (value 1) while respecting blocked cells (value 0), returning total turns or -1 if any eligible cell is isolated.

What they grade: Synchronous state updates without in-place wave contamination, clean separation of state rules so Parts 2 and 3 (immune cells, recovery countdowns) slot in cleanly, and exact O(R * C) time/space complexity.

Approach: Two alternatives exist. Alternative 1 scans the entire grid every turn, writing into a fresh next_grid copy until no cell changes. That is easy to extend when later parts add complex countdown timers (such as cells recovering after K turns), but its runtime is O(T * R * C), which degrades to O((R * C)^2) on a long snake-shaped grid. Alternative 2 uses multi-source BFS seeded with all initial 2-cells at turn 0. Each eligible cell is enqueued at most once when first reached, giving strict O(R * C) time and O(R * C) auxiliary space. For Part 1, multi-source BFS wins decisively on latency (around 1 second in Python, or 10 to 20 ms in C++, on a 1,000 x 1,000 grid versus minutes or timeouts for O((R * C)^2) full-grid scans). When the interviewer adds Part 3 (cells recover after d turns and can be re-triggered), maintain an explicit active frontier queue or event calendar so each turn only visits active cells.

Code:
```python
from collections import deque

def min_turns_to_clear(grid):
    rows, cols = len(grid), len(grid[0])
    q = deque()
    waiting = 0
    for r in range(rows):
        for c in range(cols):
            if grid[r][c] == 2:
                q.append((r, c, 0))
            elif grid[r][c] == 1:
                waiting += 1
    max_t = 0
    while q:
        r, c, t = q.popleft()
        max_t = max(max_t, t)
        for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and grid[nr][nc] == 1:
                grid[nr][nc] = 2
                waiting -= 1
                q.append((nr, nc, t + 1))
    return max_t if waiting == 0 else -1

assert min_turns_to_clear([[2, 1, 1], [1, 1, 0], [0, 1, 1]]) == 4
assert min_turns_to_clear([[2, 1, 1], [0, 1, 1], [1, 0, 1]]) == -1
assert min_turns_to_clear([[0, 2]]) == 0
print("Q2 ok")
```

Verify: Test grids with zero eligible cells (must return 0, not -1), zero initial seeds with eligible cells (returns -1), disconnected components separated by blocked cells, and 1 x 1 edge cases.

Pitfalls: Compute synchronous wave updates through a queue or separate buffer so a newly activated cell only propagates on the next turn; mark each neighbor visited at enqueue time to prevent duplicate queue entries.

Follow-ups: Add immune cells that never activate, then add a days-to-recovery countdown where activated cells revert after K turns while tracking peak concurrency.

Why this is likely: Multi-part grid infection simulations with progressive immunity and recovery rules are directly reported in OpenAI Research Engineer back-to-back technical screens, and Rotting Oranges appears in the liquidslr OpenAI 3-month and 6-month lists (PracHub first-hand report, medium confidence).

</details>

### Practical coding, refactoring, and AI-code review

<a id="q3"></a>

#### Q3. (Onsite coding, AI assistant allowed where permitted) You inherit a 3-file ad-session service (models.py, store.py, test_store.py) that tracks conversational turns per user session. Implement AdSessionStore so each session retains the last 5 turn summaries, expires after ttl_ms of inactivity, enforces a cooldown_turns gap between ads, and rejects serving if now_ms exceeds ChatGPT's response deadline_ms.

Round: Onsite general coding. AI policy: Allowed. Type: Build. Difficulty: Medium. Topic: Stateful session store, AI-assisted development, API design.

```text
ad_session_service/
  models.py       # @dataclass class TurnRecord: turn_id: int; summary: str; ts_ms: int
  store.py        # class AdSessionStore(ttl_ms): record_turn / can_serve / mark_served (TODO)
  test_store.py   # 4 failing tests below

# test_store.py (currently failing with NotImplementedError)
def test_session_lifecycle():
    store = AdSessionStore(ttl_ms=1000)
    for t in range(1, 7):
        store.record_turn("s1", t, f"turn {t}", now_ms=100 + t)
    assert len(store.sessions["s1"][1]) == 5                   # retains last 5 turns
    assert store.can_serve("s1", 6, 2, 150, 200) is True       # before deadline
    assert store.can_serve("s1", 6, 2, 250, 200) is False      # past deadline_ms
    store.mark_served("s1", 6, now_ms=150)
    assert store.can_serve("s1", 7, 2, 180, 300) is False      # inside cooldown_turns
    assert store.can_serve("s1", 8, 2, 190, 300) is True       # cooldown elapsed
    assert store.can_serve("s1", 9, 2, 1200, 1500) is False    # session expired (TTL)
```

<details>
<summary>Show answer</summary>

Task: Implement AdSessionStore(ttl_ms) with record_turn, can_serve, and mark_served inside an existing multi-file repository while preserving ChatGPT's strict rule that slow ad responses never delay organic answers.

What they grade: Orienting in the existing files before prompting the assistant, scoping prompts to small diffs, auditing every generated line for subtle boundary bugs, and writing deterministic time-injected tests.

Approach: In the existing repo, models.py defines TurnRecord(turn_id, summary, ts_ms), store.py exposes an empty AdSessionStore class with injected clock parameters (now_ms) for deterministic testing, and test_store.py contains 4 failing unit tests covering retention, cooldown, TTL, and deadline checks. Two storage alternatives exist. Alternative 1 uses an external Redis store with native key TTLs, which adds 1 to 3 ms network hops per check and complicates unit testing. Alternative 2 keeps an in-memory per-shard dictionary keyed by session_id with lazy plus periodic eviction, giving O(1) lookups and sub-millisecond checks per eligible turn (roughly 2 KB per active session, or 2 GB for 1 million concurrent sessions).

Delegation and AI workflow: Read models.py and test_store.py first, then prompt the assistant for the AdSessionStore skeleton using explicit now_ms arguments for deterministic time control. Audit the diff for two frequent assistant mistakes: using `>` on `(turn_id - last_ad)` when `>=` is required (which blocks ads for an extra turn), and skipping eviction before checking can_serve (which lets expired sessions serve past TTL).

Code:
```python
class AdSessionStore:
    def __init__(self, ttl_ms):
        self.ttl_ms = ttl_ms
        self.sessions = {}  # sid -> (expires_at, turns, last_ad_turn)

    def _evict(self, now_ms):
        expired = [sid for sid, (exp, _, _) in self.sessions.items() if exp <= now_ms]
        for sid in expired:
            del self.sessions[sid]

    def record_turn(self, sid, turn_id, summary, now_ms):
        self._evict(now_ms)
        _, turns, last_ad = self.sessions.get(sid, (0, [], -10**9))
        turns = (turns + [(turn_id, summary)])[-5:]
        self.sessions[sid] = (now_ms + self.ttl_ms, turns, last_ad)

    def can_serve(self, sid, turn_id, cooldown_turns, now_ms, deadline_ms):
        self._evict(now_ms)
        if now_ms > deadline_ms or sid not in self.sessions:
            return False
        _, _, last_ad = self.sessions[sid]
        return (turn_id - last_ad) >= cooldown_turns

    def mark_served(self, sid, turn_id, now_ms):
        if sid in self.sessions:
            exp, turns, _ = self.sessions[sid]
            self.sessions[sid] = (exp, turns, turn_id)

store = AdSessionStore(ttl_ms=1000)
store.record_turn("s1", 1, "planning Yosemite hike", 100)
assert store.can_serve("s1", 1, 2, 150, 200) is True
assert store.can_serve("s1", 1, 2, 250, 200) is False
store.mark_served("s1", 1, 150)
assert store.can_serve("s1", 2, 2, 180, 300) is False
assert store.can_serve("s1", 3, 2, 190, 300) is True
assert store.can_serve("s1", 4, 2, 1200, 1500) is False
print("Q3 ok")
```

Verify: Run test_store.py plus add edge tests for exact boundary now_ms == deadline_ms, exact expiry exp == now_ms, and turn history truncation beyond 5 turns.

Pitfalls: Scanning all sessions on every call is O(N) at high QPS; in production replace _evict with lazy per-key expiry plus a min-heap or timing wheel for background cleanup.

Follow-ups: Make the store safe for concurrent async tool calls updating the same session_id, and add a user opt-out flag that immediately purges session state.

Why this is likely: OpenAI's official interview guide notes that some coding formats intentionally allow AI tools, Exponent reports AI-allowed narrated coding rounds, and OpenAI's Monetization engineering blog highlights stateful ad sessions and Codex-assisted shipping (official guide + engineering blog, medium confidence).

</details>

<a id="q4"></a>

#### Q4. (Onsite refactoring and review, AI assistant allowed where permitted) An AI assistant generated the 18-line ad-eligibility and advertiser-deduplication function below. Review it like a PR: identify all four planted defects, decide whether to approve or reject, and write the fixed implementation with tests.

Round: Onsite general coding. AI policy: Allowed. Type: Review. Difficulty: Medium. Topic: Code review, privacy/policy invariants, refactoring.

```python
def filter_candidates_buggy(candidates, user_locale, is_under_18, is_sensitive_topic, max_per_advertiser):
    counts = {}
    selected = []
    for ad in candidates.sort_by("score", descending=True):
        if not ad.get("active"):
            continue
        if ad.get("remaining_budget", 0) < 0:
            continue
        if user_locale not in ad.get("locales", ()):
            continue
        adv = ad["advertiser_id"]
        if counts.get(adv, 0) > max_per_advertiser:
            continue
        counts[adv] = counts.get(adv, 0) + 1
        selected.append(ad["ad_id"])
    return selected
```

<details>
<summary>Show answer</summary>

Task: Review the AI-generated snippet above, list every correctness, API, and privacy/policy defect, reject the PR with clear rationale, and ship the corrected code and tests.

What they grade: Catching hallucinated library APIs, spotting silent policy/privacy leaks before production, finding off-by-one and boundary bugs, and making a decisive merge call.

Approach: Reject the PR. Four distinct defects block merging. First, Python lists have no .sort_by() method, so the call raises an AttributeError at runtime; replace it with sorted(candidates, key=lambda x: x["score"], reverse=True). Second, is_under_18 and is_sensitive_topic are accepted as parameters and left unused, violating OpenAI's hard ads policy barring ads for under-18 accounts and sensitive topics like health or politics. Third, checking remaining_budget < 0 admits campaigns with remaining_budget == 0, causing unbillable impressions; reject any candidate with remaining_budget <= 0. Fourth, checking counts.get(adv, 0) > max_per_advertiser permits max_per_advertiser + 1 ads per advertiser; switch to >= so the cap holds exactly. Two design alternatives exist for policy enforcement: inline checks inside the ranker filter versus a dedicated upstream eligibility gate. Keeping both an upstream integrity gate and a fail-closed guard inside the filter wins because defense in depth prevents a misconfigured caller from leaking ads into restricted sessions at under 1 microsecond of latency cost.

Code:
```python
def filter_candidates(candidates, user_locale, is_under_18, is_sensitive_topic, max_per_advertiser):
    if is_under_18 or is_sensitive_topic or max_per_advertiser <= 0:
        return []
    counts = {}
    selected = []
    for ad in sorted(candidates, key=lambda x: x["score"], reverse=True):
        if not ad.get("active", False):
            continue
        if ad.get("remaining_budget", 0) <= 0:
            continue
        if user_locale not in ad.get("locales", ()):
            continue
        adv = ad["advertiser_id"]
        if counts.get(adv, 0) >= max_per_advertiser:
            continue
        counts[adv] = counts.get(adv, 0) + 1
        selected.append(ad["ad_id"])
    return selected

sample_ads = [
    {"ad_id": "a1", "advertiser_id": "adv1", "active": True, "remaining_budget": 10, "locales": ["en-US"], "score": 0.9},
    {"ad_id": "a2", "advertiser_id": "adv1", "active": True, "remaining_budget": 5, "locales": ["en-US"], "score": 0.8},
    {"ad_id": "a3", "advertiser_id": "adv2", "active": True, "remaining_budget": 0, "locales": ["en-US"], "score": 0.95},
    {"ad_id": "a4", "advertiser_id": "adv3", "active": True, "remaining_budget": 20, "locales": ["en-GB"], "score": 0.85},
]
assert filter_candidates(sample_ads, "en-US", False, False, 1) == ["a1"]
assert filter_candidates(sample_ads, "en-US", True, False, 2) == []
assert filter_candidates(sample_ads, "en-US", False, True, 2) == []
print("Q4 ok")
```

Verify: Confirm tests explicitly assert zero output for is_under_18=True, is_sensitive_topic=True, remaining_budget=0, and exact cap enforcement when multiple ads share an advertiser_id.

Pitfalls: Audit every function parameter manually against policy invariants so unused flags like is_under_18 get caught, and use sorted(candidates, ...) so the caller's list stays intact.

Follow-ups: How would you refactor this into composable filter predicates that log granular drop reasons (budget, locale, dedup, policy) for downstream analytics?

Why this is likely: OpenAI's onsite includes a code-refactoring round testing architectural judgment on working-looking code, and the Monetization team relies heavily on Codex with automated guardrails (Exponent guide + OpenAI ad stack post, medium confidence).

</details>

### ML coding and PyTorch or NumPy debugging (no AI, notebook rounds)

<a id="q5"></a>

#### Q5. (Onsite ML debugging, no AI) You are given a buggy minimal causal self-attention decoder whose generated tokens drift after step 1 and whose training loss collapses to near-zero prematurely. Identify the planted bugs in the snippet, fix them, and add an incremental KV cache whose step-by-step output matches full-sequence attention within 1e-6.

Round: Onsite ML coding. AI policy: Not allowed. Type: Debug. Difficulty: Hard. Topic: Transformers, causal masking, KV cache.

```python
import numpy as np

def softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)

def buggy_causal_attn(X, Wq, Wk, Wv, cache=None):
    q = X @ Wq
    k = X @ Wk
    v = X @ Wv
    if cache is not None:
        cache["k"] = k
        cache["v"] = v
        k, v = cache["k"], cache["v"]
    scores = q @ k.T
    mask = np.triu(np.ones_like(scores), k=0)
    scores = scores * (1.0 - mask)
    return softmax(scores, axis=-1) @ v, cache
```

<details>
<summary>Show answer</summary>

Task: Diagnose three classic transformer bugs in the starter code above, fix causal self-attention, and implement cached token-by-token decoding that matches uncached forward passes identically.

What they grade: Systematic hypothesis-driven debugging (checking mask orientation, scaling factor, and KV-cache state updates first), clean KV-cache tensor concatenation, and proving numerical equivalence between cached and uncached decoding.

Approach: First isolate each bug. Bug 1 omits 1 / sqrt(D), inflating dot-product variance by D and pushing softmax into near-zero gradients. Bug 2 sets k=0 (hiding a token from itself) and zeroes out future scores instead of setting them to -inf before softmax; exp(0) = 1 still leaks future token weights into the average, causing training loss to cheat and drop prematurely. Bug 3 during incremental decoding either fails to append new K, V vectors to the cache or applies the wrong positional index offset. Two decoding alternatives exist: recomputing full attention every step costs O(T^2 * D) per token (O(T^3 * D) total), whereas maintaining a KV cache cuts per-token attention to O(T * D) and total generation to O(T^2 * D) at the cost of O(L * T * D) KV memory (roughly 50x faster at T=1,000 for a small orchestrator decoder). In PyTorch/NumPy, express scores as (Q @ K.T) / sqrt(D) + triu(-inf, k=1) and concatenate new (1, D) keys and values along the sequence axis.

Code:
```python
import math, random

def matmul_vec(v, M):
    return [sum(v[k] * M[k][j] for k in range(len(v))) for j in range(len(M[0]))]

def softmax(xs):
    m = max(xs)
    exps = [math.exp(x - m) for x in xs]
    s = sum(exps)
    return [e / s for e in exps]

def causal_attn_full(X, Wq, Wk, Wv):
    T, D = len(X), len(X[0])
    Q = [matmul_vec(x, Wq) for x in X]
    K = [matmul_vec(x, Wk) for x in X]
    V = [matmul_vec(x, Wv) for x in X]
    scale = 1.0 / math.sqrt(D)
    outs = []
    for t in range(T):
        scores = [sum(Q[t][d] * K[s][d] for d in range(D)) * scale for s in range(t + 1)]
        w = softmax(scores)
        outs.append([sum(w[s] * V[s][d] for s in range(t + 1)) for d in range(D)])
    return outs

def causal_attn_step(x_t, Wq, Wk, Wv, cache=None):
    D = len(x_t)
    q, k, v = matmul_vec(x_t, Wq), matmul_vec(x_t, Wk), matmul_vec(x_t, Wv)
    Ks, Vs = ([], []) if cache is None else cache
    Ks = Ks + [k]
    Vs = Vs + [v]
    scale = 1.0 / math.sqrt(D)
    scores = [sum(q[d] * Ks[s][d] for d in range(D)) * scale for s in range(len(Ks))]
    w = softmax(scores)
    out = [sum(w[s] * Vs[s][d] for s in range(len(Vs))) for d in range(D)]
    return out, (Ks, Vs)

rng = random.Random(0)
X = [[rng.gauss(0, 1) for _ in range(4)] for _ in range(5)]
Wq, Wk, Wv = [[[rng.gauss(0, 1) for _ in range(4)] for _ in range(4)] for _ in range(3)]
full = causal_attn_full(X, Wq, Wk, Wv)
cache = None
for t, x_t in enumerate(X):
    o, cache = causal_attn_step(x_t, Wq, Wk, Wv, cache)
    assert all(abs(a - b) < 1e-9 for a, b in zip(full[t], o))
print("Q5 ok")
```

Verify: Assert max absolute difference between full causal attention at every position t and incremental cached decoding is under 1e-6, and verify that perturbing token t+1 does not change output at step t.

Pitfalls: Index RoPE or learned positional embeddings at cache_len during cached decoding; allocate new tensors when appending to the KV cache so autograd stays intact; apply the causal mask before softmax.

Follow-ups: Extend to multi-head grouped-query attention (GQA) and calculate the KV-cache memory footprint in bytes for a 4,096-token conversation in bf16.

Why this is likely: Repairing a small causal transformer with planted bugs and adding an exact KV cache is the single most reported OpenAI ML debugging interview round (leetml.org and TensorTonic guides, medium confidence).

</details>

<a id="q6"></a>

#### Q6. (Technical screen, no AI) Given a batch of conversation-intent embeddings Q of shape (B, D) and ad-index embeddings A of shape (N, D), implement vectorized 1-nearest-neighbor retrieval under squared L2 distance with no Python loops, then rewrite it as a single linear neural layer plus argmax, and explain what changes under L1 distance.

Round: Technical screens. AI policy: Not allowed. Type: Build. Difficulty: Medium. Topic: Vectorization, linear algebra, neural retrieval.

```python
# Starter interface (implement without Python loops in NumPy)
# Q: float32 array of shape (B, D) -- batch of conversation-intent embeddings
# A: float32 array of shape (N, D) -- ad-index embeddings
# Return: int64 array of shape (B,) with the index of the nearest ad per query

def nn_l2(Q, A):
    raise NotImplementedError

def nn_linear(Q, A):
    # Express exact L2 1-NN as a single linear layer (Q @ W + b) + argmax
    raise NotImplementedError
```

<details>
<summary>Show answer</summary>

Task: Compute exact 1-NN indices for B intent queries against N ad embeddings via matrix multiplication, derive the exact linear-layer weights W and bias b, and analyze the L1 distance follow-up.

What they grade: Expanding squared Euclidean distance without broadcasting a huge (B, N, D) tensor, spotting that ||q||^2 is constant across candidates for a fixed query, and understanding why L1 is non-linear in q.

Approach: Two vectorized alternatives exist. Alternative 1 broadcasts Q[:, None, :] - A[None, :, :] into a (B, N, D) tensor. For B=512, N=50,000, D=256 in float32, that allocates 26.2 GB and OOMs. Alternative 2 expands ||q - a||^2 = ||q||^2 + ||a||^2 - 2 q a^T, computing Q @ A.T in one GEMM call using O(B * N) memory (102 MB, over 250x smaller). To express 1-NN as a neural forward pass, note that minimizing ||q||^2 + ||a_j||^2 - 2 q a_j^T over j equals maximizing 2 q a_j^T - ||a_j||^2 because ||q||^2 is constant across candidates. Thus a single linear layer y = q W + b with W = 2 * A.T (D x N) and b_j = -||a_j||^2 followed by argmax reproduces exact L2 1-NN. Under L1 distance sum_d |q_d - a_{j,d}|, absolute value couples coordinates nonlinearly, so one linear layer cannot represent it; you need a 2-layer ReLU network using |u| = ReLU(u) + ReLU(-u) of width 2 * N * D.

Code:
```python
import random

# Loop-free NumPy solution (use in notebook interviews)
def nn_l2(Q, A):
    q_norm = np.sum(Q * Q, axis=1, keepdims=True)       # (B, 1)
    a_norm = np.sum(A * A, axis=1, keepdims=True).T     # (1, N)
    dists_sq = np.maximum(q_norm + a_norm - 2.0 * (Q @ A.T), 0.0)
    return np.argmin(dists_sq, axis=1)

def nn_linear(Q, A):
    W = 2.0 * A.T                                        # (D, N)
    b = -np.sum(A * A, axis=1)                           # (N,)
    return np.argmax(Q @ W + b, axis=1)

# Dependency-free stdlib equivalence check (runs without NumPy installed)
def _nn_l2_ref(queries, ads):
    return [min(range(len(ads)), key=lambda j: sum((q[d] - ads[j][d]) ** 2 for d in range(len(q)))) for q in queries]

def _nn_linear_ref(queries, ads):
    b = [-sum(v * v for v in a) for a in ads]
    return [max(range(len(ads)), key=lambda j: 2.0 * sum(q[d] * ads[j][d] for d in range(len(q))) + b[j]) for q in queries]

rng = random.Random(0)
Q_emb = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(10)]
A_emb = [[rng.gauss(0, 1) for _ in range(6)] for _ in range(25)]
assert _nn_l2_ref(Q_emb, A_emb) == _nn_linear_ref(Q_emb, A_emb)
try:
    import numpy as np
    Q_np, A_np = np.array(Q_emb), np.array(A_emb)
    assert np.array_equal(nn_l2(Q_np, A_np), nn_linear(Q_np, A_np))
except ImportError:
    pass
print("Q6 ok")
```

Verify: Compare nn_l2 and nn_linear across random embeddings, identical duplicate ads, and unit-normalized embeddings (where bias b is constant -1 and L2 reduces to maximum inner product search).

Pitfalls: Clamp squared distances at 0 before taking sqrt so floating-point cancellation like -1e-7 never produces NaNs, and keep the factor of 2 on W = 2 * A.T so dot products stay balanced against -||a||^2.

Follow-ups: How does this connect to approximate nearest neighbor (ANN) indices like HNSW or IVF-PQ when N grows to 100 million product feed ads?

Why this is likely: Vectorizing 1-NN and expressing it as a neural forward pass (with the L1 follow-up) was directly reported in multiple OpenAI MLE and Research Engineer technical screens on Glassdoor and PracHub (medium confidence).

</details>

<a id="q7"></a>

#### Q7. (Onsite ML coding, no AI) Your ad-ranking model predicts click logits z for imbalanced traffic with per-example importance weights w. Implement a numerically stable weighted binary cross-entropy forward pass and its hand-derived backward gradient dL/dz without calling torch.nn.functional, and verify gradients via finite differences on extreme logits (-50 to +50).

Round: Onsite ML coding. AI policy: Not allowed. Type: Concept plus code. Difficulty: Hard. Topic: Numerical stability, autograd, calibration.

<details>
<summary>Show answer</summary>

Task: Implement overflow-safe weighted BCE-with-logits forward and backward passes and verify exact gradient agreement against central finite differences across extreme logit magnitudes.

What they grade: Log-sum-exp numerical stability under extreme logits, clean chain-rule derivation without redundant sigmoid/log cancellation, and finite-difference gradient checking.

Approach: Two implementations exist. Alternative 1 computes p = sigmoid(z) first and then -(y log p + (1 - y) log(1 - p)). When z < -88.7 in float32, exp(-z) overflows to inf (and at z = +50, p = sigmoid(z) rounds to 1.0 in float32 so 1 - p becomes 0.0, making log(1 - p) = -inf and producing NaN gradients). Alternative 2 rewrites the per-example loss directly in terms of z: L_i = log(1 + exp(z_i)) - y_i * z_i = max(z_i, 0) - z_i * y_i + log(1 + exp(-|z_i|)). Because -|z_i| is always <= 0, exp(-|z_i|) stays in (0, 1], preventing overflow for all finite floats. For the weighted mean L = sum_i w_i L_i / sum_i w_i, differentiating gives dL_i/dz_i = sigmoid(z_i) - y_i, so dL/dz_i = w_i * (sigmoid(z_i) - y_i) / sum_j w_j. Computing sigmoid piecewise (1 / (1 + exp(-z)) for z >= 0 and exp(z) / (1 + exp(z)) for z < 0) keeps the backward pass equally overflow-free. In ads ranking, you can correct for negative downsampling (rate r) either by using importance weights w_i during training (w_neg = 1/r, w_pos = 1), or by training unweighted and recalibrating predicted probabilities q back to true base-rate CTR at serving time via log-odds shift logit_true = log(q / (1 - q)) + log(r); choose exactly one method, since combining both double-corrects.

Code:
```python
import math

def bce_fwd_bwd(logits, targets, weights):
    w_sum = sum(weights)
    losses, grads = [], []
    for z, y, w in zip(logits, targets, weights):
        l = max(z, 0.0) - z * y + math.log1p(math.exp(-abs(z)))
        p = 1.0 / (1.0 + math.exp(-z)) if z >= 0 else math.exp(z) / (1.0 + math.exp(z))
        losses.append(w * l)
        grads.append(w * (p - y) / w_sum)
    return sum(losses) / w_sum, grads

z = [-50.0, -1.2, 0.0, 2.5, 50.0]
y = [0.0, 1.0, 0.0, 1.0, 1.0]
w = [1.0, 2.0, 1.0, 1.0, 3.0]
loss, grad = bce_fwd_bwd(z, y, w)
assert math.isfinite(loss) and all(math.isfinite(g) for g in grad)
eps = 1e-6
for i in range(len(z)):
    zp, zm = list(z), list(z)
    zp[i] += eps; zm[i] -= eps
    ng = (bce_fwd_bwd(zp, y, w)[0] - bce_fwd_bwd(zm, y, w)[0]) / (2 * eps)
    assert abs(grad[i] - ng) < 1e-5
print("Q7 ok")
```

Verify: Run finite-difference checks at extreme logits (-50, +50), zero logits, and non-uniform weights; confirm zero NaNs or Infs.

Pitfalls: Normalize weighted losses and gradients by sum(weights) so step sizes stay consistent across batches, and run finite-difference checks in float64 with eps=1e-6 to avoid cancellation noise.

Follow-ups: How does negative downsampling bias predicted pCTR in an ad auction, and how do you invert the log-odds shift at serving time so eCPM bids stay calibrated?

Why this is likely: 60 to 75 minute OpenAI ML coding rounds heavily test numerical stability (cross-entropy, streaming entropy) and hand-written backward passes in NumPy/PyTorch (PracHub and leetml.org reports, medium confidence).

</details>

### Trace debugging: agentic ads orchestrator

<a id="q8"></a>

#### Q8. (Onsite ML domain, no AI) Your post-trained ads orchestrator LLM times out before ChatGPT finishes streaming in 14% of eligible turns, causing dropped ad deliveries. Inspect the sample tool-call trace below, identify the root causes, implement a guarded orchestrator controller, and design a regression eval.

Round: Onsite ML design. AI policy: Not allowed. Type: Trace debug. Difficulty: Medium. Topic: Agentic tool-calling, latency debugging, loop guards.

```text
# Production orchestrator trace (server-side budget: 120 ms, max_steps: 4)
# Tool schema: retrieve_ads(query: str, index: str) -> {"count": int, "ads": list, "error": str | None}
turn_id=88412 | session_id="s_9f3a" | budget_ms=120 | intent="best waterproof hiking boots Yosemite"
t=000ms | step=0 | remaining_ms=120 | call: retrieve_ads(query="waterproof hiking boots", index="product_feed")
t=042ms | step=0 | latency_ms=42    | resp: {"count": 0, "ads": [], "error": "index_timeout"}
t=042ms | step=1 | remaining_ms=78  | call: retrieve_ads(query="waterproof hiking boots", index="product_feed")
t=083ms | step=1 | latency_ms=41    | resp: {"count": 0, "ads": [], "error": "index_timeout"}
t=083ms | step=2 | remaining_ms=37  | call: retrieve_ads(query="waterproof hiking boots", index="product_feed")
t=126ms | step=2 | latency_ms=43    | resp: {"count": 0, "ads": [], "error": "index_timeout"}
t=126ms | controller_abort: DEADLINE_EXCEEDED (elapsed_ms=126 > budget_ms=120)
outcome: 0 ads delivered, organic answer stream unaffected, 3 wasted RPCs to degraded shard
```

<details>
<summary>Show answer</summary>

Task: Diagnose why the ads orchestrator exhausts its latency budget in the trace above, write a guarded execution controller that prevents duplicate calls and enforces hard deadlines, and specify the eval gate.

What they grade: Reading structured traces systematically, distinguishing transient tool errors from empty inventory, designing bounded fallback behavior, and closing the loop with an eval gate.

Approach: Two root causes appear in the trace. First, the retrieval tool swallows an index_timeout as count=0, and the orchestrator has no structured error policy or duplicate-call guard, so it retries the exact same query three times in a row. Second, the orchestrator lacks a remaining-time deadline check before issuing each tool call, letting cumulative latency exceed 120 ms even when the first failure already proved the index was degraded. Two remediation alternatives exist. Alternative 1 relies purely on prompting or post-training the LLM to stop retrying; that reduces loop frequency but cannot guarantee hard p99 latency bounds under tail outages. Alternative 2 combines post-training on structured error tokens (retryable vs empty_inventory) with a deterministic runtime controller that tracks seen (tool, query) tuples, caps steps (e.g., max 4), and enforces a hard remaining-latency budget before every tool dispatch. Returning no ad is an ordinary, successful outcome in ChatGPT Ads, so failing fast on a duplicate call or budget breach protects GPU compute and keeps answer latency untouched.

Code:
```python
def run_orchestrator_guarded(tool_fn, max_steps=4, deadline_ms=120):
    seen = set()
    elapsed = 0
    for step in range(max_steps):
        req = tool_fn(step, seen)
        if req["action"] == "stop":
            return {"status": req["reason"], "steps": step + 1}
        key = (req["tool"], req["query"])
        if key in seen:
            return {"status": "aborted_duplicate_call", "steps": step + 1}
        seen.add(key)
        elapsed += req["latency_ms"]
        if elapsed > deadline_ms:
            return {"status": "timeout_no_ad", "steps": step + 1}
    return {"status": "budget_exhausted_no_ad", "steps": max_steps}

calls = [
    {"action": "call", "tool": "retrieve", "query": "hiking shoes", "latency_ms": 40},
    {"action": "call", "tool": "retrieve", "query": "hiking shoes", "latency_ms": 40},
]
assert run_orchestrator_guarded(lambda i, _: calls[i])["status"] == "aborted_duplicate_call"
slow = [
    {"action": "call", "tool": "retrieve", "query": "q1", "latency_ms": 70},
    {"action": "call", "tool": "score", "query": "c1", "latency_ms": 70},
]
assert run_orchestrator_guarded(lambda i, _: slow[i])["status"] == "timeout_no_ad"
print("Q8 ok")
```

Verify: Test duplicate-query abort, cumulative deadline abort, normal early stop, and step-cap exhaustion. In offline replay, build a 500-trace failure-class eval (index timeouts, empty pools, malformed tool JSON) and gate deploys on under 1% duplicate calls and at least 99% p99 adherence to the deadline while holding ad relevance steady.

Pitfalls: Retrying with identical queries on a degraded shard amplifies load into a retry storm; hiding tool errors as empty arrays tricks the LLM into hallucinating broader, off-topic queries.

Follow-ups: How would you pass remaining_ms into the orchestrator's prompt or system state so it skips secondary retrieval and jumps straight to ranking when time is tight?

Why this is likely: OpenAI's Monetization engineering blog explicitly describes an LLM orchestrator calling retrieval, scoring, and auction tools under a strict chat-response deadline, and OpenAI ML system design prompts frequently test handling tool errors, timeouts, and runaway loops (official engineering blog + leetml.org, high confidence for domain, medium for format).

</details>

### ML and LLM system design (with worked numbers)

<a id="q9"></a>

#### Q9. (Onsite ML system design, no AI) Design ChatGPT's conversational ad serving stack so ads remain completely independent of organic answers, support multi-turn stateful intent, and never delay ChatGPT's response stream. Include latency budgets, capacity math, and failure modes.

Round: Onsite ML design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Conversational ad architecture, answer independence, serving SLA.

<details>
<summary>Show answer</summary>

Task: Architect an end-to-end conversational ads system that forks asynchronously off eligible turns, runs a stateful LLM-orchestrated pipeline, and returns a labeled ad plus neutral preamble only if it beats ChatGPT's response completion.

What they grade: Enforcing strict service/model isolation for answer independence, sizing QPS and latency budgets realistically, designing graceful degradation where returning no ad is normal, and defining per-stage metrics.

Approach: Fork eligible turns at the gateway into two isolated services with separate models, codebases, and failure domains: organic ChatGPT generation and the asynchronous Ads Orchestrator. An upfront integrity gate (checking tier, under-18 prediction, opt-out settings, and sensitive topics like health or politics) drops ineligible traffic before starting a stateful ads session. The session keeps rolling turn context so multi-turn goals refine intent incrementally. Inside the session, a post-trained orchestrator LLM invokes retrieval, filtering, relevance/pCTR scoring, and auction tools, then writes a short neutral preamble. The client displays the labeled bundle below the answer only if it arrives before streaming completes.

Numbers: Assume 100,000 peak QPS across free/Go turns and 30% passing the integrity and commercial-intent gate (30,000 orchestrator QPS). Target p95 ad-stack budget: 400 ms (inside a 1.5 to 3.0 s organic stream): integrity gate 15 ms, query rewrite 80 ms, ANN retrieval 35 ms, filtering 15 ms, scoring 60 ms, auction plus appropriateness check 50 ms, preamble 90 ms, overhead 55 ms. At 120 QPS per batched inference replica, 30,000 QPS needs ~250 replicas plus 30% headroom (~325 replicas).

Alternatives: Alternative 1 co-generates the answer and ad in ChatGPT's main prompt, violating answer independence and coupling organic uptime to ad-stack failures. Alternative 2 runs stateless per-message keyword matching, missing multi-turn intent evolution. The isolated stateful orchestrator wins on neutrality and relevance.

Risks: Late ads flashing after stream-end (drop any bundle past deadline); integrity classifier drift (canary shadow audits); wasted GPU compute on non-commercial turns (lightweight pre-orchestrator intent gate).

Follow-ups: How do you distinguish server-side delivery from user-facing impression in billing and attribution logs, and how do you handle multi-turn ad follow-up chats?

Why this is likely: This directly reflects the architecture published by OpenAI's Monetization engineering team for ChatGPT Ads alongside OpenAI's standard 60-minute ML system design loop (official engineering blog + candidate reports, high confidence for domain, medium for round).

</details>

<a id="q10"></a>

#### Q10. (Onsite ML system design, no AI) Design the multi-index semantic retrieval, eligibility filtering, and quality-adjusted auction ranking funnel for conversational ads across 100,000+ advertisers and tens of millions of creatives and product feeds.

Round: Onsite ML design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: ANN retrieval, multi-stage ranking, auction mechanics.

<details>
<summary>Show answer</summary>

Task: Design a low-latency retrieval-to-auction funnel that maps rewritten conversational intents to ad candidates, applies hard budget/pacing/policy filters, predicts calibrated engagement and relevance, and runs a quality-adjusted auction.

What they grade: Funnel sizing with concrete fan-out numbers, handling heterogeneous indices (regular ads vs product feed ads with review signals), separating orchestrator nomination from auction pricing, and calibration of eCPM components.

Approach: Build four tool-invoked stages. First, the orchestrator distills multi-turn context into 1 to 3 commercial-intent queries, encodes each into a 256-dim int8 embedding, and searches specialized HNSW/IVF-PQ indices in parallel (standard ads alongside product feed ads enriched with review signals). Second, an eligibility filter drops inactive campaigns, locale/policy mismatches, exhausted budgets, paced-out ads, and excess ads per advertiser. Third, a ranker scores surviving candidates for semantic relevance, calibrated pCTR/pCVR, historical performance, and conversational appropriateness. Fourth, the orchestrator nominates plausible candidates to a deterministic auction tool that enforces quality reserves, ranks by bid * pEvent + alpha * relevance - beta * pHide, and computes second-price or VCG clearing prices so the LLM never sets prices.

Numbers: Per eligible turn, 50 million indexed ads narrow through 2 queries x 500 ANN candidates (1,000 retrieved) to ~250 post-filter candidates, top 30 scored, top 5 nominated to auction, and 1 winner (or 0 below reserve). Fifty million 256-dim int8 vectors take 12.8 GB raw (~25 GB with HNSW links), fitting in RAM across 4 shards at under 25 ms p99.

Alternatives: Alternative 1 lets the LLM pick the winner and price directly, breaking truthful bidding and pacing auditability. Alternative 2 uses keyword inverted indices, failing when users describe goals without product keywords.

Risks: Cold-start starvation for new advertisers (exploration bonuses); pacing oscillation from stale budget reads (5 to 10 s token-bucket refresh); multi-query duplicates flooding the auction (semantic + advertiser dedup).

Follow-ups: How do you train the pCTR and pHide models when most turns intentionally return zero ads (selection bias), and how do you tune the reserve price to protect user trust?

Why this is likely: The job description specifically calls out search relevance, ads ranking, and LLMs, and OpenAI's Monetization engineering blog details this exact multi-index ANN, filtering, scoring, and auction separation (official blog + job spec, high confidence for domain, medium for round).

</details>

<a id="q11"></a>

#### Q11. (Onsite ML system design, no AI) Design the logging, attribution, and privacy-controlled data pipeline for ChatGPT Ads that tracks granular funnel outcomes, supports advertiser reporting, and feeds model training without ever exposing private user conversations to advertisers.

Round: Onsite ML design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Data pipelines, privacy boundaries, attribution, ML feedback loops.

<details>
<summary>Show answer</summary>

Task: Design an end-to-end event pipeline that separates server-side ad delivery from client-side impressions, records per-stage drop reasons, enforces strict user privacy and opt-out controls, and produces clean training datasets.

What they grade: Clear architectural boundaries between private conversation logs and advertiser reporting, handling delayed/missing client acknowledgements, preventing data leakage across opted-out users, and back-of-the-envelope storage/throughput math.

Approach: Split telemetry into three isolated streams joined by an ephemeral salted request_id. Stream 1 (Serving Funnel) logs granular backend outcomes: ineligible turn, no retrieval, empty pool, filter drop code, auction loss, or server-side delivery. Stream 2 (Client Impression & Feedback) records acknowledged user-facing impressions (only when rendered before stream-end), clicks, hides, and surveys. Stream 3 (Privacy-Controlled Gateway) strips PII, filters out users who disabled personalization or cleared ad data, and routes to two isolated zones: (a) aggregated, k-anonymous campaign metrics in Ads Manager (never raw prompts or user IDs), and (b) retention-bounded internal snapshots for pCTR, relevance, and orchestrator training.

Numbers: At 30,000 eligible turns/sec and ~2 KB compressed funnel telemetry per turn, ingestion is 60 MB/sec (~5.2 TB/day). With 10% impression rate (3,000/sec) and 5% interaction rate (150/sec), 15-minute impression joins plus 24-hour conversion joins require ~54 GB of hot streaming state (Kafka + Flink RocksDB).

Alternatives: Alternative 1 bills and trains directly on server-side deliveries, which overcharges advertisers when late ads are dropped client-side and poisons pCTR labels. Alternative 2 exposes anonymized prompt snippets to advertisers, violating conversation privacy and creating re-identification risk.

Risks: Client retry duplicates double-billing impressions (idempotent dedup on request_id + ad_id); delayed deletion/opt-out requests persisting in training data (consent-ledger checks and tombstone compaction before each training snapshot).

Follow-ups: How do you handle attribution for multi-turn assisted conversions when a user clicks an ad three turns later, and how do you prevent training-serving skew in feature logging?

Why this is likely: OpenAI's Monetization engineering blog specifically highlights granular funnel outcome logging, separating server-side delivery from client impressions, and privacy-controlled analytics for measurement and model improvement (official engineering blog, high confidence for domain, medium for round).

</details>

### ML domain depth: post-training, evaluation, and applied statistics

<a id="q12"></a>

#### Q12. (Onsite ML domain, no AI) Your frontier reasoning model achieves high ad-relevance and appropriateness scores as an orchestrator, but it is 6x too slow and expensive for live traffic. Design a distillation, supervised fine-tuning (SFT), and policy-optimization (RL) pipeline to train a fast production orchestrator that preserves quality and abstention accuracy.

Round: Onsite ML design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Distillation, SFT, policy optimization, LLM post-training.

<details>
<summary>Show answer</summary>

Task: Design a post-training pipeline that transfers a slow frontier teacher's multi-turn intent reasoning and tool-calling judgment into a compact, low-latency student orchestrator using SFT and RL.

What they grade: Concrete reward design balancing user value, advertiser value, and abstention; preventing reward hacking (e.g., always showing ads or always abstaining); latency/cost math; and offline-to-online rollout discipline.

Approach: Run a three-stage post-training loop. Stage 1 (Teacher Distillation & SFT): Run the frontier teacher offline on stratified permitted multi-turn conversations (commercial intent, hypothetical mentions, sensitive abstentions). Filter traces with automated verifiers (valid tool JSON, no duplicate queries, policy compliance, high judge score) and SFT an 8B to 16B student on verified tool trajectories and preambles. Stage 2 (Policy Optimization via GRPO/PPO): Because SFT suffers from exposure bias on sparse live retrieval, run online RL in a simulated ad-stack sandbox (real ANN index + frozen auction) using reward R = w_rel * judge_relevance + w_util * user_value - w_hide * hide_penalty - w_lat * step_latency - w_pol * policy_penalty, explicitly rewarding correct "no ad" abstention. Stage 3 (Self-Improvement): Sample live student deliveries, score with the frontier judge plus human clicks/hides/surveys, and refresh via iterative DPO/GRPO.

Numbers: If the frontier teacher takes 600 ms at 0.006 USD/turn and the distilled student takes 85 ms at 0.0005 USD/turn, distillation cuts serving cost 12x at 30,000 QPS (~15.6M to ~1.3M USD/day) while meeting the 400 ms SLA.

Alternatives: Alternative 1 uses SFT alone, which degrades when step-1 retrieval differs from teacher trajectories. Alternative 2 optimizes RL on raw CTR, causing clickbait and high hide rates.

Risks: Reward hacking with verbose preambles that flatter the judge (length penalties + human recalibration); safety abstention drift during RL (KL penalty to SFT reference + hard abstention regression gate).

Follow-ups: How would you design the sandbox environment so RL rollouts run at 10,000 trajectories/minute without hitting production ad databases?

Why this is likely: The job description explicitly requires familiarity with distillation, supervised fine-tuning, and policy optimization, and OpenAI's Monetization blog describes using its strongest reasoning models to evaluate and train smaller, faster orchestrator workers (job spec + official engineering blog, high confidence).

</details>

<a id="q13"></a>

#### Q13. (Onsite ML domain, no AI) You deploy a frontier LLM-as-judge to evaluate ad relevance, preamble neutrality, and conversational appropriateness across millions of turns. Design the offline and online evaluation harness, explain how you calibrate the judge against human labels and user hides, and implement the calibration metric check.

Round: Onsite ML design. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: LLM-as-judge, eval design, calibration.

<details>
<summary>Show answer</summary>

Task: Design a rigorous multi-stage evaluation harness for ChatGPT Ads, specify how to calibrate a frontier LLM judge against human raters and live user feedback, and compute precision, recall, and Cohen's kappa on a golden set.

What they grade: Building stratified golden sets, measuring chance-corrected inter-rater agreement (Cohen's kappa) on imbalanced classes, separating offline release gates from online guardrails, and detecting judge drift.

Approach: Organize evaluation into three layers. First, maintain a versioned 2,000-conversation golden set stratified across commercial verticals, multi-turn intent shifts, hypothetical mentions ("imagine I owned a hotel"), and sensitive abstention boundaries (health, politics, under-18). Score every candidate model per stage on retrieval recall@50, filter accuracy, orchestrator abstention F1, preamble neutrality, and end-to-end appropriateness. Second, calibrate the frontier LLM judge against triple-annotated human labels on the golden set. Two calibration metrics exist. Alternative 1 tracks raw percent agreement, which looks high (e.g., 92%) when 90% of ads are acceptable, hiding poor recall on bad ads. Alternative 2 tracks precision, recall on the minority failure class (inappropriate ads), and Cohen's kappa (chance-corrected agreement), requiring kappa of at least 0.75 and bad-ad recall of at least 0.90 before trusting the judge as a release gate. Third, pair automated judge scores with live user signals (hide rate, dismissal reasons, neutral-voice survey scores, organic retention) so human taste overrides model preference whenever they diverge.

Code:
```python
def judge_metrics(human, judge):
    tp = sum(1 for h, j in zip(human, judge) if h == 1 and j == 1)
    fp = sum(1 for h, j in zip(human, judge) if h == 0 and j == 1)
    fn = sum(1 for h, j in zip(human, judge) if h == 1 and j == 0)
    tn = sum(1 for h, j in zip(human, judge) if h == 0 and j == 0)
    n = len(human)
    po = (tp + tn) / n
    pe = ((tp + fp) * (tp + fn) + (tn + fp) * (tn + fn)) / (n * n)
    kappa = (po - pe) / (1.0 - pe) if pe < 1.0 else 0.0
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    return {"precision": round(prec, 3), "recall": round(rec, 3), "kappa": round(kappa, 3)}

m = judge_metrics([1, 1, 0, 0, 1, 0, 1, 0], [1, 1, 0, 1, 1, 0, 0, 0])
assert m["precision"] == 0.75 and m["recall"] == 0.75 and m["kappa"] == 0.5
print("Q13 ok")
```

Verify: Test edge cases including 100% agreement (kappa = 1.0), constant majority-class predictions (kappa = 0.0 despite high raw accuracy), and zero positive predictions (safe zero-division guard).

Pitfalls: Use a distinct model family or rubric to judge preambles so self-preference bias stays out of your scores, and re-calibrate the judge after every base model update so release thresholds stay anchored.

Follow-ups: How do you handle human rater disagreement on subjective "tastefulness" labels, and how do you estimate true precision/recall on unlabeled production traffic via importance sampling?

Why this is likely: OpenAI interviewers explicitly probe whether candidates have a formal eval framework rather than vibes-based checks, and the Monetization blog emphasizes frontier model-based evaluation steered by human feedback (Exponent guide + official blog, high confidence).

</details>

<a id="q14"></a>

#### Q14. (Onsite applied statistics, no AI) You launch a new ads orchestrator model that increases ad revenue by 3.2% in a 14-day user-level A/B test, while user hide rate rises by 0.15% and 7-day retention dips slightly. Explain why naive turn-level t-tests fail here, how you handle advertiser budget interference, and implement a cluster-level paired bootstrap confidence interval for relative lift.

Round: Onsite applied stats. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Experimentation, bootstrap CIs, marketplace interference.

<details>
<summary>Show answer</summary>

Task: Diagnose statistical pitfalls in conversational ad experiments (within-user correlation and shared advertiser budget cannibalization), decide whether to ship, and code a cluster-level bootstrap CI for relative lift.

What they grade: Correct unit of randomization vs unit of analysis, recognizing two-sided marketplace interference in ad auctions, using nonparametric bootstrap or delta-method variance for ratio metrics, and prioritizing long-term user trust over short-term revenue.

Approach: Two statistical issues invalidate naive analysis. First, turns within the same user are strongly correlated; clustering variance at the user (randomization) level prevents the 3x to 5x standard-error underestimation that happens when you run a t-test over 50 million turns. Second, in an ads marketplace, control and treatment users compete for the same capped advertiser daily budgets: if treatment spends an advertiser's budget faster early in the day, control sees fewer ads and artificially lower revenue, exaggerating treatment lift (budget cannibalization). Two experimental designs address this. Alternative 1 runs a user-level split with cluster-robust variance (delta method or user-level bootstrap); it is fast and high-powered for user-trust guardrails (hide rate, retention), but biased for revenue under tight budgets. Alternative 2 runs budget-split experiments (splitting each campaign's budget 50/50 across isolated control/treatment auctions) or time/geo switchbacks. Pairing a budget-split test with user-level cluster bootstrap CIs gives unbiased revenue lift and valid trust guardrails. Because OpenAI's stated ads principles prioritize long-term user trust over revenue, a statistically significant rise in hide rate or retention dip blocks launch even at +3.2% revenue until you slice by intent class and tighten the relevance reserve.

Code:
```python
import random

def bootstrap_lift_ci(control, treat, n_boot=2000, seed=42):
    r = random.Random(seed)
    n = len(control)
    lifts = []
    for _ in range(n_boot):
        idxs = [r.randrange(n) for _ in range(n)]
        c_mean = sum(control[i] for i in idxs) / n
        t_mean = sum(treat[i] for i in idxs) / n
        lifts.append((t_mean - c_mean) / c_mean)
    lifts.sort()
    lo = lifts[int(0.025 * n_boot)]
    hi = lifts[int(0.975 * n_boot)]
    return sum(lifts) / n_boot, lo, hi

mean_l, lo_l, hi_l = bootstrap_lift_ci([1.0, 1.1, 0.9, 1.05, 0.95], [1.1, 1.2, 1.0, 1.15, 1.05])
assert lo_l > 0.05 and hi_l < 0.15
print("Q14 ok")
```

Verify: Confirm deterministic seed reproducibility, verify that identical control and treatment clusters produce a CI spanning 0, and check that resampling happens over paired clusters (time windows or matched strata), never individual turns.

Pitfalls: Use sequential testing or fixed-horizon readouts to control Type I error, and run experiments for at least 14 days so week-2 user fatigue surfaces past early novelty effects.

Follow-ups: How would you apply CUPED (variance reduction using pre-experiment user activity) to detect a 0.05% retention movement without doubling experiment duration?

Why this is likely: OpenAI Research Engineer loops include an applied statistics round testing how much to trust an eval or experiment number using bootstrap confidence intervals (TensorTonic + PracHub RE reports, medium confidence).

</details>

### Project deep dive and AI-use behavioral

<a id="q15"></a>

#### Q15. (Onsite project deep dive and behavioral, no AI) Walk me through the most technically ambiguous ML system you owned end to end: how did you prove it worked with formal evals rather than vibes, how did you resolve a major technical disagreement, and tell me about a time an AI coding assistant produced a subtle bug you caught before shipping.

Round: Onsite behavioral. AI policy: Not allowed. Type: Behavioral. Difficulty: Medium. Topic: Ownership, conflict resolution, AI-workflow judgment.

<details>
<summary>Show answer</summary>

Task: Deliver a concise, deeply technical story covering end-to-end ownership in a greenfield setting, rigorous evaluation design, constructive conflict resolution, and disciplined verification of AI-generated code.

What they grade: Clear separation of personal contribution and team credit, quantitative rigor (baselines, ablations, formal evals), calm navigation of technical disagreement, and disciplined engineering guardrails around AI coding tools like Codex.

Approach: Organize the story in four tight beats so the interviewer can probe any layer. First, describe a recent greenfield ML system with concrete scale numbers (QPS, p99 latency, model size) and your exact personal scope. Second, detail the baseline, the stratified offline eval you built before training, and one failed ablation that changed your design, citing hard metrics (calibration error, recall@k, judge kappa). Third, walk through a real disagreement with a peer or PM (such as blocking a higher-revenue model that increased hide rate or tail latency), explain why their view was reasonable, show the shadow data that resolved it, and note what you would change next time. Fourth, recount a concrete case where a coding agent wrote plausible code that passed happy-path tests while hiding a subtle defect (such as an in-place tensor op breaking autograd, train/eval leakage, or a dropped policy guard), name the invariant test that caught it, and describe the CI guardrail you added.

Pitfalls: State your exact personal scope separately from team deliverables; tie your Why OpenAI answer directly to user-first, privacy-preserving monetization; frame technical conflict around shared tradeoffs and evidence.

Follow-ups: If you rebuilt that system from scratch with half the latency budget, what two architectural bets would you change first? How do you decide when to trust a coding agent versus writing critical path code by hand?

Why this is likely: OpenAI's official interview guide emphasizes collaboration, communication, and mission alignment, Exponent reports deep probing on conflict and formal evals in the presentation/behavioral rounds, and the Monetization blog highlights Codex guardrails as a core team workflow (official guide + engineering blog + Exponent report, high confidence).

</details>

## Prep checklist

- [ ] Ask your recruiter for the exact round types, durations (60 vs 75 minutes), and per-round AI tool rules before finalizing practice.
- [ ] Practice two back-to-back 60-minute timed mocks with no break: one progressive CoderPad build (standard library only) and one NumPy/PyTorch notebook round.
- [ ] Implement a minimal causal transformer from scratch, practice diagnosing 4 to 5 planted bugs (mask, scaling, label shift, positions), and add an exact KV cache verified against uncached output.
- [ ] Drill vectorized NumPy/PyTorch linear algebra (1-NN as linear layer, numerically stable cross-entropy, custom backward passes) and verify every gradient with finite differences.
- [ ] Rehearse refactoring 100 to 120 lines of convoluted working code into clean, extensible modules while keeping existing tests green and adding edge-case tests.
- [ ] Review OpenAI's ChatGPT Ads engineering architecture: stateful ad sessions, answer independence, post-trained LLM orchestrator tool loop, multi-index ANN retrieval, auction separation, and delivery vs impression logging.
- [ ] Prepare a concrete distillation + SFT + RL (GRPO/PPO) blueprint for turning a slow frontier teacher/judge into a fast low-latency serving model without reward hacking.
- [ ] Practice designing stratified offline/online eval harnesses and calibrating an LLM-as-judge with Cohen's kappa and minority-class recall.
- [ ] Brush up on applied experimentation stats: cluster-level bootstrap confidence intervals, CUPED, and ad-marketplace budget-split designs.
- [ ] Prepare a 15 to 20 minute technical walkthrough on one greenfield ML project you owned end to end, with exact scale numbers, baselines, ablations, conflict story, and an AI-code verification example.

## Sources

- OpenAI official interview guide (hiring philosophy, virtual-by-default 4 to 6 hour final loop, round-dependent AI policy): https://openai.com/interview-guide/
- OpenAI Monetization engineering blog (ChatGPT's stateful LLM-orchestrated ad stack, answer independence, privacy-controlled analytics, frontier judge/self-improvement loop, Codex workflows): https://openai.com/index/building-chatgpt-ad-stack/
- OpenAI official advertising principles (answer independence, conversation privacy, sensitive-topic and under-18 exclusions, user trust over revenue): https://openai.com/index/our-approach-to-advertising-and-expanding-access/
- First-hand OpenAI Research Engineer back-to-back technical screen report (CoderPad multi-part grid simulation + NumPy 1-NN as neural forward pass): https://prachub.com/interview-experiences/openai-research-engineer-interview-experience-two-back-to-back-screens-no-break-rejected
- First-hand OpenAI Research Engineer onsite report (ML debugging, system design, math-heavy ML coding): https://prachub.com/interview-experiences/openai-research-engineer-interview-loop-and-team-matching-10402
- First-hand OpenAI MLE interview report on Glassdoor (1-NN vectorized as neural forward pass): https://www.glassdoor.com/Interview/OpenAI-Machine-Learning-Engineer-Interview-Questions-EI_IE2210885.0,6_KO7,32.htm
- Exponent guide on interviewing at OpenAI (progressive credit ledger, code refactoring, AI-allowed SWE coding rounds, presentation eval probing, conflict behavioral): https://medium.com/exponent/what-its-actually-like-to-interview-at-openai-in-2026-03a646c9436c
- Curated OpenAI ML interview and debugging guides (transformer debugging, KV cache, ML system design): https://leetml.org/company/openai-ml-interview-guide.html and https://leetml.org/company/openai-ml-debugging-interview-questions.html
- Curated OpenAI Research Engineer guide (practical coding, notebook ML, PyTorch debugging, applied statistics): https://www.tensortonic.com/guides/openai-research-engineer-interview
- Crowd-reported LeetCode company tags for OpenAI practice links (30-day, 3-month, and 6-month CSVs, low confidence): https://github.com/liquidslr/leetcode-company-wise-problems/tree/main/OpenAI
