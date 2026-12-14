# Databricks: Staff Machine Learning Engineer, CustomerLake (ML/LLM)

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

Databricks publishes one engineering interview guide for the whole company: a recruiter screen, a one hour technical screen, internal team matching, a panel of four to six one hour interviews on CoderPad and Google Meet, then a hiring committee and references. The guide has no machine learning loop, and no public report covers the CustomerLake team, so the ML rounds below come from candidate reports for other ML engineer loops at Databricks. Confirm the exact mix, and which rounds allow AI, with your recruiter.

1. Recruiter screen. 30 minutes, video. Background, level, why this team. AI: not applicable.
2. Technical screen. 1 hour on CoderPad. Usually one coding problem; some senior ML engineer candidates instead got a plain software system design problem, because Databricks hires ML engineers to the general engineering bar. AI: not allowed.
3. Onsite coding. 1 hour on CoderPad. Production-quality code with tests, edge cases and Big-O, plus requirement changes mid-problem. The question bank repeats, so the follow-ups decide the result. AI: not allowed.
4. Onsite algorithms, moving to an AI-assisted format. 1 hour. The classic version is a data structures and algorithms problem. Recent candidate reports for software engineer and forward deployed engineer loops describe a new version where you design the solution and an LLM writes the code, and you explain how you steer it on edge cases. No ML engineer report of it yet. AI: provided in the new format, not allowed in the classic one.
5. ML coding. About 1 hour. One senior ML engineer report lists it; other aggregated reports saw none, so treat it as possible. AI: unknown.
6. ML system design. About 1 hour on a shared drawing board. Reported ML prompts are graded on model behavior, evaluation, cost and production reliability. AI: not allowed.
7. AI development round (reported once, for a senior software engineer). Add a feature to a repository too large to read, using up to three AI agents, then explain how you would test it. AI: provided.
8. Domain deep dive. 1 hour. A past system you built, its tradeoffs and scaling problems, possibly a related design problem. AI: not allowed.
9. Hiring manager. 1 hour. Career, ownership, cross-team work and leadership at your level. A conversation with no coding. AI: not allowed.
10. Hiring committee and references. Candidates report rejections here even after clearing every round. AI: not applicable.

Classic algorithm questions are limited to two because Databricks' own guide still lists an algorithm round and recent candidate reports still show a repeating bank of medium problems. The rest follows the job listing: ML and LLM evaluation, reading production traces, personalization from customer behavior, and turning ambiguous customer problems into small shippable systems.

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | Count customer events in a rolling 5 minute window with O(1) amortized updates | Classic algorithm | Technical screen or onsite algorithms | Not allowed | Medium |
| [Q2](#q2) | On a commute grid where each cell allows one travel mode, pick the fastest mode | Classic algorithm | Technical screen or onsite algorithms | Not allowed | Medium |
| [Q3](#q3) | Design a sessionizer for customer events, let the LLM write it, and catch what it misses | Build | Onsite algorithms (AI-assisted format) | Provided (LLM assistant) | Medium |
| [Q4](#q4) | Add consent and frequency-cap suppression to a large audience activation repo | Build | AI development round | Provided (coding agents) | Hard |
| [Q5](#q5) | Review this AI-written churn feature function before it feeds a production model | Review | Onsite algorithms (AI-assisted format) | Provided (LLM assistant) | Medium |
| [Q6](#q6) | The recommendation eval harness scores a perfect list below 1.0. Find and fix the bugs | Debug | Onsite coding | Not allowed | Medium |
| [Q7](#q7) | An audience-builder agent shipped empty and stale audiences. Read the traces, fix it | Trace debug | ML system design | Not allowed | Hard |
| [Q8](#q8) | Estimate a new next-best-offer policy's purchase rate from logged data before any test | Concept plus code | ML coding | Unknown | Hard |
| [Q9](#q9) | Your LLM judge agrees with humans 88% of the time. Can it gate releases? | Concept plus code | ML coding | Unknown | Medium |
| [Q10](#q10) | The churn model has strong offline AUC but the retention campaign shows no lift. Why? | Concept plus code | ML system design | Not allowed | Hard |
| [Q11](#q11) | Design next-best-action personalization for millions of customer profiles | Design | ML system design | Not allowed | Hard |
| [Q12](#q12) | Design an evaluation framework that ties model quality to purchases and retention | Design | ML system design | Not allowed | Hard |
| [Q13](#q13) | LLM or gradient boosted model for purchase propensity? Decide with cost and latency | Design | ML system design | Not allowed | Medium |
| [Q14](#q14) | Design the customer profile service that agents and models read at low latency | Design | Technical screen | Not allowed | Hard |
| [Q15](#q15) | A marketing assistant answers metric questions with the wrong definition. Fix retrieval | Design | ML system design | Not allowed | Medium |
| [Q16](#q16) | Tell me about a time AI output was wrong but looked right. How did you catch it? | Behavioral | Hiring manager | Not allowed | Medium |

### Coding: classic rounds (no AI, as at Databricks)

<a id="q1"></a>

#### Q1. (Technical screen or onsite algorithms, no AI) Customer events stream in with non-decreasing timestamps in seconds. Implement record(ts) and count(now) so count returns how many events happened in the last 300 seconds, with O(1) amortized cost per call.

Round: Technical screen or onsite algorithms. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Queues, sliding window, data streams.
Related practice: [Number of Recent Calls](https://leetcode.com/problems/number-of-recent-calls/) (Easy), [Time Based Key-Value Store](https://leetcode.com/problems/time-based-key-value-store/) (Medium), [Find All Anagrams in a String](https://leetcode.com/problems/find-all-anagrams-in-a-string/) (Medium).

<details>
<summary>Show answer</summary>

Task: A class `RollingCounter(window)` with `record(ts)` and `count(now)`. Timestamps are whole seconds and never go backwards. An event at second t counts while `now - t < window`. Traffic can reach thousands of events per second for one workspace, so storing one entry per event is too much memory.

What they grade: a working first version, the memory fix without being asked, clean eviction logic, tests against a brute force, and the follow-up on multiple customers.

Approach: Start from the simple version: a deque of raw timestamps, append on record, pop from the left while the oldest is outside the window. That is O(1) amortized but holds every event, so at 5,000 events per second it keeps 1.5 million entries. Two alternatives fix memory. A ring of 300 buckets indexed by `ts % 300` caps memory at 300 slots, but `count` sums 300 buckets each call. A deque of `[second, count]` pairs plus a running total gives O(1) amortized for both calls and at most 300 entries. I pick the second, and say the ring wins if timestamps can arrive slightly out of order, because a bucket can be updated in place.

Code:

```python
from collections import deque
import random

class RollingCounter:
    """Events in the last `window` seconds. Timestamps arrive in non-decreasing order."""
    def __init__(self, window=300):
        self.w = window
        self.q = deque()          # [second, count] pairs, oldest first
        self.total = 0

    def _evict(self, now):
        while self.q and self.q[0][0] <= now - self.w:
            self.total -= self.q.popleft()[1]

    def record(self, ts):
        if self.q and self.q[-1][0] == ts:
            self.q[-1][1] += 1    # same second: bump, do not append
        else:
            self.q.append([ts, 1])
        self.total += 1
        self._evict(ts)

    def count(self, now):
        self._evict(now)
        return self.total

def brute(events, now, w):
    return sum(1 for t in events if now - w < t <= now)

if __name__ == "__main__":
    rc = RollingCounter(300)
    for t in (1, 1, 2, 300):
        rc.record(t)
    assert rc.count(300) == 4
    assert rc.count(301) == 2          # both events at second 1 expire
    assert rc.count(900) == 0
    for _ in range(200):
        rc, seen, t = RollingCounter(60), [], 0
        for _ in range(300):
            t += random.choice([0, 0, 1, 2, 7, 61])
            rc.record(t); seen.append(t)
            assert rc.count(t) == brute(seen, t, 60)
    print("q1 ok")
```

Verify: two events in the same second, an event exactly 300 seconds old (it must drop), a gap longer than the window, and a randomized comparison with a brute force over 60,000 calls.

Pitfalls:
- Using `<` where `<=` belongs in eviction, which keeps an event one second too long.
- Evicting only in `record`, so `count` after a quiet period returns stale totals.
- Forgetting that the total must drop by the bucket count, not by one.

Follow-ups: per-customer counts for millions of customers (a dict of counters with lazy eviction, or bucketed counts in a time-series store); out-of-order events within 5 seconds (the ring); thread safety (one lock per counter, or shard by customer).

Why this is likely: Databricks' own interview guide lists an algorithm round. Hit counter is on the crowd-reported LeetCode three-month list and was the problem in a recent AI-assisted round report; the related KV Store With Rolling QPS question was frequent earlier, but aggregated reports have not seen it in recent months (medium confidence for the pattern, low for this exact wording).

</details>

<a id="q2"></a>

#### Q2. (Technical screen or onsite algorithms, no AI) A city grid has a start S, a destination D, blocked cells X, and cells marked with the one travel mode allowed there. Each mode has minutes and cost per block. Return the mode that reaches D fastest, breaking ties by cost.

Round: Technical screen or onsite algorithms. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Breadth-first search on a grid.
Related practice: [Shortest Path in Binary Matrix](https://leetcode.com/problems/shortest-path-in-binary-matrix/) (Medium), [Path With Minimum Effort](https://leetcode.com/problems/path-with-minimum-effort/) (Medium), [Shortest Path in a Grid with Obstacles Elimination](https://leetcode.com/problems/shortest-path-in-a-grid-with-obstacles-elimination/) (Hard).

<details>
<summary>Show answer</summary>

Task: `best_mode(grid, modes)` returns `(mode, minutes, cost)` or `None`. You may not switch modes on the way, you move in four directions, and S and D are usable by every mode.

What they grade: reading the constraint that modes cannot mix, choosing BFS over Dijkstra for the right reason, clean tie-breaking, and complexity.

Approach: Because a trip uses one mode, every step of that trip costs the same, so the fastest trip in a mode is the one with the fewest blocks. That is plain BFS, run once per mode over only that mode's cells. Total time is O(k * R * C) for k modes. Alternative one is Dijkstra over states (cell, mode); it gives the same answer but adds a log factor and only pays off if per-cell costs vary or switching is allowed, which is the usual follow-up. Alternative two, a single BFS that ignores modes, is wrong because it can mix modes. Compare candidates as tuples `(minutes, cost, mode)` so the tie-break is explicit and deterministic.

Code:

```python
from collections import deque

def best_mode(grid, modes):
    """grid: rows of 'S', 'D', 'X' (blocked) or a digit naming the only mode allowed there.
    modes: {digit: (minutes_per_block, cost_per_block)}.
    Return (mode, minutes, cost) with least minutes, ties by cost, or None."""
    R, C = len(grid), len(grid[0])
    start = next((r, c) for r in range(R) for c in range(C) if grid[r][c] == "S")
    best = None
    for m, (mins, cost) in sorted(modes.items()):
        dist = {start: 0}
        q = deque([start])
        steps = None
        while q:
            r, c = q.popleft()
            if grid[r][c] == "D":
                steps = dist[(r, c)]
                break
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                nr, nc = r + dr, c + dc
                if 0 <= nr < R and 0 <= nc < C and (nr, nc) not in dist \
                        and grid[nr][nc] in (m, "D"):
                    dist[(nr, nc)] = dist[(r, c)] + 1
                    q.append((nr, nc))
        if steps is None:
            continue
        cand = (steps * mins, steps * cost, m)
        if best is None or cand < best:
            best = cand
    return None if best is None else (best[2], best[0], best[1])

if __name__ == "__main__":
    grid = ["S11X",
            "2X1X",
            "2211",
            "XX2D"]
    modes = {"1": (3, 0), "2": (1, 4)}
    # mode 1: S->(0,1)->(0,2)->(1,2)->(2,2)->(2,3)->D = 6 blocks, 18 min, cost 0
    # mode 2: S->(1,0)->(2,0)->(2,1)->? (3,2) needs (2,2)='1' -> unreachable
    assert best_mode(grid, modes) == ("1", 18, 0)
    assert best_mode(["SXD"], {"1": (1, 1)}) is None
    assert best_mode(["SD"], {"1": (5, 1), "2": (5, 0)}) == ("2", 5, 0)   # tie on time, cheaper wins
    print("q2 ok")
```

Verify: a grid where the cheaper mode is unreachable, no route at all, a tie on minutes broken by cost, D adjacent to S, and a 1 by n grid.

Pitfalls:
- Marking D as blocked for every mode because it is not a digit.
- Returning the first mode that reaches D instead of comparing all.
- Running Dijkstra and never explaining why BFS is enough.

Follow-ups: allow switching modes at a penalty (Dijkstra on (cell, mode) states); a budget cap on cost (a resource-constrained shortest path, or prune by cost per state); a 10,000 by 10,000 grid (bidirectional BFS, or compress runs of equal cells).

Why this is likely: aggregated candidate reports rank Optimal Commute Grid among the three most common Databricks coding questions in recent months, asked in technical screens as well as onsites; this is a pattern match, not the exact prompt (medium confidence).

</details>

### Coding: AI-assisted rounds (assistant provided)

<a id="q3"></a>

#### Q3. (Onsite algorithms, AI-assisted format, LLM assistant provided) Design a function that splits each customer's events into sessions on gaps longer than 30 minutes and returns the session count and longest session per customer. Explain the design, have the LLM write it, and show how you check its output.

Round: Onsite algorithms (AI-assisted format). AI policy: Provided (LLM assistant). Type: Build. Difficulty: Medium. Topic: Sorting, grouping, prompt as spec.

<details>
<summary>Show answer</summary>

Task: `sessionize(events, gap=1800)` takes unsorted `(customer_id, ts)` pairs and returns `{customer_id: (sessions, longest_seconds)}`. Events exactly 1,800 seconds apart stay in one session.

What they grade: a design stated before any prompt, a prompt written as a spec, reading every line the model returns, and tests that catch its mistakes.

Approach: Say the design first: group by customer in one pass (O(n)), sort each group (O(n log n) total), then one scan per group tracking session start and the previous timestamp. The alternative, sorting all events by (customer, ts) once, has the same complexity and is better when data is already in a dataframe; grouping first is simpler to read here.

Then the prompt, written as a spec: "Write `sessionize(events, gap=1800)`. Input is unsorted. A new session starts only when the gap is strictly greater than `gap`. Return per customer the session count and the longest session in seconds, where a single-event session has length 0. Handle empty input. No external libraries." Listing the boundary rule and the unsorted input in the prompt gives you something to check the output against.

A typical first draft assumes sorted input and uses `>=` for the gap. A test with an event at exactly 1,800 seconds and one with out-of-order timestamps both fail on it; ask for the two fixes by name and keep the rest of the draft.

Code:

```python
from collections import defaultdict

def sessionize(events, gap=1800):
    """events: iterable of (customer_id, ts_seconds) in any order.
    A new session starts when the gap to the previous event is MORE than `gap` seconds.
    Returns {customer_id: (num_sessions, longest_session_seconds)}."""
    by_cust = defaultdict(list)
    for cid, ts in events:
        by_cust[cid].append(ts)
    out = {}
    for cid, ts_list in by_cust.items():
        ts_list.sort()                      # the AI draft forgot this
        sessions, start, prev, longest = 1, ts_list[0], ts_list[0], 0
        for t in ts_list[1:]:
            if t - prev > gap:              # exactly `gap` apart stays in one session
                longest = max(longest, prev - start)
                sessions += 1
                start = t
            prev = t
        out[cid] = (sessions, max(longest, prev - start))
    return out

if __name__ == "__main__":
    ev = [("a", 0), ("a", 1800), ("a", 3601), ("b", 50), ("a", 100)]
    assert sessionize(ev) == {"a": (2, 1800), "b": (1, 0)}
    assert sessionize([("c", 10), ("c", 5000), ("c", 4000)]) == {"c": (2, 1000)}
    assert sessionize([("d", 0), ("d", 1800)]) == {"d": (1, 1800)}   # exactly gap apart: one session
    assert sessionize([("d", 0), ("d", 1801)]) == {"d": (2, 0)}
    assert sessionize([]) == {}
    print("q3 ok")
```

Verify: the exact-boundary gap, out-of-order input, a single-event customer, empty input, and the longest session ending at the last event (the final `max` after the loop).

Pitfalls:
- Accepting code that passes the happy path because it looks idiomatic.
- Letting the model pick the boundary rule silently.
- Forgetting the last session when computing the longest.

Follow-ups: the same logic over 10 billion events in Spark (a window function with `lag` per customer and a running sum of session starts); late events arriving after a session closed.

Why this is likely: recent candidate reports for Databricks engineering loops describe an algorithm round where the candidate designs and an LLM implements; no ML engineer report confirms it yet (medium confidence for the format, low for this role).

</details>

<a id="q4"></a>

#### Q4. (AI development round, coding agents provided) In this audience activation repository, add consent and frequency-cap suppression so no customer who opted out of a channel, or got 3 or more sends on it in 7 days, is ever exported. Show your plan, what you check in the agents' diff, and the tests.

Round: AI development round. AI policy: Provided (coding agents). Type: Build. Difficulty: Hard. Topic: Multi-file change, shared gates, test design.

<details>
<summary>Show answer</summary>

Task: The repository, too large to read in full, has this relevant slice:

```text
audiences/
  builder.py            # turns a segment definition into members
  members.py            # Member(customer_id, channel)
  filters.py            # existing filters: deleted customers, test accounts
activation/
  exporter.py           # export_full(): nightly push to ad and email partners
  incremental.py        # export_incremental(): pushes members added since last run
  partners/
    email.py
    ads.py
compliance/
  consent.py            # ConsentStore.allowed(customer_id, channel)
messaging/
  sendlog.py            # SendLog.count_7d(customer_id, channel)
tests/
  test_exporter.py
```

What they grade: using agents to find every path before writing code, one shared gate instead of copies, reviewing the diff line by line, and a test for each export path.

Approach: Delegation plan. Agent one only searches: "List every function that sends members to a partner, and every caller of `filters.py`." That returns two paths, `export_full` and `export_incremental`, and the second one is easy to miss. Agent two writes `eligible()` in `filters.py` that applies consent and the cap. Agent three writes tests. I keep the merge decision.

In the diff I check three things: consent is checked per channel, not per customer; the cap uses `< 3`, so the third send blocks the fourth; and both export paths call the gate. The agent's first diff wired `eligible()` into `export_full` only. My test for `export_incremental` failed, and I pointed the agent at `incremental.py` by name.

Code:

```python
# Minimal stand-ins for the repo modules, so the new tests run on their own.
from dataclasses import dataclass

@dataclass
class Member:
    customer_id: str
    channel: str

class ConsentStore:
    def __init__(self, opted_out):
        self.opted_out = set(opted_out)          # (customer_id, channel)
    def allowed(self, cid, channel):
        return (cid, channel) not in self.opted_out

class SendLog:
    def __init__(self, sends):
        self.sends = sends                       # {(cid, channel): sends in last 7 days}
    def count_7d(self, cid, channel):
        return self.sends.get((cid, channel), 0)

def eligible(members, consent, sendlog, cap=3):
    """The one shared gate. Both export_full and export_incremental must call it."""
    return [m for m in members
            if consent.allowed(m.customer_id, m.channel)
            and sendlog.count_7d(m.customer_id, m.channel) < cap]

def export_full(members, consent, sendlog):
    return [m.customer_id for m in eligible(members, consent, sendlog)]

def export_incremental(added, consent, sendlog):
    return [m.customer_id for m in eligible(added, consent, sendlog)]   # the AI draft skipped this

if __name__ == "__main__":
    ms = [Member("a", "email"), Member("b", "email"), Member("c", "sms")]
    consent = ConsentStore({("b", "email")})
    log = SendLog({("c", "sms"): 3, ("a", "email"): 2})
    assert export_full(ms, consent, log) == ["a"]
    assert export_incremental(ms, consent, log) == ["a"]
    assert export_full([Member("a", "sms")], consent, log) == ["a"]   # consent is per channel
    assert export_full([Member("b", "email")], consent, log) == []    # nothing eligible
    print("q4 ok")
```

Verify: an opted-out customer on each path, a customer opted out of email but not SMS, the cap boundary at exactly 3, and a full export with nothing eligible (the partner call must still succeed with an empty list).

Pitfalls:
- Trusting the agent's summary ("added suppression to exports") without counting call sites.
- Copying the filter into each exporter, so the next path forgets it.
- Reading consent once per batch, so an opt-out during the run still exports.

Follow-ups: the send log is eventually consistent (read it at export time and treat a lookup failure as not eligible); how you would test that the package builds but behaves wrongly (a contract test on partner payloads).

Why this is likely: one recent senior engineer report describes exactly this round shape (a huge repository, add a feature with up to three agents, explain testing); the CustomerLake domain is my choice (low confidence for this role).

</details>

<a id="q5"></a>

#### Q5. (Onsite algorithms, AI-assisted format, LLM assistant provided) The assistant wrote this function to build churn features and a segment query. Review it like a pull request: list the defects, decide whether to merge, and write the fix with tests.

Round: Onsite algorithms (AI-assisted format). AI policy: Provided (LLM assistant). Type: Review. Difficulty: Medium. Topic: Label leakage, edge cases, injection, complexity.

<details>
<summary>Show answer</summary>

Task: Review this AI-generated code:

```python
import pandas as pd
from datetime import timedelta

def churn_features(events, customers, cutoff):
    feats = {}
    for c in customers:
        ev = [e for e in events if e["customer_id"] == c]
        last30 = [e for e in ev if e["ts"] >= cutoff - timedelta(days=30)]
        feats[c] = {
            "orders_30d": len(last30),
            "spend_30d": sum(e["amount"] for e in last30),
            "days_since_last": (cutoff - max(e["ts"] for e in ev)).days,
            "trend": pd.Series([e["amount"] for e in ev]).rolling_by_customer(7).mean(),
        }
    return feats

def segment_query(segment_name):
    return f"SELECT customer_id FROM segments WHERE name = '{segment_name}'"
```

What they grade: finding the defects that hurt a model quietly, a clear merge decision, and tests that would have caught each one.

Approach: Defects, worst first. One, leakage: `last30` has no upper bound, so events after the cutoff become features and offline AUC looks great while production fails. Two, `days_since_last` crashes on a customer with no history. Three, `rolling_by_customer` does not exist in pandas; the model invented it. Four, the segment name goes straight into SQL, which is an injection risk because segment names come from users. Five, the loop scans all events per customer, O(customers * events), which is hours at 10 million customers. Six, the 30 day boundary is inclusive, so an event exactly 30 days old counts; pick a rule and test it.

Decision: do not merge. The leakage alone makes any model trained on it untrustworthy. The fix filters to `ts <= cutoff` once, groups in one pass, returns `None` for empty history, drops the invented call, and parameterizes the query.

Code:

```python
from collections import defaultdict
from datetime import datetime, timedelta

def churn_features(events, customers, cutoff):
    """events: dicts with customer_id, ts (datetime), amount. Only events at or before
    cutoff are features; nothing after cutoff may leak in."""
    hist = defaultdict(list)
    for e in events:                            # one pass, not one scan per customer
        if e["ts"] <= cutoff:
            hist[e["customer_id"]].append(e)
    feats = {}
    for c in customers:
        ev = hist.get(c, [])
        last30 = [e for e in ev if e["ts"] > cutoff - timedelta(days=30)]
        feats[c] = {
            "orders_30d": len(last30),
            "spend_30d": round(sum(e["amount"] for e in last30), 2),
            "days_since_last": (cutoff - max(e["ts"] for e in ev)).days if ev else None,
        }
    return feats

def segment_query(segment_name):
    # parameterized, never an f-string with user text
    return "SELECT customer_id FROM segments WHERE name = %s", (segment_name,)

if __name__ == "__main__":
    cut = datetime(2026, 1, 31)
    ev = [{"customer_id": "a", "ts": cut - timedelta(days=1), "amount": 10.0},
          {"customer_id": "a", "ts": cut - timedelta(days=30), "amount": 5.0},   # boundary: excluded
          {"customer_id": "a", "ts": cut + timedelta(hours=5), "amount": 99.0}]  # future: excluded
    f = churn_features(ev, ["a", "new"], cut)
    assert f["a"] == {"orders_30d": 1, "spend_30d": 10.0, "days_since_last": 1}
    assert f["new"]["days_since_last"] is None and f["new"]["orders_30d"] == 0
    sql, params = segment_query("vip'; DROP TABLE segments;--")
    assert "%s" in sql and params[0].startswith("vip'")
    print("q5 ok")
```

Verify: an event after the cutoff, an event exactly 30 days old, a customer with no events, and a segment name with a quote in it.

Pitfalls:
- Reviewing style and missing the leakage, which no linter flags.
- Fixing the crash with `default=cutoff`, which reports 0 days for new customers.

Follow-ups: how you would detect leakage in a feature pipeline you did not write (train on a time split and compare with a random split; a large gap is a warning).

Why this is likely: recent reports describe Databricks AI-assisted rounds that grade how candidates check model output, and the listing asks for hands-on model evaluation (medium confidence for a review task, low for this exact code).

</details>

### Coding: debugging and traces

<a id="q6"></a>

#### Q6. (Onsite coding, no AI, as at Databricks) This recommendation eval harness reports precision@2 of 0.5 for a list that is perfect. Find the bugs, fix them, and show the tests that prove the fix.

Round: Onsite coding. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: Ranking metrics, test design.

<details>
<summary>Show answer</summary>

Task: The harness as given:

```python
def precision_recall_at_k(recs, relevant, k):
    all_rel = set().union(*relevant.values())
    p_sum = r_sum = 0
    for user, items in recs.items():
        top = items[:k - 1]
        hits = len(set(top) & all_rel)
        p_sum += hits / k
        r_sum += hits / k
    n = len(recs)
    return p_sum / n, r_sum / n

# failing test: perfect list should score 1.0
assert precision_recall_at_k({"u": ["a", "b"]}, {"u": {"a", "b"}}, 2) == (1.0, 1.0)
```

What they grade: reproducing first, one hypothesis at a time, fixing root causes, and tests that pin each bug.

Approach: Run the failing test: it returns (0.5, 0.5), not 1.0. Hypothesis one: the slice. `items[:k - 1]` keeps one item, so hits can never reach k. Fix it and the test passes, but I keep going because there are other suspicious lines. Hypothesis two: `all_rel` merges every user's relevant items, so recommending another user's purchase counts as a hit. That inflates scores for popular items, which matters for a personalization team because it rewards a popularity baseline. Hypothesis three: recall divides by k instead of the number of relevant items. Hypothesis four: users with no relevant items count as zeros in the average, which drags both metrics down by however many cold users exist. Skip them, and log how many were skipped next to the metric.

The alternative fix, switching to a library metric, is fine in production, but in the interview it hides whether you understood the bugs; say you would cross-check against one after.

Code:

```python
def precision_recall_at_k(recs, relevant, k):
    """recs: {user: ranked item list}; relevant: {user: set of items bought later}.
    Users with no relevant items are skipped (recall is undefined for them)."""
    p_sum = r_sum = n = 0
    for user, items in recs.items():
        rel = relevant.get(user, set())
        if not rel:
            continue
        top = items[:k]                 # bug was items[:k-1]
        hits = len(set(top) & rel)      # bug: intersected with all users' relevant items
        p_sum += hits / k
        r_sum += hits / len(rel)        # bug: divided by k
        n += 1
    return (p_sum / n, r_sum / n) if n else (0.0, 0.0)

if __name__ == "__main__":
    recs = {"u1": ["x", "y", "z"], "u2": ["y", "q", "r"], "u3": ["a", "b", "c"]}
    rel = {"u1": {"x", "y"}, "u2": {"x"}, "u3": set()}
    p, r = precision_recall_at_k(recs, rel, 2)
    assert (round(p, 3), round(r, 3)) == (0.5, 0.5), (p, r)   # u1: 2/2 and 2/2; u2: 0 and 0
    p, r = precision_recall_at_k({"u": ["a", "b"]}, {"u": {"a", "b"}}, 2)
    assert (p, r) == (1.0, 1.0)                                 # a perfect list scores 1.0
    assert precision_recall_at_k({"u": ["a"]}, {"u": {"a"}}, 2) == (0.5, 1.0)   # k larger than the list: precision still divides by k
    print("q6 ok")
```

Verify: the perfect list, a user whose hit belongs to another user, a user with no relevant items, k larger than the list, and a hand-computed two-user case.

Pitfalls:
- Stopping after the first fix because the given test passes.
- Keeping cold users in the average and calling the lower number "conservative".

Follow-ups: add NDCG@k; what metric you would report to the business instead (incremental purchases from an online test, because offline precision does not measure lift).

Why this is likely: Databricks' guide grades coding on test coverage and edge cases, and the listing asks for model evaluation in production; the bug list is mine (medium confidence for a debug task, low for this exact code).

</details>

<a id="q7"></a>

#### Q7. (ML system design, no AI) An agent turns marketer requests into audience SQL. Last week it shipped an empty audience as ready, and audiences built from "last 30 days" requests drifted. Read these traces, name the failure classes, fix them, and design the eval that proves the fix.

Round: ML system design. AI policy: Not allowed. Type: Trace debug. Difficulty: Hard. Topic: Agent traces, tool errors, eval design.

<details>
<summary>Show answer</summary>

Task: Two of the traces, trimmed:

```json
{"request": "Customers who bought twice in the last 30 days",
 "steps": [
   {"tool": "get_schema", "input": "orders",
    "output": {"columns": ["customer_id", "order_ts"]}},
   {"tool": "run_sql", "input": "SELECT ... WHERE order_ts >= '2024-05-01' ...",
    "output": {"rows": [[812]]}}],
 "final": {"audience_size": 812, "status": "ready"}}
{"request": "High value customers with no order in the last 60 days",
 "steps": [
   {"tool": "run_sql", "input": "SELECT ... WHERE ltv_score > 0.8 ...",
    "output": {"rows": [], "_raw": "error: column ltv_score not found"}}],
 "final": {"audience_size": 0, "status": "ready"}}
```

What they grade: reading traces before guessing, separating failure classes, a fix at the right layer, and an eval with pass criteria.

Approach: Three failure classes and one symptom. One, a swallowed tool error: `run_sql` turns a SQL error into an empty result, so the agent sees zero rows and reports success. The symptom is an empty audience shipped as ready. The fix belongs in the tool: return a structured error, and make the agent's final step refuse `ready` for an empty audience unless the request implies it. Two, a hardcoded date in trace one: the model wrote a literal date from its own sense of "today". Fix by putting the current date in the system context and requiring relative filters (`CURRENT_DATE - INTERVAL 30 DAYS`). Three, the agent skipped `get_schema` in trace two and guessed a column. Fix by making schema lookup a required first step. The tagger below labels each trace with these classes and the symptom, so you can count them across all failing traces.

Alternatives: retrying on empty results hides the error class instead of fixing it; a larger model reduces guessed columns but does nothing for the swallowed error.

Eval: 150 requests with gold SQL or gold audience counts, stratified by request type (relative dates, joins, rare columns). Pass criteria: zero empty audiences marked ready when gold is non-empty, audience size within 2% of gold on 95% of cases, and no literal dates. Run it on every prompt or tool change.

Code:

```python
import json
import re

DATE = re.compile(r"'\d{4}-\d{2}-\d{2}'")

def classify(trace):
    """Return the failure classes found in one audience-builder agent trace."""
    found = set()
    schema_seen = False
    for s in trace["steps"]:
        if s.get("tool") == "get_schema":
            schema_seen = True
        if s.get("tool") == "run_sql":
            if not schema_seen:
                found.add("skipped_schema_lookup")
            out = s["output"]
            if out.get("rows") == [] and "error" in out.get("_raw", ""):
                found.add("swallowed_sql_error")
            if DATE.search(s["input"]) and "CURRENT_DATE" not in s["input"]:
                found.add("hardcoded_date")
    if trace["final"].get("audience_size") == 0 and trace["final"].get("status") == "ready":
        found.add("empty_audience_shipped")
    return found

TRACES = [
    {"request": "Customers who bought twice in the last 30 days",
     "steps": [{"tool": "get_schema", "input": "orders", "output": {"columns": ["customer_id", "order_ts"]}},
               {"tool": "run_sql", "input": "SELECT ... WHERE order_ts >= '2024-05-01' ...",
                "output": {"rows": [[812]], "_raw": ""}}],
     "final": {"audience_size": 812, "status": "ready"}},
    {"request": "High value customers with no order in the last 60 days",
     "steps": [{"tool": "run_sql", "input": "SELECT ... ltv_score > 0.8 ...",
                "output": {"rows": [], "_raw": "error: column ltv_score not found"}}],
     "final": {"audience_size": 0, "status": "ready"}},
]

if __name__ == "__main__":
    tally = {}
    for t in TRACES:
        for f in classify(t):
            tally[f] = tally.get(f, 0) + 1
    assert tally == {"hardcoded_date": 1, "skipped_schema_lookup": 1,
                     "swallowed_sql_error": 1, "empty_audience_shipped": 1}, tally
    print("q7 ok", json.dumps(tally, sort_keys=True))
```

Verify: rerun the tagger on all failing traces before and after the fix, and check the counts drop to zero for the swallowed error.

Pitfalls:
- Blaming the model for what is a tool contract bug.
- Judging the fix on the two traces you read instead of a held-out set.

Follow-ups: how you would sample production traces to find new failure classes (sample by outcome, oversample complaints and empty results).

Why this is likely: the listing asks the hire to inspect production traces and understand how models reason, and CustomerLake is described as an agentic customer data platform (high confidence for the theme, low for the exact traces); no report places trace reading in a specific round, so the round is a guess.

</details>

### ML coding and evaluation

<a id="q8"></a>

#### Q8. (ML coding) You have six months of logs from a policy that picked offers at random, with the propensity of each choice. Estimate the purchase rate of a new next-best-offer policy before running an A/B test, and say when the estimate can be trusted.

Round: ML coding. AI policy: Unknown. Type: Concept plus code. Difficulty: Hard. Topic: Off-policy evaluation, personalization.

<details>
<summary>Show answer</summary>

Task: Given rows of (context, action, propensity, reward) and a deterministic new policy, estimate the new policy's mean reward.

What they grade: picking an unbiased estimator, knowing its variance problem, a simulation that shows the code is right, and the conditions under which you would not trust it.

Approach: Inverse propensity scoring weights each logged row where the new policy agrees with the logged action by 1 / propensity. It is unbiased if the logged propensities are correct and every action the new policy takes had a nonzero chance of being logged. Its weakness is variance: with small propensities, a few rows dominate. Self-normalized IPS divides by the sum of weights instead of n; it adds a small bias but usually cuts variance a lot, so I report both. A third option, the direct method (fit a reward model and score the new policy), has low variance but inherits the model's bias; doubly robust combines both and is what I would ship if a reward model exists.

Trust conditions: propensities were logged at decision time, not reconstructed; the new policy's actions have support in the logs; and the effective sample size, (sum of w) squared over sum of w squared, stays above a few thousand. With 3 uniform offers and 200,000 rows, the effective size is about 67,000, so the estimate is tight.

Code:

```python
import random

def ips(logs, new_policy):
    """logs: (context, action, propensity, reward). new_policy(context) -> action (deterministic).
    Returns (IPS, SNIPS) estimates of the new policy's mean reward."""
    logged = {(x, a) for x, a, _, _ in logs}
    for x in {x for x, _, _, _ in logs}:
        if (x, new_policy(x)) not in logged:
            raise ValueError(f"no support: action {new_policy(x)!r} never logged for context {x!r}")
    num = den = 0.0
    for x, a, p, r in logs:
        w = (new_policy(x) == a) / p
        num += w * r
        den += w
    return num / len(logs), num / den

if __name__ == "__main__":
    random.seed(7)
    offers = ["discount", "free_ship", "none"]
    # true purchase rate by (segment, offer)
    rate = {("new", "discount"): .12, ("new", "free_ship"): .08, ("new", "none"): .03,
            ("loyal", "discount"): .10, ("loyal", "free_ship"): .15, ("loyal", "none"): .09}
    logs = []
    for _ in range(200_000):
        x = random.choice(["new", "loyal"])
        a = random.choice(offers)                   # uniform logging policy, p = 1/3
        logs.append((x, a, 1 / 3, int(random.random() < rate[(x, a)])))
    policy = lambda x: "discount" if x == "new" else "free_ship"
    truth = (rate[("new", "discount")] + rate[("loyal", "free_ship")]) / 2   # 0.135
    est_ips, est_snips = ips(logs, policy)
    assert abs(est_ips - truth) < 0.005 and abs(est_snips - truth) < 0.005, (est_ips, est_snips)
    try:
        ips(logs, lambda x: "vip_bundle")
        raise AssertionError("no-support policy was scored")
    except ValueError:
        pass
    print("q8 ok", round(est_ips, 4), round(est_snips, 4), truth)
```

Verify: the simulation recovers a known truth within half a point; a policy that picks never-logged actions must be rejected, not scored as zero.

Pitfalls:
- Using propensities from a model fit after the fact.
- Reporting IPS without a confidence interval or effective sample size.

Follow-ups: the logging policy was not random but a previous model (propensities come from its scores; clip very small ones and say what bias that adds).

Why this is likely: the listing asks for personalization from customer behavior and for evaluation that ties to business value; one Databricks ML engineer report lists an ML coding round (low confidence for this exact task).

</details>

<a id="q9"></a>

#### Q9. (ML coding) Humans labelled 200 assistant answers; your LLM judge agrees with them on 88%. Decide whether the judge can gate releases of the personalization assistant, and show the numbers.

Round: ML coding. AI policy: Unknown. Type: Concept plus code. Difficulty: Medium. Topic: LLM-as-judge calibration, agreement statistics.

<details>
<summary>Show answer</summary>

Task: Given human and judge pass or fail labels, decide whether the judge is good enough to block a release, and what to change if not.

What they grade: correcting raw agreement for class imbalance, an interval on the corrected number, and a concrete decision.

Approach: 88% sounds good until you look at the base rate. Humans passed 85% of answers. A judge that passes everything would agree 85% of the time. So compute Cohen's kappa, which corrects for chance agreement, and a bootstrap interval because 200 labels is small. In this data the judge passes 97% of answers and catches only 6 of 30 bad ones. Kappa is about 0.30 with a 95% interval of roughly 0.10 to 0.47. That judge cannot gate releases: it would let most regressions through.

What I would change: report the judge's recall on failures directly, because that is what a gate needs. Rewrite the judge prompt with the 24 missed failures as examples, split the rubric into separate yes or no checks (grounded in the customer's data, offer allowed for this customer, tone), and re-measure on a fresh labelled set, not the one used to tune it. Gate only when failure recall is above about 0.8 and kappa above about 0.6.

Alternatives: pairwise judging (old answer versus new) is more stable than absolute scores for release decisions; human review of a sample is the fallback while the judge is weak.

Code:

```python
import random

def kappa(a, b):
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    pa, pb = sum(a) / n, sum(b) / n
    pe = pa * pb + (1 - pa) * (1 - pb)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

def judge_report(human, judge, iters=2000, seed=0):
    tp = sum(h and j for h, j in zip(human, judge))
    fp = sum((not h) and j for h, j in zip(human, judge))
    fn = sum(h and (not j) for h, j in zip(human, judge))
    rnd = random.Random(seed)
    idx = range(len(human))
    ks = []
    for _ in range(iters):
        s = [rnd.choice(idx) for _ in idx]
        ks.append(kappa([human[i] for i in s], [judge[i] for i in s]))
    ks.sort()
    return {"agreement": sum(h == j for h, j in zip(human, judge)) / len(human),
            "kappa": round(kappa(human, judge), 3),
            "kappa_ci95": (round(ks[int(.025 * iters)], 3), round(ks[int(.975 * iters)], 3)),
            "judge_pass_rate": (tp + fp) / len(human),
            "human_pass_rate": (tp + fn) / len(human)}

if __name__ == "__main__":
    # 200 labelled answers: 170 good per humans. The judge passes nearly everything.
    human = [1] * 170 + [0] * 30
    judge = [1] * 170 + [1] * 24 + [0] * 6
    rep = judge_report(human, judge)
    assert rep["agreement"] == 0.88
    assert rep["kappa"] < 0.4            # high raw agreement, weak judge
    assert rep["judge_pass_rate"] > rep["human_pass_rate"]
    print("q9 ok", rep)
```

Verify: a perfect judge gives kappa 1.0; a judge that passes everything gives kappa 0.

Pitfalls:
- Tuning the judge prompt and measuring it on the same 200 labels.
- Averaging scores across answer types that fail for different reasons.

Follow-ups: how many labels you need to estimate failure recall within plus or minus 0.1 (60 to 100 labelled failures depending on the true recall, so label more or oversample likely failures).

Why this is likely: the listing asks for model evaluation and monitoring AI quality in production, and reported Databricks ML design prompts are graded on evaluation (medium confidence).

</details>

<a id="q10"></a>

#### Q10. Your churn model has strong offline AUC, and the retention team sent an offer to the top 10% riskiest customers. The holdout shows no lift. Explain why, and show what you would target instead.

Round: ML system design. AI policy: Not allowed. Type: Concept plus code. Difficulty: Hard. Topic: Uplift modeling, causal targeting.

<details>
<summary>Show answer</summary>

Task: Diagnose why a good churn predictor produced a useless campaign, and propose a targeting method that optimizes saved customers.

What they grade: separating prediction from treatment effect, a design that can measure uplift, and the business framing.

Approach: The model answered the wrong question. It ranks who will churn, but the campaign needs who will stay because of the offer. The riskiest customers are often already gone (moved, switched, unhappy with something an offer cannot fix), so their response to the offer is near zero. Customers in the middle of the risk range are where the offer changes behavior. The simulation shows the gap: on 200,000 customers, targeting the top 10% by risk saves about 160 customers, targeting the top 10% by uplift saves about 4,700.

To get uplift you need randomized treatment data. Run the next campaign with a random 20% holdout across all risk bands, then fit an uplift model. Two options: a two-model approach (one model on treated, one on control, subtract) is easy but noisy; a single model with treatment as a feature, or a causal forest, handles small effects better. Evaluate with a Qini curve on held-out randomized data, not AUC.

Business framing: the metric is incremental retained revenue minus offer cost. If the offer costs 20 and a saved customer is worth 300, target anyone with uplift above about 7%.

Code:

```python
import random

def simulate(n=200_000, seed=1):
    """Customers have churn risk and a separate response to a retention offer.
    The riskiest customers are often 'lost causes' whose churn the offer cannot change."""
    rnd = random.Random(seed)
    pop = []
    for _ in range(n):
        risk = rnd.random()
        # uplift peaks for middle-risk customers and is near zero for the riskiest
        uplift = 0.25 * max(0.0, 1 - abs(risk - 0.5) * 2.2)
        pop.append((risk, uplift))
    k = n // 10
    by_risk = sorted(pop, key=lambda c: -c[0])[:k]
    by_uplift = sorted(pop, key=lambda c: -c[1])[:k]
    by_random = rnd.sample(pop, k)
    saved = lambda group: sum(u for _, u in group)
    return saved(by_risk), saved(by_uplift), saved(by_random)

if __name__ == "__main__":
    risk_saved, uplift_saved, random_saved = simulate()
    assert uplift_saved > random_saved > risk_saved, (risk_saved, uplift_saved, random_saved)
    print("q10 ok", round(risk_saved), round(uplift_saved), round(random_saved))
```

Verify: the simulation also checks that a random 10% saves more customers than the risk-ranked 10%, which shows the risk ranking is worse than random for this offer.

Pitfalls:
- Claiming lift from comparing treated customers to the rest of the base instead of a randomized holdout.
- Evaluating an uplift model with churn AUC.

Follow-ups: what if you cannot hold out anyone (use past campaigns with natural variation, and say the estimate is weaker); how you explain this to a marketer (show saved customers per offer sent).

Why this is likely: the listing names churn and lifetime value modeling and asks for optimizing real business value such as retention (high confidence for the theme).

</details>

### ML and system design (no AI)

<a id="q11"></a>

#### Q11. Design next-best-action personalization for a customer data platform: for each of 50 million customer profiles, pick the next message, channel and offer, and improve it from outcomes.

Round: ML system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Recommendation, batch and real-time scoring, feedback loops.

<details>
<summary>Show answer</summary>

Task: Choose what to send each customer and when, across email, push and ads, with consent and frequency caps, and learn from purchases and retention.

What they grade: clarifying the objective, a staged design that starts small, numbers for serving and cost, and the feedback loop.

Approach: Clarify first: the objective (incremental purchases within 14 days), the action space (say 40 offers times 3 channels), latency (most sends are scheduled, a few react to site events within seconds), and constraints (consent, caps, budget).

Design in three stages. Candidate generation: rules and eligibility filters cut 120 actions to about 15 per customer. Scoring: a gradient boosted model per action family predicts incremental response from behavior features (recency, frequency, category affinity, past responses), trained on randomized exploration data. Policy: pick the best eligible action with epsilon-greedy at 5 to 10% uniform exploration and log the propensity of every choice, so new offers get data and off-policy evaluation stays possible. Thompson sampling also works, but its propensities must be estimated by simulation before off-policy evaluation.

Numbers: 50 million profiles times 15 candidates is 750 million scores per nightly batch; at 200,000 scores per second per cluster that is about an hour. Real-time triggers are perhaps 1% of traffic, served from a feature store with a 50 millisecond budget.

Where an LLM fits: writing message variants and turning a marketer's goal into eligibility rules, not scoring 750 million pairs, which would cost far more than the uplift it adds.

Alternatives: one large ranking model over all actions (better coverage, harder to explain to marketers); pure rules (fast to ship, never learns). Start with the staged design because each stage can ship and be measured alone.

Exploration of 5% on 50 million sends also gives 2.5 million randomized events per cycle, enough for off-policy evaluation of new policies.

Risks: feedback loops that over-target already engaged customers, cold-start offers, and caps applied after scoring so the chosen action is often ineligible.

Why this is likely: the listing asks for personalization based on customer behavior, recommendations and targeting, and reported Databricks ML design prompts grade evaluation, cost and reliability (high confidence for the theme).

</details>

<a id="q12"></a>

#### Q12. Design the evaluation framework that lets CustomerLake customers optimize models for real business value (purchases, retention, product usage), not just offline metrics.

Round: ML system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Offline to online evaluation, experimentation, guardrails.

<details>
<summary>Show answer</summary>

Task: A framework every customer team can use: offline checks, online tests, and a decision rule that ties model changes to business outcomes.

What they grade: a ladder from cheap to expensive evidence, the statistics of online tests, and protection against misleading wins.

Approach: Use four steps, from cheapest evidence to most expensive. Step one, offline replay: ranking metrics and off-policy estimates on logged randomized data, cheap and run on every change. Step two, shadow scoring: the new model scores live traffic without acting, to check feature skew and latency. Step three, an online test with a persistent holdout, because the business question is lift versus doing nothing, not versus the old model only. Step four, long-term holdouts of 1 to 2% of customers that never get personalization, to measure cumulative effect and catch novelty.

Make the primary metric chosen per use case and fixed before the test (14 day purchases, 90 day retention), with guardrails (unsubscribe rate, complaint rate, margin).

Numbers: detecting a lift from 4.0% to 4.2% purchase rate at 80% power and 5% significance needs about 150,000 customers per arm. Variance reduction with pre-period behavior (CUPED) often cuts that by 30 to 50%, which matters for smaller customers of the platform.

Alternatives: interleaving gives faster ranking comparisons but does not measure business lift; bandits optimize during the test but make clean effect estimates harder. Default to holdout tests, offer bandits for creative selection.

Risks: offline metrics that disagree with online results (track the correlation per use case and stop trusting the ones that do not predict), peeking at results daily, and tests that run during a sale.

Why this is likely: the listing says the hire will build the platform and evaluation framework that let customers optimize for purchases, retention and product usage (high confidence for the theme).

</details>

<a id="q13"></a>

#### Q13. A product manager wants to replace the purchase propensity model with an LLM that reads each customer's event history. Decide with cost, latency and quality numbers, and say where the LLM does belong.

Round: ML system design. AI policy: Not allowed. Type: Design. Difficulty: Medium. Topic: Model choice, cost math, LLM versus classic ML.

<details>
<summary>Show answer</summary>

Task: Compare a gradient boosted model with an LLM scorer for daily propensity on 50 million customers, and recommend a design.

What they grade: putting numbers on both options, a fair quality test, and a scrappy path that ships.

Approach: Cost first. A history of 200 events is roughly 4,000 tokens. Scoring 50 million customers daily is 200 billion input tokens a day. At 10 cents to 1 dollar per million input tokens, that is 20,000 to 200,000 dollars a day, and at a few hundred milliseconds per call it needs heavy parallel capacity. The boosted model scores the same population in under an hour on a few CPU nodes, well under 50 dollars per run. That makes the LLM at least 400 times more expensive per day.

Quality: on tabular behavior features, boosted trees are hard to beat; an LLM may help where the signal is in text (support tickets, reviews, free-form survey answers) that the features ignore.

Recommendation: keep the boosted model as the scorer. Use an LLM offline to turn text into features (complaint topic, intent to cancel), add them, and measure the lift on a time-split holdout. Also use the LLM to explain a score to a marketer in plain words for the 1% of profiles they open.

Alternatives: a small fine-tuned model on event sequences (a sequence transformer) is a middle path if the boosted model plateaus; test it only after the text features.

Numbers: a fair test is the same time split, the same label window, and the business metric on a randomized campaign, not just AUC. If the LLM adds 0.01 AUC but costs at least 400 times more, it fails unless the campaign shows matching lift.

Risks: prompt changes that silently shift scores, no calibration, and personal data sent to a model without governance.

Why this is likely: the listing asks the hire to evaluate ML and LLM approaches for personalization use cases and to turn problems into scrappy MVPs (high confidence for the theme). No report places this decision in a specific round, so the round is a guess.

</details>

<a id="q14"></a>

#### Q14. (Technical screen, software system design) Design the customer profile service: it merges events from many sources into one profile per customer and serves profiles to models and agents at low latency.

Round: Technical screen. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Storage, identity resolution, caching, consistency.

<details>
<summary>Show answer</summary>

Task: Ingest web, app, purchase and support events, resolve identities, keep a current profile per customer, and serve reads to scoring jobs and agents.

What they grade: requirements before boxes, APIs and schema, numbers, and failure handling, which recent reports say Databricks design rounds focus on.

Approach: Requirements: 50 million profiles, 20,000 events per second average with 5x peaks, reads of 5,000 per second at under 20 milliseconds p99, profiles fresh within 5 minutes, deletes honored for privacy within 24 hours.

APIs: `GET /profiles/{id}` returns traits and recent aggregates; `POST /events` accepts batches; `DELETE /profiles/{id}` starts erasure.

Design: events land in an append-only Delta table. A streaming job resolves identities (email, device id, loyalty id) into a graph and assigns a stable profile id. A second streaming job updates aggregates per profile. A key-value serving store holds the current profile, about 2 KB each, so 100 GB in total, which fits a small replicated cluster. The lakehouse tables stay the source of truth; the serving store can be rebuilt from them.

Alternatives: computing profiles on read from the event table is simple but misses the latency target by orders of magnitude; a nightly batch rebuild is cheap but breaks the freshness requirement. Streaming updates plus a nightly reconciliation job wins.

Numbers: 20,000 events per second at about 500 bytes is about 860 GB a day raw, so partition by date and compact.

Risks: identity merges that wrongly join two people (keep merge history so you can split), hot keys from bots, and deletes that miss the serving store or backups.

Why this is likely: an ML engineer report says the Databricks technical screen was a plain software system design problem, and aggregated reports say design prompts focus on APIs, schema and failure handling (medium confidence).

</details>

<a id="q15"></a>

#### Q15. A marketing assistant answers questions like "what was retention last quarter" by retrieving metric definitions. It often picks an old or wrong definition. Design the retrieval and the evaluation that fixes it.

Round: ML system design. AI policy: Not allowed. Type: Design. Difficulty: Medium. Topic: Retrieval-augmented generation, metadata, evaluation.

<details>
<summary>Show answer</summary>

Task: Make the assistant use the current, governed definition of each metric, and prove it with an eval.

What they grade: diagnosing retrieval before blaming generation, structured fixes over prompt tweaks, and a measurable eval.

Approach: First split the failure: is the right definition missing from the retrieved set, or retrieved but not used? Log the top 5 retrieved chunks for 100 failing questions. Usually the problem is retrieval: "retention" matches ten documents, including an old wiki page and a dashboard note.

Fixes, in order. One, store each metric definition as one governed record with name, synonyms, owner, status and SQL. Two, resolve the metric name first with exact and synonym match against that catalog, and only fall back to semantic search when there is no match. Three, filter by status so deprecated definitions never reach the model. Four, make the answer cite the definition id so a wrong pick is visible.

Alternatives: a bigger embedding model or reranker helps fuzzy questions but still ranks a well-written old page above a terse current one; fine-tuning the generator does nothing for a retrieval miss.

Numbers: an eval of 200 questions across 40 metrics with gold definition ids. Report retrieval recall at 5, correct-definition rate in the final answer, and answer accuracy against gold SQL results. Target 98% correct definition, since a wrong retention number in a board deck is costly.

Risks: synonyms that collide across teams (two "active customer" definitions), so ask a clarifying question when two governed metrics match.

Why this is likely: the listing names retrieval-augmented generation, prompt design and evaluation, and CustomerLake sits on governed lakehouse data (medium confidence for this scenario).

</details>

### Hiring manager

<a id="q16"></a>

#### Q16. Tell me about a time an AI tool gave you code or a model output that was wrong but looked right. How did you catch it, and what did you change in how you work?

Round: Hiring manager. AI policy: Not allowed. Type: Behavioral. Difficulty: Medium. Topic: AI use, verification, ownership.

<details>
<summary>Show answer</summary>

Task: A short, specific story with a measurable consequence and a lasting change in practice.

What they grade: ownership, a verification habit you can describe step by step, and judgment about where AI helps.

Approach: Use one story with numbers. Example shape: "I used an assistant to write the feature pipeline for a churn model. Offline AUC jumped from 0.78 to 0.91, which was too good. I checked the feature window and found the generated code read events up to the label date, not the cutoff. After the fix, AUC was 0.80. If we had shipped it, the retention campaign would have targeted the wrong customers for a quarter."

Then the change: "I now write the spec and the edge cases before prompting, I add a time-split test to every feature pipeline, and I treat any large offline jump as a bug until proven otherwise. I still use assistants for most boilerplate and tests, because they save hours, but I read every line of anything that touches labels, money or customer data."

At staff level, add the team effect: you wrote the check into the team's pipeline template, so others got it for free.

Pitfalls:
- A story where the AI was wrong but nothing was at stake.
- Claiming you never use AI, which reads as out of date for a team building agents.
- No number anywhere in the story.

Verify: before the interview, time your story at about two minutes and check it has a cause, a catch, a number and a change.

Follow-ups: when would you let an agent merge code without review (never for data that trains models; perhaps for formatting).

Why this is likely: the hiring manager round covers how you approach problems and leadership, and recent Databricks loops now grade how candidates validate AI output (medium confidence).

</details>

## Prep checklist

- [ ] Solve a rolling-window counter and a grid BFS by hand, with tests, in under 30 minutes each, no AI.
- [ ] Practice one algorithm problem in the AI-assisted format: state the design, write the prompt as a spec, then find what the model got wrong.
- [ ] Practice a multi-file change with a coding agent: map every call site first, then review the diff line by line.
- [ ] Review one AI-written feature pipeline for leakage, empty inputs and invented APIs.
- [ ] Rebuild precision@k, recall@k and NDCG@k from scratch and test them against hand-computed cases.
- [ ] Implement IPS and self-normalized IPS and check them on a simulation with a known answer.
- [ ] Compute Cohen's kappa and a bootstrap interval for an LLM judge, and decide a gate threshold.
- [ ] Explain uplift versus churn risk with one worked example and a Qini curve.
- [ ] Sketch a next-best-action system with numbers for scoring volume, latency and exploration traffic.
- [ ] Sketch a profile service with APIs, schema, storage size and delete handling.
- [ ] Prepare one deep dive on a 0-to-1 ML product you shipped, with the tradeoffs you would change.
- [ ] Prepare one two minute story about catching a wrong AI output.

## Sources

- Databricks engineering interview prep guide (official): https://www.databricks.com/sites/default/files/2025-04/engineering-careers-site-interview-prep-april-2025-002.pdf
- Databricks, Interviewing With Us (official): https://www.databricks.com/company/careers/interview-prep
- Databricks, Introducing CustomerLake (official blog): https://www.databricks.com/blog/introducing-customerlake-agentic-cdp
- 1Point3Acres, Databricks interview trends report (aggregated candidate reports, medium confidence): https://www.1point3acres.com/interview/guides/databricks-interview-trend-2026q4
- 1Point3Acres, Harmful Content Detection ML design (ML engineer track, medium confidence): https://www.1point3acres.com/interview/problems/company/databricks/harmful-content-detection-ml-design
- PracHub, senior software engineer report with an AI hit counter and a large-repo AI round (first-hand, medium confidence): https://prachub.com/interview-experiences/databricks-senior-software-engineer-interview-experience-ai-hit-counter-and-a-large-repo-feature
- PracHub, forward deployed engineer report with an AI-assisted algorithms round (first-hand, medium confidence): https://prachub.com/interview-experiences/databricks-forward-deployed-engineer-interview-with-coding-and-an-ai-assisted-onsite-39576
- PracHub, ML engineer technical screen that was software system design (first-hand, medium confidence): https://prachub.com/interview-experiences/databricks-machine-learning-engineer-interview-experience-failed-the-system-design-tech-screen-messaging-app
- Reddit r/OfferEngineering, senior ML engineer loop (first-hand, search snippet only, low confidence): https://www.reddit.com/r/OfferEngineering/comments/1tkotw1/databricks_senior_mle_interview/
- Nyrion, Databricks AI-assisted rounds summary (prep vendor, low confidence): https://nyrion.ai/companies/databricks
- Blind, Databricks staff engineer coding rounds thread (forum, low confidence): https://www.teamblind.com/post/databricks-staff-engineer-interview-coding-rounds-ivps1g88
- liquidslr/leetcode-company-wise-problems, Databricks lists (crowd-reported LeetCode company tags, low confidence): https://github.com/liquidslr/leetcode-company-wise-problems/tree/main/Databricks
