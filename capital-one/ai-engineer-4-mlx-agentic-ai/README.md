# Capital One: AI Engineer 4 (MLX, Agentic AI, Gen AI workflows)

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

Capital One's AI and ML recruiters describe the process on the company careers site: a recruiter screen, a coding assessment, a hiring manager interview, then Power Day with four one-hour interviews that carry equal weight. The questions inside each round depend on the team, so ask your recruiter which team you will meet. No candidate report names this MLX agentic team yet; the rounds below combine the official page with 2026 reports from AI engineers, ML engineers and level 4 engineers. All rounds are on video.

1. Recruiter screen (about 30 minutes). Background and the scope of your AI projects. Some 2026 ML loops go straight from the assessment to Power Day. AI: not relevant.
2. CodeSignal coding assessment (70 minutes, four data structures and algorithms questions, pass or fail, proctored). AI: not allowed.
3. Hiring manager interview (about 30 minutes, sometimes longer). A deep dive on your projects; AI engineer reports describe detailed questions on LLM inference parameters. AI: not allowed.
4. Power Day: coding and AI depth (60 minutes). 30 minutes of live coding in CodeSignal, then 30 minutes on the team's AI skills. A senior AI engineer report had an in-place array problem, a buggy similarity API with tests, then guardrails, agent versus workflow and latency. AI: not allowed.
5. Power Day: system design (45 to 60 minutes, video whiteboard). An end-to-end LLM or agent platform, for example an enterprise agent platform. The interviewer gives functional requirements and expects you to add scale, latency, availability and security. AI: not allowed.
6. Power Day: behavioral (60 minutes). STAR stories with a second layer of follow-up questions. AI: not allowed.
7. Power Day: case study (60 minutes). Built on a public Capital One product; the most reported is virtual card numbers, with rule checks and buggy code to fix and extend. AI: not allowed.
8. Possible agentic coding round (about 20 minutes for a bug, about 20 for a feature). Fix a bug and build a feature in an unfamiliar full-stack app with Claude Code inside CodeSignal. Reported for level 4 engineers and ML engineers late in 2026, not yet for AI engineers. AI: provided (Claude Code).

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | Build an account ledger class that processes deposits, withdrawals, transfers and... | Classic algorithm | CodeSignal assessment | Not allowed | Medium |
| [Q2](#q2) | Reorder an array of transaction risk tiers in place so all highs come first, then... | Classic algorithm | Power Day: coding and AI depth | Not allowed | Medium |
| [Q3](#q3) | This embedding similarity endpoint fails three tests. Find and fix the bugs from the... | Debug | Power Day: coding and AI depth | Not allowed | Medium |
| [Q4](#q4) | With Claude Code, fix the bug where merchants see every payer's payments, then build... | Debug | Possible agentic coding round | Provided (Claude Code) | Medium |
| [Q5](#q5) | Review this AI-written tool-calling loop for a banking agent before it merges. Find the... | Review | Possible agentic coding round | Provided (Claude Code) | Medium |
| [Q6](#q6) | Write an output guardrail for a customer-facing agent: redact card numbers and SSNs,... | Build | Power Day: coding and AI depth | Not allowed | Medium |
| [Q7](#q7) | Should this dispute-intake task be an agent or a fixed workflow? Estimate cost and... | Concept plus code | Power Day: coding and AI depth | Not allowed | Medium |
| [Q8](#q8) | This agent trace shows a 40-second answer to a balance question. Find why and fix it | Trace debug | Power Day: coding and AI depth | Not allowed | Medium |
| [Q9](#q9) | Your agent's tool calls get erratic when temperature rises. Show what temperature and... | Concept plus code | Hiring manager interview | Not allowed | Medium |
| [Q10](#q10) | Design an enterprise agent platform that many Capital One teams can build agents on | Design | Power Day: system design | Not allowed | Hard |
| [Q11](#q11) | Design a multi-agent workflow that writes post-call summaries for long fraud calls,... | Design | Power Day: system design | Not allowed | Hard |
| [Q12](#q12) | Design retrieval for a banking assistant that answers from policy documents without... | Design | Power Day: system design | Not allowed | Hard |
| [Q13](#q13) | Design the evaluation for a multi-agent workflow before launch and after, including... | Design | Power Day: coding and AI depth | Not allowed | Hard |
| [Q14](#q14) | Design memory for an agent that helps the same customer across many sessions | Design | Power Day: coding and AI depth | Not allowed | Medium |
| [Q15](#q15) | Cut the serving cost of an agent workload by routing between a small and a large model.... | Concept plus code | Power Day: system design | Not allowed | Hard |
| [Q16](#q16) | Virtual card case: check these transactions against the card rules, fix the buggy... | Debug | Power Day: case study | Not allowed | Medium |
| [Q17](#q17) | Tell me how you use AI coding tools at work, a time one was wrong, and how you caught it | Behavioral | Power Day: behavioral | Not allowed | Easy |

### Coding: assessment and Power Day (no AI, as at Capital One)

<a id="q1"></a>

#### Q1. (Online assessment, no AI) Build an account ledger class that processes deposits, withdrawals, transfers and a "top spenders" query, rejecting any operation that would overdraw an account or touch an unknown one.

Round: CodeSignal assessment. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Hash maps, simulation, sorting.
Related practice: [Simple Bank System](https://leetcode.com/problems/simple-bank-system/) (Medium), [Design Memory Allocator](https://leetcode.com/problems/design-memory-allocator/) (Medium)

Given spec, as a CodeSignal level-by-level task:

```text
Ledger(balances: list[int])           # accounts are numbered 1..n
deposit(acct, amount)   -> bool
withdraw(acct, amount)  -> bool       # fails if it would go below zero
transfer(src, dst, amount) -> bool    # all-or-nothing
top_spenders(k) -> list[str]          # "acct(total_out)" sorted by total out desc, then acct asc
Level 1: deposit and withdraw
Level 2: transfer
Level 3: top_spenders, counting withdrawals and outgoing transfers
Invalid account numbers, zero or negative amounts return False
Self-transfer returns False
Example: Ledger([10, 100]); transfer(2, 1, 30) -> True; top_spenders(1) -> ["2(30)"]
```

<details>
<summary>Show answer</summary>

Task: Implement the class so each level's tests pass in order, under the assessment's time limit.

What they grade: correct results on hidden tests, edge cases (bad account, negative amount, self-transfer), and finishing enough levels in 70 minutes across four questions.

Approach: Store balances in a list indexed from 1 and outgoing totals in a parallel list. A single `_valid` helper checks the account range so every method rejects bad input the same way. Transfers check both accounts and the source balance before changing anything, so a failed transfer leaves no partial state. For `top_spenders`, sort accounts by (negative outgoing total, account number) and take k. That is O(n log n) per query, fine for assessment sizes. If the follow-up level calls it thousands of times on large n, `heapq.nsmallest(k, ...)` gives O(n log k), and a sorted structure updated on each write would give faster reads at the cost of slower writes; ask which the tests stress.

I considered a dict keyed by account. It handles sparse ids, but the spec numbers accounts 1 to n, and a list is simpler and faster. Integer cents avoid float error, which matters for money even in an assessment.

Code:

```python
class Ledger:
    def __init__(self, balances):
        self.bal = [0] + list(balances)
        self.out = [0] * len(self.bal)

    def _valid(self, a):
        return isinstance(a, int) and 1 <= a < len(self.bal)

    def deposit(self, a, amt):
        if not self._valid(a) or amt <= 0:
            return False
        self.bal[a] += amt
        return True

    def withdraw(self, a, amt):
        if not self._valid(a) or amt <= 0 or self.bal[a] < amt:
            return False
        self.bal[a] -= amt
        self.out[a] += amt
        return True

    def transfer(self, s, d, amt):
        if s == d or not (self._valid(s) and self._valid(d)) or amt <= 0 or self.bal[s] < amt:
            return False
        self.bal[s] -= amt
        self.bal[d] += amt
        self.out[s] += amt
        return True

    def top_spenders(self, k):
        order = sorted(range(1, len(self.bal)), key=lambda a: (-self.out[a], a))
        return [f"{a}({self.out[a]})" for a in order[:k]]

if __name__ == "__main__":
    L = Ledger([10, 100, 0])
    assert L.transfer(2, 1, 30) and L.bal[1:] == [40, 70, 0]
    assert not L.transfer(3, 1, 1) and not L.transfer(1, 1, 5) and not L.transfer(1, 9, 5)
    assert not L.withdraw(1, 41) and L.withdraw(1, 40) and L.bal[1] == 0
    assert not L.deposit(0, 5) and not L.deposit(2, -1) and L.deposit(3, 7)
    assert L.top_spenders(2) == ["1(40)", "2(30)"]
    assert L.top_spenders(5) == ["1(40)", "2(30)", "3(0)"]
    print("q1 ok")
```

Verify: the overdraft boundary (withdrawing exactly the balance succeeds, one more fails), account 0 and n + 1, self-transfer, ties in `top_spenders` broken by account number, and k larger than the account count.

Pitfalls: counting deposits as spending; mutating the source before validating the destination; float amounts; spending 30 minutes on level 3 of the first question when three more questions wait.

Follow-ups: scheduled payments that run at a timestamp; merging two accounts; an audit log you can replay.

Why this is likely: Capital One's AI and ML recruiting page describes a 70 minute, four question data structures and algorithms assessment ("Think LeetCode"), an AI engineer review on Glassdoor confirms four LeetCode-style questions, and Simple Bank System sits on the crowd-reported six month Capital One list (high confidence for the format, low for this exact prompt).

</details>

<a id="q2"></a>

#### Q2. (Power Day live coding, no AI) Reorder an array of transaction risk tiers in place so all highs come first, then mediums, then lows, in one pass and O(1) extra space; then say how you would keep the original order within each tier.

Round: Power Day: coding and AI depth. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Two pointers, in-place partitioning.
Related practice: [Sort Colors](https://leetcode.com/problems/sort-colors/) (Medium), [Partition Array According to Given Pivot](https://leetcode.com/problems/partition-array-according-to-given-pivot/) (Medium)

Given:

```text
tiers = [0, 2, 1, 2, 0, 1, 2]     # 2 = high, 1 = medium, 0 = low
after reorder(tiers):  [2, 2, 2, 1, 1, 0, 0]
Constraints: one pass, O(1) extra memory, mutate the list
Part 2: records are (txn_id, tier); keep input order inside each tier
Interviewer note: 30 minutes for the coding half, then the AI half begins
```

<details>
<summary>Show answer</summary>

Task: Partition in place in one pass, explain the invariant, then handle the stable variant.

What they grade: a correct three-pointer partition with a clear invariant, tests that include duplicates and edge sizes, and a sensible answer on stability.

Approach: This is the Dutch national flag partition with the order flipped. Keep three regions: `[0, hi)` holds highs, `[hi, i)` holds mediums, `(lo, end]` holds lows, and `[i, lo]` is unknown. Look at `a[i]`. A high swaps into position `hi` and both pointers advance, because the value that comes back is a medium already seen. A low swaps with `a[lo]` and only `lo` moves, because the value that arrives is still unknown. A medium just advances `i`. The loop ends when `i` passes `lo`. Each element is examined at most once, so it is O(n) time and O(1) space.

Alternatives: counting sort (count each tier, then overwrite) is also O(n) and simpler, but it takes two passes and cannot carry records with ids, since it rewrites values rather than moving items. `sorted(..., key=...)` is O(n log n) and allocates a copy, which breaks the in-place constraint.

Part 2: the three-pointer swap is not stable, because swapping a low to the end jumps it past others. Stable in place in O(n) time with O(1) space is not practical; say so, and offer a stable O(n) pass with O(n) extra space (three buckets, then write back), which is the right engineering answer for real transaction lists.

Code:

```python
def reorder(a):
    hi, i, lo = 0, 0, len(a) - 1
    while i <= lo:
        if a[i] == 2:
            a[hi], a[i] = a[i], a[hi]
            hi += 1
            i += 1
        elif a[i] == 0:
            a[i], a[lo] = a[lo], a[i]
            lo -= 1
        else:
            i += 1
    return a

def reorder_stable(recs):
    buckets = {2: [], 1: [], 0: []}
    for r in recs:
        buckets[r[1]].append(r)
    recs[:] = buckets[2] + buckets[1] + buckets[0]
    return recs

if __name__ == "__main__":
    import random
    assert reorder([0, 2, 1, 2, 0, 1, 2]) == [2, 2, 2, 1, 1, 0, 0]
    for case in ([], [1], [0, 0], [2, 0], [0, 1, 2]):
        assert reorder(list(case)) == sorted(case, reverse=True)
    rng = random.Random(7)
    for _ in range(500):
        x = [rng.randint(0, 2) for _ in range(rng.randint(0, 30))]
        assert reorder(list(x)) == sorted(x, reverse=True)
    recs = [("a", 0), ("b", 2), ("c", 0), ("d", 2), ("e", 1)]
    assert [r[0] for r in reorder_stable(recs)] == ["b", "d", "e", "a", "c"]
    print("q2 ok")
```

Verify: empty and single-element lists, all one tier, two elements in each order, and a randomized check against `sorted` with 500 cases.

Pitfalls: advancing `i` after swapping with `lo`, which skips an unexamined value; using `i < lo` and missing the last element; claiming the swap version is stable.

Follow-ups: four tiers (you need a different approach or two passes); a linked list of transactions; streaming input where you cannot hold the array.

Why this is likely: a senior lead AI engineer reported Sort Colors in place as the live coding half of a late 2026 Capital One Power Day, and the official AI and ML page says the first technical interview opens with 30 minutes of live coding in CodeSignal (medium confidence).

</details>

<a id="q3"></a>

#### Q3. (No AI, as at Capital One) This embedding similarity endpoint fails three tests. Find and fix the bugs from the code and test output, without running a debugger.

Round: Power Day: coding and AI depth. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: Vector math, API edge cases.

Given handler (the Flask route is a thin wrapper around this function) and the failing tests:

```python
import math

def similar(query, catalog, k):
    """Return the ids of the k catalog items most similar to query by cosine."""
    def cos(a, b):
        dot = sum(x * y for x, y in zip(a, b))
        return dot / (math.sqrt(sum(x * x for x in a)) * sum(y * y for y in b))
    scores = [(cos(query, v), item_id) for item_id, v in catalog.items()]
    scores.sort()
    return [item_id for _, item_id in scores[:k]]

# FAILED test_ranks_most_similar_first: expected ['a', 'b'], got ['c', 'b']
# FAILED test_zero_vector: ZeroDivisionError: float division by zero
# FAILED test_dimension_mismatch: expected 400 error, got ['x']
```

<details>
<summary>Show answer</summary>

Task: Explain each failure from the code, fix it, and add the tests that were missing.

What they grade: reading code and test output to a root cause, fixing root causes, and API behavior for bad input.

Approach: Read the test names against the code, one at a time.

1. Ranking: `scores.sort()` sorts ascending, so `[:k]` returns the least similar items. Sort by score descending, with the id as a tiebreak so results are deterministic.
2. Normalization: the denominator takes `sqrt` of the query norm but not of the catalog vector norm. It still runs, but scores are no longer cosine, and long vectors are penalized. This bug is silent; none of the three tests names it, so I add a test where scaling a vector must not change its score.
3. Zero vector: any all-zero vector divides by zero. Define its similarity as 0.0 or reject it; for an endpoint I return a 400 for a zero query and score zero catalog vectors as 0.0, so one bad catalog row cannot break every request.
4. Dimension mismatch: `zip` silently truncates to the shorter vector, so a 3-dimensional query against 4-dimensional vectors returns plausible garbage. Validate lengths and raise a client error.

Alternatives: computing with NumPy over a matrix is faster for large catalogs (one matrix-vector product) and is what I would ship; normalizing catalog vectors once at write time makes each query a dot product. For a 30 minute fix I keep the pure Python shape and mention both.

Code:

```python
import math

class BadRequest(ValueError):
    pass

def similar(query, catalog, k):
    def norm(v):
        return math.sqrt(sum(x * x for x in v))
    qn = norm(query)
    if qn == 0:
        raise BadRequest("query vector is all zeros")
    if k <= 0:
        return []
    scores = []
    for item_id, v in catalog.items():
        if len(v) != len(query):
            raise BadRequest(f"{item_id}: dimension {len(v)} != {len(query)}")
        vn = norm(v)
        s = 0.0 if vn == 0 else sum(x * y for x, y in zip(query, v)) / (qn * vn)
        scores.append((s, item_id))
    scores.sort(key=lambda t: (-t[0], t[1]))
    return [item_id for _, item_id in scores[:k]]

if __name__ == "__main__":
    cat = {"a": [1.0, 0.0], "b": [1.0, 1.0], "c": [-1.0, 0.0], "z": [0.0, 0.0]}
    assert similar([2.0, 0.0], cat, 2) == ["a", "b"]
    assert similar([1.0, 0.0], {"a": [1, 0], "a10": [10, 0]}, 2) == ["a", "a10"]  # scale invariant, tie by id
    assert similar([1.0, 0.0], cat, 10)[-1] == "c"
    for bad in (lambda: similar([0, 0], cat, 1), lambda: similar([1, 0, 0], {"x": [1, 0]}, 1)):
        try:
            bad(); raise AssertionError("expected BadRequest")
        except BadRequest:
            pass
    assert similar([1, 0], cat, 0) == []
    print("q3 ok")
```

Verify: the three original tests, plus scale invariance, k larger than the catalog, k of zero, and a zero catalog vector.

Pitfalls: fixing only the sort and leaving the silent norm bug; catching ZeroDivisionError and returning an empty list, which hides bad data; returning 500 for client mistakes.

Follow-ups: 10 million vectors (approximate nearest neighbor index, recall versus latency); float32 versus float64 drift in tests.

Why this is likely: a senior lead AI engineer reported a Python Flask API that computes cosine similarity, handed over with code and tests to find and fix the bug, in a late 2026 Capital One Power Day coding round (medium confidence).

</details>

### Coding with Claude Code: possible agentic round

<a id="q4"></a>

#### Q4. (AI assistant allowed, Claude Code provided) In this unfamiliar payments app, fix the bug where a merchant sees every payer's payments, then design and build a refund feature, reading every diff Claude produces.

Round: Possible agentic coding round. AI policy: Provided (Claude Code). Type: Debug. Difficulty: Medium. Topic: Authorization bugs, working with a coding agent.

Given repo and bug panel:

```text
payments-app/
  frontend/ (React + Vite)
    src/pages/MerchantPayments.tsx    # calls GET /payments
    src/api/client.ts
  backend/ (FastAPI)
    app/main.py
    app/routes/payments.py            # list_payments(role, user_id=None)
    app/services/payments_service.py  # filter_payments(payments, role, user_id)
    app/models.py                     # Payment(id, payer_id, merchant_id, amount, status)
    tests/test_payments.py            # 6 tests, all passing
README.md                             # demo logins: payer1, merchant1, admin1
Bug panel: "Merchant users can see payments made to other merchants."
```

<details>
<summary>Show answer</summary>

Task: About 20 minutes for the bug and 20 for the feature, talking through your plan while Claude works.

What they grade: orienting before prompting, narrow prompts that name files, reading and testing the diff, and judgment about what Claude got wrong. Candidates report the round grades how you use AI; finishing matters less.

Approach: Read the README and the bug panel, then reproduce: log in as merchant1 and confirm foreign payments appear. Form a hypothesis before prompting: the route never passes the logged-in user id to the service, or the service ignores it for merchants. Prompt narrowly: "Read app/routes/payments.py and app/services/payments_service.py. A merchant sees payments for other merchants. Find where the merchant's user id should filter the list. Propose the smallest fix and a failing test first; edit nothing else." Check the diff: the route passes `current_user.id`, the service filters `merchant_id == user_id` for merchants and `payer_id == user_id` for payers, and the new test fails before the fix.

A wrong output to watch for: Claude may "fix" it in `MerchantPayments.tsx` by filtering on the client. That hides the bug in the UI while the API still leaks every payment, which is an authorization failure. Reject it and keep the fix server-side.

Refund feature: say the design out loud before prompting: who may refund (the merchant on its own payment, or an admin), only `completed` payments, amount at most the remaining unrefunded total, idempotency key so a double click does not refund twice, and an audit record. Check permission before the idempotency lookup, and scope keys to the caller and payment, so a replayed key never skips authorization. Then delegate the service function and tests first, the route second, the UI last.

Alternatives: one large prompt for the whole feature is faster to type but produces a wide diff you cannot review in 20 minutes; small scoped prompts keep each diff reviewable.

Code:

```python
def filter_payments(payments, role, user_id):
    if role == "admin":
        return list(payments)
    if user_id is None:
        raise PermissionError("user id required")
    key = {"merchant": "merchant_id", "payer": "payer_id"}.get(role)
    if key is None:
        raise PermissionError(f"unknown role {role}")
    return [p for p in payments if p[key] == user_id]

def refund(payment, actor_role, actor_id, amount, seen_keys, key):
    if actor_role != "admin" and not (actor_role == "merchant" and payment["merchant_id"] == actor_id):
        raise PermissionError("not allowed to refund this payment")
    k = (actor_id, payment["id"], key)
    if k in seen_keys:
        return seen_keys[k]
    if payment["status"] != "completed" or amount <= 0:
        raise ValueError("payment not refundable")
    if payment.get("refunded", 0) + amount > payment["amount"]:
        raise ValueError("refund exceeds payment")
    payment["refunded"] = payment.get("refunded", 0) + amount
    seen_keys[k] = payment["refunded"]
    return payment["refunded"]

if __name__ == "__main__":
    ps = [{"id": 1, "payer_id": "p1", "merchant_id": "m1", "amount": 50, "status": "completed"},
          {"id": 2, "payer_id": "p2", "merchant_id": "m2", "amount": 20, "status": "completed"}]
    assert [p["id"] for p in filter_payments(ps, "merchant", "m1")] == [1]
    assert [p["id"] for p in filter_payments(ps, "payer", "p2")] == [2]
    assert len(filter_payments(ps, "admin", None)) == 2
    for bad in (lambda: filter_payments(ps, "merchant", None), lambda: filter_payments(ps, "guest", "x")):
        try:
            bad(); raise AssertionError("expected PermissionError")
        except PermissionError:
            pass
    keys = {}
    assert refund(ps[0], "merchant", "m1", 20, keys, "k1") == 20
    assert refund(ps[0], "merchant", "m1", 20, keys, "k1") == 20      # double click, same key
    try:
        refund(ps[0], "merchant", "m2", 5, keys, "k2"); raise AssertionError
    except PermissionError:
        pass
    try:
        refund(ps[0], "merchant", "m2", 20, keys, "k1"); raise AssertionError   # replayed key, wrong merchant
    except PermissionError:
        pass
    try:
        refund(ps[0], "admin", "a1", 31, keys, "k3"); raise AssertionError
    except ValueError:
        pass
    print("q4 ok")
```

Verify: a test that fails before the fix and passes after; payer and admin views unchanged; refund permission, overflow, status and idempotency cases; the full existing suite still green.

Pitfalls: accepting a client-side filter; letting Claude edit tests to pass; going silent while Claude runs instead of narrating your hypothesis.

Follow-ups: what you would change with a week (role checks as a dependency, row-level filtering in the query, audit trail).

Why this is likely: a level 4 engineer reported this exact payments app shape (merchant sees all payments because the user id is dropped, then a refund feature) with a built-in Claude in CodeSignal late in 2026, and an ML engineer Power Day in December 2026 had the same round; no AI engineer report confirms it yet (low to medium confidence for this role).

</details>

<a id="q5"></a>

#### Q5. (AI assistant allowed) Review this AI-written tool-calling loop for a banking agent before it merges. Find the defects, rank them by risk, and write the fix with tests.

Round: Possible agentic coding round. AI policy: Provided (Claude Code). Type: Review. Difficulty: Medium. Topic: Agent loops, tool safety.

Given code, generated from the prompt "write an agent loop that calls tools until the model answers":

```python
import json

def run_agent(llm, tools, user, question):
    messages = [{"role": "user", "content": question}]
    while True:
        reply = llm.chat(messages, tools=list(tools))
        if reply.tool_call is None:
            return reply.text
        name = reply.tool_call.name
        args = json.loads(reply.tool_call.arguments, object_hook=tools[name].schema)
        try:
            result = tools[name](**args)
        except Exception:
            result = ""
        messages.append({"role": "tool", "content": str(result)})
```

<details>
<summary>Show answer</summary>

Task: Review as you would a teammate's pull request, but assume nothing the agent wrote was checked.

What they grade: catching the risky defects first, spotting an API misuse, and a fix with tests.

Approach: Rank by risk to customers.

1. No authorization. The model chooses the tool and the arguments, including the account id, so a prompt like "show account 12345" could read someone else's data. The harness must check that the tool is allowed for this user and that `account_id` belongs to `user`, outside the model. Pass only the tools this user may call, so the model never sees forbidden ones.
2. Unbounded loop. `while True` with a model that keeps calling tools burns tokens and latency forever. Cap steps (for example 8) and return a safe fallback.
3. Swallowed errors. An exception becomes an empty string, so the model may tell the customer the balance is zero. Return a structured error the model can see and that monitoring can count.
4. API misuse. `object_hook` expects a function applied to each decoded dict; passing a schema object either fails or is silently wrong. The agent invented a validation shortcut. Parse, then validate required keys explicitly.
5. Unknown tool. `tools[name]` raises KeyError on a hallucinated tool name and crashes the loop.
6. Missing tool call id and assistant message. Many chat APIs require the assistant's tool-call message before the tool result, otherwise the next request fails.

I would ask Claude to "list each library call here and the documented signature", then check those claims myself; that surfaces invented parameters faster than "find bugs".

Alternatives: a framework agent loop (LangGraph and similar) handles message shapes and step limits, but authorization still belongs to you; writing the loop by hand keeps it reviewable for a regulated product.

Code:

```python
import json

def run_agent(llm, tools, allowed, user, question, max_steps=8):
    messages = [{"role": "user", "content": question}]
    for _ in range(max_steps):
        reply = llm.chat(messages, tools=[t for t in tools if allowed(user, t)])
        if reply.get("tool_call") is None:
            return reply["text"]
        call = reply["tool_call"]
        messages.append({"role": "assistant", "tool_call": call})
        tool = tools.get(call["name"])
        if tool is None or not allowed(user, call["name"]):
            result = {"error": f"tool {call['name']} not available"}
        else:
            try:
                args = json.loads(call["arguments"])
                if args.get("account_id") not in (None, *user["accounts"]):
                    result = {"error": "account not owned by user"}
                else:
                    result = {"ok": tool(**args)}
            except Exception as e:
                result = {"error": f"{type(e).__name__}: {e}"}
        messages.append({"role": "tool", "id": call["id"], "content": json.dumps(result)})
    return "I could not finish this request. A specialist can help."

class ScriptLLM:
    def __init__(self, replies):
        self.replies, self.seen = list(replies), []
    def chat(self, messages, tools=None):
        self.seen.append(messages[-1])
        return self.replies.pop(0) if self.replies else {"tool_call": {"id": "x", "name": "balance", "arguments": "{}"}}

if __name__ == "__main__":
    tools = {"balance": lambda account_id=None: 120}
    user = {"id": "u1", "accounts": ["A1"]}
    ok = lambda u, t: t == "balance"
    llm = ScriptLLM([{"tool_call": {"id": "1", "name": "balance", "arguments": '{"account_id": "B9"}'}},
                     {"text": "done"}])
    assert run_agent(llm, tools, ok, user, "q") == "done"
    assert "not owned" in llm.seen[-1]["content"]
    llm = ScriptLLM([{"tool_call": {"id": "1", "name": "wire", "arguments": "{}"}}, {"text": "x"}])
    run_agent(llm, tools, ok, user, "q"); assert "not available" in llm.seen[-1]["content"]
    llm = ScriptLLM([{"tool_call": {"id": "1", "name": "balance", "arguments": "{bad"}}, {"text": "y"}])
    run_agent(llm, tools, ok, user, "q"); assert "JSONDecodeError" in llm.seen[-1]["content"]
    assert "could not finish" in run_agent(ScriptLLM([]), tools, ok, user, "q", max_steps=3)
    print("q5 ok")
```

Verify: a tool call for someone else's account is refused; a hallucinated tool returns an error instead of crashing; bad JSON is reported; the step cap ends a looping model.

Pitfalls: listing style issues first; fixing authorization in the prompt ("only use the user's accounts") instead of in code; dropping the error so the model guesses.

Follow-ups: which tools need human confirmation (payments, address changes); logging tool calls without logging account numbers.

Why this is likely: candidate reports say Capital One's agentic round grades how you use and check Claude Code's output, and the job lists agents, guardrails and governance; reviewing agent-written code with planted defects fits both (medium confidence).

</details>

### AI depth: agents, guardrails and inference

<a id="q6"></a>

#### Q6. (No AI, as at Capital One) Write an output guardrail for a customer-facing agent: redact card numbers and SSNs, block answers that promise credit decisions, and log why each change was made.

Round: Power Day: coding and AI depth. AI policy: Not allowed. Type: Build. Difficulty: Medium. Topic: Guardrails, PII handling.

Given policy, from the team's guardrail doc:

```text
Rule G1  Card numbers (13 to 19 digits, spaces or dashes allowed) that pass the Luhn check
         are replaced with "card ending XXXX" (last 4 digits only)
Rule G2  US SSNs (AAA-GG-SSSS, not starting 000, 666 or 9xx) are replaced with "[SSN removed]"
Rule G3  The agent may not state or imply a credit decision ("you are approved",
         "your limit will increase to"). Block the whole answer and return the fallback.
Rule G4  Every change is logged as (rule, span start, span end), never the raw value
Fallback "I can't confirm that here. A specialist can review your request."
Input examples: "Your card 4111 1111 1111 1111 was charged." -> "Your card card ending 1111 was charged."
                "Order 1234567890123 shipped."               -> unchanged (fails Luhn)
```

<details>
<summary>Show answer</summary>

Task: Implement `guard(text) -> (text, log)` that applies G1 to G4, with tests.

What they grade: correct detection with few false positives, never logging the sensitive value, and a design that adds rules without rewriting.

Approach: Run deterministic checks on the model's output after generation, before it reaches the customer. G3 runs first: if the answer implies a credit decision, nothing else matters, so return the fallback. For card numbers, a regex finds candidate digit runs with optional separators, then the Luhn check removes most order numbers and phone-like strings; without Luhn, every 16-digit reference would be redacted. SSNs use a pattern that excludes invalid area numbers. Replacements happen from the end of the string backwards, so earlier offsets in the log stay correct. The log stores rule and span only.

Alternatives: a trained PII model (or an LLM judge) catches free-form leaks such as "my social is five five five..." but adds 50 to 300 milliseconds and its own errors. Regex plus Luhn is fast and auditable; I would run it on every response and add a model-based check for higher-risk flows. For G3, a keyword list is brittle; in production it should be a small classifier with these phrases as tests, but phrases are the right start in a 30 minute round.

Code:

```python
import re

CARD = re.compile(r"\b(?:\d[ -]?){12,18}\d\b")
SSN = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
DECISION = re.compile(r"\byou(?:'re| are) approved\b|\blimit will (?:increase|go up)\b|\bguarantee(?:d)? approval\b", re.I)
FALLBACK = "I can't confirm that here. A specialist can review your request."

def luhn(digits):
    total = 0
    for i, ch in enumerate(reversed(digits)):
        d = int(ch)
        if i % 2:
            d = d * 2 - 9 if d > 4 else d * 2
        total += d
    return total % 10 == 0

def guard(text):
    if DECISION.search(text):
        return FALLBACK, [("G3", 0, len(text))]
    edits = []
    for m in CARD.finditer(text):
        digits = re.sub(r"\D", "", m.group())
        if 13 <= len(digits) <= 19 and luhn(digits):
            edits.append(("G1", m.start(), m.end(), f"card ending {digits[-4:]}"))
    for m in SSN.finditer(text):
        edits.append(("G2", m.start(), m.end(), "[SSN removed]"))
    for rule, s, e, rep in sorted(edits, key=lambda x: -x[1]):
        text = text[:s] + rep + text[e:]
    return text, [(r, s, e) for r, s, e, _ in sorted(edits, key=lambda x: x[1])]

if __name__ == "__main__":
    out, log = guard("Your card 4111 1111 1111 1111 was charged.")
    assert out == "Your card card ending 1111 was charged." and log == [("G1", 10, 29)]
    assert guard("Order 1234567890123 shipped.")[0] == "Order 1234567890123 shipped."
    out, log = guard("SSN 123-45-6789 and 4111-1111-1111-1111.")
    assert out == "SSN [SSN removed] and card ending 1111." and [r for r, _, _ in log] == ["G2", "G1"]
    assert guard("SSN 666-12-3456")[0] == "SSN 666-12-3456"
    assert guard("Good news, you are approved for 5k!")[0] == FALLBACK
    assert all("4111" not in str(x) for x in guard("4111111111111111")[1])
    print("q6 ok")
```

Verify: Luhn-valid and invalid numbers, separators, two items in one answer (offsets stay right), invalid SSN ranges, a decision phrase, and a check that no log entry contains digits from the input.

Pitfalls: logging the matched value "for debugging"; redacting every long number; guarding only the model input and not its output.

Follow-ups: streaming responses (buffer until a sentence ends, or a card number can split across chunks); measuring false positive rate on a week of real answers.

Why this is likely: Capital One's AI and ML recruiting page tells platform candidates to brush up on ethical guardrails and LLM safety, the job lists guardrails, and a senior AI engineer Power Day asked about guardrails in the AI half of the coding round (medium confidence).

</details>

<a id="q7"></a>

#### Q7. Should this dispute-intake task be an agent or a fixed workflow? Estimate cost and latency for both with the numbers given, and say which you would ship.

Round: Power Day: coding and AI depth. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Agent versus workflow tradeoffs.

Given:

```text
Task: a customer disputes a card charge in chat. Steps: identify the transaction, classify the reason,
check eligibility rules, collect missing details, open the case.
Fixed workflow: 4 LLM calls in a known order, about 1,500 input and 200 output tokens each
Agent: plans its own tool calls; measured mean 7 calls per task, 2,500 input and 250 output tokens each,
  with 8 percent of tasks needing 15 or more calls
Model price: 3 dollars per million input tokens, 15 dollars per million output tokens
Latency: 0.6 s per call plus 0.02 s per 100 output tokens
Volume: 40,000 disputes a day. Success on a 500-task eval: workflow 91 percent, agent 94 percent
```

<details>
<summary>Show answer</summary>

Task: Compute daily cost and mean latency for both, then make a recommendation with conditions.

What they grade: doing the arithmetic, weighing reliability and auditability alongside accuracy, and a choice with a fallback.

Approach: Cost per call is input tokens times 3 per million plus output tokens times 15 per million. Workflow: 1,500 times 3e-6 is 0.0045 dollars plus 200 times 15e-6 is 0.003, so 0.0075 per call, 0.03 per task, about 1,200 dollars a day. Agent: 0.0075 plus 0.00375 is 0.01125 per call, times 7 is about 0.079 per task, about 3,150 dollars a day, and the 8 percent long tail costs more than twice the mean each. Latency: workflow about 4 times 0.64 s, roughly 2.6 s; agent about 7 times 0.65 s, about 4.55 s, with the 8 percent tail at roughly 10 s or more (15 calls is 9.75 s).

The agent buys 3 points of success (about 1,200 more resolved disputes a day) for roughly 2,000 dollars a day and slower, less predictable answers. For a regulated flow like disputes, the workflow's fixed order is easier to audit and test. I would ship the workflow and add an agent fallback only for the cases the workflow cannot classify, then measure whether that recovers most of the 3 points. That hybrid usually captures most of the gain because the failures cluster in a few messy cases.

Alternatives: pure agent (best accuracy, worst cost and audit story); pure workflow (cheapest, misses odd cases); hybrid routing on workflow confidence (my choice). Also check whether the 3 point gap is real: on 500 tasks, the 95 percent interval on a difference near 3 points is about plus or minus 3.3 points, so it may be noise. Run a paired comparison on the same tasks before paying for it.

Code:

```python
def per_task(calls, tin, tout, pin=3e-6, pout=15e-6, base=0.6, per100=0.02):
    cost = calls * (tin * pin + tout * pout)
    latency = calls * (base + per100 * tout / 100)
    return cost, latency

if __name__ == "__main__":
    wf_c, wf_l = per_task(4, 1500, 200)
    ag_c, ag_l = per_task(7, 2500, 250)
    daily = 40_000
    print(f"workflow ${wf_c*daily:,.0f}/day {wf_l:.1f}s  agent ${ag_c*daily:,.0f}/day {ag_l:.2f}s")
    assert round(wf_c, 4) == 0.03 and round(wf_c * daily) == 1200
    assert round(ag_c * daily) == 3150 and 4.5 < ag_l < 4.6
    hybrid = wf_c + 0.15 * ag_c                       # agent fallback on 15 percent of tasks
    assert wf_c * daily < hybrid * daily < 0.6 * ag_c * daily      # about 1,670 dollars a day
    print("q7 ok")
```

Verify: recompute by hand once; vary the fallback share and the long-tail share; confirm the eval difference with a paired test before deciding.

Pitfalls: comparing accuracy only; ignoring the tail; calling an agent "more intelligent" without numbers.

Follow-ups: what changes if a smaller model handles classification (see Q15); how you would cap the agent's steps.

Why this is likely: a senior lead AI engineer reported "agent versus workflow" and latency in the AI half of a late 2026 Capital One Power Day, and another AI engineer report describes comparing agents with traditional workflows by cost and customer trust (medium confidence).

</details>

<a id="q8"></a>

#### Q8. This agent trace shows a 40-second answer to "what is my balance?". Find the causes from the trace and fix them.

Round: Power Day: coding and AI depth. AI policy: Not allowed. Type: Trace debug. Difficulty: Medium. Topic: Agent latency, tool design.

Given trace:

```text
t(s)   step  event
0.0    1     plan: "find account, then balance"                     (LLM 1.8 s)
1.8    2     tool search_accounts(query="balance")  -> 3 accounts     (0.4 s)
2.2    3     LLM: "which account?"                                   (1.9 s)
4.1    4     tool get_account(id=A1)                                 (0.3 s)
4.4    5     tool get_account(id=A2)                                 (0.3 s)
4.7    6     tool get_account(id=A3)                                 (0.3 s)
5.0    7     LLM: "need balances"                                    (2.1 s)
7.1    8     tool get_balance(id=A1) -> timeout after 10 s, retry
17.1   9     tool get_balance(id=A1) -> 212.40                       (0.5 s)
17.6   10    tool get_balance(id=A2) -> timeout after 10 s, retry
27.6   11    tool get_balance(id=A2) -> 18.03                         (0.5 s)
28.1   12    tool get_balance(id=A3) -> 0.00                          (0.4 s)
28.5   13    LLM: validation agent re-checks all three balances      (6.9 s)
35.4   14    LLM: final answer with three balances                   (4.6 s)
40.0         done
```

<details>
<summary>Show answer</summary>

Task: Attribute the 40 seconds, name the root causes, and propose fixes with the expected new latency.

What they grade: reading a trace quantitatively, separating tool problems from agent design problems, and fixes that do not trade away correctness.

Approach: Add up the time. Two 10 second timeouts cost 20 s, half the total. Sequential tool calls cost about 3 s more. LLM steps cost 17.3 s across five calls, and the validation step alone is 6.9 s.

Root causes:

1. A 10 second timeout on a balance lookup that normally takes 0.5 s, retried at once with the same timeout. Set the timeout near the p99 (say 1.5 s) and retry once with jitter; also find out why the balance service times out (cold cache, the trace shows it on first access).
2. The agent fetches accounts one at a time. Run independent calls in parallel, or better, expose one `get_balances(user)` tool; a simple question should need one tool call.
3. Too many LLM hops for a simple intent. Route "balance" to a fixed workflow (intent classifier, one tool call, a template answer) and keep the agent for open-ended requests.
4. The validation agent re-checks numbers that came straight from a system of record. Validate generated claims against tool results in code (do the numbers in the answer match the tool outputs?) instead of another LLM call.

Expected after fixes: classifier 0.3 s, one balance call 0.5 s, template or short LLM answer 1 s, about 2 s total.

Verify: replay this trace's inputs against the fixed path; add a latency budget test (p95 under 3 s on 200 replayed balance questions); add a test that the answer's numbers equal the tool results exactly.

Pitfalls: raising timeouts to "fix" errors; removing validation entirely instead of making it deterministic; optimizing LLM speed first when tools cost half the time.

Follow-ups: how you would alert on this in production (per-step latency histograms, timeout rate per tool); what the customer sees while a slow tool runs.

Why this is likely: the job lists latency, observability and agentic workflows, and a senior AI engineer Power Day asked about latency in the AI half of the coding round; trace debugging is a common format for agent roles (medium confidence).

</details>

<a id="q9"></a>

#### Q9. Your agent's tool calls get erratic when temperature rises. Show with numbers what temperature and top-p do to the next-token distribution, and choose settings for the planner and the writer.

Round: Hiring manager interview. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Sampling parameters, agent reliability.

Given planner logits for the next tool name on the request "what's my balance?":

```text
tool               logit
get_balance         4.0
get_transactions    2.5
open_dispute        1.0
transfer_funds      0.0
Settings to compare: temperature 0.2, temperature 1.5, and temperature 1.5 with top-p 0.9
Observed in logs: at temperature 1.0 and above, about 1 in 30 balance requests
called a tool other than get_balance, and some arguments were malformed JSON
Question: which settings for the planner, which for the customer-facing writer, and why
```

<details>
<summary>Show answer</summary>

Task: Given logits for the planner's next token, compute the distribution at two temperatures, apply top-p, and explain the effect on tool selection.

What they grade: correct math, linking sampling to agent behavior (wrong tool, malformed arguments), and practical settings with reasons.

Approach: Temperature divides logits before softmax. Below 1 it sharpens the distribution toward the top token; above 1 it flattens it, giving more mass to unlikely tokens. Top-p keeps the smallest set of tokens whose probabilities sum to at least p, renormalizes, and samples from that set, so it cuts the long tail regardless of how flat the distribution is.

Take planner logits for four tool names: get_balance 4.0, get_transactions 2.5, open_dispute 1.0, transfer_funds 0.0. At T = 0.2 the top tool has probability above 0.99. At T = 1.5 it drops to about 0.64 and transfer_funds rises to about 0.04. In an agent, a 4 percent chance of choosing a money-moving tool on a balance question is unacceptable, and the same flattening raises the chance of malformed JSON in arguments. With top-p 0.9 at T = 1.5, transfer_funds is removed from the candidate set, but open_dispute still remains.

Settings: planner and tool arguments at temperature 0 to 0.2 with constrained decoding to the tool schema; the customer-facing writer at 0.5 to 0.7 for natural wording, still checked by the guardrail in Q6. Put safety in code: permissions for money-moving tools are checked by the harness (Q5), whatever the sampling settings.

Alternatives: greedy decoding everywhere is most repeatable but can loop on the same tool; self-consistency (sample several plans, vote) improves hard planning at several times the cost.

Code:

```python
import math

def softmax(logits, t):
    z = [x / t for x in logits]
    m = max(z)
    e = [math.exp(x - m) for x in z]
    s = sum(e)
    return [x / s for x in e]

def top_p(probs, p):
    order = sorted(range(len(probs)), key=lambda i: -probs[i])
    keep, total = [], 0.0
    for i in order:
        keep.append(i)
        total += probs[i]
        if total >= p:
            break
    z = sum(probs[i] for i in keep)
    return {i: probs[i] / z for i in keep}

if __name__ == "__main__":
    logits = [4.0, 2.5, 1.0, 0.0]
    cold, hot = softmax(logits, 0.2), softmax(logits, 1.5)
    print([round(x, 3) for x in cold], [round(x, 3) for x in hot])
    assert cold[0] > 0.99 and 0.62 < hot[0] < 0.66 and 0.03 < hot[3] < 0.05
    kept = top_p(hot, 0.9)
    assert 3 not in kept and 2 in kept and abs(sum(kept.values()) - 1) < 1e-9
    print("q9 ok")
```

Verify: probabilities sum to 1, lower temperature never lowers the top token's share, top-p never keeps fewer than one token.

Pitfalls: saying temperature "adds creativity" without the mechanism; setting temperature 0 and assuming identical outputs (batching and hardware can still vary results).

Follow-ups: how top-k differs; how you would measure trajectory variance across 20 runs of the same task.

Why this is likely: a 2026 Capital One AI engineer review on Glassdoor describes 12 interview questions on how LLM inference parameters affect performance and agent trajectories, in a project deep dive with no live coding (medium confidence).

</details>

### System design: LLM and agent platforms

<a id="q10"></a>

#### Q10. Design an enterprise agent platform that many Capital One teams can build agents on: tool registry, orchestration, guardrails, evaluation and observability, with numbers.

Round: Power Day: system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Agent platforms.

<details>
<summary>Show answer</summary>

Task: Twenty product teams want to ship agents (servicing chat, fraud summaries, internal analyst tools). Build the shared platform so each team writes only its prompts and tools, and risk teams can audit everything.

What they grade: clear requirements (you add the non-functional ones), separation of platform and team concerns, where safety is enforced, and capacity math.

Approach: Five components. A tool registry where each tool declares a schema, an owner, a data classification, whether it moves money, and an idempotency flag; registration goes through review. An orchestration runtime that runs agent graphs (workflow steps and agent loops) with step limits, timeouts and checkpointed state, so a crashed worker resumes. A policy layer between the runtime and every tool: it checks the caller's entitlements and the customer's ownership of the resource, and requires human confirmation for tools marked sensitive. Guardrails on input (prompt injection, PII) and output (Q6). A model gateway that routes to approved models, enforces per-team quotas, and records every prompt and completion for audit with PII masked.

Evaluation and observability: every run emits a trace (steps, tool calls, tokens, latency, guardrail hits). Teams register an offline eval set; the platform blocks a deploy if task success drops beyond a set margin (Q13).

Numbers: assume 2 million agent runs a day across teams, peaking at 3x average, so about 70 runs per second at peak. At 6 model calls per run that is about 420 calls per second to the gateway; with a p50 of 1 s per call, about 420 concurrent requests, which sets the serving capacity request to the inference team. Trace storage: 20 KB per run is 40 GB a day, about 15 TB a year before retention rules.

Alternatives: each team builds its own stack (fast start, no shared governance, duplicated guardrails); a single central team builds every agent (consistent, but a bottleneck). The platform with team-owned tools and prompts is the middle path.

Risks: noisy neighbors on shared GPUs (quotas and priority classes), a tool that skips the policy layer (only the runtime can reach tool endpoints, enforced by network policy), and audit gaps (immutable trace store, retention set with compliance).

Follow-ups: versioning prompts and tools together; rolling back a bad agent release in minutes.

Why this is likely: a senior lead AI engineer reported "Design an Enterprise Agent Platform" as the design prompt in a late 2026 Capital One Power Day, and the official AI and ML page says this round asks for "a full end-to-end infrastructure built on modern LLM concepts" (high confidence for the round, medium for this prompt at level 4).

</details>

<a id="q11"></a>

#### Q11. Design a multi-agent workflow that writes post-call summaries for long fraud calls, with a validation step that catches wrong facts before a human specialist sees them.

Round: Power Day: system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Multi-agent workflows, validation.

<details>
<summary>Show answer</summary>

Task: Fraud calls last from a few minutes to an hour. After each call, specialists need a structured summary: customer intent, disputed transactions, actions taken, promises made, next steps. Wrong amounts or invented promises are the main risk.

What they grade: a decomposition with clear contracts, a validation design that checks facts against sources, and cost and latency numbers.

Approach: Four stages. An understanding step extracts intent and entities (transaction ids, amounts, dates) from the transcript into a schema. A reasoning step writes the summary from those entities and the transcript. A validation step checks every factual claim against sources: amounts and transaction ids against the extracted entities and the transaction system (in code), and promises against transcript spans (a model asked to quote the supporting line; no quote means flag). A formatting step renders the approved summary. Failed validation sends the item back to the reasoning step once with the specific errors, then to a human queue.

Long calls: an hour of audio is roughly 9,000 words, about 12,000 tokens. That fits current context windows, but chunk by speaker turn anyway so extraction can cite spans.

Numbers: assume 30,000 long calls a day. With 4 model calls of about 15,000 input and 600 output tokens, at 3 and 15 dollars per million, each call costs about 0.054 dollars, about 0.22 per summary, about 6,500 dollars a day. Latency is not interactive (summaries can arrive within a minute after the call), so batch requests to raise GPU throughput.

Alternatives: one large model call that does everything is cheaper (one call) and simpler, but gives no checkpoint to validate structured facts. A fine-tuned smaller open-weight model for extraction cuts cost; keep a larger model for reasoning if evals show it matters.

Risks: the validator agreeing with the writer because both share a model's blind spots (deterministic checks for numbers, a different model or human sampling for the rest); transcription errors on amounts (cross-check with the transaction system); PII in logs (mask before storage).

Verify: an offline set of 300 transcripts with gold summaries; measure factual error rate per summary and the share sent to humans.

Why this is likely: Capital One has described a production multi-agent workflow (MACAW) with understanding, reasoning, validation and explaining agents, and the job lists agents and multi-agent workflows (medium confidence).

</details>

<a id="q12"></a>

#### Q12. Design retrieval for a banking assistant that answers from internal policy documents, cites its source, and refuses when the policy does not cover the question.

Round: Power Day: system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: RAG, vector search.

<details>
<summary>Show answer</summary>

Task: Associates ask questions such as "can I waive this fee for a customer in a disaster area?". Answers must come from current policy, cite it, and say so when nothing applies.

What they grade: chunking and indexing choices, retrieval quality, freshness, access control, refusal behavior, and numbers.

Approach: Ingest: parse policies by section and keep headings and effective dates; chunk on section boundaries at about 300 to 500 tokens with the heading path prepended, because policy rules depend on their section context. Store chunks with metadata (product, region, effective date, access group). Index: hybrid retrieval, BM25 for exact terms such as fee codes plus dense embeddings for paraphrases, merged and reranked by a cross-encoder on the top 50. Filter by access group and effective date before ranking, so an associate never sees chunks they cannot open.

Generation: the prompt carries the top 5 chunks with ids; the answer must cite ids, and a post-check confirms each cited id was retrieved and that quoted numbers appear in the chunk. If the reranker's top score is below a calibrated threshold, answer "this policy does not cover that; contact the policy owner" instead of guessing.

Numbers: 200,000 policy pages at about 600 tokens each is about 120 million tokens, about 300,000 chunks. At 1,024 float32 dimensions that is about 1.2 GB of vectors, which fits one node with an HNSW index; replicate for availability. Query path: embed 20 ms, hybrid search 30 ms, rerank 50 candidates 80 ms, generation 1.5 to 3 s.

Alternatives: long-context stuffing of whole policies skips retrieval but costs more per query and still misses across documents; fine-tuning on policies goes stale whenever a policy changes, while retrieval updates in minutes.

Risks: outdated policies (effective-date filter and re-index on publish), hallucinated citations (post-check), and access leaks (apply the access filter before ranking).

Verify: 400 real questions with the correct section labeled; measure recall at 5, citation accuracy, and refusal precision on questions with no answer.

Why this is likely: AI engineer reports describe an enterprise RAG design for a banking chatbot covering chunking, vector database scaling and hallucination, and the job lists similarity search and vector databases (medium confidence).

</details>

<a id="q13"></a>

#### Q13. Design the evaluation for a multi-agent workflow before launch and after, including how you know the LLM judge can be trusted.

Round: Power Day: coding and AI depth. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Agent evaluation.

<details>
<summary>Show answer</summary>

Task: Take the Q11 summary workflow. Decide what to measure, build the offline gate, and define production monitoring.

What they grade: metrics tied to user and risk outcomes, per-step and end-to-end evaluation, judge calibration, sample sizes, and monitoring that catches drift.

Approach: Measure at two levels. End to end: factual errors per summary (amounts, ids, promises), coverage of required fields, specialist edit rate, and latency and cost. Per step: extraction precision and recall on entities, validator catch rate on planted errors, and the share of items escalated to humans.

Offline set: 300 to 500 real transcripts stratified by call length and fraud type, with gold entities labeled by specialists, plus 50 transcripts with planted errors to test the validator. Deterministic checks score entities; a rubric-based LLM judge scores completeness and clarity.

Judge trust: two specialists label 200 summaries; measure their agreement, then the judge's agreement with them. Use the judge only on criteria where it agrees with humans about as well as humans agree with each other, and re-check after any prompt or model change. Use a different model family for the judge than the writer where possible.

Numbers: to detect a drop in error-free rate from 95 to 92 percent with 80 percent power at 5 percent significance, you need about 1,050 summaries per arm unpaired; a paired comparison on the same transcripts needs far fewer, so run every candidate on the same set.

After launch: sample 1 percent of summaries for specialist review each week, track edit rate and validator escalation rate daily, and alert when either moves beyond its weekly range. Feed every corrected summary back into the eval set.

Alternatives: human review of everything (trusted, does not scale); judge only (scales, drifts); the mix above is standard.

Risks: eval set going stale, judge bias toward longer answers, and metrics that reward refusing to summarize.

Why this is likely: the job lists model evaluation, experimentation and observability for agents and multi-agent workflows, and Capital One engineers have discussed evals for multi-agent workflows publicly (medium confidence).

</details>

<a id="q14"></a>

#### Q14. Design memory for an agent that helps the same customer across many sessions: what it remembers, where it is stored, how it is retrieved, and how a customer can make it forget.

Round: Power Day: coding and AI depth. AI policy: Not allowed. Type: Design. Difficulty: Medium. Topic: Agent memory.

<details>
<summary>Show answer</summary>

Task: A servicing agent should remember that a customer prefers text messages and is mid-way through a dispute, without storing what it should not.

What they grade: memory types with reasons, retrieval and freshness, privacy and deletion, and cost.

Approach: Separate three kinds. Session memory is the current conversation, kept in context and summarized when long. Profile memory holds stable facts and preferences (preferred channel, language), stored as structured fields with source and timestamp. Episodic memory holds past interactions as short summaries with links to the case record, retrieved by recency and relevance when a new session starts.

Write path: after each session, an extraction step proposes memory updates as structured records; rules decide what may be stored (no card numbers, no health details, no inferred traits), and anything that conflicts with an existing fact replaces it only with a newer source. Read path: at session start, load the profile and the 3 most relevant episodes (about 500 tokens).

Numbers: 20 million customers with an average of 2 KB of memory each is about 40 GB, small for a key-value store; retrieval adds about 20 to 50 ms per session start.

Forgetting: memory records are keyed by customer id, so deletion requests remove them, and the agent never stores memory inside model weights or caches that cannot be purged.

Alternatives: replay the full history each session (simple, expensive, leaks old context); vector search over raw transcripts (flexible, harder to control and delete). For a regulated setting, I pick the structured profile plus summarized episodes.

Risks: stale facts (timestamps and expiry), wrong facts written from a misunderstanding (only write facts the customer stated or systems confirm), and memory used to make credit decisions (excluded by policy).

Verify: tests that a deletion request removes all records; an eval where sessions reference earlier ones and the agent must use, or correctly ignore, memory.

Why this is likely: the job's preferred qualifications name memory alongside LLM inference, similarity search and guardrails as technologies to have developed (medium confidence).

</details>

<a id="q15"></a>

#### Q15. Cut the serving cost of an agent workload by routing between a small and a large model. Given the traffic and eval numbers, compute the savings and the quality risk.

Round: Power Day: system design. AI policy: Not allowed. Type: Concept plus code. Difficulty: Hard. Topic: Model routing, inference cost.

Given:

```text
Traffic: 5 million model calls a day, mean 2,000 input and 300 output tokens
Large model (hosted): 3 dollars per million input, 15 per million output; task success 93 percent
Small open-weight model, self-hosted: about 0.3 and 0.6 dollars per million tokens at 60 percent GPU use;
  success 81 percent overall, 95 percent on the "simple" class
Router: classifies calls as simple or hard; 65 percent of traffic is simple;
  router accuracy on simple calls 92 percent (8 percent of simple calls go to the large model),
  and 5 percent of hard calls are wrongly sent to the small model, where success is 55 percent
```

<details>
<summary>Show answer</summary>

Task: Compute daily cost and expected success for all-large versus routed, and say whether to ship.

What they grade: correct expected-value math, attention to the misrouting cost, and the operational side of self-hosting.

Approach: All-large cost per call is 2,000 times 3e-6 plus 300 times 15e-6, which is 0.006 plus 0.0045, 0.0105 dollars, about 52,500 dollars a day. Small cost per call is 0.0006 plus 0.00018, about 0.00078 dollars.

Routed: simple calls are 65 percent; 92 percent of them go small and 8 percent go large. Hard calls are 35 percent; 95 percent go large and 5 percent go small. Share sent small is 0.65 times 0.92 plus 0.35 times 0.05, about 0.616. Cost drops to roughly 0.616 times 0.00078 plus 0.384 times 0.0105, about 0.0045 dollars per call, about 22,600 dollars a day, a 57 percent cut.

Quality: simple calls succeed at 95 percent on the small model. The givens only state the large model's overall 93 percent, not its per-class split, so I assume 93 percent on both classes and say so; if the large model is above 95 percent on simple calls, routing them costs a little quality. Misrouted hard calls drop from 93 to 55 percent, which costs about 0.7 points. Under that assumption net success comes out near 93.5 percent, roughly level with all-large; ask for the large model's per-class success before claiming a gain. The code computes it exactly, with the per-class rates as explicit parameters. The risk sits in the misrouted hard calls, so tune the router threshold for hard-call recall and add escalation when the small model's output fails validation.

Alternatives: quantize or distill the large model instead (simpler routing, smaller savings); cache repeated prompts (cheap win if many calls share prefixes); batch non-interactive calls to raise GPU use above 60 percent.

Code:

```python
def routed(p_simple=0.65, r_simple=0.92, r_hard_leak=0.05,
           c_large=2000*3e-6 + 300*15e-6, c_small=2000*0.3e-6 + 300*0.6e-6,
           s_large_simple=0.93, s_large_hard=0.93, s_small_simple=0.95, s_small_hard=0.55):
    small_simple = p_simple * r_simple
    large_simple = p_simple * (1 - r_simple)
    small_hard = (1 - p_simple) * r_hard_leak
    large_hard = (1 - p_simple) * (1 - r_hard_leak)
    cost = (small_simple + small_hard) * c_small + (large_simple + large_hard) * c_large
    success = (small_simple * s_small_simple + small_hard * s_small_hard
               + large_simple * s_large_simple + large_hard * s_large_hard)
    return cost, success

if __name__ == "__main__":
    calls = 5_000_000
    all_large = 2000 * 3e-6 + 300 * 15e-6
    cost, succ = routed()
    print(f"all large ${all_large*calls:,.0f}/day 93.0%  routed ${cost*calls:,.0f}/day {succ:.1%}")
    assert round(all_large * calls) == 52500
    assert 0.55 < 1 - cost / all_large < 0.60
    assert 0.93 < succ < 0.94
    _, worse = routed(r_hard_leak=0.20)
    assert worse < succ
    print("q15 ok")
```

Verify: hand-check one branch; sweep the hard-call leak rate to show where routing stops paying; confirm the small model's 95 percent on simple calls with a paired eval on held-out traffic.

Pitfalls: quoting token prices for self-hosting without GPU utilization; ignoring misrouted hard calls; no fallback when the small model fails.

Follow-ups: what GPU count the small model needs at peak; how to roll out the router behind a flag.

Why this is likely: the job asks for optimizing inference for latency, throughput and cost and working with infrastructure on GPU use, and Capital One has described building on customized open-weight models; Power Day design asks for scale and cost thinking (medium confidence).

</details>

### Case study and behavioral

<a id="q16"></a>

#### Q16. (No AI, as at Capital One) Virtual card case: check these transactions against the card rules, fix the buggy validator, then extend it to tell Visa from Mastercard.

Round: Power Day: case study. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: Business rules in code.

Given rules and code:

```python
# Rules for a virtual card number (VCN):
#  R1 a transaction is valid only if the card is active and not expired on the transaction date
#  R2 amount must be at most the card's single-use limit
#  R3 merchant must match the merchant the VCN is locked to, when it is locked
#  R4 a single-use card accepts exactly one approved transaction
def is_valid(card, txn):
    if card["status"] == "active" or txn["date"] < card["expires"]:
        if txn["amount"] < card["limit"]:
            if card["merchant"] is None or card["merchant"] == txn["merchant"]:
                return True
    return False
# Part 2: network by number: Visa 13 or 16 digits starting with 4; Mastercard 16 digits with first two digits 51 to 55 or first four digits 2221 to 2720
```

<details>
<summary>Show answer</summary>

Task: Talk through benefits of virtual cards briefly, then find the bugs, fix them, and add the network rule.

What they grade: reading rules carefully, AND versus OR logic, boundary conditions, and a clean extension.

Approach: Start with the business side in two minutes: virtual numbers limit fraud exposure (a leaked number is single-use or merchant-locked), and the cost is more cards to manage and some failed legitimate charges when limits are tight.

Then compare code to rules:

1. `or` should be `and` in R1: an expired active card passes today, and so does an inactive card if the date is early.
2. R2 says "at most", so `<` should be `<=`; a charge equal to the limit is wrongly declined.
3. R4 is missing: a single-use card should reject once it has an approved transaction.
4. Expiry boundary: decide whether the expiry date itself is valid; ask the interviewer, then encode it (I assume the card works through the expiry date).

Part 2: write one function that strips separators, checks length, then prefix rules in order; return "unknown" when no rule matches.

Alternatives: one big boolean expression is compact but hard to explain; returning the failing rule name helps the case discussion and support teams, so I return a reason.

Code:

```python
def check(card, txn):
    if card["status"] != "active" or txn["date"] > card["expires"]:
        return False, "R1"
    if txn["amount"] > card["limit"]:
        return False, "R2"
    if card["merchant"] is not None and card["merchant"] != txn["merchant"]:
        return False, "R3"
    if card.get("single_use") and card.get("approved", 0) >= 1:
        return False, "R4"
    card["approved"] = card.get("approved", 0) + 1
    return True, "ok"

def network(number):
    d = "".join(ch for ch in number if ch.isdigit())
    if len(d) in (13, 16) and d[0] == "4":
        return "visa"
    if len(d) == 16 and (51 <= int(d[:2]) <= 55 or 2221 <= int(d[:4]) <= 2720):
        return "mastercard"
    return "unknown"

if __name__ == "__main__":
    card = {"status": "active", "expires": "2027-01-31", "limit": 100, "merchant": "M1", "single_use": True}
    assert check(dict(card), {"date": "2027-01-31", "amount": 100, "merchant": "M1"}) == (True, "ok")
    assert check(dict(card), {"date": "2027-02-01", "amount": 5, "merchant": "M1"}) == (False, "R1")
    assert check(dict(card, status="frozen"), {"date": "2026-01-01", "amount": 5, "merchant": "M1"}) == (False, "R1")
    assert check(dict(card), {"date": "2026-01-01", "amount": 101, "merchant": "M1"}) == (False, "R2")
    assert check(dict(card), {"date": "2026-01-01", "amount": 5, "merchant": "M2"}) == (False, "R3")
    c = dict(card); check(c, {"date": "2026-01-01", "amount": 5, "merchant": "M1"})
    assert check(c, {"date": "2026-01-02", "amount": 5, "merchant": "M1"}) == (False, "R4")
    assert network("4111 1111 1111 1111") == "visa" and network("4" + "0" * 12) == "visa"
    assert network("5599-0000-0000-0000") == "mastercard" and network("2720" + "0" * 12) == "mastercard"
    assert network("5600000000000000") == "unknown" and network("2721" + "0" * 12) == "unknown"
    assert network("4" + "0" * 17) == "unknown"
    print("q16 ok")
```

Verify: each rule's boundary (amount equal to limit, transaction on the expiry date), a frozen card with an early date, the second use of a single-use card, and network edges such as 5599 versus 5600, 2720 versus 2721, and an 18-digit number starting with 4. The interview's rules may use different ranges; read them off the screen.

Pitfalls: fixing the first bug and moving on; reading rules from memory instead of re-reading the screen; not asking about the expiry boundary.

Follow-ups: the rules change during the interview (new limit types); how you would test rule changes before release.

Why this is likely: Capital One's AI and ML page says the case is built on public Capital One products and is the same across AI and ML roles, and 2026 reports, including a senior lead AI engineer, describe the virtual card number case with rule checks and bug fixes, and two experienced reports from November and December 2026 (an ML engineer and a level 4 engineer) add a Visa or Mastercard extension by length and prefix (high confidence for the case, medium for the extension).

</details>

<a id="q17"></a>

#### Q17. Tell me how you use AI coding tools at work, a time one was wrong, and how you caught it.

Round: Power Day: behavioral. AI policy: Not allowed. Type: Behavioral. Difficulty: Easy. Topic: AI use and judgment.

<details>
<summary>Show answer</summary>

Task: A STAR answer of about 3 minutes, ready for a second layer of follow-up questions.

What they grade: specific habits, ownership of the result, a concrete catch, and the "second layer": what else you considered and what you would change.

Approach: Situation and task: name a real piece of work, for example adding a retry policy to a service that calls a payments API, with a deadline. Action: say what you delegated and what you kept. A strong version: you wrote the test cases first, asked the assistant for the implementation in one file, and read the diff line by line. The catch: it retried on every error, including a 409 conflict that means the payment already went through, so a retry could charge twice. You caught it because your test list included "non-retryable errors", added a failing test, restricted retries to timeouts and 503s, and added an idempotency key. Result: give a number (zero duplicate charges in the first month, or review time saved).

Then the second layer, before they ask: what you considered (asking the assistant to review its own diff, which missed the issue), and a rule you now follow (assistants draft, tests and humans decide for anything that moves money).

Pitfalls: a story where nothing went wrong; "I always use AI" or "I never use AI" with no reasoning; blaming the tool instead of describing your check.

Verify: before the interview, write the story with numbers and two likely follow-ups ("how would you set team rules for AI use?", "what if the deadline did not allow full review?").

Follow-ups: how you would explain the risk to a non-technical partner; how you would measure whether AI tools help your team.

Why this is likely: one 2026 new grad report lists a question on how you use AI, the agentic round grades how you work with Claude Code, and the official AI and ML page says interviewers look for a second layer of questions in behavioral answers (low to medium confidence).

</details>

## Prep checklist

- [ ] Do two timed 70 minute sets of four CodeSignal-style problems in Python, including a multi-level class like the Q1 ledger, without AI.
- [ ] Solve the in-place three-way partition from memory and explain its invariant aloud in under 5 minutes.
- [ ] Practice debugging a small API from code and failing tests only, as in Q3, listing silent bugs as well as the failing ones.
- [ ] Run one 40 minute drill in an unfamiliar repo with Claude Code: fix a bug, then build a feature, with narrow prompts and every diff read.
- [ ] Write the Q6 guardrail and Q5 agent loop fixes from scratch, with tests for permissions and redaction.
- [ ] Prepare numbers for agent versus workflow and model routing (Q7, Q15) so you can do the arithmetic quickly on a whiteboard.
- [ ] Rehearse 45 minute designs for an enterprise agent platform, a validated multi-agent summary workflow and a policy RAG assistant, each with capacity math.
- [ ] Explain temperature and top-p with a worked example and say where each setting belongs in an agent.
- [ ] Practice the virtual card case: rule checks out loud, AND and OR bugs, boundaries, and a network extension.
- [ ] Prepare four STAR stories (challenging the status quo, a hard problem, learning fast, catching an AI tool's mistake) with numbers and follow-ups.

## Sources

- https://www.capitalonecareers.com/insider-tips-for-ai-and-machine-learning-interviews-tech-101-cdev
- https://www.fastprep.io/experience/capital-one-interviews-2026-62ntdyeqrj
- https://www.glassdoor.com/Interview/Capital-One-AI-Engineer-Interview-Questions-EI_IE3736.0,11_KO12,23.htm
- https://www.interviewquery.com/prep-guides/capital-one-ai-engineer
- https://prachub.com/interview-experiences/capital-one-machine-learning-engineer-interview-experience-four-power-day-rounds-and-agentic-coding
- https://prachub.com/interview-experiences/capital-one-ai-engineer-interview-experience-four-question-oa-left-q3-blank-and-tripped-on-the-digit-swap-problem
- https://interviewlegend.com/guides/companies/capital-one/system-design/sd-overview
- https://www.calibrd.com/interview-prep/capital-one-interview
- https://venturebeat.com/orchestration/why-capital-one-built-its-multi-agent-ai-platform-around-open-weight-models
- https://twimlai.com/go/765
- https://github.com/liquidslr/leetcode-company-wise-problems/tree/main/Capital%20One
