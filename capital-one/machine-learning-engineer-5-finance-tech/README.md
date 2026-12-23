# Capital One: Machine Learning Engineer 5 (Finance Tech)

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

Capital One's AI and ML recruiters describe the process on the company careers site: a recruiter screen, a 70 minute coding assessment, a resume review and a 30 minute hiring manager interview, then Power Day, four one-hour interviews that carry equal weight (technical coding plus ML depth, system design, behavioral and a case study). Recent machine learning engineer reports mostly match it, with two changes: one Nov 2026 report says ML engineers no longer get a phone screen, and one Power Day swapped the coding hour for an AI coding round with Claude Code. No report names Finance Tech, so ask your recruiter which team and which Power Day format you will get. All rounds are on video.

1. Recruiter screen, sometimes a hiring manager call (about 30 minutes each). Career history and the scope of your ML work; the manager call digs into your current project. AI: not relevant.
2. CodeSignal coding assessment (70 minutes, four data structures and algorithms questions, pass or fail, proctored). Reported ML engineer sets mix short easy tasks with long, wordy simulation, string, matrix and geometry problems. AI: not allowed.
3. Power Day: ML technical (60 minutes). Either 30 minutes of live coding then 30 minutes of ML depth, or a full hour of ML questions. Reported topics: bias and variance, parameters and hyperparameters, batch and real-time inference, very large training sets, feature engineering, the model lifecycle, deployment, monitoring and a fraud API that misses its latency budget. AI: not allowed.
4. Power Day: ML system design (60 minutes). An end-to-end ML or LLM system chosen by the hiring team; not in every ML engineer loop. AI: not allowed.
5. Power Day: behavioral (45 to 60 minutes). STAR stories with a second layer of follow-up questions. AI: not allowed.
6. Power Day: case study (60 minutes). Built on a public Capital One product; ML engineers report the virtual card number case: business pros and cons, rule checks, buggy validation code to fix, then an extension. AI: not allowed.
7. Possible AI coding round (60 minutes). Reported in one recent ML engineer Power Day: fix a bug and build a feature in a full-stack payments app with Claude Code running in a CodeSignal terminal. AI: provided (Claude Code).

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | Process a stream of commands on a bit array (set, clear, flip all, get, count) in O(1)... | Classic algorithm | CodeSignal assessment | Not allowed | Medium |
| [Q2](#q2) | Return every root-to-leaf path in a cost center tree, then only the paths whose amounts... | Classic algorithm | Power Day: ML technical | Not allowed | Medium |
| [Q3](#q3) | This fraud scoring endpoint takes 212 ms against a 50 ms budget. Use the trace to find... | Trace debug | Power Day: ML technical | Not allowed | Medium |
| [Q4](#q4) | With Claude Code, fix the bug where a merchant sees every payer's payments, then add... | Debug | Possible AI coding round | Provided (Claude Code) | Medium |
| [Q5](#q5) | Review this AI-written feature builder for a daily cash forecast before it merges. Find... | Review | Possible AI coding round | Provided (Claude Code) | Medium |
| [Q6](#q6) | Your cash forecast uses a new payroll calendar feature. Show how you would measure what... | Concept plus code | Power Day: ML technical | Not allowed | Medium |
| [Q7](#q7) | A treasury model scores 2% error in training and 11% in validation. Diagnose it with... | Concept plus code | Power Day: ML technical | Not allowed | Medium |
| [Q8](#q8) | Decide batch or real-time inference for three Finance models and size each with numbers | Concept plus code | Power Day: ML technical | Not allowed | Medium |
| [Q9](#q9) | Your training data is 2 TB of transactions. Build per-account features that merge... | Build | Power Day: ML technical | Not allowed | Medium |
| [Q10](#q10) | Design a forecasting platform that produces daily forecasts for thousands of Finance... | Design | Power Day: ML system design | Not allowed | Hard |
| [Q11](#q11) | Design anomaly detection for general ledger journal entries that accountants review... | Design | Power Day: ML system design | Not allowed | Hard |
| [Q12](#q12) | Design an LLM assistant that answers Finance analysts' questions from governed data... | Design | Power Day: ML system design | Not allowed | Hard |
| [Q13](#q13) | Design the evaluation for that Finance assistant, before launch and in production,... | Design | Power Day: ML system design | Not allowed | Hard |
| [Q14](#q14) | Roll out a retrained model with one-box, blue/green and gradual dial-up. Write the... | Concept plus code | Power Day: ML technical | Not allowed | Medium |
| [Q15](#q15) | Forecast error jumped from 4% to 10% in one week. Use this monitoring log to find the... | Trace debug | Power Day: ML technical | Not allowed | Medium |
| [Q16](#q16) | Virtual card case: check transactions against digit-coded rules, fix the buggy... | Debug | Power Day: case study | Not allowed | Medium |
| [Q17](#q17) | Tell me about a time you replaced an established approach with a new one, and how you... | Behavioral | Power Day: behavioral | Not allowed | Easy |

### Coding: assessment and Power Day (no AI, as at Capital One)

<a id="q1"></a>

#### Q1. (Online assessment, no AI) Process a stream of commands on a bit array (set, clear, flip all, get, count) in O(1) time per command, and return the outputs of every get and count.

Round: CodeSignal assessment. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Simulation, lazy state.
Related practice: [Design Memory Allocator](https://leetcode.com/problems/design-memory-allocator/) (Medium), [Simple Bank System](https://leetcode.com/problems/simple-bank-system/) (Medium)

Given spec:

```text
run(bits: list[int], commands: list[str]) -> list[int]
"SET i"    make bit i equal 1
"CLEAR i"  make bit i equal 0
"FLIP"     invert every bit
"GET i"    append the current value of bit i to the output
"COUNT"    append the number of 1 bits to the output
Constraints: n and the number of commands up to 100,000
Example: run([1,0,0], ["FLIP","GET 0","SET 0","COUNT"]) -> [0, 3]
```

<details>
<summary>Show answer</summary>

Task: Return the outputs in order without rewriting the whole array on every FLIP.

What they grade: passing hidden tests at full size, a correct invariant, and finishing fast enough to leave time for the other three questions.

Approach: A naive FLIP loops over n bits, so 100,000 flips on 100,000 bits is 10^10 steps and times out. Keep a global `flipped` flag instead, plus a running `ones` count of the logical values. The stored bit at i is the raw value; the logical value is `raw XOR flipped`. FLIP toggles the flag and sets `ones = n - ones`. SET and CLEAR compute the logical value first and only touch the array and the count when the value actually changes, so repeated SETs do not inflate the count. GET returns the logical value. Every command is O(1), total O(n + q).

An alternative is a segment tree with lazy flips, which is O(log n) per command and is only worth it when the follow-up adds range flips ("FLIP l r"). Mention it, and build it only if the interviewer asks for range flips.

Code:

```python
def run(bits, commands):
    raw = list(bits)
    n, flipped, ones, out = len(raw), 0, sum(bits), []
    for cmd in commands:
        op, *arg = cmd.split()
        if op == "FLIP":
            flipped ^= 1
            ones = n - ones
        elif op in ("SET", "CLEAR"):
            i, want = int(arg[0]), 1 if op == "SET" else 0
            if raw[i] ^ flipped != want:
                raw[i] ^= 1
                ones += 1 if want else -1
        elif op == "GET":
            out.append(raw[int(arg[0])] ^ flipped)
        elif op == "COUNT":
            out.append(ones)
        else:
            raise ValueError(f"unknown command {cmd!r}")
    return out

if __name__ == "__main__":
    assert run([1, 0, 0], ["FLIP", "GET 0", "SET 0", "COUNT"]) == [0, 3]
    assert run([0, 0], ["SET 1", "SET 1", "COUNT", "FLIP", "COUNT", "GET 1"]) == [1, 1, 0]
    assert run([1], ["CLEAR 0", "CLEAR 0", "COUNT", "FLIP", "FLIP", "GET 0"]) == [0, 0]
    big = run([0] * 100_000, ["FLIP"] * 100_000 + ["COUNT"])
    assert big == [0]
    assert run([1, 0], []) == []
    print("q1 ok")
```

Verify: repeated SET or CLEAR on the same bit, SET right after FLIP, an even number of flips, the full-size flip stress test, and an empty command list.

Pitfalls: updating `ones` on a SET that changes nothing; flipping the stored array on FLIP; parsing every command with a regex inside the loop.

Follow-ups: range flips (segment tree), "COUNT l r" queries, and undo of the last k commands.

Why this is likely: Capital One's AI and ML recruiting page describes a 70 minute, four question data structures and algorithms assessment, and an ML engineer review on Glassdoor reports a stateful bit-array command question on it (high confidence for the format, medium for this exact prompt).

</details>

<a id="q2"></a>

#### Q2. (Power Day live coding, no AI) Return every root-to-leaf path in a cost center tree as "A>B>C" strings, then only the paths whose amounts sum to a target.

Round: Power Day: ML technical. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Tree traversal, DFS.
Related practice: [Binary Tree Paths](https://leetcode.com/problems/binary-tree-paths/) (Easy), [Path Sum II](https://leetcode.com/problems/path-sum-ii/) (Medium)

Given spec:

```text
class Node:
    name: str
    amount: int            # spend booked directly on this node
    children: list[Node]
paths(root) -> list[str]                  # "Finance>Treasury>Cash", left to right
paths_with_sum(root, target) -> list[str] # sum of amounts along the path == target
Trees can be 10,000 levels deep (a chain), so recursion depth matters in Python.
Example: Finance(0) -> [Treasury(5) -> [Cash(3)], Tax(8)]
paths -> ["Finance>Treasury>Cash", "Finance>Tax"]; paths_with_sum(target=8) -> both
```

<details>
<summary>Show answer</summary>

Task: Two functions in about 30 minutes, leaving the other half of the hour for ML questions.

What they grade: correct traversal order, handling the deep-chain case, and talking through complexity while coding.

Approach: Depth-first search, carrying the path so far and its running sum. A recursive version is shortest, but Python's default recursion limit is 1,000, so a 10,000-level chain crashes. Use an explicit stack of (node, path, total) tuples and push children in reverse so output stays left to right. Copying the path list at every push is O(depth) per node, which makes a chain O(n^2) in memory traffic. Store a parent pointer per stack entry instead and rebuild the string only at leaves: memory is O(n) and output cost is the sum of leaf path lengths, which is unavoidable.

The second function is the same walk with a filter at the leaves. Amounts can be negative (credits), so you cannot prune when the running sum passes the target. Say that out loud; it is the usual follow-up.

Code:

```python
class Node:
    def __init__(self, name, amount=0, children=None):
        self.name, self.amount, self.children = name, amount, children or []

def _walk(root, keep):
    if root is None:
        return []
    out, stack = [], [(root, None, root.amount)]
    while stack:
        node, parent, total = stack.pop()
        entry = (node.name, parent)
        if not node.children:
            if keep(total):
                names, e = [], entry
                while e:
                    names.append(e[0])
                    e = e[1]
                out.append(">".join(reversed(names)))
            continue
        for child in reversed(node.children):
            stack.append((child, entry, total + child.amount))
    return out

def paths(root):
    return _walk(root, lambda total: True)

def paths_with_sum(root, target):
    return _walk(root, lambda total: total == target)

if __name__ == "__main__":
    t = Node("Finance", 0, [Node("Treasury", 5, [Node("Cash", 3)]), Node("Tax", 8)])
    assert paths(t) == ["Finance>Treasury>Cash", "Finance>Tax"]
    assert paths_with_sum(t, 8) == ["Finance>Treasury>Cash", "Finance>Tax"]
    assert paths_with_sum(Node("A", 5, [Node("B", -5), Node("C", 1)]), 0) == ["A>B"]
    chain = Node("n0")
    cur = chain
    for i in range(1, 10_000):
        nxt = Node(f"n{i}", 1)
        cur.children.append(nxt)
        cur = nxt
    assert paths_with_sum(chain, 9_999)[0].endswith(">n9999")
    assert paths(None) == [] and paths(Node("solo")) == ["solo"]
    print("q2 ok")
```

Verify: empty tree, a single node, negative amounts, left-to-right order, and the 10,000-level chain.

Pitfalls: recursion depth, pruning on running sum with negative credits, and treating a node with an empty child list differently from a leaf.

Follow-ups: count paths with the target sum that start anywhere (prefix sums in a hash map), and return the most expensive leaf.

Why this is likely: Capital One's AI and ML page describes 30 minutes of live coding in CodeSignal before the ML half, a New York ML engineer review reports "30 min leetcode + ML concepts after", and an ML engineer Power Day report names a root-to-leaf tree paths problem (high confidence for the format, medium for the problem).

</details>

### ML depth: debugging and production (no AI, as at Capital One)

<a id="q3"></a>

#### Q3. This fraud scoring endpoint takes 212 ms against a 50 ms budget. Use the trace to find where the time goes and fix it without changing the model.

Round: Power Day: ML technical. AI policy: Not allowed. Type: Trace debug. Difficulty: Medium. Topic: Real-time inference latency.

```text
POST /score  txn_id=7f3a  total=212 ms  (p50 over 1,000 requests)
  load_model()                 118 ms   joblib.load("fraud_v9.pkl") from disk
  get_features("customer")      31 ms   feature store call 1
  get_features("merchant")      29 ms   feature store call 2
  get_features("device")        27 ms   feature store call 3
  model.predict_proba()          4 ms   gradient boosted trees, 400 trees
  write_audit_log()              3 ms   synchronous insert
handler code:
  def score(txn):
      model = joblib.load(MODEL_PATH)
      feats = {}
      for kind in ("customer", "merchant", "device"):
          feats.update(get_features(kind, txn))
      p = model.predict_proba([to_vector(feats)])[0][1]
      write_audit_log(txn, p)
      return p
```

<details>
<summary>Show answer</summary>

Task: Get p50 under 50 ms and keep p99 in view, using only serving changes.

What they grade: reading the trace before guessing, ordering fixes by gain, and numbers for the result.

Approach: The model load is 118 ms of 212, so fix that first: load once at process start (or on first request behind a lock) and keep it in memory. That alone gives 94 ms. The three feature calls are independent and run one after another (87 ms). Run them concurrently and the wait becomes the slowest call, about 31 ms; better still, ask the feature store for all three entity types in one batched read if it supports it, which also cuts connection overhead. The audit insert does not affect the response, so push it to a queue or background task. New total: about 31 + 4 + 1 = 36 ms at p50.

Then look at p99. Concurrent calls make tail latency the maximum of three tails, so set a per-call timeout (say 40 ms) with a documented fallback: score with default features and flag the decision for review, or route to rules. A cache for slow-changing merchant features (TTL of minutes) removes one call for most traffic. If the model itself became the bottleneck, options are fewer trees, a compiled predictor such as Treelite, or ONNX runtime, each checked against the current model's scores before switching.

Code:

```python
import asyncio, time

DELAYS = {"customer": 0.031, "merchant": 0.029, "device": 0.027}

async def get_features(kind):
    await asyncio.sleep(DELAYS[kind])
    return {kind + "_risk": 0.1}

class Model:
    def predict(self, feats):
        return min(1.0, sum(feats.values()))

MODEL = Model()  # loaded once at startup, not per request
AUDIT_QUEUE = []
DEFAULT_RISK = 0.5

async def fetch(k):
    # per-call timeout; on timeout use a default feature and flag the decision for review
    try:
        return await asyncio.wait_for(get_features(k), 0.040)
    except asyncio.TimeoutError:
        return {k + "_risk": DEFAULT_RISK, "fallback": 1}

async def score():
    parts = await asyncio.gather(*(fetch(k) for k in DELAYS))  # concurrent calls
    feats = {k: v for part in parts for k, v in part.items()}
    fallback = feats.pop("fallback", 0)
    p = MODEL.predict(feats)
    AUDIT_QUEUE.append((p, fallback))  # written by a background worker, off the request path
    return p, fallback

async def main():
    t0 = time.perf_counter()
    p, fallback = await score()
    ms = (time.perf_counter() - t0) * 1000
    assert abs(p - 0.3) < 1e-9 and fallback == 0 and ms < 50, ms
    DELAYS["device"] = 0.2  # one feature call hangs
    t0 = time.perf_counter()
    p, fallback = await score()
    ms = (time.perf_counter() - t0) * 1000
    assert fallback == 1 and abs(p - 0.7) < 1e-9 and ms < 50, ms
    print(f"q3 ok, {ms:.0f} ms with fallback")

if __name__ == "__main__":
    asyncio.run(main())
```

Verify: a load test at expected peak, p50 and p99 before and after, a timeout test where one feature call hangs, and identical scores from old and new code on a replayed day of traffic.

Pitfalls: caching the model without a reload path for new versions; dropping the audit write when the queue is full; a timeout fallback nobody monitors.

Follow-ups: what if the feature store has no batch read; how to warm a new pod; how you would know the fallback rate is too high.

Why this is likely: an ML engineer Power Day report describes a question on a fraud detection model behind an API that misses a 50 ms latency requirement, and another ML engineer says interviewers cared about deployment (medium confidence).

</details>

### AI coding round (Claude Code provided, if your loop has it)

<a id="q4"></a>

#### Q4. (AI coding round, Claude Code provided) With Claude Code, fix the bug where a merchant sees every payer's payments, then add refund requests that payers file and admins approve or deny.

Round: Possible AI coding round. AI policy: Provided (Claude Code). Type: Debug. Difficulty: Medium. Topic: Authorization bug, full-stack feature.

```text
payments-app/
  README.md                      demo logins: payer1, merchant1, admin1
  frontend/src/api.ts
  frontend/src/pages/Payments.tsx
  backend/app/main.py            FastAPI app, session cookie sets request.state.user
  backend/app/routes/payments.py
  backend/app/models.py          Payment(id, payer_id, merchant_id, amount, status)
  backend/tests/test_payments.py
frontend/src/api.ts
  export async function listPayments(user) {
    return fetch(`/api/payments?role=${user.role}`).then(r => r.json());
  }
backend/app/routes/payments.py
  @router.get("/payments")
  def list_payments(role: str, user_id: str | None = None):
      if role == "admin": return db.all()
      if role == "payer": return db.where(payer_id=user_id)
      if role == "merchant" and user_id: return db.where(merchant_id=user_id)
      return db.all()
```

<details>
<summary>Show answer</summary>

Task: Reproduce the bug, fix the cause, add the refund flow with tests, and narrate while Claude works.

What they grade: orienting before prompting, reading every diff, testing, and explaining design choices; reports say the interviewer watches how you work with the AI.

Approach: Skim the README for demo logins, log in as merchant1 and reproduce in the app pane. Read `api.ts` and the route yourself first: the client never sends `user_id`, and the route falls through to `db.all()`. The deeper bug is that the server trusts a role from the query string. The fix takes the user from the session (`request.state.user`), ignores client-supplied identity, and fails closed for unknown roles.

Built-in Claude is slow, so send one detailed prompt per part. Prompt 1: "In backend/app/routes/payments.py, derive the user from request.state.user, filter by role, return 403 for unknown roles, never return all payments to non-admins. Update the frontend call to stop sending role. Add tests for payer, merchant, admin and unknown role." While it runs, explain the plan for refunds. Prompt 2: "Add RefundRequest(payment_id, payer_id, status pending|approved|denied). POST /refunds by the payer who made a posted payment; POST /refunds/{id}/decision by admin only; no duplicate pending refund per payment; tests for each rule."

Check the diff for: identity read from the session, no `return db.all()` fallback, authorization on the decision endpoint, and the state machine. One wrong output to catch: the first attempt only added `user_id` to the frontend fetch, which fixes the screen but leaves the API open to anyone who edits the URL. Reject it and ask for the server-side fix plus a test that calls the API directly with another merchant's id.

Code:

```python
class Forbidden(Exception):
    pass

PAYMENTS = [
    {"id": 1, "payer_id": "p1", "merchant_id": "m1", "status": "posted"},
    {"id": 2, "payer_id": "p2", "merchant_id": "m2", "status": "posted"},
    {"id": 3, "payer_id": "p1", "merchant_id": "m2", "status": "pending"},
]
REFUNDS = []

def list_payments(user):
    if user["role"] == "admin":
        return PAYMENTS
    key = {"payer": "payer_id", "merchant": "merchant_id"}.get(user["role"])
    if key is None:
        raise Forbidden("unknown role")
    return [p for p in PAYMENTS if p[key] == user["id"]]

def request_refund(user, payment_id):
    pay = next((p for p in PAYMENTS if p["id"] == payment_id), None)
    if user["role"] != "payer" or pay is None or pay["payer_id"] != user["id"]:
        raise Forbidden("only the payer of an existing payment")
    if pay["status"] != "posted":
        raise ValueError("only posted payments can be refunded")
    if any(r["payment_id"] == payment_id and r["status"] == "pending" for r in REFUNDS):
        raise ValueError("refund already pending")
    REFUNDS.append({"id": len(REFUNDS) + 1, "payment_id": payment_id, "status": "pending"})
    return REFUNDS[-1]

def decide_refund(user, refund_id, approve):
    if user["role"] != "admin":
        raise Forbidden("admins only")
    r = next(r for r in REFUNDS if r["id"] == refund_id)
    if r["status"] != "pending":
        raise ValueError("already decided")
    r["status"] = "approved" if approve else "denied"
    return r

if __name__ == "__main__":
    m1, p1, admin = {"role": "merchant", "id": "m1"}, {"role": "payer", "id": "p1"}, {"role": "admin", "id": "a"}
    assert [p["id"] for p in list_payments(m1)] == [1]
    assert [p["id"] for p in list_payments(p1)] == [1, 3] and len(list_payments(admin)) == 3
    for bad in ({"role": "guest", "id": "x"},):
        try: list_payments(bad); raise AssertionError
        except Forbidden: pass
    r = request_refund(p1, 1)
    for call in (lambda: request_refund(p1, 1), lambda: request_refund(p1, 3), lambda: request_refund(p1, 2)):
        try: call(); raise AssertionError
        except (ValueError, Forbidden): pass
    try: decide_refund(p1, r["id"], True); raise AssertionError
    except Forbidden: pass
    assert decide_refund(admin, r["id"], True)["status"] == "approved"
    print("q4 ok")
```

Verify: each role sees exactly its rows, a direct API call with someone else's id is refused, payer and admin flows still work, and every refund rule has a test.

Pitfalls: fixing only the frontend; trusting client role or id; letting Claude edit tests until they pass; staying silent while it runs.

Follow-ups: partial refunds, an audit trail of decisions, and what you would change with a day or a week (session hardening, pagination, idempotency keys).

Why this is likely: a recent ML engineer Power Day report describes this exact payments task in CodeSignal with Claude Code in a terminal, and a candidate roundup lists the same task for experienced engineers (medium confidence that your loop includes the round).

</details>

<a id="q5"></a>

#### Q5. (AI coding round, Claude Code provided) Review this AI-written feature builder for a daily cash forecast before it merges. Find the defects, then show the fixed logic with tests.

Round: Possible AI coding round. AI policy: Provided (Claude Code). Type: Review. Difficulty: Medium. Topic: Feature pipelines, leakage, code review.

```text
# AI-generated: build training rows for a 7-day-ahead cash-flow forecast
import pandas as pd

def build_features(df: pd.DataFrame, conn, horizon_days: int = 7) -> pd.DataFrame:
    df = df.sort_values("date")
    df["roll_mean_7"] = df.groupby("account")["net_flow"].rolling(7).mean().values
    df["lag_1"] = df.groupby("account")["net_flow"].lag(1)
    df["target"] = df.groupby("account")["net_flow"].shift(-horizon_days + 1)
    df["is_month_end"] = df["date"].dt.day == 30
    ccy = df["ccy"].iloc[0]
    rates = pd.read_sql(f"SELECT * FROM fx_rates WHERE ccy = '{ccy}'", conn)
    df = df.merge(rates, on=["date", "ccy"], how="left")
    return df.dropna()
```

<details>
<summary>Show answer</summary>

Task: List every defect with its impact, fix the logic, and prove the fix with tests.

What they grade: catching silent bugs that still run as well as crashes; a test for each fix; and clear notes on what you would ask the AI to change.

Approach: Read it line by line, then run it on a tiny two-account frame where you know the answers.

1. `groupby().rolling(7).mean().values` returns rows grouped by account, but `df` is sorted by date, so `.values` pastes account A's means onto account B's rows. It runs and silently corrupts the feature. Use `groupby("account")["net_flow"].transform(lambda s: s.shift(1).rolling(7).mean())`, which aligns by index and excludes today.
2. `GroupBy.lag` does not exist in pandas; the AI invented it. Use `.shift(1)`.
3. `shift(-horizon_days + 1)` is an off-by-one: the label is 6 days ahead, not 7. Use `shift(-horizon_days)`.
4. `day == 30` misses 31-day months and February. Use `dt.is_month_end`, or better, the business-day month end from the Finance calendar.
5. The f-string SQL is an injection risk and only loads the first row's currency. Use a parameterized query over all currencies in the frame.
6. `dropna()` after a left merge silently drops every day with a missing rate. Count those rows and fail loudly over a threshold.

My follow-up prompt: "Rewrite with transform plus shift for lags and rolling means, shift(-horizon) for the label, is_month_end, a parameterized query for all currencies, and a test frame with two interleaved accounts." Then I read the new diff for the same six points.

Code:

```python
import calendar
from collections import defaultdict
from datetime import date, timedelta

def build_rows(rows, horizon=7, window=7):
    by_acct = defaultdict(list)
    for r in sorted(rows, key=lambda r: (r["account"], r["date"])):
        by_acct[r["account"]].append(r)
    out = []
    for acct, rs in by_acct.items():
        flows = [r["net_flow"] for r in rs]
        for i, r in enumerate(rs):
            if i < window or i + horizon >= len(rs):
                continue
            d = r["date"]
            out.append({
                "account": acct, "date": d,
                "lag_1": flows[i - 1],
                "roll_mean_7": sum(flows[i - window:i]) / window,
                "is_month_end": d.day == calendar.monthrange(d.year, d.month)[1],
                "target": flows[i + horizon],
            })
    return out

def fx_query(ccys):
    marks = ", ".join("?" for _ in ccys)
    return f"SELECT date, ccy, rate FROM fx_rates WHERE ccy IN ({marks})", list(ccys)

if __name__ == "__main__":
    start = date(2024, 1, 1)
    rows = []
    for k in range(70):
        rows.append({"account": "A", "date": start + timedelta(k), "net_flow": k})
        rows.append({"account": "B", "date": start + timedelta(k), "net_flow": 1000 + k})
    out = build_rows(rows)
    a = next(r for r in out if r["account"] == "A" and r["date"] == start + timedelta(10))
    assert a["lag_1"] == 9 and a["roll_mean_7"] == sum(range(3, 10)) / 7 and a["target"] == 17
    b = next(r for r in out if r["account"] == "B" and r["date"] == start + timedelta(10))
    assert b["roll_mean_7"] > 1000
    flag = {r["date"]: r["is_month_end"] for r in out if r["account"] == "A"}
    assert flag[date(2024, 1, 31)] and flag[date(2024, 2, 29)] and not flag[date(2024, 2, 28)]
    sql, params = fx_query(["USD", "EUR"])
    assert "?" in sql and "USD" not in sql and params == ["USD", "EUR"]
    print("q5 ok")
```

Verify: two interleaved accounts, a label exactly 7 days ahead, January 31 and February 29 flagged as month end, and no raw values inside the SQL string.

Pitfalls: approving because it runs; a rolling mean that includes the current day's value when the forecast is made before the day closes; trusting the AI's own unit tests.

Follow-ups: how you would catch misaligned features automatically (a test that recomputes one account by hand), and point-in-time joins for late-arriving data.

Why this is likely: candidate reports say Capital One's AI coding round looks at how candidates work with Claude Code and check its output, and the role asks for data pipelines that feed ML models; this exact prompt is an estimate (medium confidence for the skill, low for the prompt).

</details>

### ML depth: modeling choices (no AI, as at Capital One)

<a id="q6"></a>

#### Q6. Your cash forecast uses a new payroll calendar feature. Show how you would measure what that one feature adds, offline and in production.

Round: Power Day: ML technical. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Feature importance, ablation.

<details>
<summary>Show answer</summary>

Task: Quantify one feature's contribution and say which number you would trust for a ship decision.

What they grade: knowing that importance scores and value to the business are different, picking a method that fits the question, and handling correlated features.

Approach: I would use three methods, from cheapest to most trustworthy.

1. Permutation importance on a held-out period: shuffle the feature's values, rescore, and measure the error increase. It is model-agnostic and cheap, but with correlated features (payroll calendar and day-of-month) shuffling one leaves the other to carry the signal, so it understates both.
2. Drop-column ablation: retrain without the feature on the same folds and compare backtest error across several time-based folds, reporting the mean and spread. This answers "does the model need it" and handles correlation, at the cost of one retrain per fold.
3. Production test: shadow or A/B the model with and without it and compare forecast error on the decision that matters, for example the size of the daily cash buffer. Offline error gains often shrink in production.

SHAP values explain individual forecasts and help reviewers, but they measure attribution. For the keep-or-drop decision I would rely on the ablation and the production test. For a regulated Finance model, the ablation result also goes into the model documentation.

Code:

```python
import random

def fit2(x1, x2, y):
    a = sum(v * v for v in x1); b = sum(u * v for u, v in zip(x1, x2)); c = sum(v * v for v in x2)
    d = sum(u * v for u, v in zip(x1, y)); e = sum(u * v for u, v in zip(x2, y))
    det = a * c - b * b
    return ((c * d - b * e) / det, (a * e - b * d) / det)

def mse(w, x1, x2, y):
    return sum((w[0] * u + w[1] * v - t) ** 2 for u, v, t in zip(x1, x2, y)) / len(y)

random.seed(7)
n = 2000
payroll = [random.choice([0.0, 1.0]) for _ in range(n)]
weekday = [random.gauss(0, 1) for _ in range(n)]
y = [3.0 * p + 0.5 * w + random.gauss(0, 0.5) for p, w in zip(payroll, weekday)]
tr, te = slice(0, 1500), slice(1500, n)
w = fit2(payroll[tr], weekday[tr], y[tr])
base = mse(w, payroll[te], weekday[te], y[te])
shuffled = payroll[te]; random.shuffle(shuffled)
perm_gain = mse(w, shuffled, weekday[te], y[te]) - base
wd = sum(u * t for u, t in zip(weekday[tr], y[tr])) / sum(u * u for u in weekday[tr])  # refit without payroll
drop_gain = sum((wd * u - t) ** 2 for u, t in zip(weekday[te], y[te])) / (n - 1500) - base
assert perm_gain > 1.0 and drop_gain > 1.0 and base < 0.4
print(f"q6 ok base={base:.3f} permutation_gain={perm_gain:.2f} drop_gain={drop_gain:.2f}")
```

Verify: repeat the permutation several times and report the spread, use time-ordered folds only, and compare against a correlated twin feature.

Pitfalls: random K-fold on time series, reading permutation scores as causal, and judging on in-sample error.

Follow-ups: two features that only help together; a feature that improves error but adds a fragile upstream dependency.

Why this is likely: a recent ML engineer Power Day report lists "What if you want to analyze the impact of a single feature?" and feature engineering among its ML questions (medium confidence).

</details>

<a id="q7"></a>

#### Q7. A treasury model scores 2% error in training and 11% in validation. Diagnose it with learning curves and choose between more data, regularization and a simpler model.

Round: Power Day: ML technical. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Bias and variance, model selection.

<details>
<summary>Show answer</summary>

Task: Name the problem from the numbers, show how you would confirm it, and pick a fix with a reason.

What they grade: reading the gap correctly, a concrete check that confirms the diagnosis, and a choice tied to cost.

Approach: A low training error with a much higher validation error is high variance: the model fits noise in the training period. Before trusting that, rule out two other causes of the gap. First, leakage or a split mismatch: if validation is a later period and the business changed, the gap can be drift, not variance. Second, a bug in the validation pipeline, such as features computed differently.

Then plot learning curves: train and validation error as the training set grows, using time-ordered folds. If validation error keeps falling as data grows, more history helps. If it flattens far above training error, the model is too flexible for the signal, so regularize (stronger L2, shallower trees, fewer features, earlier stopping) or simplify. If both curves are high and close, the problem is bias, and you need better features or a more flexible model instead.

The choice also depends on cost: more history may not exist for a new product, while regularization is a hyperparameter change you can backtest in an hour. I would tune regularization with time-series cross-validation and pick the simplest model within one standard error of the best score.

Code:

The code below shows the companion check, a validation curve: error against model complexity (polynomial degree) on a fixed training set. A learning curve instead varies the training-set size at a fixed complexity.

```python
import math, random

def solve(A, b):
    n = len(A)
    M = [row[:] + [b[i]] for i, row in enumerate(A)]
    for c in range(n):
        p = max(range(c, n), key=lambda r: abs(M[r][c]))
        M[c], M[p] = M[p], M[c]
        for r in range(n):
            if r != c:
                f = M[r][c] / M[c][c]
                M[r] = [x - f * y for x, y in zip(M[r], M[c])]
    return [M[i][n] / M[i][i] for i in range(n)]

def fit_poly(xs, ys, deg, lam=1e-9):
    X = [[x ** k for k in range(deg + 1)] for x in xs]
    A = [[sum(r[i] * r[j] for r in X) + (lam if i == j else 0) for j in range(deg + 1)] for i in range(deg + 1)]
    b = [sum(r[i] * y for r, y in zip(X, ys)) for i in range(deg + 1)]
    return solve(A, b)

def err(w, xs, ys):
    return sum((sum(c * x ** k for k, c in enumerate(w)) - y) ** 2 for x, y in zip(xs, ys)) / len(xs)

random.seed(1)
f = lambda x: math.sin(3 * x)
xtr = [-1 + 2 * i / 13 for i in range(14)]
ytr = [f(x) + random.gauss(0, 0.2) for x in xtr]
xva = [-0.98 + 1.96 * i / 199 for i in range(200)]
yva = [f(x) + random.gauss(0, 0.2) for x in xva]
res = {d: (err(fit_poly(xtr, ytr, d), xtr, ytr), err(fit_poly(xtr, ytr, d), xva, yva)) for d in (1, 4, 12)}
assert res[1][0] > res[4][0] > res[12][0]
assert res[1][1] > res[4][1] and res[12][1] > res[4][1]
print("q7 ok", {d: (round(a, 3), round(b, 3)) for d, (a, b) in res.items()})
```

Verify: in this validation curve, the degree 1 fit is high on both (bias), degree 12 is lowest on training and worse than degree 4 on validation (variance), and the chosen setting wins on several time folds.

Pitfalls: shuffling time series before splitting, tuning on the test period, and calling every gap overfitting without checking for drift.

Follow-ups: how this changes for gradient boosted trees (depth, learning rate, rounds) and how you would explain the choice to a model risk reviewer.

Why this is likely: two ML engineer Power Day reports list the bias and variance trade-off among the ML questions, and Capital One says the ML half goes deep on skills tied to the team (medium confidence).

</details>

<a id="q8"></a>

#### Q8. Decide batch or real-time inference for three Finance models and size each with numbers: a daily cash position forecast, a check on outgoing payments before release, and a month-end accrual estimate.

Round: Power Day: ML technical. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Batch and real-time inference.

<details>
<summary>Show answer</summary>

Task: Pick a serving mode per model from how fresh the answer must be, then estimate the compute.

What they grade: tying the choice to the decision's timing, numbers for each option, and the failure mode of each.

Approach: The deciding question is when the prediction is used and how fresh its inputs must be.

The cash position forecast feeds a morning funding decision. Inputs settle overnight, so a nightly batch job is right: score every account after the close, write results to a table, and alert if the job misses its deadline. Real-time would add cost and a serving system for no gain.

The payment release check runs while a payment waits, so it is real-time. Assume 2 million payments a day: about 23 per second on average and, with a 10x peak, about 230 per second. At 5 ms of CPU per score, the peak needs about 1.2 cores; with two availability zones and headroom, four small pods. Most of the latency and cost sits in the feature lookups (Q3).

The accrual estimate runs once at month end on a few hundred thousand lines, so batch, with a manual rerun path because accountants will ask for reruns after late entries.

A middle option is near-real-time micro-batches every few minutes from a stream, useful when freshness matters but no one is waiting on a response, such as intraday liquidity dashboards.

Code:

```python
def realtime_pods(per_day, peak_factor, cpu_ms, cores_per_pod=1, zones=2, headroom=0.6):
    peak_qps = per_day / 86_400 * peak_factor
    cores = peak_qps * cpu_ms / 1000
    per_zone = max(1, -(-cores // (cores_per_pod * headroom)))
    return round(peak_qps), round(cores, 2), int(per_zone * zones)

def batch_minutes(rows, rows_per_sec_per_core, cores):
    return rows / (rows_per_sec_per_core * cores) / 60

qps, cores, pods = realtime_pods(2_000_000, 10, 5)
assert (qps, cores, pods) == (231, 1.16, 4)
assert round(batch_minutes(5_000_000, 20_000, 16), 2) == 0.26
print("q8 ok", qps, cores, pods)
```

Verify: the batch job's deadline against the funding decision time, and a load test of the real-time path at peak with its fallback.

Pitfalls: building real-time serving for a once-a-day decision; batch scores used after inputs have changed; training features computed one way and serving features another.

Follow-ups: what happens to the payment check when the model is down (rules fallback, queue), and how you keep batch and online features consistent.

Why this is likely: an ML engineer Power Day report lists batch versus real-time inference among its ML technical questions, and the role asks for production ML in the cloud (medium confidence).

</details>

<a id="q9"></a>

#### Q9. Your training data is 2 TB of transactions. Build per-account features (count, mean, variance, min, max) that are computed per partition and merged exactly, then choose Spark, Ray or Dask for the job.

Round: Power Day: ML technical. AI policy: Not allowed. Type: Build. Difficulty: Medium. Topic: Distributed data preparation.

<details>
<summary>Show answer</summary>

Task: Write mergeable aggregates so any partitioning gives the same answer, and justify the engine.

What they grade: an exact merge of partition results, numerical stability, and an engine choice with numbers.

Approach: Each partition keeps, per account, a small state: count, mean, M2 (sum of squared deviations), min and max. Two states merge with Chan's parallel formula: the new mean is the count-weighted mean, and M2 adds a correction term delta squared times n1 times n2 over n. This is exact and avoids the precision loss of summing squares of large amounts. Averaging per-partition means is wrong whenever partitions have different counts.

For the engine: 2 TB of tabular data with group-bys and joins to reference tables is what Spark does best; with 200 executors at about 10 GB each, a shuffle by account finishes in minutes, and the output is a feature table for training. Ray fits better when each task runs Python model code, such as training thousands of per-series forecasting models or hyperparameter search, because it schedules many small Python tasks and actors cheaply. Dask suits pandas-style work up to a few hundred GB on one team's cluster. Here I would use Spark for the aggregation and Ray for the training stage after it.

Code:

```python
import random, statistics

def new_state(x):
    return [1, x, 0.0, x, x]

def add(s, x):
    n, mean, m2, lo, hi = s
    n += 1
    d = x - mean
    mean += d / n
    m2 += d * (x - mean)
    return [n, mean, m2, min(lo, x), max(hi, x)]

def merge(a, b):
    n = a[0] + b[0]
    d = b[1] - a[1]
    mean = a[1] + d * b[0] / n
    m2 = a[2] + b[2] + d * d * a[0] * b[0] / n
    return [n, mean, m2, min(a[3], b[3]), max(a[4], b[4])]

def aggregate(partition):
    out = {}
    for acct, amt in partition:
        out[acct] = add(out[acct], amt) if acct in out else new_state(amt)
    return out

def combine(parts):
    total = {}
    for p in parts:
        for acct, s in p.items():
            total[acct] = merge(total[acct], s) if acct in total else s
    return total

random.seed(3)
rows = [(f"acct{random.randrange(5)}", 1e9 + random.gauss(0, 100)) for _ in range(5000)]
parts = [aggregate(rows[i::7]) for i in range(7)]
merged = combine(parts)
for acct in merged:
    xs = [a for k, a in rows if k == acct]
    n, mean, m2, lo, hi = merged[acct]
    assert n == len(xs) and abs(mean - statistics.fmean(xs)) < 1e-4
    assert abs(m2 / (n - 1) - statistics.variance(xs)) / statistics.variance(xs) < 1e-6
    assert lo == min(xs) and hi == max(xs)
print("q9 ok")
```

Verify: the merged result matches a single pass for any partition count, on amounts around one billion where naive sum-of-squares loses precision, and with a partition that has one row.

Pitfalls: averaging averages, skewed keys (one huge corporate account) that overload a single task, and features computed with data after the training cutoff.

Follow-ups: handling the skewed key (salting), percentiles (sketches such as t-digest), and incremental daily updates.

Why this is likely: the role requires large-scale distributed systems for ML data (Spark, Ray, Dask), and an ML engineer Power Day report asks how you handle a very large training set (medium confidence).

</details>

### ML system design for Finance (no AI, as at Capital One)

<a id="q10"></a>

#### Q10. Design a forecasting platform that produces daily forecasts for thousands of Finance series (cash, revenue, expense lines), with backtesting, retraining and a way for analysts to trust the numbers.

Round: Power Day: ML system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Forecasting at scale.

<details>
<summary>Show answer</summary>

Task: Cover data, models, training, backtesting, serving, monitoring and governance, with sizes.

What they grade: clear requirements, a model strategy with alternatives, capacity numbers and how Finance users get explanations and overrides.

Approach: Start with requirements: which decisions use the forecasts (funding, planning), horizon (1 to 90 days), refresh (daily by 7 am), accuracy metric (weighted MAPE or scaled error by line), and hierarchy (accounts roll up to entities and to the total, and totals must add up).

Data: settled daily series from the Finance data products, a calendar table (payroll, holidays, quarter ends), and known future events. Store features in a point-in-time table so backtests never see later corrections.

Models: a seasonal naive and an exponential smoothing baseline per series, plus one global gradient boosted model across all series with lag, calendar and hierarchy features. Reconcile the hierarchy after forecasting (bottom-up or a least-squares reconciliation).

Numbers: Assume 5,000 series with 3 years of daily history, about 5.5 million rows; the global model trains in minutes on one node. Per-series statistical fits at about half a second each take about 42 minutes on one core and under 2 minutes as Ray tasks on 32 cores. A rolling-origin backtest with 12 folds multiplies that by 12, still well inside a nightly window.

Alternatives: per-series statistical models only (simple, explainable, weak on short histories); deep global models such as temporal fusion transformers (strong on many related series, costly to explain and govern). The global boosted model plus baselines wins on accuracy per unit of effort, and the baseline stays as a fallback.

Risks: silent upstream changes (Q15), regime shifts at quarter end, and analysts overriding without a record. Store every override with a reason and track whether overrides beat the model. Model documentation, champion and challenger comparisons, and approvals follow the bank's model risk process.

Why this is likely: Capital One says the system design round is set by the hiring team, an ML engineer review lists an ML design round, and Finance Tech's job page names Forecasting and Resiliency as a pillar; this prompt is an estimate (low confidence for the exact prompt).

</details>

<a id="q11"></a>

#### Q11. Design anomaly detection for general ledger journal entries that accountants review during the month-end close, with a fixed review budget.

Round: Power Day: ML system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Anomaly detection, human review.

<details>
<summary>Show answer</summary>

Task: Flag the entries most worth an accountant's time, explain each flag, and learn from reviews.

What they grade: framing around the review budget, layered methods with alternatives, numbers, and a feedback loop.

Approach: Requirements first: who reviews (close accountants), how many flags they can handle (say 300 a day per entity group), when (during the close window), and what counts as a true anomaly (misposting, wrong period, duplicate, unusual amount, unusual approver). There are few labels at the start, so start with rules and unsupervised scores, then add a supervised model once reviews create labels.

Layers: deterministic checks (duplicates, entries posted after the period, round amounts above a limit, self-approval); per-account statistical baselines (amount z-score against the same account and period last year, day-of-close patterns); and an unsupervised score such as an isolation forest over amount, account, counterparty, user, time and text features from the description. Rank by a combined score and cut at the review budget.

Numbers: Assume 2 million journal lines a day during the close. Rules and baselines run as a Spark job in minutes. If 1 in 10,000 lines is a real problem, that is 200 a day; with 300 review slots, precision near 50% catches most of them, so measure recall at the budget, not AUC.

Alternatives: supervised classification only (needs labels you do not have yet), autoencoders (strong on mixed features, harder to explain to auditors). Rules plus isolation forest wins at launch because each flag can carry a reason ("amount 14 times this account's usual"); move to a supervised ranker after a few closes of labels.

Risks: alert fatigue, feedback bias (only flagged items get labels, so sample some unflagged entries for review), and auditors needing reproducible results. Version data, rules and models so any past flag can be regenerated.

Why this is likely: Finance Tech's job page names Accounting and Reporting and the integrity of the general ledger as a pillar, and Capital One lets the hiring team set the design prompt; the prompt itself is an estimate (low confidence).

</details>

<a id="q12"></a>

#### Q12. Design an LLM assistant that answers Finance analysts' questions from governed data products and policy documents, without inventing numbers or showing data a user may not see.

Round: Power Day: ML system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: LLM systems, retrieval, guardrails.

<details>
<summary>Show answer</summary>

Task: Architecture for questions like "why did operating expense run over plan last quarter in this division", with sizing, access control and guardrails.

What they grade: grounding every number, access control, latency and cost estimates, and alternatives.

Approach: Two kinds of questions need two tools. Numeric questions go to text-to-SQL over a semantic layer of approved metrics (named measures and joins), so the model picks "opex_actual" and "opex_plan" instead of writing joins from scratch. Policy questions go to retrieval over chunked policy documents with citations. A router (a small classifier or the LLM with a tool choice) picks the path; mixed questions call both.

Grounding: every number in the answer must come from a query result in the same session. The response shows the query, the metric definitions used and the document citations. A post-check compares numbers in the text with the result set and blocks mismatches.

Access control: queries run with the user's own entitlements (row and column level security in the warehouse), retrieval filters documents by the user's groups before ranking, and logs omit sensitive values.

Numbers: 2,000 analysts at 15 questions a day is 30,000 a day, about 1 per second averaged over an 8 hour working day and a few per second at peak. At about 6,000 input and 500 output tokens per question, that is roughly 195 million tokens a day, so prompt caching of the schema and metric catalog matters. Latency target: first tokens under 2 seconds, full answer under 10 seconds, with warehouse queries capped.

Alternatives: fine-tuning a model on Finance data (stale numbers, hard to govern) versus retrieval plus SQL tools (fresh, auditable); a single agent with many tools versus a fixed two-path workflow. The fixed workflow wins at launch for predictability and audit.

Risks: wrong joins that return plausible numbers, prompt injection in documents, and over-trust. Evaluate before launch (Q13), keep a human-visible query, and refuse when no approved metric exists.

Why this is likely: Capital One says its AI and ML system design round asks for end-to-end systems built on modern LLM concepts, and a sister Finance Tech AI Enablement posting lists LLM inference, similarity search, guardrails and agentic AI for Finance users (medium confidence for the theme, low for the prompt).

</details>

<a id="q13"></a>

#### Q13. Design the evaluation for that Finance assistant, before launch and in production, including how you score answers that contain numbers.

Round: Power Day: ML system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: LLM evaluation.

<details>
<summary>Show answer</summary>

Task: Define the test sets, metrics, release gates and production signals, and write the numeric scorer.

What they grade: execution-based scoring for SQL, separate checks for grounding and access control, judge calibration, and gates with numbers.

Approach: Build a golden set with Finance analysts: about 300 numeric questions with reference SQL and expected results, 150 policy questions with the passages that answer them, and 50 questions the assistant must refuse (no approved metric, or data outside the user's entitlements). Split by difficulty and division.

Metrics: for numeric questions, execution accuracy, meaning the result set matches the reference within a tolerance, because several different queries can return the right answer. For policy questions, citation correctness and an LLM judge score for faithfulness, calibrated against 100 human-graded answers (aim for agreement above 0.7 Cohen's kappa before trusting it). Separately: numbers in the text match the result set, refusal precision and recall, and latency.

Release gates: execution accuracy at least 90% overall and no division below 80%, zero answers that leak data across entitlements in the red-team set, numeric mismatch below 1%, and p95 latency under 10 seconds.

Production: log query, result and answer; sample 1% for weekly analyst review; track thumbs-down, edits and escalations; rerun the golden set on every model, prompt or schema change.

Alternatives: judge-only scoring (cheap but misses wrong numbers that read well) versus execution checks (exact but need reference SQL). Use execution for numbers and a calibrated judge for prose.

Code:

```python
def results_match(got, want, rel_tol=1e-4):
    if len(got) != len(want):
        return False
    norm = lambda rows: sorted(tuple(round(v, 6) if isinstance(v, float) else v for v in r) for r in rows)
    for g, w in zip(norm(got), norm(want)):
        for a, b in zip(g, w):
            if isinstance(a, float) or isinstance(b, float):
                if abs(a - b) > rel_tol * max(1.0, abs(b)):
                    return False
            elif a != b:
                return False
    return True

assert results_match([("ops", 10.00001)], [("ops", 10.0)])
assert results_match([("b", 2.0), ("a", 1.0)], [("a", 1.0), ("b", 2.0)])
assert not results_match([("ops", 10.5)], [("ops", 10.0)])
assert not results_match([("ops", 1.0)], [("ops", 1.0), ("tax", 2.0)])
print("q13 ok")
```

Risks: a golden set that drifts from real questions; refresh it monthly from production logs.

Why this is likely: Capital One's AI and ML page says system design rounds are built on modern LLM concepts and that content shifts with the team, and the sister Finance Tech posting lists model evaluation and experimentation; this prompt is an estimate (low confidence).

</details>

### Deployment and monitoring (no AI, as at Capital One)

<a id="q14"></a>

#### Q14. Roll out a retrained model with one-box, blue/green and gradual dial-up. Write the automated gate that decides whether each step proceeds or rolls back.

Round: Power Day: ML technical. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Safe deployment.

<details>
<summary>Show answer</summary>

Task: Define the stages, the metrics each stage checks, and code for the go or no-go decision.

What they grade: stages that limit blast radius, a statistical gate that decides each step, and a fast rollback.

Approach: Before any traffic, run the new model in shadow on a replay and confirm its scores track the current model's, apart from expected differences. One-box: deploy to a single instance taking a small share of real traffic, watch errors and latency for crash-type problems. Blue/green: stand up the full new fleet (green) beside the current one (blue) so switching back is only a routing change. Dial-up: move traffic 1%, 5%, 25%, 50%, 100%, holding each step long enough to collect enough decisions to compare.

The gate compares the canary with the baseline on three things: system health (error rate, p99 latency), model health (score distribution shift, share of fallback decisions), and a business metric where available (for a payment check, the rate of payments held). For error rates use a two-proportion z-test so a step does not pass on noise or fail on one bad minute. At a 0.2% base error rate, detecting a doubling at z=2.33 needs about 10,000 canary decisions; with 2,000 you expect only 4 errors, too few to tell signal from noise. Latency gets a hard ceiling. Any failure rolls traffic back to blue automatically and pages the owner.

Alternatives: a big-bang switch (fastest, largest blast radius) or a long A/B test (best for business metrics, slow). Staged dial-up with automatic gates balances speed and risk for a retrain; a new model family deserves an A/B test first.

Code:

```python
import math

def z_two_prop(x1, n1, x2, n2):
    p = (x1 + x2) / (n1 + n2)
    se = math.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    return 0.0 if se == 0 else (x2 / n2 - x1 / n1) / se

def gate(base, canary, p99_limit_ms=50, z_limit=2.33, min_n=10_000):
    if canary["n"] < min_n:
        return "wait"
    if canary["p99_ms"] > p99_limit_ms:
        return "rollback"
    if z_two_prop(base["errors"], base["n"], canary["errors"], canary["n"]) > z_limit:
        return "rollback"
    return "proceed"

base = {"n": 200_000, "errors": 400, "p99_ms": 41}
assert gate(base, {"n": 500, "errors": 1, "p99_ms": 40}) == "wait"
assert gate(base, {"n": 10_000, "errors": 22, "p99_ms": 43}) == "proceed"
assert gate(base, {"n": 10_000, "errors": 45, "p99_ms": 43}) == "rollback"
assert gate(base, {"n": 10_000, "errors": 20, "p99_ms": 61}) == "rollback"
print("q14 ok")
```

Verify: test the rollback path in staging, check the gate on a replay of a known bad release, and recompute the 10,000 minimum if the base error rate changes.

Pitfalls: gates on averages that hide tail latency; comparing canary and baseline over different hours; no owner for the page.

Follow-ups: rolling back a model whose outputs already fed downstream systems; how many decisions you need per step.

Why this is likely: the role's preferred qualifications name pre-production testing, one-box, blue/green and gradual dial-up deployment, monitoring and alarms, and ML engineer reports say interviewers focus on deployment and monitoring (medium confidence).

</details>

<a id="q15"></a>

#### Q15. Forecast error jumped from 4% to 10% in one week. Use this monitoring log to find the cause, fix it and stop it from happening again.

Round: Power Day: ML technical. AI policy: Not allowed. Type: Trace debug. Difficulty: Medium. Topic: Drift, data contracts.

```text
model: cash_forecast_v14            metric: weekly MAPE
week 1: 4.1%   week 2: 4.3%   week 3: 9.8%   week 4: 10.2%
population stability index (PSI), week 3 vs training window
  wire_volume_usd        0.02
  ach_count              0.04
  fx_rate_eur            0.01
  card_settlement_amt    3.71
  days_to_month_end      0.00
feature summary, card_settlement_amt
  training median     18,420.55     week 3 median  1,842,051.00
pipeline events, week 3 Monday
  deploy settlement-feed 2.3.0   note: "amounts now reported in minor units"
  retrain job: skipped (schedule is monthly)
```

<details>
<summary>Show answer</summary>

Task: Read the log, name the root cause, fix production, and add a guard.

What they grade: going from metric to feature to upstream change in order, confirming with a second signal, and a lasting fix.

Approach: Error jumped in week 3 and stayed, which points to a step change rather than slow drift. PSI above 0.25 usually means a major shift; four features are near zero and one is 3.71, so the problem is in card settlement amounts. The median jumped almost exactly 100 times, and that same Monday the settlement feed started reporting amounts "in minor units", meaning cents instead of dollars. The model sees settlements 100 times larger than anything in training.

Fix in order. Stop the harm: divide by 100 in our ingestion (or pin to the old feed version) and rerun the week's forecasts, telling the treasury users which numbers were affected. Keep the current model and retrain only after the inputs are corrected, because a model trained on the bad week would learn the wrong scale. Then fix it properly: agree a data contract with the feed owner that includes units, and add checks that fail the pipeline before scoring.

Prevention: schema and unit checks at ingestion, PSI per feature with an alert threshold, a ratio check of today's median against a rolling median that flags jumps near powers of ten, and subscribing to upstream release notes.

Code:

```python
import math, random

def psi(expected, actual, bins=10):
    s = sorted(expected)
    edges = [s[int(len(s) * k / bins)] for k in range(1, bins)]
    def dist(xs):
        counts = [0] * bins
        for x in xs:
            counts[sum(x > e for e in edges)] += 1
        return [max(c / len(xs), 1e-4) for c in counts]
    e, a = dist(expected), dist(actual)
    return sum((ai - ei) * math.log(ai / ei) for ei, ai in zip(e, a))

def unit_jump(train_median, new_median, tol=0.15):
    ratio = new_median / train_median
    k = round(math.log10(ratio))
    return k if k != 0 and abs(ratio / 10 ** k - 1) < tol else 0

random.seed(5)
train = [random.lognormvariate(9.8, 0.6) for _ in range(5000)]
same = [random.lognormvariate(9.8, 0.6) for _ in range(2000)]
cents = [x * 100 for x in same]
assert psi(train, same) < 0.1 and psi(train, cents) > 1.0
assert unit_jump(18_420.55, 1_842_051.00) == 2 and unit_jump(100.0, 130.0) == 0
print("q15 ok", round(psi(train, cents), 2))
```

Verify: the corrected feature's PSI returns near zero, rerun forecasts match the week 2 error level, and the new check fails on a replay of the bad week.

Pitfalls: retraining on corrupted data, blaming seasonality without checking features, and fixing only in the model while other consumers of the feed stay broken.

Follow-ups: what if two features shifted at once; how to tell a real business shift from a data bug.

Why this is likely: the role requires retraining, maintaining and monitoring models in production, and an ML engineer Power Day report says interviewers asked about the full cycle, deployment and monitoring (medium confidence).

</details>

### Case study (no AI, as at Capital One)

<a id="q16"></a>

#### Q16. (Case study, no AI) Virtual card case: check transactions against digit-coded rules, fix the buggy validation function, then extend it to detect the card network from the number.

Round: Power Day: case study. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: Business rules, boolean logic.

```text
Rules (positions counted from 1, left to right)
Transaction ID, 8 digits:  digit 7 = 1 online, 0 in person;  digit 6 = 1 charge, 0 authorization
Card number, 16 digits:    digit 15 = 1 merchant-bound;  digit 14 = 1 Mastercard, 0 Visa;  digit 13 = 1 multi-use
Visa is valid if:        (merchant-bound AND multi-use) OR (online AND amount < 100 AND charge)
Mastercard is valid if:  (NOT merchant-bound AND amount < 100) OR (merchant-bound AND amount > 100)
Given code:
def is_valid(card, txn, amount):
    online = txn[7] == "1"
    charge = txn[6] == "1"
    bound = card[15] == "1"
    mc = card[14] == "1"
    multi = card[13] == "1"
    if mc:
        return not bound or amount < 100 or bound and amount >= 100
    return bound or multi and online and amount < 100 and charge
```

<details>
<summary>Show answer</summary>

Task: Discuss virtual cards briefly, judge sample transactions, fix every bug, then extend.

What they grade: tying the code back to each written rule, careful AND and OR logic, boundaries, and clean extension; reports say nearly every boolean in the given code is wrong.

Approach: Open with the business side in two minutes: virtual card numbers protect customers because a leaked number can be locked to one merchant or one use, and they help the bank with fewer fraud losses and card reissues; the costs are more numbers to manage and customer confusion at checkout.

Then the bugs. Python indexes from 0, so "digit 7" is `txn[6]`, not `txn[7]`; every position is off by one. The Mastercard line mixes OR where the rule needs AND: "not bound or amount < 100" passes any unbound card and any small amount. The second branch uses `>=` where the rule says strictly more than 100. The Visa line's precedence is wrong: `bound or (multi and ...)` instead of `(bound and multi) or (online and ...)`. There is also no input validation, so a 15-digit card silently reads the wrong digit.

For the extension, real networks are identified by prefix and length: Visa starts with 4 (13 or 16 digits in this case), Mastercard starts with 51 to 55 or 2221 to 2720 (16 digits). Keep each rule in a small function or table so new networks do not touch the validity logic.

Code:

```python
def digit(s, pos):
    return s[pos - 1] == "1"

def is_valid(card, txn, amount):
    if len(card) != 16 or len(txn) != 8 or not (card.isdigit() and txn.isdigit()):
        raise ValueError("bad card or transaction id")
    online, charge = digit(txn, 7), digit(txn, 6)
    bound, mc, multi = digit(card, 15), digit(card, 14), digit(card, 13)
    if mc:
        return (not bound and amount < 100) or (bound and amount > 100)
    return (bound and multi) or (online and amount < 100 and charge)

def network(card):
    if card.startswith("4") and len(card) in (13, 16):
        return "Visa"
    if len(card) == 16 and (51 <= int(card[:2]) <= 55 or 2221 <= int(card[:4]) <= 2720):
        return "Mastercard"
    return "Unknown"

def card(multi, mc, bound):
    return "000000000000" + str(multi) + str(mc) + str(bound) + "0"

if __name__ == "__main__":
    assert is_valid(card(1, 0, 1), "00000000", 500)
    assert is_valid(card(0, 0, 0), "00000110", 99.99)
    assert not is_valid(card(0, 0, 0), "00000100", 50)
    assert not is_valid(card(0, 0, 0), "00000010", 50)
    assert is_valid(card(0, 1, 0), "00000000", 99)
    assert not is_valid(card(0, 1, 0), "00000000", 100)
    assert not is_valid(card(0, 1, 1), "00000000", 100)
    assert is_valid(card(0, 1, 1), "00000000", 100.01)
    assert network("4111111111111111") == "Visa" and network("5500000000000004") == "Mastercard"
    assert network("2720990000000000") == "Mastercard" and network("6011000000000004") == "Unknown"
    for bad_card, bad_txn in (("123", "00000000"), (card(0, 0, 0), "0000001"), ("000000000000x000", "00000000")):
        try:
            is_valid(bad_card, bad_txn, 5)
            raise AssertionError
        except ValueError:
            pass
    print("q16 ok")
```

Verify: one test per clause of each rule, amounts of exactly 100 on both sides, and malformed inputs.

Pitfalls: spending too long judging sample rows by hand, fixing only the failing examples, and missing the index shift.

Follow-ups: positions that can hold values other than 0 and 1, an added rule such as online Visa over $1,000 being invalid, and how you would make rules configurable.

Why this is likely: two ML engineer Power Day reports describe the virtual card number case with digit-coded rules, buggy AND and OR logic to fix and an extension, and Capital One says the case is the same across AI and ML roles (high confidence).

</details>

### Behavioral (no AI, as at Capital One)

<a id="q17"></a>

#### Q17. Tell me about a time you replaced an established approach with a new one, how you convinced people, and how you checked the new approach was actually better.

Round: Power Day: behavioral. AI policy: Not allowed. Type: Behavioral. Difficulty: Easy. Topic: Challenging the status quo.

<details>
<summary>Show answer</summary>

Task: One STAR story with numbers, your own decisions, and the evidence you used.

What they grade: your specific contribution, the why behind each choice, openness to other options, and proof of the outcome; Capital One's recruiters say they want people who ask "a second layer of questions".

Approach: Pick a story where the old way was reasonable, you measured the result, and you checked the new method with evidence before the team switched. A sample outline:

Situation: our team retrained a demand model by hand each quarter. Forecast error crept up between retrains, and each retrain took two engineers about a week.

Task: I owned the model's accuracy and believed scheduled retraining with automated backtests would beat manual quarterly runs.

Action: I ran both approaches side by side for two quarters on historical data first: automated monthly retraining cut average error from 9% to 6% in the backtest. Others worried an automated retrain could ship a bad model, which was a fair point, so I added a gate: the new model had to beat the current one on a holdout and pass distribution checks, or the job kept the old model and alerted us. I showed the backtest and the gate design in our review, asked the person most skeptical to try to break it, and changed the threshold after their feedback.

Result: we switched after one quarter of shadow runs; error held near 6%, and engineer time on retraining dropped from about a week per quarter to an hour of review. The gate blocked one bad retrain in the first six months, caused by an upstream data gap, which convinced the remaining skeptics.

Pitfalls: a story where the old approach was obviously bad; "we" with no clear "I"; no measured result; no mention of what you would do differently.

Follow-ups: what if the data had said the old way was better; who disagreed most and why; what you learned about persuading people; if the new approach used AI tooling, such as an AI-assisted pipeline or generated code, how did you check its output before others relied on it?

Why this is likely: two ML engineer Power Day reports list "a time you solved a problem with a new approach, different from the company's established approach" or "how do you challenge the status quo" among three behavioral questions, and Capital One describes STAR with follow-up questions (high confidence).

</details>

## Prep checklist

- [ ] Do two timed 70 minute sets of four CodeSignal-style problems without AI, including one long simulation like Q1 and one wordy string or matrix task.
- [ ] Practice tree and grid traversal with an explicit stack in 30 minutes, then switch straight to ML questions, as in Q2.
- [ ] Rehearse ML fundamentals as production decisions: bias and variance from learning curves (Q7), one feature's value (Q6), batch versus real-time with numbers (Q8).
- [ ] Walk a latency trace (Q3) and a drift log (Q15) out loud, naming the first number you look at and why.
- [ ] Write mergeable aggregates (Q9) from memory and explain when you would pick Spark, Ray or Dask.
- [ ] Run one 40 minute drill in an unfamiliar repo with Claude Code: reproduce a bug, fix it server side, add a feature with tests, and read every diff (Q4).
- [ ] Review a piece of AI-written pipeline code for silent bugs such as misaligned rows and invented APIs (Q5).
- [ ] Prepare 45 minute designs for a forecasting platform, ledger anomaly detection and a Finance LLM assistant, each with capacity numbers and governance (Q10 to Q13).
- [ ] Explain a staged rollout with an automatic gate and rollback (Q14).
- [ ] Practice the virtual card case end to end: business discussion, rule checks, AND and OR bugs, boundaries and an extension (Q16).
- [ ] Prepare four STAR stories with numbers: challenging the status quo, delivering on time despite a surprise, a task others thought too hard, and learning something new fast.

## Sources

- https://www.capitalonecareers.com/insider-tips-for-ai-and-machine-learning-interviews-tech-101-cdev
- https://prachub.com/interview-experiences/capital-one-machine-learning-engineer-interview-experience-four-power-day-rounds-and-agentic-coding
- https://prachub.com/interview-experiences/capital-one-machine-learning-engineer-interview-experience-four-rounds-including-a-virtual-credit-card-case-study
- https://prachub.com/interview-experiences/capital-one-machine-learning-engineer-interview-experience-70-minute-oa-with-four-long-questions
- https://prachub.com/interview-experiences/capital-one-machine-learning-engineer-interview-experience-manager-round-ran-long-after-a-slow-oa
- https://www.fastprep.io/experience/capital-one-tip-agentic-coding-round-2026-16-experiences-3wxmoy0xvf
- https://www.fastprep.io/experience/capital-one-interviews-2026-62ntdyeqrj
- https://www.glassdoor.com/Interview/Capital-One-Machine-Learning-Engineer-Interview-Questions-EI_IE3736.0,11_KO12,37.htm
- https://www.capitalonecareers.com/job/cambridge/lead-machine-learning-engineer-finance-tech-ai-enablement/1732/97792461376
- https://trueinterview.io/study/capitalone-machine-learning-engineer-interview-process
- https://github.com/liquidslr/leetcode-company-wise-problems/tree/main/Capital%20One
