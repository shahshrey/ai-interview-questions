# Netflix: Machine Learning/AI Engineer Intern (Master's or PhD)

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

Netflix's internships page describes a take-home assessment followed by about two to three interview rounds that test technical, role-specific and behavioral skills, with team matching along the way. Each team sets its own rounds, and you choose one of five research communities when you apply (Personalization; Language, Speech, LLMs and Agents; Computer Vision and Media Understanding; Graphics and Media Generation; Causal and Decision Science). Every reported intern round is virtual.

1. Take-home CodeSignal assessment (90 minutes, 6 questions). 2026 ML intern reports describe 4 multiple choice questions worked by hand (Bayes' theorem, forward-pass arithmetic, KNN, Transformer basics) and 2 coding questions (a sparse matrix product, and a data-format conversion with missing-value imputation). AI: not allowed.
2. Possible AI-assisted CodeSignal assessment. In the 2026 cycle, SWE intern and new grad loops added a second assessment that provides an AI assistant and records how you use it. No ML intern report confirms it yet. AI: provided (CodeSignal assistant).
3. Technical screen (about 60 minutes). 20 minutes on a past project, then 40 minutes of ML coding. A research intern screen instead went deep on self-attention, LoRA and optimizers. AI: none reported.
4. Research or project presentation panel (45 to 60 minutes, no coding). You present one of your own projects or papers and defend your choices. AI: not relevant.
5. Hiring manager and potential mentor conversations (15 to 30 minutes each). Fit with the team's problems, your research interests and the culture memo; team matching happens here. ML design questions may come up in this round or in the screen. AI: not relevant.
6. Possible design round. SWE interns had a separate system design round. For ML interns, expect ML design questions inside rounds 3 and 5. AI: not relevant.

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | Multiply two sparse matrices given as (row, col, value) triples, without building the... | Classic algorithm | Take-home assessment | Not allowed | Medium |
| [Q2](#q2) | Flatten nested viewing-session records into a table and impute missing values by the... | Build | Take-home assessment | Not allowed | Medium |
| [Q3](#q3) | Work two assessment items by hand and in code: a Bayes update for a spam-like... | Concept plus code | Take-home assessment | Not allowed | Easy |
| [Q4](#q4) | Implement recall@k and NDCG@k for a recommender's ranked lists, matching the given... | Build | Technical screen | None reported (assume off unless the recruiter says otherwise) | Medium |
| [Q5](#q5) | This logistic regression training loop reports 99 percent validation accuracy but fails... | Debug | Technical screen | None reported (assume off unless the recruiter says otherwise) | Medium |
| [Q6](#q6) | Review this AI-written feature pipeline for a watch-time model before it merges. Find... | Review | Possible AI-assisted assessment | Provided (CodeSignal assistant) | Medium |
| [Q7](#q7) | With the assistant, add a "recently watched" exclusion to a three-file candidate... | Build | Possible AI-assisted assessment | Provided (CodeSignal assistant) | Medium |
| [Q8](#q8) | Show with numbers why attention divides by the square root of the key dimension, and... | Concept plus code | Technical screen | None reported (assume off unless the recruiter says otherwise) | Medium |
| [Q9](#q9) | Will a LoRA fine-tune of a 7B model fit on one 24 GB GPU? Do the memory accounting and... | Concept plus code | Technical screen | None reported (assume off unless the recruiter says otherwise) | Medium |
| [Q10](#q10) | This training log shows the loss turning to NaN at step 1,200. Find the cause from the... | Trace debug | Technical screen | None reported (assume off unless the recruiter says otherwise) | Medium |
| [Q11](#q11) | Optimize this per-member feature computation that has not finished after a full day... | Optimize | Technical screen | None reported (assume off unless the recruiter says otherwise) | Medium |
| [Q12](#q12) | Design the recommendation pipeline for a "because you watched" row: candidates, ranking,... | Design | Technical screen or hiring manager | Unknown | Hard |
| [Q13](#q13) | Design an evaluation for an LLM agent that helps members find a title by describing it... | Design | Technical screen or hiring manager | Unknown | Hard |
| [Q14](#q14) | A new artwork-selection model raised clicks in an A/B test. Size the test, reduce its... | Concept plus code | Technical screen or hiring manager | Unknown | Hard |
| [Q15](#q15) | In your project presentation, a panelist says your 1.8 point gain is noise. Show it... | Concept plus code | Research presentation panel | Unknown | Medium |
| [Q16](#q16) | Tell me about a project where an AI tool wrote part of your ML code. How did you check... | Behavioral | Hiring manager and mentor | Unknown | Easy |

### Assessment coding (no AI, as at Netflix's first assessment)

<a id="q1"></a>

#### Q1. (Online assessment, no AI) Multiply two sparse matrices given as (row, col, value) triples, without building the dense matrices, and return the nonzero result triples in row-major order.

Round: Take-home assessment. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Sparse data, hash maps.
Related practice: [Multiply Strings](https://leetcode.com/problems/multiply-strings/) (Medium), [Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/) (Medium)

Given spec:

```text
sparse_matmul(a, b, m, k, n) -> list[tuple[int, int, float]]
  a: nonzero entries of an m x k matrix as (row, col, value)
  b: nonzero entries of a k x n matrix as (row, col, value)
  return the nonzero entries of a @ b as (row, col, value), sorted by (row, col)
Constraints: m, k, n up to 100,000; each input has at most 200,000 nonzeros
A dense m x k array would not fit in memory
Entries that cancel to exactly 0 must be dropped
Example: a = [(0, 0, 1), (0, 2, 2)], b = [(0, 1, 3), (2, 1, 4)], m=1, k=3, n=2
         -> [(0, 1, 11)]
```

<details>
<summary>Show answer</summary>

Task: Compute the product touching only pairs of nonzeros that actually meet, and return it sorted.

What they grade: avoiding the dense product, the right index join, dropping zeros, and complexity you can state.

Approach: An entry `a[i][t]` only contributes to row i of the result through row t of b. So group b's nonzeros by row once: `b_rows[t] = [(j, value), ...]`. Then for each nonzero `(i, t, x)` in a, add `x * y` to `c[(i, j)]` for every `(j, y)` in `b_rows[t]`. The cost is the number of matching pairs, the sum over a's nonzeros of the size of the b row they hit, plus sorting the output. With 100,000 squared cells, the dense approach is impossible; the join touches only useful work.

Alternatives: convert both to CSR and use `scipy.sparse` (`A @ B`) in real work, which runs the same row-by-row algorithm in C and is what I would ship; it is likely not available in the assessment, and the grader wants the algorithm. Grouping a by column instead of b by row is symmetric. A dense NumPy product is fine only when the matrices are small, roughly under a few thousand on a side.

Floating point: sums that should cancel may land at 1e-17 rather than 0. The spec says exactly 0, so I drop exact zeros and mention a tolerance as a follow-up.

Code:

```python
from collections import defaultdict

def sparse_matmul(a, b, m, k, n):
    b_rows = defaultdict(list)
    for t, j, y in b:
        b_rows[t].append((j, y))
    c = defaultdict(float)
    for i, t, x in a:
        for j, y in b_rows.get(t, ()):
            c[(i, j)] += x * y
    return sorted((i, j, v) for (i, j), v in c.items() if v != 0)

def dense(trip, r, cols):
    d = [[0.0] * cols for _ in range(r)]
    for i, j, v in trip:
        d[i][j] += v
    return d

if __name__ == "__main__":
    import random
    assert sparse_matmul([(0, 0, 1), (0, 2, 2)], [(0, 1, 3), (2, 1, 4)], 1, 3, 2) == [(0, 1, 11)]
    assert sparse_matmul([(0, 0, 1), (0, 1, -1)], [(0, 0, 2), (1, 0, 2)], 1, 2, 1) == []
    assert sparse_matmul([], [(0, 0, 1)], 2, 2, 2) == []
    rng = random.Random(3)
    for _ in range(50):
        m, k, n = rng.randint(1, 6), rng.randint(1, 6), rng.randint(1, 6)
        a = list({(rng.randrange(m), rng.randrange(k)): rng.randint(-3, 3) for _ in range(8)}.items())
        b = list({(rng.randrange(k), rng.randrange(n)): rng.randint(-3, 3) for _ in range(8)}.items())
        a = [(i, j, v) for (i, j), v in a if v]
        b = [(i, j, v) for (i, j), v in b if v]
        da, db = dense(a, m, k), dense(b, k, n)
        want = sorted((i, j, float(sum(da[i][t] * db[t][j] for t in range(k))))
                      for i in range(m) for j in range(n)
                      if sum(da[i][t] * db[t][j] for t in range(k)) != 0)
        assert sparse_matmul(a, b, m, k, n) == want
    print("q1 ok")
```

Verify: the worked example, cancellation to zero, an empty input, and 50 random small cases compared with a dense product.

Pitfalls: iterating over all k columns per row (dense in disguise); forgetting to drop zeros; returning unsorted output.

Follow-ups: a tolerance for float cancellation; a result too large for memory (stream rows of a in order and emit each finished row).

Why this is likely: a Master's ML intern reported a sparse matrix multiplication coding task in the 2026 Netflix CodeSignal take-home, and a prep vendor summarizing 2026 reports lists the same format (medium confidence). The exact LeetCode problem is paid, so the practice links are free stand-ins.

</details>

<a id="q2"></a>

#### Q2. (Online assessment, no AI) Flatten nested viewing-session records into a table and impute missing values by the rules given, so the output feeds a training job.

Round: Take-home assessment. AI policy: Not allowed. Type: Build. Difficulty: Medium. Topic: Data wrangling, imputation.

Given spec and input:

```text
records = [
  {"member": "m1", "sessions": [{"title": "t1", "device": "tv",  "minutes": 42},
                                {"title": "t2", "device": None,  "minutes": None}]},
  {"member": "m2", "sessions": [{"title": "t1", "device": "web", "minutes": None},
                                {"title": "t1", "minutes": 30}]},
  {"member": "m3", "sessions": []},
]
Output: one row per session, columns (member, title, device, minutes), in input order
Rule 1: missing or None device -> "unknown"
Rule 2: missing minutes -> median minutes of the same title over known values
Rule 3: if a title has no known minutes, use the global median of known minutes
Rule 4: members with no sessions produce no rows
Expected: m2's first t1 row gets 36.0 (median of 42 and 30); m1's t2 row gets 36.0 (global median)
```

<details>
<summary>Show answer</summary>

Task: Write `flatten(records)` returning a list of row tuples that obeys the four rules.

What they grade: correct handling of absent keys versus None, computing statistics before filling, and clean two-pass code.

Approach: Two passes. The first pass walks every session and collects known minutes per title and overall. Computing medians first matters, because filling as you go would let imputed values leak into later medians. The second pass emits rows, using `.get` so a missing key and an explicit None are treated the same way. The median helper sorts and averages the middle pair for even counts. An empty list of known values everywhere is an edge case: I return None for minutes and say so in a comment.

Alternatives: in pandas, this is `pd.json_normalize(records, "sessions", ["member"])`, then `fillna` with `groupby("title")["minutes"].transform("median")` followed by the global median. I would use that in real work; it is shorter and faster on millions of rows. Without pandas in the environment, plain Python is clearer to test. Mean imputation is the other common choice, but watch minutes are skewed by binge sessions, so the median is more robust, which is likely why the spec asks for it.

Code:

```python
def median(xs):
    s = sorted(xs)
    n = len(s)
    if n == 0:
        return None
    return float(s[n // 2]) if n % 2 else (s[n // 2 - 1] + s[n // 2]) / 2

def flatten(records):
    by_title, every = {}, []
    for r in records:
        for s in r.get("sessions") or []:
            v = s.get("minutes")
            if v is not None:
                by_title.setdefault(s.get("title"), []).append(v)
                every.append(v)
    title_med = {t: median(v) for t, v in by_title.items()}
    global_med = median(every)
    rows = []
    for r in records:
        for s in r.get("sessions") or []:
            minutes = s.get("minutes")
            if minutes is None:
                minutes = title_med.get(s.get("title"), global_med)
            rows.append((r["member"], s.get("title"), s.get("device") or "unknown", minutes))
    return rows

if __name__ == "__main__":
    records = [
        {"member": "m1", "sessions": [{"title": "t1", "device": "tv", "minutes": 42},
                                      {"title": "t2", "device": None, "minutes": None}]},
        {"member": "m2", "sessions": [{"title": "t1", "device": "web", "minutes": None},
                                      {"title": "t1", "minutes": 30}]},
        {"member": "m3", "sessions": []},
    ]
    assert flatten(records) == [("m1", "t1", "tv", 42), ("m1", "t2", "unknown", 36.0),
                                ("m2", "t1", "web", 36.0), ("m2", "t1", "unknown", 30)]
    assert median([5, 1, 3]) == 3.0 and median([]) is None
    assert flatten([{"member": "x", "sessions": [{"title": "a"}]}]) == [("x", "a", "unknown", None)]
    print("q2 ok")
```

Verify: absent keys versus None, a title with no known values, an even count median, a member with no sessions, and an input where nothing is known.

Pitfalls: computing medians after filling; treating an empty string device as valid; mutating the input records.

Follow-ups: add a `minutes_was_missing` flag column so the model can learn from missingness; do it in one pass over a stream too large for memory.

Why this is likely: a Master's ML intern reported a data-format conversion with missing-value imputation as the second coding task in the 2026 Netflix CodeSignal take-home (medium confidence).

</details>

<a id="q3"></a>

#### Q3. (Online assessment, no AI) Work two assessment items by hand and in code: a Bayes update for a flagged-account classifier, and one forward pass of a tiny network with given weights.

Round: Take-home assessment. AI policy: Not allowed. Type: Concept plus code. Difficulty: Easy. Topic: Probability, forward propagation.

Given:

```text
Item A: 2 percent of accounts are shared outside the household.
  A detector flags 90 percent of shared accounts and 5 percent of normal ones.
  An account is flagged. What is the probability it is shared?
Item B: x = [1.0, 2.0]
  hidden h = relu(W1 x + b1), W1 = [[0.5, -1.0], [1.5, 0.5]], b1 = [0.0, -1.0]
  output y = sigmoid(w2 . h + b2), w2 = [2.0, -1.0], b2 = 0.5
  What is y, to 3 decimals?
Options are multiple choice; show the work
```

<details>
<summary>Show answer</summary>

Task: Get both numbers right by hand in a few minutes, then confirm with code.

What they grade: setting up Bayes' rule with base rates, careful matrix arithmetic, and knowing where ReLU zeroes a unit.

Approach: Item A. P(shared | flag) = P(flag | shared) P(shared) / P(flag). The numerator is 0.9 times 0.02 = 0.018. P(flag) adds the false alarms: 0.018 + 0.05 times 0.98 = 0.018 + 0.049 = 0.067. So the answer is 0.018 / 0.067, about 0.269. Most flagged accounts are normal, because the base rate is low. The common wrong answer is 0.9, which ignores the base rate.

Item B. First hidden unit: 0.5 times 1 + (-1.0) times 2 + 0 = -1.5, and ReLU makes it 0. Second: 1.5 times 1 + 0.5 times 2 - 1 = 1.5. So h = [0, 1.5]. Output logit: 2 times 0 + (-1) times 1.5 + 0.5 = -1.0. sigmoid(-1) is 1 / (1 + e), about 0.269.

Both answers are about 0.269 here, a coincidence; trust the work and move on.

Alternatives: for item A, odds form is faster by hand: prior odds 2:98, likelihood ratio 0.9 / 0.05 = 18, posterior odds 36:98, probability 36 / 134 = 0.269. For item B, writing the matrix product as two dot products avoids transposition slips.

Code:

```python
import math

def bayes(prior, tpr, fpr):
    num = tpr * prior
    return num / (num + fpr * (1 - prior))

def forward(x, W1, b1, w2, b2):
    h = [max(0.0, sum(w * xi for w, xi in zip(row, x)) + b) for row, b in zip(W1, b1)]
    z = sum(w * hi for w, hi in zip(w2, h)) + b2
    return h, 1 / (1 + math.exp(-z))

if __name__ == "__main__":
    p = bayes(0.02, 0.9, 0.05)
    assert abs(p - 36 / 134) < 1e-12 and round(p, 3) == 0.269
    h, y = forward([1.0, 2.0], [[0.5, -1.0], [1.5, 0.5]], [0.0, -1.0], [2.0, -1.0], 0.5)
    assert h == [0.0, 1.5] and round(y, 3) == 0.269
    assert bayes(0.5, 0.9, 0.05) > 0.94          # with a 50 percent prior the flag is strong
    print("q3 ok")
```

Verify: odds form agrees with Bayes' rule; check the ReLU unit that goes negative; change the prior to 50 percent and see the posterior jump.

Pitfalls: ignoring base rates; applying ReLU to the output; forgetting the bias on the hidden layer.

Follow-ups: how the answer changes if two independent detectors both flag; the gradient of y with respect to w2.

Why this is likely: 2026 Netflix ML intern take-home reports list four multiple choice items on Bayes' theorem, forward-propagation arithmetic, KNN and Transformer basics (medium confidence).

</details>

### ML coding in the technical screen (no AI reported)

<a id="q4"></a>

#### Q4. Implement recall@k and NDCG@k for a recommender's ranked lists, matching the given spec, and explain why the two metrics can disagree.

Round: Technical screen. AI policy: None reported (assume off unless the recruiter says otherwise). Type: Build. Difficulty: Medium. Topic: Ranking metrics.

Given spec:

```text
ranked: dict member -> list of title ids, best first (may contain duplicates by bug)
relevant: dict member -> set of title ids the member watched in the next week
recall_at_k(ranked, relevant, k): mean over members with at least one relevant title
    of |top k (deduplicated) intersect relevant| / min(k, |relevant|)
ndcg_at_k(ranked, relevant, k): mean over the same members of DCG / IDCG
    DCG = sum over positions p = 1..k of rel_p / log2(p + 1), rel_p in {0, 1}
    IDCG = DCG of a perfect list with min(k, |relevant|) hits at the top
Members with no relevant titles are skipped; members missing from ranked score 0
Example: ranked {"m": ["a", "b", "c"]}, relevant {"m": {"c"}}, k = 3
    recall 1.0, ndcg = (1 / log2(4)) / 1 = 0.5
```

<details>
<summary>Show answer</summary>

Task: Write both functions, test them on the example and edge cases, and explain a disagreement case.

What they grade: correct normalization, handling the stated edge cases, and understanding what each metric rewards.

Approach: Deduplicate each list while keeping order, since a duplicated hit should not count twice; then take the top k. Recall@k counts hits and divides by min(k, number relevant), so a member with 20 relevant titles is not capped below 1 by a list of 10. NDCG@k discounts each hit by its position with 1 / log2(p + 1) and divides by the best possible DCG, so it lies in [0, 1] and rewards putting hits near the top. Members with no relevant titles are skipped because neither metric is defined for them, and a member missing from `ranked` scores 0, so a model that silently drops members is penalized.

They disagree when two lists have the same hits in different positions. A list with the hit at position 1 and one with the hit at position 10 have equal recall@10, but NDCG of 1.0 versus about 0.29. For a homepage row where members see the first few items, NDCG (or recall at a small k) better matches what members see.

Alternatives: MAP rewards order too but is harder to explain; graded relevance (minutes watched) would replace the binary rel_p, at the cost of choosing a gain function.

Code:

```python
import math

def _topk(lst, k):
    seen, out = set(), []
    for x in lst:
        if x not in seen:
            seen.add(x)
            out.append(x)
        if len(out) == k:
            break
    return out

def recall_at_k(ranked, relevant, k):
    scores = []
    for m, rel in relevant.items():
        if not rel:
            continue
        hits = sum(1 for x in _topk(ranked.get(m, []), k) if x in rel)
        scores.append(hits / min(k, len(rel)))
    return sum(scores) / len(scores) if scores else 0.0

def ndcg_at_k(ranked, relevant, k):
    scores = []
    for m, rel in relevant.items():
        if not rel:
            continue
        dcg = sum(1 / math.log2(p + 2) for p, x in enumerate(_topk(ranked.get(m, []), k)) if x in rel)
        idcg = sum(1 / math.log2(p + 2) for p in range(min(k, len(rel))))
        scores.append(dcg / idcg)
    return sum(scores) / len(scores) if scores else 0.0

if __name__ == "__main__":
    r, rel = {"m": ["a", "b", "c"]}, {"m": {"c"}}
    assert recall_at_k(r, rel, 3) == 1.0 and abs(ndcg_at_k(r, rel, 3) - 0.5) < 1e-12
    assert recall_at_k({"m": ["c", "c", "a"]}, {"m": {"c", "a"}}, 2) == 1.0   # duplicate does not double count
    assert ndcg_at_k({}, {"m": {"x"}}, 5) == 0.0 and recall_at_k({"m": ["x"]}, {"m": set()}, 5) == 0.0
    top = ndcg_at_k({"m": ["h"] + list("abcdefghi")[:9]}, {"m": {"h"}}, 10)
    low = ndcg_at_k({"m": list("abcdefgij") + ["h"]}, {"m": {"h"}}, 10)
    assert top == 1.0 and abs(low - 1 / math.log2(11)) < 1e-12
    print("q4 ok")
```

Verify: the example, duplicates, a missing member, a member with no relevant titles, and the same hit at positions 1 and 10.

Pitfalls: dividing recall by k instead of min(k, relevant); counting duplicate hits; averaging over members with no relevant titles, which dilutes the score.

Follow-ups: vectorize with NumPy for 10 million members; why offline NDCG gains often shrink online.

Why this is likely: a Feb 2026 Netflix ML intern report describes 40 minutes of ML coding tied to a past project, and the Personalization community centers on ranked recommendations (medium confidence for the format, low for this exact metric).

</details>

<a id="q5"></a>

#### Q5. This churn model's training code reports 99 percent validation accuracy but fails in production. Find every bug in the data preparation and fix it.

Round: Technical screen. AI policy: None reported (assume off unless the recruiter says otherwise). Type: Debug. Difficulty: Medium. Topic: Data leakage, train and validation splits.

Given code and notes:

```python
import random

# rows: one per member per week, keys: member, minutes_7d, titles_7d, cancel_page_visits, churned
# note from the data owner: cancel_page_visits counts visits in the 30 days AFTER the snapshot
def prepare(rows, seed=0):
    X = [[r["minutes_7d"], r["titles_7d"], r["cancel_page_visits"]] for r in rows]
    y = [r["churned"] for r in rows]
    mu = [sum(col) / len(col) for col in zip(*X)]
    X = [[v - m for v, m in zip(x, mu)] for x in X]
    idx = list(range(len(rows)))
    random.Random(seed).shuffle(idx)
    cut = int(0.8 * len(idx))
    train = idx[:cut]
    val = idx[cut - 2000:]          # "a bit more data for validation"
    return X, y, train, val
```

<details>
<summary>Show answer</summary>

Task: List each bug, say which one explains 99 percent, and rewrite `prepare` so validation predicts production.

What they grade: spotting target leakage, split leakage and preprocessing leakage, and ranking them by impact.

Approach: Four problems, ranked.

1. Target leakage. `cancel_page_visits` is measured after the snapshot, so it encodes the outcome: members who visit the cancel page often churn. This alone can produce 99 percent, and in production the feature does not exist yet at prediction time. Drop it, or replace it with visits in the 30 days before the snapshot.
2. Overlapping splits. `val = idx[cut - 2000:]` includes the last 2,000 training rows, so part of validation was trained on.
3. Same member in both splits. Rows are weekly snapshots per member, and a random row split puts one member's weeks on both sides, so the model can memorize members. Split by member (group split), or better by time: train on earlier weeks, validate on later ones, as production does.
4. Preprocessing on all rows. The means are computed before splitting, which leaks validation statistics. It is small here but a habit that bites with target encoding. Fit on train only.

Alternatives: a time-based split is the most faithful for churn, since production always predicts the future; a member-grouped random split is acceptable when history is short. I would use time first and report both if asked.

Code:

```python
import random

FEATURES = ["minutes_7d", "titles_7d", "cancel_visits_prev_30d"]

def prepare(rows, val_frac=0.2, seed=0):
    members = sorted({r["member"] for r in rows})
    random.Random(seed).shuffle(members)
    val_members = set(members[: int(len(members) * val_frac)])
    train = [i for i, r in enumerate(rows) if r["member"] not in val_members]
    val = [i for i, r in enumerate(rows) if r["member"] in val_members]
    raw = [[r[f] for f in FEATURES] for r in rows]
    mu = [sum(raw[i][j] for i in train) / len(train) for j in range(len(FEATURES))]
    X = [[v - m for v, m in zip(x, mu)] for x in raw]
    y = [r["churned"] for r in rows]
    return X, y, train, val, mu

if __name__ == "__main__":
    rng = random.Random(1)
    rows = [{"member": f"m{i % 300}", "minutes_7d": rng.randint(0, 900), "titles_7d": rng.randint(0, 9),
             "cancel_visits_prev_30d": rng.randint(0, 3), "cancel_page_visits": 0, "churned": rng.random() < 0.1}
            for i in range(3000)]
    X, y, tr, va, mu = prepare(rows)
    assert not set(tr) & set(va) and len(tr) + len(va) == len(rows)
    assert not {rows[i]["member"] for i in tr} & {rows[i]["member"] for i in va}
    assert abs(mu[0] - sum(rows[i]["minutes_7d"] for i in tr) / len(tr)) < 1e-9
    assert "cancel_page_visits" not in FEATURES
    print("q5 ok")
```

Verify: no index in both splits, no member in both splits, means equal the training means, and the leaked column is gone. Then retrain: validation accuracy should fall to something believable, and compare it with a majority-class baseline (90 percent here, since churn is 10 percent).

Pitfalls: fixing only the overlap and keeping the leaked feature; reporting accuracy on an imbalanced label instead of AUC or recall at a fixed precision.

Follow-ups: how to catch future-dated features automatically (a feature timestamp check against the snapshot); which metric to report for 10 percent churn.

Why this is likely: a Feb 2026 Netflix ML intern screen was ML coding on past project work, and the job asks for familiarity with end-to-end ML pipelines; leakage debugging is a common ML screen format (medium confidence).

</details>

### Working with an AI assistant (if your loop has the AI-assisted assessment)

<a id="q6"></a>

#### Q6. (AI assistant allowed) Review this AI-written feature pipeline for a watch-time model before it merges. Find the defects, including any made-up API, and write a corrected version with tests.

Round: Possible AI-assisted assessment. AI policy: Provided (CodeSignal assistant). Type: Review. Difficulty: Medium. Topic: Feature windows, label construction.

Given code, generated from the prompt "build 28-day member features and a next-7-day watch-minutes label":

```python
import pandas as pd

def build_features(events: pd.DataFrame, as_of: str) -> pd.DataFrame:
    # events columns: member_id, title_id, ts (datetime), minutes
    ev = events[events.ts <= as_of]
    feats = ev.groupby("member_id").agg(
        minutes_28d=("minutes", "sum"),
        titles_28d=("title_id", "nunique"),
    )
    feats["avg_minutes_per_title"] = feats.minutes_28d / feats.titles_28d
    feats["days_since_last"] = (pd.Timestamp(as_of) - ev.groupby("member_id").ts.max()).dt.days
    feats = feats.clip_outliers(upper_quantile=0.99)
    feats = feats.fillna(0)
    feats["label_next_7d"] = events[events.ts > as_of].groupby("member_id").minutes.sum()
    return feats.reset_index()
```

<details>
<summary>Show answer</summary>

Task: Review as if you will own this code in production, then fix it and show the tests.

What they grade: finding window and label bugs that tests on toy data miss, catching the invented method, and verifying instead of trusting the assistant.

Approach: Read it against the prompt, line by line.

1. Made-up API. pandas DataFrames have no `clip_outliers` method; this would raise AttributeError. Use `clip(upper=feats.quantile(0.99), axis=1)` per column, and only on features, never on the label.
2. Missing lower bound. The "28d" features use all history before `as_of`; there is no `ts > as_of - 28 days` filter.
3. Label window too wide. `ts > as_of` takes all future events, not the next 7 days, so labels for old snapshots include months of viewing.
4. Missing labels become NaN. `fillna` runs before the label is added, and members with no future viewing get NaN, which most trainers drop or crash on. Members with zero future minutes are exactly the ones a watch-time model must see. Fill the label with 0.
5. Member population. Members active in the label window but not in the feature window are dropped, which is acceptable if the population is "active members", but it should be a stated choice.

How I would use the assistant: ask it "list every pandas method used here with its documented signature", then check those claims in the docs. It will often confirm its own invented method, so check its claims against the docs.

Alternatives: computing features in SQL in the warehouse with explicit window bounds is safer for production, since the window is visible in one place; pandas is fine for the prototype.

Code (the windows and labels in plain Python, testable without pandas):

```python
from collections import defaultdict

def build_features(events, as_of, feat_days=28, label_days=7):
    lo, hi = as_of - feat_days, as_of + label_days
    mins, titles, last, label = defaultdict(int), defaultdict(set), {}, defaultdict(int)
    for m, t, day, minutes in events:
        if lo < day <= as_of:
            mins[m] += minutes
            titles[m].add(t)
            last[m] = max(last.get(m, day), day)
        elif as_of < day <= hi:
            label[m] += minutes
    rows = {}
    for m in mins:
        rows[m] = {"minutes_28d": mins[m], "titles_28d": len(titles[m]),
                   "avg_minutes_per_title": mins[m] / len(titles[m]),
                   "days_since_last": as_of - last[m], "label_next_7d": label.get(m, 0)}
    return rows

if __name__ == "__main__":
    ev = [("a", "t1", 100, 50), ("a", "t2", 60, 999),   # day 60 is outside the 28-day window
          ("a", "t1", 103, 20), ("a", "t3", 140, 500),  # day 140 is outside the label window
          ("b", "t1", 90, 30)]
    f = build_features(ev, as_of=100)
    assert f["a"]["minutes_28d"] == 50 and f["a"]["titles_28d"] == 1
    assert f["a"]["label_next_7d"] == 20 and f["b"]["label_next_7d"] == 0
    assert f["b"]["days_since_last"] == 10
    print("q6 ok")
```

Verify: an event just outside each window, a member with no future viewing (label 0), and the day boundaries (`as_of` belongs to features, `as_of + 1` to the label).

Pitfalls: trusting that toy tests pass; clipping the label; letting the assistant "fix" AttributeError by deleting the clipping line silently.

Follow-ups: how to backfill these features for 52 weekly snapshots without leakage.

Why this is likely: the job asks for thoughtful use of AI tools with the ability to explain, check and own the results, and 2026 SWE intern loops at Netflix included a CodeSignal assessment with an AI assistant whose use is recorded; no ML intern report confirms that round (low to medium confidence).

</details>

<a id="q7"></a>

#### Q7. (AI assistant allowed) With the assistant, add a "recently watched" exclusion to a three-file candidate service: drop titles the member finished in the last 30 days, keep titles still in progress, and keep every existing test green.

Round: Possible AI-assisted assessment. AI policy: Provided (CodeSignal assistant). Type: Build. Difficulty: Medium. Topic: Multi-file change, working with an assistant.

Given repo:

```text
candidates/
  service.py         # get_candidates(member_id, history, catalog, now_day) -> list[title_id]
                     #   calls generate() then apply_filters()
  generate.py        # generate(member_id, catalog) -> popular titles, then genre neighbors
  filters.py         # apply_filters(cands, member, catalog, now_day)
                     #   drops titles not available in the member's catalog
                     #   drops maturity-blocked titles
  history.py         # Event(title_id, day, progress) where progress in [0.0, 1.0]
tests/
  test_service.py    # 7 tests, all passing; uses fixed now_day values
  test_filters.py    # 5 tests, all passing
README.md            # "finished" means progress >= 0.95
```

<details>
<summary>Show answer</summary>

Task: About 30 minutes: plan, delegate, review the diff, add tests, and explain your checks.

What they grade: a narrow prompt that names files and rules, reading the diff, tests for the boundaries, and catching where the assistant went wrong.

Approach: Read README.md and `filters.py` first; the definition of "finished" (progress at least 0.95) lives in the README, and the filters already take `now_day`. Plan: one new filter in `filters.py`, wired into `apply_filters`, with tests in `test_filters.py`. Nothing else should change.

Prompt: "In candidates/filters.py, add a filter that removes titles the member finished (progress >= 0.95, see README) within the last 30 days before now_day, inclusive of day now_day - 30. Keep titles with progress below 0.95. Use the now_day argument; do not read the clock. Add it to apply_filters after the availability filter. Write tests first in tests/test_filters.py for: finished 30 days ago (dropped), 31 days ago (kept), progress 0.94 (kept), rewatched and finished twice (dropped). Edit no other files."

Wrong output caught: the assistant's first diff called `datetime.date.today()` inside the filter and compared with `<` instead of `<=`. The clock call makes the existing tests depend on the run date, and the comparison drops the day-30 boundary case. I rejected both and pointed back to `now_day`.

Check in the diff: only two files touched; the filter runs after availability; the order of the remaining candidates is unchanged; no existing test was edited.

Alternatives: filtering in `generate.py` saves work but mixes generation with policy; one place for all filters is easier to audit.

Code:

```python
def drop_recently_finished(cands, history, now_day, days=30, done=0.95):
    recent = {e[0] for e in history if e[2] >= done and now_day - days <= e[1] <= now_day}
    return [c for c in cands if c not in recent]

if __name__ == "__main__":
    h = [("a", 70, 1.0), ("b", 69, 1.0), ("c", 99, 0.94), ("d", 50, 1.0), ("d", 95, 0.97)]
    assert drop_recently_finished(["a", "b", "c", "d", "e"], h, now_day=100) == ["b", "c", "e"]
    assert drop_recently_finished([], h, 100) == []
    assert drop_recently_finished(["a"], [("a", 101, 1.0)], 100) == ["a"]   # future-dated event ignored
    print("q7 ok")
```

Verify: the four new boundary tests, the 12 existing tests, and an order-preservation check.

Pitfalls: accepting a clock call; letting the assistant rewrite tests to pass; a filter that also drops in-progress titles.

Follow-ups: should rewatches of kids' titles be exempt; how would you measure whether this filter helps.

Why this is likely: Netflix's 2026 SWE intern loops had an AI-assisted CodeSignal assessment that records your AI use, and the ML intern listing asks candidates to explain, check and own AI results; not yet confirmed for ML interns (low confidence).

</details>

### ML depth (technical screen)

<a id="q8"></a>

#### Q8. Show with numbers why attention divides the scores by the square root of the key dimension, and what goes wrong in training if you remove it at d = 256.

Round: Technical screen. AI policy: None reported (assume off unless the recruiter says otherwise). Type: Concept plus code. Difficulty: Medium. Topic: Self-attention.

<details>
<summary>Show answer</summary>

Task: Derive the variance of a query-key dot product, compute what the softmax does with and without scaling, and connect it to gradients.

What they grade: a short derivation, a numeric check, and the link from saturated softmax to vanishing gradients.

Approach: Assume query and key entries are independent with mean 0 and variance 1, as they roughly are after normalization and initialization. Then q · k is a sum of d products, each with mean 0 and variance 1, so the dot product has variance d and standard deviation sqrt(d). At d = 256 the raw scores have standard deviation 16. Over 10 keys, logits that differ by tens of units make the softmax put nearly all its weight on one key.

That matters for training because the softmax gradient is p_i (1 - p_i) on the diagonal; when one probability is near 1 and the rest near 0, every term is near zero, so the attention weights stop learning early. Dividing by sqrt(d) brings the standard deviation back to 1, keeping the softmax in a range where it can still spread weight and pass gradient.

The code checks both claims: the empirical standard deviation grows like sqrt(d), and the softmax entropy collapses without scaling.

Alternatives: a learned temperature or QK normalization (normalizing q and k before the dot product) also controls the scale and is used in some large models for stability; the fixed 1 / sqrt(d) costs nothing and matches the initialization assumption, which is why it is the default.

Code:

```python
import math, random

def dot_std(d, n=3000, seed=0):
    rng = random.Random(seed)
    vals = [sum(rng.gauss(0, 1) * rng.gauss(0, 1) for _ in range(d)) for _ in range(n)]
    mu = sum(vals) / n
    return math.sqrt(sum((v - mu) ** 2 for v in vals) / n)

def softmax_entropy(logits):
    m = max(logits)
    e = [math.exp(x - m) for x in logits]
    s = sum(e)
    p = [x / s for x in e]
    return -sum(pi * math.log(pi) for pi in p if pi > 0), max(p)

if __name__ == "__main__":
    for d in (16, 64, 256):
        s = dot_std(d)
        print(d, round(s, 1))
        assert abs(s / math.sqrt(d) - 1) < 0.1
    rng = random.Random(1)
    d, keys = 256, 10
    q = [rng.gauss(0, 1) for _ in range(d)]
    ks = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(keys)]
    raw = [sum(a * b for a, b in zip(q, k)) for k in ks]
    h_raw, p_raw = softmax_entropy(raw)
    h_scaled, p_scaled = softmax_entropy([x / math.sqrt(d) for x in raw])
    print(round(h_raw, 3), round(p_raw, 3), round(h_scaled, 3), round(p_scaled, 3))
    assert h_scaled > h_raw and p_raw > p_scaled
    print("q8 ok")
```

Verify: the measured standard deviation matches sqrt(d) within 10 percent for three sizes; scaled entropy is higher and the top weight lower than unscaled.

Pitfalls: claiming the scale fixes numerical overflow (max subtraction does that); dividing by d instead of sqrt(d), which over-flattens.

Follow-ups: why the derivation breaks if q and k are correlated; where the scale goes when using QK normalization.

Why this is likely: a 2026 Netflix ML research intern screen covered self-attention, LoRA, optimizers, ViT and CNN, and a prep vendor summarizing 2026 reports lists attention scaling as a common follow-up (medium confidence).

</details>

<a id="q9"></a>

#### Q9. Will a LoRA fine-tune of a 7B model fit on one 24 GB GPU with batch 4 and sequence 2,048? Do the memory accounting, then say what you would change if it does not.

Round: Technical screen. AI policy: None reported (assume off unless the recruiter says otherwise). Type: Concept plus code. Difficulty: Medium. Topic: LoRA, training memory.

Given:

```text
Model: 32 layers, hidden size 4,096, 32 heads, about 7.0e9 parameters, weights in bf16
LoRA: rank 16 on the q, k, v and o projections (each 4,096 x 4,096) in every layer
Optimizer: AdamW on LoRA parameters only, fp32 master weights, gradients and two moments
Batch 4, sequence 2,048, flash attention on
Activation estimate per layer without checkpointing: 34 x seq x batch x hidden bytes
With checkpointing: keep only each layer's input (2 bytes x seq x batch x hidden),
  and recompute one layer at a time in the backward pass
Allow 2 GB for the CUDA context and fragmentation
```

<details>
<summary>Show answer</summary>

Task: Add up weights, trainable state and activations, compare with 24 GB, and propose changes.

What they grade: a correct LoRA parameter count, knowing that frozen weights still need memory, and that activations, not the optimizer, usually decide the fit.

Approach: Frozen weights: 7.0e9 parameters times 2 bytes is 14 GB. LoRA adds two small matrices per adapted projection, rank times (input plus output) parameters: 16 times 8,192 = 131,072 each, times 4 projections times 32 layers, about 16.8 million trainable parameters. AdamW with fp32 master weights, gradients and two moments costs 16 bytes per trainable parameter, about 0.27 GB. This is why LoRA works: the optimizer state is tiny.

Activations decide it. Without checkpointing: 34 times 2,048 times 4 times 4,096 bytes is about 1.14 GB per layer, about 36.5 GB for 32 layers. That does not fit. With checkpointing: layer inputs cost 2 times 2,048 times 4 times 4,096, about 0.067 GB per layer and 2.1 GB in total, plus one layer recomputed at 1.14 GB. Total: 14 + 0.27 + 2.1 + 1.14 + 2 is about 19.6 GB, which fits with some margin.

Alternatives, if it does not fit or you want a bigger batch: QLoRA (4-bit frozen weights) cuts 14 GB to about 3.5 GB plus small overhead; halving the batch and using gradient accumulation halves activations while keeping the effective batch; a shorter sequence helps linearly. Full fine-tuning would need about 16 bytes times 7e9, 112 GB, before activations, so it is out of the question on one GPU.

Code:

```python
GB = 1e9

def lora_fit(params=7.0e9, layers=32, h=4096, r=16, mats=4, seq=2048, batch=4,
             ckpt=True, overhead=2 * GB, weight_bytes=2):
    weights = params * weight_bytes
    trainable = r * (h + h) * mats * layers
    opt = trainable * 16
    per_layer = 34 * seq * batch * h
    acts = (2 * seq * batch * h * layers + per_layer) if ckpt else per_layer * layers
    total = weights + opt + acts + overhead
    return trainable, total / GB

if __name__ == "__main__":
    n, total = lora_fit()
    print(f"trainable {n/1e6:.1f}M, total {total:.1f} GB")
    assert 16.7e6 < n < 16.8e6 and 19 < total < 20
    _, no_ckpt = lora_fit(ckpt=False)
    assert no_ckpt > 24
    _, qlora = lora_fit(weight_bytes=0.5)
    assert qlora < 10
    print("q9 ok")
```

Verify: hand-check the parameter count; confirm the no-checkpoint case exceeds 24 GB; on a real GPU, compare with `torch.cuda.max_memory_allocated` after a few steps.

Pitfalls: counting only trainable parameters and forgetting frozen weights; ignoring activations; forgetting flash attention's role (without it, attention scores add several GB per layer at this length).

Follow-ups: which rank to pick and how to tell from a validation curve; merging adapters for serving.

Why this is likely: a 2026 Netflix ML research intern screen asked about LoRA and optimizers, and a prep vendor lists LoRA in Feb and May 2026 Netflix MLE reports (medium confidence).

</details>

<a id="q10"></a>

#### Q10. This training log shows the loss turning to NaN at step 1,200. Find the cause from the log and the loss code, and fix it so the run is stable.

Round: Technical screen. AI policy: None reported (assume off unless the recruiter says otherwise). Type: Trace debug. Difficulty: Medium. Topic: Training stability, numerics.

Given log and code:

```text
step   lr        loss    grad_norm   amp_scale   note
200    4.0e-4    5.91    2.1         65536       warmup to 3.0e-3 over 1,500 steps
600    1.2e-3    3.40    3.8         65536
1000   2.0e-3    2.31    9.7         65536
1100   2.2e-3    2.20    24.0        65536
1150   2.3e-3    2.18    61.5        65536
1190   2.4e-3    2.41    380.2       65536
1199   2.4e-3    3.02    2210.0      32768       overflow detected, scale halved
1200   2.4e-3    nan     nan         16384       max |logit| = 7.1e4 in fp16 (fp16 max 65504)

# loss used by the trainer (fp16 autocast on)
probs = torch.softmax(logits, dim=-1)
loss = -torch.log(probs[torch.arange(len(y)), y]).mean()
# no gradient clipping configured
```

<details>
<summary>Show answer</summary>

Task: Explain the chain of events from the numbers, name the root causes, and give fixes in order.

What they grade: reading the trend before the failure, separating trigger from root cause, and fixes that address each.

Approach: The loss itself looks fine until step 1,190, but the gradient norm grows about 2.5x from step 1,000 to 1,100 and then speeds up, 2.6x by step 1,150 and 6x more by step 1,190, while the learning rate keeps rising under warmup. That pattern is a divergence building up over many steps. By step 1,199 the update is large enough to push logits past the fp16 range (65,504), and the loss code then fails in two ways: softmax of overflowed logits returns NaN or exact zeros, and `log(0)` is negative infinity. The loss scaler halving its scale does not help, because the overflow is in the forward pass.

Root causes, in order: no gradient clipping while the gradient norm grew 200 times; a peak learning rate too high for this model (the instability starts near 2e-3); and a loss that takes softmax and then log as separate steps. Autocast runs both in fp32, but the fp16 logits feeding them have already overflowed to inf, and a separate log can hit log(0).

Fixes: replace the two lines with `F.cross_entropy(logits.float(), y)`, which uses log-sum-exp and never takes log of zero. Casting logits that already overflowed in fp16 does not recover them, so also compute the output projection in fp32, or switch to bf16, whose exponent range matches fp32, if the hardware supports it. Clip the gradient norm to 1.0. Lower the peak learning rate (try 1e-3) or lengthen warmup. Restart from the step 1,000 checkpoint.

Alternatives: z-loss (a small penalty on log-sum-exp) keeps logits bounded in large models; skipping batches with NaN hides the problem and should only be a safety net.

Code (the numerics without a GPU):

```python
import math

def naive_nll(logits, y):
    m = [math.exp(min(x, 709)) for x in logits]   # exp overflows past about 709 in float64
    s = sum(m)
    p = m[y] / s
    return float("inf") if p == 0 else -math.log(p)

def stable_nll(logits, y):
    m = max(logits)
    return -(logits[y] - m - math.log(sum(math.exp(x - m) for x in logits)))

def clip(grads, max_norm=1.0):
    n = math.sqrt(sum(g * g for g in grads))
    return grads if n <= max_norm else [g * max_norm / n for g in grads]

if __name__ == "__main__":
    small = [2.0, 1.0, 0.1]
    assert abs(naive_nll(small, 0) - stable_nll(small, 0)) < 1e-12
    big = [800.0, 0.0, -50.0]
    assert naive_nll(big, 2) == float("inf")
    assert abs(stable_nll(big, 2) - 850.0) < 1e-9
    g = clip([300.0, 400.0])
    assert abs(math.hypot(*g) - 1.0) < 1e-12 and clip([0.3, 0.4]) == [0.3, 0.4]
    print("q10 ok")
```

Verify: the stable loss matches the naive one on small logits and stays finite on large ones; after the fix, the gradient norm stays bounded through step 2,000 on the same data order.

Pitfalls: blaming one bad batch; only lowering the loss scale; restarting with the same settings and a new seed.

Follow-ups: how to log per-layer gradient norms to find which layer blows up first.

Why this is likely: The Feb 2026 Netflix ML intern screen was hands-on ML coding (Glassdoor), and a 2026 ML research intern screen covered optimizers (1point3acres 1166105); a training-stability trace is a plausible form for both (low to medium confidence).

</details>

<a id="q11"></a>

#### Q11. Optimize this per-member feature computation that has not finished after a full day of running on one day of viewing events. Keep the output identical and explain the speedup with numbers.

Round: Technical screen. AI policy: None reported (assume off unless the recruiter says otherwise). Type: Optimize. Difficulty: Medium. Topic: Complexity, data processing.

Given code and sizes:

```python
def member_features(members, events):
    # members: list of member ids; events: list of (member_id, title_id, minutes, day)
    out = {}
    for m in members:
        mine = [e for e in events if e[0] == m]
        titles = []
        for e in mine:
            if e[1] not in titles:
                titles.append(e[1])
        total = sum(e[2] for e in mine)
        out[m] = (total, len(titles), max((e[3] for e in mine), default=None))
    return out

# sizes: 300,000 members, 20 million events in one day
```

<details>
<summary>Show answer</summary>

Task: Find the hot spots, rewrite for one pass, prove the output is identical, and state the new cost.

What they grade: spotting the quadratic scan, choosing the right data structures, and testing equivalence.

Approach: Two costs dominate. The list comprehension scans all events for every member: 300,000 times 20 million is 6e12 comparisons. At roughly 1 second per member scan in CPython, that is about 80 hours. Inside, `e[1] not in titles` is a linear search in a list, quadratic in a member's title count. Replace both with one pass over events that updates a per-member dict: a running total, a set of titles, and a running maximum day. That is O(E) with constant-time set operations, about 20 million updates, seconds in plain Python and well under a second with columnar tools.

Keep the output identical: members with no events still appear, with total 0, 0 titles and None for the last day, as the original's `default=None` produces. Events for members not in the list are ignored, as the original does.

Alternatives: pandas `groupby("member").agg(total=("minutes","sum"), titles=("title","nunique"), last=("day","max"))` is the usual answer and vectorized; at 20 billion events I would use Spark with the same aggregation. Sorting events by member and then grouping costs O(E log E), more than the O(E) dict pass, but an external sort streams, so it works when memory is tight.

Code:

```python
import random, time

def member_features_slow(members, events):
    out = {}
    for m in members:
        mine = [e for e in events if e[0] == m]
        titles = []
        for e in mine:
            if e[1] not in titles:
                titles.append(e[1])
        out[m] = (sum(e[2] for e in mine), len(titles), max((e[3] for e in mine), default=None))
    return out

def member_features_fast(members, events):
    want = set(members)
    total, titles, last = {}, {}, {}
    for m, t, minutes, day in events:
        if m not in want:
            continue
        total[m] = total.get(m, 0) + minutes
        titles.setdefault(m, set()).add(t)
        last[m] = day if m not in last else max(last[m], day)
    return {m: (total.get(m, 0), len(titles.get(m, ())), last.get(m)) for m in members}

if __name__ == "__main__":
    rng = random.Random(0)
    members = [f"m{i}" for i in range(600)]
    events = [(f"m{rng.randrange(700)}", rng.randrange(50), rng.randint(1, 90), rng.randrange(7))
              for _ in range(30000)]
    t0 = time.perf_counter(); a = member_features_slow(members, events); t1 = time.perf_counter()
    b = member_features_fast(members, events); t2 = time.perf_counter()
    assert a == b
    assert member_features_fast(["x"], []) == {"x": (0, 0, None)}
    print(f"slow {t1-t0:.2f}s fast {t2-t1:.3f}s")
    assert (t1 - t0) > 5 * (t2 - t1)
    print("q11 ok")
```

Verify: equality with the original on random data that includes unknown members and members with no events; timing on a sample, then an extrapolation (the slow version grows with members times events, the fast one with events).

Pitfalls: changing output for members with no events; sorting when not needed; optimizing the inner title loop but keeping the outer scan.

Follow-ups: count distinct titles over 90 days for 300 million members without exact sets (HyperLogLog sketches).

Why this is likely: the Feb 2026 Netflix ML intern screen spent 40 minutes on ML coding around a past project, and data processing at scale is central to personalization work (low to medium confidence).

</details>

### ML design, evaluation and experiments

<a id="q12"></a>

#### Q12. Design the recommendation pipeline for a "because you watched X" row: candidate generation, ranking, cold start for new titles, and how you would evaluate it offline and online.

Round: Technical screen or hiring manager. AI policy: Unknown. Type: Design. Difficulty: Hard. Topic: Recommender systems.

<details>
<summary>Show answer</summary>

Task: A row on the home page shows titles related to one the member recently watched. Design it end to end with numbers.

What they grade: a two-stage design with reasons, cold start handling, a sound evaluation plan, and awareness of serving cost.

Approach: Assume 200 million profiles, 20,000 titles, and 40 candidates shown per row after ranking.

Candidate generation (recall): three sources merged to about 300 candidates. Item-to-item co-watch ("members who finished X then started Y", normalized for popularity so each row reflects X instead of the overall top 10); embedding neighbors from a two-tower or matrix factorization model, served with an approximate nearest neighbor index (20,000 titles at 128 dimensions is about 10 MB in float32, trivial); and content embeddings from synopsis, genre and video features, which are the only source for new titles.

Ranking: a model scores each candidate for this member, given X. Features: similarity to X, member history, recency, title popularity, and whether the member already started the title. Label: a play that lasts beyond a threshold, so the row is rewarded for viewing that satisfies. A gradient-boosted tree is a strong first model and cheap to serve; a small neural ranker can follow once the data pipeline is stable.

Serving: rows can be precomputed nightly per member and title X (a few hundred titles per member at most), with a light re-rank at request time for things like just-finished titles. Precomputing is cheaper; real-time scoring is needed only for fast-changing signals.

Cold start: new titles get candidates from content embeddings and a small exploration budget (for example 2 percent of impressions), until co-watch data accumulates.

Evaluation: offline, recall@k and NDCG@k on the next week's plays with a time-based split (Q4); online, an A/B test on member-level metrics (hours of satisfying viewing, retention proxies), with row-level click rate only as a diagnostic.

Alternatives: one end-to-end sequence model for all rows is simpler to operate but harder to explain per row; pure co-watch is easy but popularity-biased and blind to new titles.

Risks: feedback loops (the row trains on its own impressions; log propensities); duplicate titles across rows (page-level de-duplication).

Why this is likely: the Personalization research community covers recommendations, and a prep vendor summarizing 2026 Netflix MLE reports lists a recommendation system design prompt; for interns it is more likely inside the screen or the manager conversation than as its own round (low to medium confidence).

</details>

<a id="q13"></a>

#### Q13. Design an evaluation for an LLM agent that helps members find a title from a vague description ("the show where a kid detective solves cases in Norway"), using a catalog search tool.

Round: Technical screen or hiring manager. AI policy: Unknown. Type: Design. Difficulty: Hard. Topic: Agent evaluation.

<details>
<summary>Show answer</summary>

Task: Decide what success means, build the offline evaluation set and metrics, decide how much to trust an LLM judge, and define a release gate.

What they grade: metrics tied to member outcomes, a realistic dataset, step-level and end-to-end checks, and sample sizes.

Approach: Success is the member finding and playing the title they meant. Measure end to end: correct title in the top 1 and top 3 answers, and "no match" answered correctly when the title is not in the catalog. Measure steps: whether the agent searched with useful queries, how many tool calls it used, and the hallucination rate (titles named that are not in the catalog, which must be near zero because a member cannot play them). Track latency and cost per session too.

Dataset: mine search logs for sessions where members typed several failed queries and then played a title; the final play is a strong label for the original vague description. Add 200 hand-written descriptions across languages and the known hard cases (remakes with the same name, titles available in some regions only). Split by time so the agent is not tuned on its own test set.

Scoring: correctness is checked in code against title ids, with no judge needed. Use an LLM judge only for answer quality (helpful wording, honest "I am not sure"), and calibrate it: two people label 200 answers, and the judge is trusted only on criteria where it agrees with people about as well as they agree with each other.

Numbers: to detect a drop in top-1 accuracy from 80 to 76 percent at 80 percent power, about 1,700 examples per variant unpaired; running both versions on the same examples (paired) needs far fewer, so a 1,500-example set shared by both versions gives a stable gate.

Release gate: no drop beyond 2 points in top-1 on the paired test, hallucination rate below 0.5 percent, and p95 latency under budget. Online, an A/B test on plays started from search.

Alternatives: judge-only evaluation is fast but drifts with the judge model; human review only is trusted but too slow for each change. The mix above is standard.

Risks: logs bias toward titles that are already easy to find; regional catalogs change answers; prompts in the eval leaking into tuning.

Why this is likely: one of the five research communities on the listing is Language, Speech, LLMs and Agents, and the community's public focus includes evaluation and agentic systems (low confidence on this exact prompt).

</details>

<a id="q14"></a>

#### Q14. A new artwork-selection model raised clicks in an A/B test. Size the test, reduce its variance with pre-period data, and decide whether clicks are the right success metric.

Round: Technical screen or hiring manager. AI policy: Unknown. Type: Concept plus code. Difficulty: Hard. Topic: A/B testing, variance reduction.

Given:

```text
Unit: member (each member always sees artwork from one arm)
Baseline click-through on artwork impressions: 8.0 percent per member-week
Target: detect a 2 percent relative lift (8.00 -> 8.16 percent), two-sided alpha 0.05, power 0.80
Pre-period click-through per member is available; its correlation with the test-period
  value is about 0.5
Secondary data: plays that last at least 10 minutes, and hours viewed per member
Result after 2 weeks: clicks +3.1 percent relative (p = 0.01), 10-minute plays +0.2 percent (p = 0.70)
```

<details>
<summary>Show answer</summary>

Task: Compute the sample size, show how CUPED changes it, and interpret the result.

What they grade: correct power math, the right randomization unit, variance reduction you can explain, and judgment about the metric.

Approach: For a difference in proportions, n per arm is about (z_alpha/2 + z_beta) squared times 2 p (1 - p) divided by delta squared. With z values 1.96 and 0.84, p = 0.08 and delta = 0.0016: about 7.84 times 0.1472 divided by 2.56e-6, roughly 451,000 members per arm. Treating each member as one unit is close enough for a sketch; per-member click rates vary more than a single Bernoulli, so in practice use the observed per-member variance.

CUPED: subtract theta times the centered pre-period value from each member's metric, with theta = cov(Y, X) / var(X). The variance falls by a factor of 1 - rho squared, so with rho = 0.5 it falls by 25 percent, and the needed sample drops to about 338,000 per arm. The estimate stays unbiased because the pre-period value cannot be affected by the treatment.

Interpretation: clicks rose 3.1 percent but 10-minute plays did not move. The likely story is that the new artwork attracts clicks on titles members then abandon, which is a worse experience. Artwork should be judged on plays that last and on hours viewed, with click rate as a diagnostic. I would not ship on this result; I would look at abandonment by title and retrain with the 10-minute play as the label.

Alternatives: stratifying the randomization by pre-period activity also reduces variance and is simpler to explain, but CUPED works after the fact and usually gains more. Randomizing by impression instead of member would inflate the sample and break independence, since the same member sees many impressions.

Code:

```python
import math, random

def n_per_arm(p, rel_lift, z_a=1.96, z_b=0.8416):
    d = p * rel_lift
    return (z_a + z_b) ** 2 * 2 * p * (1 - p) / d ** 2

def cuped(y, x):
    mx, my = sum(x) / len(x), sum(y) / len(y)
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y)) / len(x)
    var = sum((a - mx) ** 2 for a in x) / len(x)
    theta = cov / var
    return [b - theta * (a - mx) for a, b in zip(x, y)]

def variance(v):
    m = sum(v) / len(v)
    return sum((a - m) ** 2 for a in v) / len(v)

if __name__ == "__main__":
    n = n_per_arm(0.08, 0.02)
    print(round(n), round(n * 0.75))
    assert 450_000 < n < 452_000
    rng = random.Random(0)
    x = [rng.gauss(0, 1) for _ in range(20000)]
    y = [0.5 * a + math.sqrt(0.75) * rng.gauss(0, 1) for a in x]    # correlation about 0.5
    ratio = variance(cuped(y, x)) / variance(y)
    assert 0.72 < ratio < 0.78
    assert abs(sum(cuped(y, x)) / len(y) - sum(y) / len(y)) < 1e-9   # mean unchanged
    print("q14 ok")
```

Verify: the sample size by hand; the simulated variance ratio near 0.75 for correlation 0.5; the CUPED mean equals the raw mean.

Pitfalls: randomizing by impression; peeking daily and stopping at the first p below 0.05; shipping on a click metric that the guardrail contradicts.

Follow-ups: how to handle novelty effects in artwork tests; when to use a quasi-experiment because you cannot randomize.

Why this is likely: the Causal and Decision Science community is one of the five on the listing, and a prep vendor summarizing 2026 Netflix MLE reports lists offline and online evaluation as a common theme (low to medium confidence).

</details>

### Presentation and behavioral

<a id="q15"></a>

#### Q15. In your project presentation, a panelist says your 1.8 point accuracy gain on 2,000 test examples is noise. Show whether it is, with a paired test you can run on the spot.

Round: Research presentation panel. AI policy: Unknown. Type: Concept plus code. Difficulty: Medium. Topic: Statistical significance for model comparisons.

Given:

```text
Your result slide: baseline 70.0 percent, your model 71.8 percent, same 2,000 test examples
Per-example outcomes are saved for both models
Breakdown: both right 1,330; only baseline right 70; only yours right 106; both wrong 494
Panelist: "With 2,000 examples, 1.8 points is within noise. How do you know?"
```

<details>
<summary>Show answer</summary>

Task: Answer with a paired analysis, give an interval, and say what you would do to make the claim stronger.

What they grade: knowing that a paired comparison beats comparing two separate intervals, computing it correctly, and staying calm and precise under challenge.

Approach: The panelist is right that each model's accuracy alone has a standard error of about 1 point (sqrt(0.7 times 0.3 / 2,000) is about 0.010), so the two separate intervals overlap. But both models ran on the same examples, so what matters is where they disagree. Only 176 examples differ: 106 favor my model and 70 favor the baseline. McNemar's test compares those two counts: chi squared with continuity correction is (|106 - 70| - 1) squared divided by 176, about 6.96, p about 0.008. A paired bootstrap over examples gives a 95 percent interval for the difference of roughly 0.5 to 3.1 points, which excludes zero.

So the gain is unlikely to be noise on this test set. Then I would add what the test cannot show: it is one test set, so I would report results over 3 seeds and on a second split, and check that the test set was never used for model selection.

Alternatives: an unpaired two-proportion test ignores the pairing and would call this not significant (p about 0.21), which is the panelist's intuition; a permutation test on per-example differences gives the same answer as the bootstrap and is easy to explain.

Code:

```python
import math, random

def mcnemar(b, c):
    stat = (abs(b - c) - 1) ** 2 / (b + c)
    return stat, math.erfc(math.sqrt(stat / 2))      # chi-square with 1 df

def paired_bootstrap(diffs, reps=4000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(reps))
    return means[int(0.025 * reps)], means[int(0.975 * reps)]

if __name__ == "__main__":
    diffs = [0] * 1330 + [-1] * 70 + [1] * 106 + [0] * 494
    assert abs(sum(diffs) / len(diffs) - 0.018) < 1e-12
    stat, p = mcnemar(106, 70)
    print(round(stat, 2), round(p, 4))
    assert 6.9 < stat < 7.0 and p < 0.01
    lo, hi = paired_bootstrap(diffs)
    print(round(lo, 4), round(hi, 4))
    assert 0 < lo < 0.018 < hi
    print("q15 ok")
```

Verify: the counts add to 2,000 and give 1.8 points; McNemar's statistic by hand; the bootstrap interval excludes zero.

Pitfalls: arguing from the overlap of two separate intervals; claiming significance without saying the test set was untouched; getting defensive with the panel.

Follow-ups: how many examples you would need to detect a 1 point gain; what changes if test examples are correlated (several per member).

Why this is likely: 2026 Netflix ML intern reports describe a 45 to 60 minute panel where you present your own project with no coding, and statistical rigor fits the Causal and Decision Science community (medium confidence for the round, low for this exact challenge).

</details>

<a id="q16"></a>

#### Q16. Tell me about a project where an AI tool wrote part of your ML code. How did you check its output, and what did you change because of what you found?

Round: Hiring manager and mentor. AI policy: Unknown. Type: Behavioral. Difficulty: Easy. Topic: AI use and ownership.

<details>
<summary>Show answer</summary>

Task: A 2 to 3 minute STAR story that shows you can explain, check and own AI-assisted work, followed by the culture link.

What they grade: concrete habits, a real catch, ownership, and candor about tradeoffs; Netflix's culture memo stresses judgment and candor.

Approach: Situation and task: pick real research or course work with an ML pipeline, for example an evaluation script for a retrieval model with a paper deadline. Action: say what you delegated and what you kept. A strong version: you wrote the metric's spec and three hand-computed test cases first, asked the assistant to implement the batched version, and compared it with your slow reference on random inputs. The catch: its NDCG divided by the ideal DCG of the full relevant set, not the top k, so scores were systematically low for members with many relevant items; or its data loader shuffled labels separately from inputs. You found it because the random comparison failed, fixed it, and kept the reference as a test.

Result: a number (the corrected metric changed your model ranking, or you caught a wrong figure before it reached a report). Then the lesson: you now keep a slow, obviously correct reference for every metric, and you treat assistant code like code from a new teammate.

Close with fit: name the research community you chose and why your project prepares you for it; mention that you would be candid with a mentor about what the AI did and did not do.

Pitfalls: a story where nothing went wrong; claiming you never use AI tools; blaming the tool rather than describing your check; vague results.

Verify: before the interview, write the story with numbers and two follow-ups ready ("what would you not delegate?", "how do you document AI use in a paper?").

Follow-ups: how you would set rules for AI use on a research team; when an assistant slowed you down.

Why this is likely: the listing asks for thoughtful use of AI tools with the ability to explain, check and own the results, and Netflix's internships page says interviews cover behavioral skills and culture fit (medium confidence).

</details>

## Prep checklist

- [ ] Do one timed 90 minute mock assessment: four hand-worked items (Bayes, forward pass, KNN, attention) and two coding tasks in plain Python, without AI.
- [ ] Implement a sparse matrix product and a nested-record flattener with imputation from scratch, with tests.
- [ ] Write recall@k and NDCG@k from memory and check them against hand-computed cases.
- [ ] Practice finding leakage in a training script: future-dated features, overlapping splits, grouped data.
- [ ] Run one 30 minute drill with an AI assistant on a small multi-file repo: narrow prompts, read every diff, and log each wrong suggestion you caught.
- [ ] Derive attention scaling and LoRA memory numbers on paper, then confirm with a short script.
- [ ] Read a diverging training log and explain the fix (clipping, learning rate, stable loss).
- [ ] Rehearse a 45 minute presentation of your best project, with backup slides on baselines, ablations and significance.
- [ ] Prepare one design each for a recommendation row and an LLM agent evaluation, with numbers.
- [ ] Read the Netflix culture memo and prepare one story about AI use and one about candid feedback.

## Sources

- https://jobs.netflix.com/careers/internships
- https://www.glassdoor.com/Interview/Netflix-Machine-Learning-Intern-Interview-Questions-EI_IE11891.0,7_KO8,31.htm
- https://www.1point3acres.com/interview/thread/1190472
- https://www.1point3acres.com/interview/thread/1166105
- https://www.1point3acres.com/interview/thread/1194945
- https://trueinterview.io/study/netflix-machine-learning-engineer-interview-process
- https://www.tryexponent.com/experiences/netflix-software-engineer-intern-interview-1d0c90
- https://jugaldb.github.io/faang-interview-prep/companies/netflix
- https://github.com/liquidslr/leetcode-company-wise-problems/tree/main/Netflix
