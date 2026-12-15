# OpenAI: Machine Learning Engineer, Implicit Signals

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

No interview report for the Implicit Signals team was found. This loop combines OpenAI's official interview guide with candidate reports from OpenAI Machine Learning Engineer loops on other teams. OpenAI's guide says skills-assessment "formats vary by team" and that some formats allow AI while others test you without it, so ask your recruiter for the prep document. The team builds classifiers and evaluation systems that give post-training and research teams feedback on model behavior, so expect noisy labels, calibration, distillation and inference cost to show up in the ML rounds.

1. Intro call (about 30 minutes, virtual). Background, motivation, why this team, with a recruiter or the hiring manager. AI: not relevant.
2. Technical screen, general coding (60 to 75 minutes, virtual). One practical problem in parts, each part adding a rule: debugging a concurrent job scheduler, a memory allocator, a multi-part grid simulation. AI: no report mentions AI tools; assume none unless your prep document says otherwise.
3. Technical screen, ML coding (60 minutes, virtual). Python with NumPy, pandas or PyTorch: improve a classifier trained on noisy multi-annotator labels, or vectorize 1-nearest-neighbor as a forward pass. AI: unknown. One aggregator tags these prompts as AI-assisted coding; first-hand reports do not mention AI.
4. Onsite ML coding and debugging (60 minutes each, virtual by default). The reported MLE onsite had 1-NN, noisy annotators, and prefix products of matrices with a forward and backward pass; one MLE phone screen had a transformer debug (then a KV cache) and a matmul forward and backward from a skeleton, which can come back onsite. AI: no report mentions AI tools; assume none unless your prep document says otherwise.
5. ML system design (60 minutes). Reported prompts include mining novel data from an unlabeled corpus with a limited labeling budget. For this team expect classifier serving and evaluation systems. AI: not allowed.
6. Project deep dive (45 to 60 minutes). One project you owned: decisions, rejected alternatives, how you measured it. AI: not relevant (discussion round).
7. Hiring manager and behavioral (45 to 60 minutes). Working with researchers, disagreement, ownership, and how you use AI agents in your work. AI: not relevant (discussion round).
8. Agentic coding option (60 minutes, some candidates). An unfamiliar Python codebase with AI tools provided. Reported for software engineers, not yet for ML engineers. AI: provided.

Two questions are classic algorithm questions because MLE candidates still report a no-AI general coding hour with algorithmic cores. The rest are practical builds, debugging, reviews, traces, designs and eval work in this team's domain.

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | This job scheduler sends batches to a rate-limited classifier endpoint. Find the... | Debug | Technical screen, general coding | Not allowed | Medium |
| [Q2](#q2) | Simulate infection spread on a grid of plants in parts: first the number of days... | Classic algorithm | Technical screen, general coding | Not allowed | Medium |
| [Q3](#q3) | Build an allocator for a serving pool of n memory slots: allocate(size, owner)... | Classic algorithm | Technical screen, general coding | Not allowed | Medium |
| [Q4](#q4) | A binary classifier is trained on rows labeled by 5 annotators of uneven quality,... | Build | Technical screen, ML coding | Unknown | Hard |
| [Q5](#q5) | Implement 1-nearest-neighbor classification with no Python loop over training... | Concept plus code | Technical screen, ML coding | Unknown | Medium |
| [Q6](#q6) | This attention-pooling text classifier trains, but loss stays near log(C) and a... | Debug | Onsite ML coding and debugging | Not allowed | Hard |
| [Q7](#q7) | Implement the forward and backward pass of Y = XW from a skeleton, prove the... | Concept plus code | Onsite ML coding and debugging | Not allowed | Medium |
| [Q8](#q8) | The team's eval script reports only accuracy for a 3-class behavior classifier... | Build | Technical screen, ML coding | Unknown | Medium |
| [Q9](#q9) | In this classifier eval repo, use the AI agent to add per-slice ECE and positive... | Build | Agentic coding option | Provided (AI coding agent) | Medium |
| [Q10](#q10) | The agent wrote this script to decide whether a new classifier can replace the... | Review | Agentic coding option | Provided (AI coding agent) | Medium |
| [Q11](#q11) | The day a new post-training checkpoint shipped, the frustration classifier's... | Trace debug | Onsite ML coding and debugging | Not allowed | Hard |
| [Q12](#q12) | Post-training researchers want to know whether classifier v2 is better than v1... | Concept plus code | ML system design | Not allowed | Hard |
| [Q13](#q13) | Researchers use a large LLM grader to label model behavior on post-training... | Design | ML system design | Not allowed | Hard |
| [Q14](#q14) | Design the serving system for a suite of 30 behavior classifiers that score... | Design | ML system design | Not allowed | Hard |
| [Q15](#q15) | You have a corpus of 100 million unlabeled conversations and a budget of 2,000... | Design | ML system design | Not allowed | Hard |
| [Q16](#q16) | Walk me through a classifier you took from an open-ended research question to... | Design | Project deep dive | Not allowed | Medium |
| [Q17](#q17) | Tell me about a time an AI agent's output looked right but was wrong in ML or... | Behavioral | Hiring manager and behavioral | Not allowed | Medium |

### General coding (no AI, as at OpenAI's reported general coding screen)

<a id="q1"></a>

#### Q1. (General coding screen, no AI, as at OpenAI) This job scheduler sends batches to a rate-limited classifier endpoint. Find the concurrency and rate-limit bugs, fix them, write tests that prove the fix, and report elapsed time and success rate.

Round: Technical screen, general coding. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: threads, locks, sliding-window rate limiting.

```python
import threading, time

class RateLimiter:
    """At most `rate` calls per `per` seconds (sliding window)."""
    def __init__(self, rate, per, clock=time.monotonic):
        self.rate, self.per, self.clock = rate, per, clock
        self.stamps = []
        self.lock = threading.Lock()

    def try_acquire(self):
        now = self.clock()
        self.stamps = [t for t in self.stamps if now - t <= self.per]
        if len(self.stamps) <= self.rate:
            self.stamps.append(now)
            return True
        return False

class Scheduler:
    def __init__(self, limiter, workers=4):
        self.queue, self.limiter, self.workers = [], limiter, workers
        self.results, self.lock = {}, threading.Lock()

    def submit(self, job_id, fn):
        self.queue.append((job_id, fn))

    def _worker(self):
        while self.queue:
            job_id, fn = self.queue.pop(0)
            if not self.limiter.try_acquire():
                self.queue.append((job_id, fn))
                continue
            with self.lock:
                self.results[job_id] = fn()

    def run(self):
        ts = [threading.Thread(target=self._worker) for _ in range(self.workers)]
        for t in ts: t.start()
        for t in ts: t.join()
        return self.results
```

<details>
<summary>Show answer</summary>

Task: list each defect with its symptom, fix them, and add tests plus timing and success-rate output.

What they grade: finding races by reading the code; tests that would fail on the old code; a fix that keeps the workers parallel.

Approach: read the shared state first. Five defects:

1. try_acquire reads and writes stamps without the lock, so two threads can both see a free slot. Hold the lock for the whole check-and-append.
2. len(stamps) <= rate admits rate + 1 calls per window. Use <.
3. now - t <= per keeps a stamp that is exactly one window old, so the boundary is off by one in the other direction. Use < so a slot frees at exactly per seconds.
4. while self.queue then pop(0) is check-then-act: another worker can empty the list between the two, raising IndexError. A queue.Queue with get_nowait fixes it.
5. fn() runs while holding the results lock, so the four workers run one job at a time. An exception in fn also kills the worker and loses the job silently. Run fn outside the lock, catch exceptions, record them as failures.

A denied job is re-queued in a busy loop that burns CPU. The fix returns how long to wait, and the worker sleeps that long.

Alternatives: a token bucket allows short bursts and needs O(1) memory; the sliding window is exact, and with a small rate the O(rate) list costs nothing. I keep the window because the spec says "per second" and the endpoint enforces a hard cap.

Code:

```python
import queue, threading, time


class RateLimiter:
    def __init__(self, rate, per, clock=time.monotonic):
        self.rate, self.per, self.clock = rate, per, clock
        self.stamps = []
        self.lock = threading.Lock()

    def try_acquire(self):
        """Return 0.0 if acquired, else the seconds to wait before retrying."""
        with self.lock:
            now = self.clock()
            self.stamps = [t for t in self.stamps if now - t < self.per]
            if len(self.stamps) < self.rate:
                self.stamps.append(now)
                return 0.0
            return self.stamps[0] + self.per - now


class Scheduler:
    def __init__(self, limiter, workers=4, sleep=time.sleep):
        self.q, self.limiter, self.workers, self.sleep = queue.Queue(), limiter, workers, sleep
        self.results, self.errors = {}, {}
        self.lock = threading.Lock()

    def submit(self, job_id, fn):
        self.q.put((job_id, fn))

    def _worker(self):
        while True:
            try:
                job_id, fn = self.q.get_nowait()
            except queue.Empty:
                return
            wait = self.limiter.try_acquire()
            while wait > 0:
                self.sleep(wait)
                wait = self.limiter.try_acquire()
            try:
                out = fn()
                with self.lock:
                    self.results[job_id] = out
            except Exception as e:
                with self.lock:
                    self.errors[job_id] = repr(e)

    def run(self):
        start = time.monotonic()
        ts = [threading.Thread(target=self._worker) for _ in range(self.workers)]
        for t in ts:
            t.start()
        for t in ts:
            t.join()
        n = len(self.results) + len(self.errors)
        return {"elapsed_s": time.monotonic() - start,
                "success_rate": len(self.results) / n if n else 1.0}


t = [0.0]
lim = RateLimiter(3, 1.0, clock=lambda: t[0])
assert [lim.try_acquire() for _ in range(3)] == [0.0, 0.0, 0.0]
assert lim.try_acquire() == 1.0          # the 4th call in the window must wait
t[0] = 1.0
assert lim.try_acquire() == 0.0          # a slot frees exactly one window later

s = Scheduler(RateLimiter(1000, 1.0), workers=4)
for i in range(8):
    s.submit(i, lambda i=i: (time.sleep(0.05), i)[1])
s.submit("bad", lambda: 1 / 0)
stats = s.run()
assert sorted(s.results) == list(range(8)) and "bad" in s.errors
assert stats["elapsed_s"] < 0.3, stats   # parallel: about 2 rounds of 50 ms, not 8
assert abs(stats["success_rate"] - 8 / 9) < 1e-9

s2 = Scheduler(RateLimiter(5, 0.2), workers=4)
for i in range(10):
    s2.submit(i, lambda i=i: i)
assert s2.run()["elapsed_s"] >= 0.19 and len(s2.results) == 10   # cap honoured
print("q1 ok")
```

Verify: the injected clock tests the boundary exactly; the timing test fails on the old code because the lock serialized jobs; the failing job no longer kills a worker.

Pitfalls: fix races with locks and a thread-safe queue, since an added sleep only hides them; test the limiter with an injected clock so boundary tests are exact; make a denied worker sleep for the returned wait so the re-queue loop stops spinning.

Follow-ups: make it fair across tenants; retry failed jobs with backoff and a cap; expose queue depth and p95 wait as metrics.

Why this is likely: a first-hand OpenAI MLE phone screen report describes exactly this format (a buggy Python job scheduler with a rate limiter, then writing tests and measuring time and success rate). Medium confidence.

</details>

<a id="q2"></a>

#### Q2. (General coding screen, no AI, as at OpenAI) Simulate infection spread on a grid of plants in parts: first the number of days until spread stops, then return -1 if some plant is never infected, then add recovery with immunity after r days.

Round: Technical screen, general coding. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: multi-source BFS, simultaneous-update simulation.
Related practice: [Rotting Oranges](https://leetcode.com/problems/rotting-oranges/) (Medium), [Game of Life](https://leetcode.com/problems/game-of-life/) (Medium)

Spec given in the pad:

```text
grid: list of equal-length strings
  "."  empty cell, never changes
  "H"  healthy plant
  "I"  infected plant
  "R"  recovered plant (part 3), immune, does not spread
Each day, all updates happen at once:
  a healthy plant with at least one infected 4-neighbour becomes infected
Part 1: return the number of days until no new infections happen
Part 2: return -1 if any healthy plant is never infected
Part 3: an infected plant recovers after r days of infection and becomes "R";
        return (days until no infected plants remain, final grid)
Part 4 (if time): a plant with K or more infected neighbours dies instead
```

<details>
<summary>Show answer</summary>

Task: one simulation function that covers parts 1 to 3, with tests that pin the day-counting rules.

What they grade: simultaneous updates (no plant infected today spreads today); clean extension from part to part; complexity; edge cases such as no infected plants or walls of empty cells.

Approach: keep the set of currently infected cells with their infection age, not the whole grid. Each day, compute the new infections from the infected set at the start of the day, then age the infected plants and recover those that reached r, then add the new ones with age 0. Computing new before mutating is what makes the update simultaneous; mutating the grid while scanning is the classic bug that lets infection travel several cells in one day.

Part 1 without recovery stops on the first day with no new infections. Part 2 checks the final grid for any "H". Part 3 keeps going until the infected set is empty, because recoveries still change the grid after spreading stops.

Alternatives: a plain multi-source BFS answers parts 1 and 2 in O(cells) as the largest distance from any infected cell, but it cannot express recovery, so I would mention it and still write the day-stepping version that extends to parts 3 and 4. Stepping is O(days x infected cells), which is at most O(cells x r) with recovery.

Code:

```python
DIRS = ((1, 0), (-1, 0), (0, 1), (0, -1))


def simulate(grid, recover_after=None):
    rows, cols = len(grid), len(grid[0])
    state = [list(r) for r in grid]
    age = {(i, j): 0 for i in range(rows) for j in range(cols) if state[i][j] == "I"}
    day = 0
    while age:
        new = {(i + di, j + dj) for (i, j) in age for di, dj in DIRS
               if 0 <= i + di < rows and 0 <= j + dj < cols
               and state[i + di][j + dj] == "H"}
        if not new and recover_after is None:
            break
        day += 1
        if recover_after is not None:
            for cell in list(age):
                age[cell] += 1
                if age[cell] >= recover_after:
                    state[cell[0]][cell[1]] = "R"
                    del age[cell]
        for (a, b) in new:
            state[a][b] = "I"
            age[(a, b)] = 0
    return day, ["".join(r) for r in state]


def days_to_infect_all(grid):
    days, final = simulate(grid)
    return -1 if any("H" in r for r in final) else days


assert days_to_infect_all(["IHH", "HHH", "HHI"]) == 2
assert days_to_infect_all(["I.H"]) == -1          # wall of empty cells
assert days_to_infect_all(["..", ".."]) == 0      # nothing to infect
assert days_to_infect_all(["IHHH"]) == 3          # one cell per day, not all at once
assert simulate(["IHH"], recover_after=1) == (3, ["RRR"])
assert simulate(["IHHH"], recover_after=2) == (5, ["RRRR"])
assert simulate(["HIH", "H.H"], recover_after=1) == (3, ["RRR", "R.R"])
print("q2 ok")
```

Verify: a one-row grid checks one cell per day; the wall checks part 2; recovery tests check that the day count includes the final recoveries.

Pitfalls: compute each day's new infections before changing the grid; stop the count on the last day that changed something; keep "R" cells immune.

Follow-ups: part 4 (K infected neighbours kill a plant after D days); then choosing a row or column to burn to minimize deaths, where greedy fails and you need a bounded search.

Why this is likely: a vendor aggregation of 242 OpenAI reports counts 48 mentions of infection-spread grids, the 1point3acres MLE index lists it for phone screens, and one PracHub MLE onsite added a burning part. Medium confidence.

</details>

<a id="q3"></a>

#### Q3. (General coding screen, no AI, as at OpenAI) Build an allocator for a serving pool of n memory slots: allocate(size, owner) returns the first fitting start slot or -1, release(owner) frees all of an owner's blocks. Then switch to best fit and show a case where it avoids a failure.

Round: Technical screen, general coding. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: free lists, interval merging, fragmentation.
Related practice: [Design Memory Allocator](https://leetcode.com/problems/design-memory-allocator/) (Medium)

Spec given in the pad:

```text
class Allocator:
    def __init__(self, n): ...                  # slots 0..n-1, all free
    def allocate(self, size, owner) -> int: ... # contiguous block, lowest start that fits; -1 if none
    def release(self, owner) -> int: ...        # free every block of owner, return slots freed
Constraints:
    n up to 100000, up to 10000 calls
    an owner may hold several blocks
    released neighbours must merge, so later large requests can fit
Part 2: add policy="best": choose the smallest hole that fits (lowest start on ties)
Part 3 (discussion): how does this relate to paged KV-cache memory in an inference server?
```

<details>
<summary>Show answer</summary>

Task: a free-list allocator with merging, first fit and best fit, plus a test that shows the difference.

What they grade: keeping the free list sorted and merged; O(holes) operations instead of scanning every slot; a concrete fragmentation example; a clear policy tradeoff.

Approach: store free space as a sorted list of (start, length) holes, and each owner's blocks in a dict. allocate scans the holes once: first fit takes the first hole that fits, best fit takes the smallest. Splitting a hole leaves the remainder in place, so the list stays sorted. release inserts the owner's blocks with bisect and then merges adjacent holes in one pass.

The naive version keeps an array of n owner ids and scans it per call, O(n) per allocate: 100,000 x 10,000 = 1e9 slot checks in the worst case, too slow in Python. So the hole list is worth the extra code: O(holes) per allocate, O(holes) per release.

Alternatives: best fit keeps large holes intact for large requests but leaves tiny unusable slivers; first fit is faster and tends to cluster allocations at the start. A buddy allocator gives O(log n) operations and little external fragmentation, at the cost of internal waste from rounding requests up to powers of two. For the discussion part: paged attention avoids the problem altogether by allocating fixed-size pages that need not be contiguous, which is why inference servers use it for KV caches.

Code:

```python
import bisect


class Allocator:
    def __init__(self, n, policy="first"):
        self.policy = policy
        self.free = [(0, n)]        # sorted, merged (start, length)
        self.owned = {}

    def allocate(self, size, owner):
        fits = [(i, s, l) for i, (s, l) in enumerate(self.free) if l >= size]
        if not fits:
            return -1
        if self.policy == "first":
            i, s, l = fits[0]
        else:
            i, s, l = min(fits, key=lambda f: (f[2], f[1]))
        if l == size:
            self.free.pop(i)
        else:
            self.free[i] = (s + size, l - size)
        self.owned.setdefault(owner, []).append((s, size))
        return s

    def release(self, owner):
        blocks = self.owned.pop(owner, [])
        for b in blocks:
            bisect.insort(self.free, b)
        merged = []
        for s, l in self.free:
            if merged and merged[-1][0] + merged[-1][1] == s:
                merged[-1] = (merged[-1][0], merged[-1][1] + l)
            else:
                merged.append((s, l))
        self.free = merged
        return sum(l for _, l in blocks)


def scenario(policy):
    a = Allocator(10, policy)
    assert a.allocate(3, "A") == 0 and a.allocate(2, "B") == 3 and a.allocate(4, "C") == 5
    assert a.release("A") == 3                  # holes: (0,3) and (9,1)
    small = a.allocate(1, "D")
    return small, a.allocate(3, "E")

assert scenario("first") == (0, -1)            # first fit splits the big hole, then fails
assert scenario("best") == (9, 0)              # best fit uses the sliver, big request fits

a = Allocator(6)
assert [a.allocate(1, o) for o in "xyxz"] == [0, 1, 2, 3]
assert a.release("y") == 1 and a.release("x") == 2
assert a.free == [(0, 3), (4, 2)]              # 0,1,2 merged into one hole
assert a.allocate(3, "w") == 0 and a.release("missing") == 0
print("q3 ok")
```

Verify: merge of three adjacent holes, releasing an unknown owner, exact-fit removal, and the first fit versus best fit scenario.

Pitfalls: merge adjacent holes on every release, so large requests fit when total free space allows; scan holes, which are few, rather than slots; keep the free list sorted after release.

Follow-ups: make allocate O(log n) with a balanced tree keyed by hole size; add compaction; explain how paging changes the picture.

Why this is likely: an MLE candidate reported a malloc question (first fit, then best fit) in an OpenAI phone screen, and design-memory-allocator tops the crowd-reported OpenAI list for the last six months. Medium confidence.

</details>

### ML coding: labels, classifiers and calibration

<a id="q4"></a>

#### Q4. (ML coding screen, AI policy unknown, so ask your recruiter) A binary classifier is trained on rows labeled by 5 annotators of uneven quality, 3 annotators per item. The baseline treats every row as an independent example with a random row split. Improve the labels and the evaluation, and show the gain.

Round: Technical screen, ML coding. AI policy: Unknown. Type: Build. Difficulty: Hard. Topic: label aggregation, annotator reliability, leakage.

```text
train.csv columns: item_id, text, annotator_id, label (0 or 1)
  about 30% of items are positive
  each item_id appears 3 times, once per annotator who labeled it
baseline.py:
  df = pd.read_csv("train.csv")
  X_tr, X_te, y_tr, y_te = train_test_split(df.text, df.label, test_size=0.2)
  model = make_pipeline(TfidfVectorizer(), LogisticRegression())
  model.fit(X_tr, y_tr)
  print("accuracy", model.score(X_te, y_te))      # reported: 0.81
You may change the labels, the split and the training data. You may not label more data.
There is a small gold set (200 items labeled by experts) you may use for evaluation only.
```

<details>
<summary>Show answer</summary>

Task: fix the evaluation first, then improve the training labels, and report the gain with honest uncertainty.

What they grade: spotting leakage before touching the model; estimating annotator reliability without ground truth; one change at a time; a trusted evaluation.

Approach: the 0.81 is not trustworthy for two reasons. The random row split puts copies of the same item (same text) in train and test, so the model is partly scored on memorized text. And the test labels are themselves noisy single votes, so a better model can look worse. Fix both before modelling: split by item_id, and evaluate on the expert gold set.

Then the labels. Step 1: majority vote of the 3 labels per item, one training row per item. Step 2: estimate each annotator's accuracy and weight votes. With 5 annotators, the one-coin Dawid-Skene model works: alternate between item posteriors and annotator accuracies (EM), starting from vote shares. Reliable annotators then outvote two weak ones. Step 3: train on the posterior as a soft label (or as a sample weight) so ambiguous items count less.

Alternatives: dropping the two worst annotators loses about 40% of the labels and leaves some items with one label; confident learning (find examples the model confidently disagrees with) helps later, but it needs a model first. EM is cheap, needs no extra data, and gives per-annotator accuracy you can report back to the labeling team.

Code (standard library; in the room you would do the same with pandas):

```python
import math, random, zlib
from collections import Counter, defaultdict


def make_data(n_items=400, seed=0):
    rng = random.Random(seed)
    acc = {"a1": 0.95, "a2": 0.9, "a3": 0.85, "a4": 0.6, "a5": 0.55}
    truth, rows = {}, []
    for item in range(n_items):
        y = int(rng.random() < 0.3)
        truth[item] = y
        for ann in rng.sample(sorted(acc), 3):
            rows.append((item, ann, y if rng.random() < acc[ann] else 1 - y))
    return truth, rows, acc


def majority(rows):
    votes = defaultdict(list)
    for item, _, label in rows:
        votes[item].append(label)
    return {i: int(2 * sum(v) > len(v)) for i, v in votes.items()}


def one_coin_em(rows, iters=20):
    by_item = defaultdict(list)
    for item, ann, label in rows:
        by_item[item].append((ann, label))
    post = {i: sum(l for _, l in v) / len(v) for i, v in by_item.items()}
    for _ in range(iters):
        agree, total = Counter(), Counter()
        for i, v in by_item.items():
            for ann, label in v:
                agree[ann] += post[i] if label == 1 else 1 - post[i]
                total[ann] += 1
        acc = {a: min(max((agree[a] + 1) / (total[a] + 2), 0.01), 0.99) for a in total}
        prior = sum(post.values()) / len(post)
        for i, v in by_item.items():
            l1, l0 = math.log(prior), math.log(1 - prior)
            for ann, label in v:
                l1 += math.log(acc[ann] if label == 1 else 1 - acc[ann])
                l0 += math.log(acc[ann] if label == 0 else 1 - acc[ann])
            post[i] = 1 / (1 + math.exp(l0 - l1))
    return post, acc


def split_by_item(item_ids, test_frac=0.2):
    test = {i for i in item_ids if zlib.crc32(str(i).encode()) % 100 < 100 * test_frac}
    return set(item_ids) - test, test


truth, rows, true_acc = make_data()
maj = majority(rows)
post, est_acc = one_coin_em(rows)
maj_ok = sum(maj[i] == truth[i] for i in truth) / len(truth)
em_ok = sum(int(post[i] > 0.5) == truth[i] for i in truth) / len(truth)
assert em_ok > maj_ok, (em_ok, maj_ok)
assert all(abs(est_acc[a] - true_acc[a]) < 0.1 for a in true_acc), est_acc
train, test = split_by_item(truth)
assert not train & test and len(test) > 0
print(f"q4 ok: label accuracy majority {maj_ok:.3f}, EM {em_ok:.3f}")
```

Verify: on simulated annotators with known accuracy, EM recovers each accuracy within 0.1 and beats majority vote on label accuracy; the item split has no overlap. On the real task, report the gold-set metric for each change, with the spread across 3 to 5 seeds.

Pitfalls: keep the gold set for evaluation only; report a gain only when it is larger than the seed-to-seed spread; keep disputed items with soft labels, because they are the hard cases the classifier most needs.

Follow-ups: what if annotator errors depend on the class (two-coin model)? What if one annotator labels 80% of the data? How do you report bias in the gold set itself?

Why this is likely: reported on PracHub's question page and in a 1point3acres MLE report, and listed in PracHub's MLE guide (an aggregation of 16 reports); this job asks for experience "working with imperfect labels". Medium confidence.

</details>

<a id="q5"></a>

#### Q5. (ML coding screen, AI policy unknown, so ask your recruiter) Implement 1-nearest-neighbor classification with no Python loop over training points, then rewrite it as a neural network forward pass and bound its memory for large query batches.

Round: Technical screen, ML coding. AI policy: Unknown. Type: Concept plus code. Difficulty: Medium. Topic: vectorization, distance expansion, memory.

```text
Inputs
  X_train: n x d float array     y_train: n ints in [0, C)
  X_query: m x d float array
Part 1: predict(X_query) -> m labels, Euclidean distance, ties go to the lowest index
        no Python loop over n (a loop over query chunks is fine)
Part 2: express the same predictor as layers: linear -> hard max -> linear
        give the weight and bias of each layer in terms of X_train and y_train
Part 3: n = 1,000,000 and m = 10,000 with d = 768 in float32.
        Estimate peak memory of the naive version and fix it.
```

<details>
<summary>Show answer</summary>

Task: a vectorized 1-NN, its forward-pass form, and a memory fix.

What they grade: the distance expansion; seeing argmin of a distance as argmax of a linear score; memory arithmetic; tie and round-off handling.

Approach: expand the squared distance: |q - x|^2 = |q|^2 - 2 q.x + |x|^2. The |q|^2 term is the same for every training point, so argmin over x of the distance equals argmax over x of q.x - 0.5|x|^2. In NumPy that is one matmul: scores = Xq @ Xtr.T + b with b = -0.5 * (Xtr * Xtr).sum(1), then argmax(1).

As layers: layer 1 is linear with weight X_train transposed (d x n) and bias b; then a hard max (one-hot of the argmax, the limit of a softmax with temperature going to 0); layer 2 is linear with weight Y, the n x C one-hot label matrix. one_hot(argmax) @ Y returns the label's one-hot row.

Numbers: the naive version broadcasts (m, n, d) differences: 1e4 x 1e6 x 768 x 4 bytes is about 30.7 TB. The matmul form still builds an m x n score matrix: 1e4 x 1e6 x 4 bytes = 40 GB. Chunk the queries: 256 queries at a time is 1 GB of scores. An approximate index (IVF or HNSW) is the alternative when exact search is too slow; exact chunked search wins when n fits in memory and you need exact answers for an eval.

Pitfalls of the expansion: computed distances can come out slightly negative from round-off, so clamp at 0 if you report distances; and float32 cancellation can reorder near-ties, so compute in float64 when ties matter.

Code (pure Python version of the same math so it runs anywhere; the NumPy lines are in the comments):

```python
import random


def matmul(A, B):
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(row, col)) for col in Bt] for row in A]


def nn_forward(Xq, Xtr, ytr, n_classes, chunk=2):
    W = [list(c) for c in zip(*Xtr)]                       # d x n   (Xtr.T)
    b = [-0.5 * sum(x * x for x in row) for row in Xtr]    # n       (-0.5 * (Xtr*Xtr).sum(1))
    Y = [[1.0 if y == c else 0.0 for c in range(n_classes)] for y in ytr]   # n x C
    out = []
    for s in range(0, len(Xq), chunk):                     # bounded memory per chunk
        for row in matmul(Xq[s:s + chunk], W):             # chunk x n scores
            z = [v + bj for v, bj in zip(row, b)]
            j = max(range(len(z)), key=lambda k: (z[k], -k))      # hard max, low index wins
            out.append(max(range(n_classes), key=lambda c: Y[j][c]))   # one_hot(j) @ Y
    return out


def brute(Xq, Xtr, ytr):
    preds = []
    for q in Xq:
        d = [sum((a - b) * (a - b) for a, b in zip(q, x)) for x in Xtr]
        preds.append(ytr[min(range(len(d)), key=lambda k: (d[k], k))])
    return preds


rng = random.Random(1)
Xtr = [[rng.gauss(0, 1) for _ in range(5)] for _ in range(60)]
ytr = [rng.randrange(3) for _ in range(60)]
Xq = [[rng.gauss(0, 1) for _ in range(5)] for _ in range(25)]
assert nn_forward(Xq, Xtr, ytr, 3) == brute(Xq, Xtr, ytr)
assert nn_forward([[1.0, 1.0]], [[1.0, 1.0], [1.0, 1.0]], [2, 0], 3) == [2]   # tie: lowest index
assert nn_forward(Xq, Xtr, ytr, 3, chunk=7) == nn_forward(Xq, Xtr, ytr, 3, chunk=25)
print("q5 ok")
```

Verify: equality with brute force on random data, a duplicate-point tie, and identical results for different chunk sizes.

Follow-ups: replace the hard max with a softmax at temperature T (soft nearest neighbor) and say what T does; k-NN with majority vote; Manhattan distance, which has no matmul expansion.

Why this is likely: "vectorize one-nearest-neighbor and express it as a neural forward pass" appears in an OpenAI MLE Glassdoor review and in aggregated MLE reports. Medium confidence.

</details>

<a id="q6"></a>

#### Q6. (ML debugging, no AI reported; seen in an OpenAI MLE phone screen) This attention-pooling text classifier trains, but loss stays near log(C) and a sample's prediction changes when other samples in its batch change. Find every bug and prove the fixes with tests.

Round: Onsite ML coding and debugging. AI policy: Not allowed. Type: Debug. Difficulty: Hard. Topic: masking, softmax axes, scaling, loss on logits.

```python
class PoolClassifier(nn.Module):
    def __init__(self, vocab, d, n_classes):
        super().__init__()
        self.emb = nn.Embedding(vocab, d)
        self.q = nn.Parameter(torch.randn(d))
        self.head = nn.Linear(d, n_classes)

    def forward(self, tokens, pad_mask):        # tokens [B, T]; pad_mask [B, T], True = real token
        h = self.emb(tokens)                     # [B, T, d]
        scores = h @ self.q / h.shape[-1]        # [B, T]
        scores = scores + pad_mask * -1e4
        w = scores.softmax(dim=0)
        pooled = (w.unsqueeze(-1) * h).sum(1)    # [B, d]
        return self.head(pooled)

def train_step(model, opt, tokens, pad_mask, labels):
    logits = model(tokens, pad_mask)
    loss = F.cross_entropy(logits.softmax(-1), labels)
    loss.backward()
    opt.step()
    return loss.item()
```

<details>
<summary>Show answer</summary>

Task: name each bug, tie it to a symptom, fix it, and write invariance tests.

What they grade: reading tensor shapes; linking symptoms to causes; tests that check properties (padding invariance, batch independence) rather than one number.

Approach: walk the shapes line by line.

1. softmax(dim=0) normalizes across the batch, not across tokens. That is why one sample's output depends on its batch mates. Use dim=-1.
2. pad_mask * -1e4 pushes down the real tokens, because the mask is True for real tokens. Mask the padding instead: scores.masked_fill(~pad_mask, float("-inf")). A row with no real tokens then gives NaN in any dtype, so drop empty rows or fill with torch.finfo(scores.dtype).min, which keeps the row finite.
3. Dividing by d instead of sqrt(d) flattens the attention: with d = 256 the scores shrink 16 times too much and pooling becomes a near-uniform mean.
4. cross_entropy already applies log-softmax. Passing probabilities applies softmax twice: the inputs lie in [0, 1], so even a perfect one-hot prediction has loss log(C + e - 1) - 1 (0.55 for C = 3, against log 3 = 1.10), and the gradients are tiny, so training stalls near log(C).
5. No opt.zero_grad(), so gradients accumulate across steps and the effective learning rate keeps growing.

Alternatives for the pooling: mean pooling over real tokens is simpler and a fine baseline; a CLS token from a pretrained encoder usually wins on quality. Attention pooling sits in between at almost no extra cost, so keep it, fixed.

Code (a pure-Python reference of the fixed forward pass plus the tests you would write in PyTorch):

```python
import math, random


def softmax(xs):
    m = max(xs)
    e = [math.exp(x - m) for x in xs]
    s = sum(e)
    return [v / s for v in e]


def forward(h, mask, q, W, b):
    d = len(q)
    scores = [sum(a * c for a, c in zip(tok, q)) / math.sqrt(d) if real else -math.inf
              for tok, real in zip(h, mask)]
    w = softmax(scores)
    pooled = [sum(w[t] * h[t][k] for t in range(len(h))) for k in range(d)]
    return [sum(p * x for p, x in zip(pooled, row)) + bk for row, bk in zip(W, b)]


def cross_entropy(logits, y):
    m = max(logits)
    return m + math.log(sum(math.exp(v - m) for v in logits)) - logits[y]


rng = random.Random(0)
d, C = 4, 3
q = [rng.gauss(0, 1) for _ in range(d)]
W = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(C)]
b = [0.0] * C
h = [[rng.gauss(0, 1) for _ in range(d)] for _ in range(5)]
base = forward(h, [True] * 5, q, W, b)
padded = h + [[rng.gauss(0, 9) for _ in range(d)] for _ in range(3)]
assert all(abs(x - y) < 1e-12 for x, y in zip(base, forward(padded, [True] * 5 + [False] * 3, q, W, b)))

big = forward([[1e4 * v for v in tok] for tok in h], [True] * 5, q, W, b)   # no overflow
assert all(math.isfinite(v) for v in big)

assert cross_entropy([10.0, 0.0, 0.0], 0) < 1e-3                 # loss on logits
assert cross_entropy(softmax([10.0, 0.0, 0.0]), 0) > 0.5         # double softmax stays high


def buggy_batch_weights(batch_scores):                           # softmax over dim=0
    cols = list(zip(*batch_scores))
    return [list(r) for r in zip(*[softmax(list(c)) for c in cols])]

a = buggy_batch_weights([[1.0, 2.0], [0.0, 0.0]])[0]
b2 = buggy_batch_weights([[1.0, 2.0], [5.0, 5.0]])[0]
assert a != b2                    # sample 0 changes when sample 1 changes: the reported symptom
print("q6 ok")
```

Verify: padding invariance with garbage in the pad rows, batch independence, finite outputs with huge scores, and a loss that can approach zero.

Pitfalls: keep reading after the first bug, since there are five; in any dtype, handle rows that are all padding when you mask with -inf; test invariances as well as a falling loss.

Follow-ups: overfit a batch of 8 as a smoke test; add a KV cache to a causal version; what changes under mixed precision.

Why this is likely: one first-hand OpenAI MLE report (PracHub) describes debugging a miniGPT and then adding a KV cache; here it is framed around a classifier. Medium confidence.

</details>

<a id="q7"></a>

#### Q7. (Onsite ML coding, no AI, as at OpenAI's reported onsite) Implement the forward and backward pass of Y = XW from a skeleton, prove the gradients with a finite-difference check, then derive what each device computes and communicates when X is sharded by rows and when W is sharded by columns.

Round: Onsite ML coding and debugging. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: backprop, gradient checking, data and tensor parallelism.

```text
def forward(X, W):            # X: B x d_in, W: d_in x d_out
    ...                       # return Y: B x d_out
def backward(X, W, dY):       # dY = dLoss/dY, shape B x d_out
    ...                       # return dX (B x d_in), dW (d_in x d_out)
def grad_check(f, X, W, eps=1e-6): ...   # compare analytic and numeric gradients
Part 2: 2 devices. (a) X split by rows (data parallel). (b) W split by columns (tensor parallel).
        For each: what does each device compute, and which collective gives the full result?
```

<details>
<summary>Show answer</summary>

Task: correct gradients, a numeric check that would catch a transpose bug, and the sharding derivation.

What they grade: getting dX = dY W^T and dW = X^T dY with the right shapes; a gradient check that perturbs both inputs; naming the collective in each sharding case.

Approach: for Y = XW, element Y[b][j] = sum_k X[b][k] W[k][j]. Differentiating gives dX[b][k] = sum_j dY[b][j] W[k][j], which is dY W^T, and dW[k][j] = sum_b X[b][k] dY[b][j], which is X^T dY. Check shapes: dY W^T is (B x d_out)(d_out x d_in) = B x d_in, and X^T dY is d_in x d_out. To test, use a scalar loss L = sum(Y * G) with a fixed random G, so dY = G, and compare each analytic entry with (L(w + eps) - L(w - eps)) / (2 eps).

Sharding works like this. (a) Rows of X on two devices, W replicated: each device computes its own rows of Y and dX locally; dW = X1^T dY1 + X2^T dY2, so each device computes a partial dW and an all-reduce sums them. That is data parallelism. (b) Columns of W split into W1 and W2: each device computes its slice of Y, no communication in the forward pass; dX = dY1 W1^T + dY2 W2^T needs an all-reduce, and each dW slice stays local. That is Megatron-style column parallelism.

Alternatives: in case (b), a row-parallel split of W instead needs an all-reduce in the forward pass; pairing column-parallel then row-parallel layers needs only one all-reduce in the forward pass and one in the backward pass per pair, which is why MLP blocks use that pattern.

Code:

```python
import random


def matmul(A, B):
    Bt = list(zip(*B))
    return [[sum(a * b for a, b in zip(r, c)) for c in Bt] for r in A]


def T(A):
    return [list(r) for r in zip(*A)]


def forward(X, W):
    return matmul(X, W)


def backward(X, W, dY):
    return matmul(dY, T(W)), matmul(T(X), dY)


def loss(X, W, G):
    return sum(y * g for yr, gr in zip(forward(X, W), G) for y, g in zip(yr, gr))


rng = random.Random(0)
B, din, dout = 3, 4, 2
X = [[rng.gauss(0, 1) for _ in range(din)] for _ in range(B)]
W = [[rng.gauss(0, 1) for _ in range(dout)] for _ in range(din)]
G = [[rng.gauss(0, 1) for _ in range(dout)] for _ in range(B)]
dX, dW = backward(X, W, G)
eps = 1e-6
for M, dM in ((X, dX), (W, dW)):
    for i in range(len(M)):
        for j in range(len(M[0])):
            old = M[i][j]
            M[i][j] = old + eps; up = loss(X, W, G)
            M[i][j] = old - eps; down = loss(X, W, G)
            M[i][j] = old
            assert abs((up - down) / (2 * eps) - dM[i][j]) < 1e-6

# (a) rows of X sharded: partial dW per device, all-reduce = sum
dW1 = backward(X[:2], W, G[:2])[1]
dW2 = backward(X[2:], W, G[2:])[1]
assert all(abs(a + b - c) < 1e-12 for r1, r2, r in zip(dW1, dW2, dW) for a, b, c in zip(r1, r2, r))

# (b) columns of W sharded: partial dX per device, all-reduce = sum
W1, W2 = [r[:1] for r in W], [r[1:] for r in W]
G1, G2 = [r[:1] for r in G], [r[1:] for r in G]
dX1, dX2 = backward(X, W1, G1)[0], backward(X, W2, G2)[0]
assert all(abs(a + b - c) < 1e-12 for r1, r2, r in zip(dX1, dX2, dX) for a, b, c in zip(r1, r2, r))
print("q7 ok")
```

Verify: the finite-difference check covers every entry of X and W; both sharding identities are tested against the unsharded gradients.

Pitfalls: use a random G in the check loss so a transposed gradient shows up; check dX as well as dW; remember that data parallel all-reduces bias gradients too.

Follow-ups: the backward pass of a prefix sum, and how a Hillis-Steele scan parallelizes it; memory of activations kept for backward.

Why this is likely: first-hand OpenAI MLE reports describe a matmul forward and backward question from a skeleton, one with a sharded matmul derivation first. Medium confidence.

</details>

<a id="q8"></a>

#### Q8. (ML coding screen, AI policy unknown, so ask your recruiter) The team's eval script reports only accuracy for a 3-class behavior classifier. Add expected calibration error, fit temperature scaling on a validation split, and show calibration improves on a separate test split while accuracy stays the same.

Round: Technical screen, ML coding. AI policy: Unknown. Type: Build. Difficulty: Medium. Topic: calibration, ECE, temperature scaling, numerical stability.

```python
# eval_report.py (current)
import json

def load(path):
    rows = [json.loads(l) for l in open(path)]
    return [r["logits"] for r in rows], [r["label"] for r in rows]

def accuracy(logits, labels):
    hits = 0
    for z, y in zip(logits, labels):
        hits += int(max(range(len(z)), key=z.__getitem__) == y)
    return hits / len(labels)

if __name__ == "__main__":
    logits, labels = load("heldout.jsonl")     # 3 classes: none, mild, strong
    print("accuracy", accuracy(logits, labels))
```

<details>
<summary>Show answer</summary>

Task: ECE with fixed bins, a temperature fitted on validation only, and a before and after table on test.

What they grade: a stable log-softmax; correct binning, including confidence 1.0; never fitting on the test split; knowing temperature scaling keeps the argmax.

Approach: ECE groups predictions by confidence (the max probability) into equal-width bins and averages |accuracy - confidence| weighted by bin size. Confidence 1.0 must go into the last bin, not one past it. Temperature scaling divides all logits by one scalar T fitted to minimize negative log-likelihood on validation. Since dividing by a positive T keeps the order of the logits, accuracy cannot change; only the confidences move. Overconfident models get T > 1.

Fit T with a one-dimensional search: NLL in T is smooth, so a grid from 0.25 to 5 followed by a finer grid is robust and needs no optimizer. Compute log-softmax as z - max(z) - log(sum(exp(z - max(z)))) to avoid overflow on large logits.

Alternatives: vector or matrix scaling (per-class parameters) fits more but can overfit a small validation set and can change predictions; isotonic regression is flexible but needs more data per class. For a classifier whose scores feed research dashboards, one parameter that cannot change decisions is the safe default; report ECE per slice as well, because a global ECE can hide a badly calibrated language or model version.

Code:

```python
import math, random


def log_softmax(z):
    m = max(z)
    lse = m + math.log(sum(math.exp(v - m) for v in z))
    return [v - lse for v in z]


def nll(logits, labels, t):
    return -sum(log_softmax([v / t for v in z])[y] for z, y in zip(logits, labels)) / len(labels)


def ece(logits, labels, t=1.0, n_bins=15):
    bins = [[0, 0.0, 0.0] for _ in range(n_bins)]
    for z, y in zip(logits, labels):
        p = [math.exp(v) for v in log_softmax([v / t for v in z])]
        conf = max(p)
        k = min(int(conf * n_bins), n_bins - 1)      # conf == 1.0 goes in the last bin
        bins[k][0] += 1
        bins[k][1] += conf
        bins[k][2] += int(p.index(conf) == y)
    n = len(labels)
    return sum(c / n * abs(hit / c - cs / c) for c, cs, hit in bins if c)


def fit_temperature(logits, labels):
    grid = [0.25 + 0.05 * i for i in range(96)]
    t = min(grid, key=lambda g: nll(logits, labels, g))
    fine = [t - 0.05 + 0.005 * i for i in range(21)]
    return min((g for g in fine if g > 0), key=lambda g: nll(logits, labels, g))


def accuracy(logits, labels):
    return sum(max(range(len(z)), key=z.__getitem__) == y for z, y in zip(logits, labels)) / len(labels)


rng = random.Random(0)
logits, labels = [], []
for _ in range(1200):
    true = [rng.gauss(0, 1.2) for _ in range(3)]
    p = [math.exp(v) for v in log_softmax(true)]
    labels.append(rng.choices(range(3), weights=p)[0])
    logits.append([3.0 * v for v in true])            # model is 3x overconfident
val_z, val_y, test_z, test_y = logits[:600], labels[:600], logits[600:], labels[600:]

t = fit_temperature(val_z, val_y)
before, after = ece(test_z, test_y), ece(test_z, test_y, t)
assert 2.0 < t < 4.5, t
assert after < before / 2, (before, after)
assert accuracy(test_z, test_y) == accuracy([[v / t for v in z] for z in test_z], test_y)
assert ece([[1000.0, 0.0, 0.0]], [0]) == 0.0           # no overflow, conf 1.0 binned
print(f"q8 ok: T={t:.2f} ECE {before:.3f} -> {after:.3f}")
```

Verify: T recovers the planted overconfidence; ECE drops by more than half on test; accuracy is identical; extreme logits neither overflow nor fall outside the bins.

Pitfalls: fit T on validation and report on test; add an equal-mass binning when almost all mass sits in the top bin; report ECE with its sample size.

Follow-ups: calibration under distribution shift after a new model checkpoint; what to do when labels are noisy (Q4).

Why this is likely: this job lists designing evaluations for "accuracy, calibration, generalization, and potential measurement bias", and calibration is a named nice-to-have; OpenAI MLE screens are reported as ML coding in Python with NumPy, pandas or PyTorch. Medium confidence for the format, high for the topic.

</details>

### AI-assisted work (agentic option, AI provided)

<a id="q9"></a>

#### Q9. (Agentic coding option, AI coding agent provided) In this classifier eval repo, use the AI agent to add per-slice ECE and positive rate to the report, and make the CI gate fail when a large slice regresses. Show your plan, what you check in each diff, and the tests.

Round: Agentic coding option. AI policy: Provided (AI coding agent). Type: Build. Difficulty: Medium. Topic: eval harness, regression gates, working with an agent.

```text
classifier_eval/
  README.md               # "python cli.py eval --data X.jsonl --baseline base.json"
  cli.py                  # parses args, calls report.build_report, gate.compare, exits 1 on failure
  evalkit/__init__.py
  evalkit/data.py         # load_jsonl(path) -> list of dicts: id, slice, label (0/1), score (0..1)
  evalkit/metrics.py      # accuracy(examples, threshold), auroc(examples)
  evalkit/report.py       # build_report(examples) -> {"accuracy": .., "auroc": ..}
  evalkit/gate.py         # compare(new, base) -> list of failure strings; AUROC drop > 0.01 fails
  tests/test_metrics.py   # 6 tests, all pass
  tests/test_gate.py      # 3 tests, all pass
  fixtures/small.jsonl    # 40 examples, 3 slices
  fixtures/base.json      # baseline report in the current format
New rule: for every slice with at least 200 examples, fail if ECE rises by more than 0.02
or the positive rate (score >= 0.5) moves by more than 2 points versus the baseline.
```

<details>
<summary>Show answer</summary>

Task: a small, reviewed change across report.py, gate.py and tests, driven through the agent.

What they grade: orienting in the repo before prompting; small scoped prompts; reading every diff; tests first for the rule's edges; catching wrong agent output.

Approach: first, read data.py, report.py, gate.py and the gate tests myself (about 5 minutes), and run the tests. Then delegate in three small steps:

1. "In evalkit/metrics.py add binary_ece(scores, labels, n_bins=10) using equal-width bins on the positive score. Do not change other functions. Add tests for score 1.0 and an empty bin." Check in the diff: bin index clamped for 1.0, empty bins skipped, no new dependency.
2. "In report.py add a slices key: per slice and an _all slice, n, ece, pos_rate. Keep the old keys." Check: old keys unchanged, so the old baseline still loads.
3. "In gate.py add the slice rule with min_n=200, max_ece_up=0.02, max_pos_shift=0.02. A slice missing from the baseline is a warning, not a crash." I write the boundary tests myself before accepting: exactly 0.02 passes, 0.021 fails, n=199 is ignored.

The wrong output I expect and check for: the agent's first gate read base["slices"][s] directly, which raises KeyError for a new slice and for every old baseline without a slices key. It also "fixed" a failing test by editing fixtures/base.json. I rejected both: fixtures stay unchanged, and missing slices produce a warning.

Alternatives: a bootstrap gate is fairer for small slices but slower to explain; fixed thresholds ship today.

Code (the logic that ends up in metrics.py and gate.py, with the tests):

```python
from collections import defaultdict


def binary_ece(scores, labels, n_bins=10):
    bins = defaultdict(lambda: [0, 0.0, 0])
    for s, y in zip(scores, labels):
        b = bins[min(int(s * n_bins), n_bins - 1)]
        b[0] += 1; b[1] += s; b[2] += y
    n = len(scores)
    return sum(c / n * abs(pos / c - tot / c) for c, tot, pos in bins.values())


def slice_report(examples, threshold=0.5):
    groups = defaultdict(list)
    for e in examples:
        groups[e["slice"]].append(e)
        groups["_all"].append(e)
    return {s: {"n": len(ex),
                "ece": binary_ece([e["score"] for e in ex], [e["label"] for e in ex]),
                "pos_rate": sum(e["score"] >= threshold for e in ex) / len(ex)}
            for s, ex in groups.items()}


def compare_slices(new, base, min_n=200, max_ece_up=0.02, max_pos_shift=0.02, tol=1e-9):
    failures, warnings = [], []
    for s, m in sorted(new.items()):
        if m["n"] < min_n:
            continue
        if s not in base:
            warnings.append(f"{s}: no baseline")
            continue
        if m["ece"] - base[s]["ece"] > max_ece_up + tol:
            failures.append(f"{s}: ece +{m['ece'] - base[s]['ece']:.3f}")
        if abs(m["pos_rate"] - base[s]["pos_rate"]) > max_pos_shift + tol:
            failures.append(f"{s}: pos_rate moved {m['pos_rate'] - base[s]['pos_rate']:+.3f}")
    return failures, warnings


assert binary_ece([1.0, 0.0], [1, 0]) == 0.0
base = {"en": {"n": 500, "ece": 0.030, "pos_rate": 0.10}}
ok = {"en": {"n": 500, "ece": 0.050, "pos_rate": 0.12}}
assert compare_slices(ok, base) == ([], [])                       # exactly at the limits
bad = {"en": {"n": 500, "ece": 0.051, "pos_rate": 0.125}}
assert len(compare_slices(bad, base)[0]) == 2
assert compare_slices({"en": {"n": 199, "ece": 0.9, "pos_rate": 0.9}}, base) == ([], [])
assert compare_slices({"ja": {"n": 300, "ece": 0.1, "pos_rate": 0.1}}, base) == ([], ["ja: no baseline"])
ex = [{"slice": "en", "label": i % 2, "score": 0.9 if i % 2 else 0.1} for i in range(10)]
rep = slice_report(ex)
assert rep["_all"]["n"] == 10 and rep["en"]["pos_rate"] == 0.5
print("q9 ok")
```

Verify: boundary tests at exactly the thresholds, a small slice ignored, a new slice warned, and the old tests plus the old baseline still passing.

Pitfalls: split the feature into small prompts; reject any diff that edits tests or fixtures to turn a failure green; compare thresholds with a small tolerance.

Follow-ups: how would you make the gate robust to label noise in small slices? How do you version the baseline when a classifier is retrained?

Why this is likely: OpenAI's agentic option is reported (for software engineers) as an existing Python codebase with AI tools provided, graded on understanding the code, planning, validating output and owning the result; this job asks for fluency with AI agents. Medium confidence that the round exists, low that MLE candidates get it.

</details>

<a id="q10"></a>

#### Q10. (Agentic coding option, AI coding agent provided) The agent wrote this script to decide whether a new classifier can replace the old one. Review it like a pull request: find the defects, decide whether to merge, and write the tests that would have caught them.

Round: Agentic coding option. AI policy: Provided (AI coding agent). Type: Review. Difficulty: Medium. Topic: eval leakage, threshold selection, hallucinated APIs, unsafe loading.

```python
import pickle, random
from sklearn.metrics import roc_auc_score, expected_calibration_error

def load(path):
    with open(path, "rb") as f:
        return pickle.load(f)                  # export from the shared bucket

def split(rows, test_frac=0.2):
    random.shuffle(rows)
    k = int(len(rows) * test_frac)
    return rows[k:], rows[:k]

def reliability_table(scores, labels, n_bins=10):
    counts = [0] * n_bins
    for s in scores:
        counts[int(s * n_bins)] += 1
    return counts

def main():
    rows = load("export.pkl")                  # one row per message; many messages per conversation
    train, test = split(rows)
    model = fit(train)
    scores = model.predict_proba([r["x"] for r in test])[:, 1]
    labels = [r["y"] for r in test]
    best_t = max((t / 100 for t in range(1, 100)), key=lambda t: f1(labels, scores > t))
    print("AUROC", roc_auc_score(labels, scores), "threshold", best_t)
    print("ECE", expected_calibration_error(labels, scores, n_bins=10))
    for lang in {r["lang"] for r in test}:
        tp, fn = count(test, scores, best_t, lang)
        print(lang, "recall", tp / (tp + fn))
```

<details>
<summary>Show answer</summary>

Task: block or approve, each defect with its impact, the fixed logic, and one test per defect.

What they grade: catching the hallucinated import and the security hole; spotting leakage that inflates the result; a clear merge decision.

Approach: block the merge. The defects, most severe first:

1. Hallucinated API: scikit-learn has no expected_calibration_error, so the script crashes at import. Write the ECE (Q8) or use calibration_curve and weight the gaps yourself.
2. pickle.load on a file from a shared bucket runs arbitrary code if anyone can write there. Export to JSON lines or Parquet.
3. Leakage: the split is by message, but messages of the same conversation share context, so near-duplicates land in train and test and the result is inflated. Split by conversation_id with a stable hash; random.shuffle is also unseeded, so results do not reproduce.
4. The threshold is tuned on the test set, then reported on it: an optimistic estimate. Tune on a validation split.
5. Off-by-one: int(s * n_bins) is 10 for a score of exactly 1.0, an IndexError. Clamp to n_bins - 1.
6. tp / (tp + fn) divides by zero for a language with no positives in test. Report "no positives" with the count instead.
7. Even fixed, it compares one number with no uncertainty: add a bootstrap interval over conversations (Q12).

Alternatives: patching each line versus rewriting main around a split(train, val, test) helper. I would rewrite the split and threshold logic and keep the rest, since most defects come from one missing concept (a validation split by conversation).

Code (the fixed pieces with the tests that catch defects 3 to 6):

```python
import zlib


def split_by_group(rows, key="conversation_id", val=0.2, test=0.2):
    out = {"train": [], "val": [], "test": []}
    for r in rows:
        u = zlib.crc32(str(r[key]).encode()) % 1000 / 1000
        out["test" if u < test else "val" if u < test + val else "train"].append(r)
    return out


def reliability_counts(scores, n_bins=10):
    counts = [0] * n_bins
    for s in scores:
        counts[min(int(s * n_bins), n_bins - 1)] += 1
    return counts


def f1(labels, preds):
    tp = sum(1 for y, p in zip(labels, preds) if y and p)
    fp = sum(1 for y, p in zip(labels, preds) if not y and p)
    fn = sum(1 for y, p in zip(labels, preds) if y and not p)
    return 2 * tp / (2 * tp + fp + fn) if tp else 0.0


def pick_threshold(val_labels, val_scores):
    return max((t / 100 for t in range(1, 100)),
               key=lambda t: (f1(val_labels, [s > t for s in val_scores]), -abs(t - 0.5)))


def safe_recall(tp, fn):
    return None if tp + fn == 0 else tp / (tp + fn)


rows = [{"conversation_id": c, "msg": m} for c in range(300) for m in range(4)]
parts = split_by_group(rows)
seen = {name: {r["conversation_id"] for r in rs} for name, rs in parts.items()}
assert not (seen["train"] & seen["test"]) and not (seen["val"] & seen["test"])
assert split_by_group(rows) == parts                       # reproducible
assert reliability_counts([0.0, 0.55, 1.0]) == [1, 0, 0, 0, 0, 1, 0, 0, 0, 1]
assert safe_recall(0, 0) is None and safe_recall(3, 1) == 0.75
t = pick_threshold([0, 0, 1, 1], [0.1, 0.3, 0.6, 0.9])
assert 0.3 <= t < 0.6
print("q10 ok")
```

Verify: no conversation in two splits, same split on every run, a score of 1.0 binned, recall on an empty slice, threshold chosen from validation data only.

Pitfalls: judge the method before the AUROC; after fixing the crash, check the split for leakage; raise the security issue first and style last.

Follow-ups: what minimum gain would you require before replacing the old classifier, and how would you test the decision on slices?

Why this is likely: AI-assisted rounds at OpenAI and elsewhere are reported to grade validating AI output, and the defects here (leakage, tuning on test, measurement on small slices) are the evaluation mistakes this team's job description guards against. Medium confidence.

</details>

### Trace debugging and evaluation

<a id="q11"></a>

#### Q11. (Onsite debugging, no AI, as at OpenAI's reported onsite) The day a new post-training checkpoint shipped, the frustration classifier's positive rate on sampled conversations jumped from 4.1% to 7.9%. Researchers think the checkpoint frustrates users. Use the logs to find out what changed and what you would do.

Round: Onsite ML coding and debugging. AI policy: Not allowed. Type: Trace debug. Difficulty: Hard. Topic: drift versus measurement bias, slice decomposition, serving config.

```text
classifier: frustration-v7 (unchanged for 6 weeks), threshold 0.5, max input 512 tokens
daily sample: 200,000 conversations
                         day -1 (checkpoint A)        day 0 (checkpoint B)
slice                    share    positive rate       share    positive rate
short (<= 512 tokens)    0.70     3.5%                0.68     3.6%
long  (> 512 tokens)     0.30     5.5%                0.32     17.0%
overall                           4.1%                         7.9%
deploy log, day 0:
  09:02 policy checkpoint B rollout 100%
  09:40 classifier-serving config: tokenizer truncation_side "left" -> "right" (shared template update)
  09:41 classifier-serving restart, 3 replicas, health OK
human spot check, day 0: 40 long conversations flagged positive, 11 judged frustrated by raters
```

<details>
<summary>Show answer</summary>

Task: decide whether the jump is user behavior, a measurement artifact, or both, with evidence and a next step.

What they grade: decomposing a rate change into mix and within-slice change; reading the deploy log; separating the policy model change from the measurement change; a cheap confirming experiment.

Approach: decompose the overall change. Mix effect (share changes at old rates): (0.68 - 0.70) x 3.5% + (0.32 - 0.30) x 5.5% = +0.04 points. Rate effect (rate changes at new shares): 0.68 x 0.1 + 0.32 x 11.5 = +3.75 points. So almost all of the 3.8-point jump is the positive rate inside long conversations, which tripled, while short conversations barely moved. Checkpoint B writing slightly longer conversations explains only the small mix effect.

Only conversations longer than 512 tokens are affected by truncation. With "left" truncation the classifier saw the end of the conversation, where frustration shows; with "right" it sees the start. The config change landed 38 minutes after the checkpoint, so day-level data cannot separate them. The spot check (11 of 40 confirmed) points to false positives.

Confirming experiment: rescore 2,000 long day-0 conversations with truncation_side "left". If the long-slice rate returns to about 5.5 to 6%, the jump is a measurement bug; any remaining excess is the checkpoint's real effect. Also compare hourly rates for 09:02 to 09:40 (checkpoint B, old config) against later hours.

Actions: roll back the config, backfill day 0 scores, give researchers the corrected number. Then pin preprocessing config to the classifier version and replay a fixed set after every serving change.

Alternatives considered: data drift (short slice stable), classifier regression (model unchanged), real behavior change (measured by the rescore).

Code (the decomposition):

```python
before = {"short": (0.70, 0.035), "long": (0.30, 0.055)}
after = {"short": (0.68, 0.036), "long": (0.32, 0.170)}

mix = sum((after[s][0] - before[s][0]) * before[s][1] for s in before)
rate = {s: after[s][0] * (after[s][1] - before[s][1]) for s in before}
total = sum(a[0] * a[1] for a in after.values()) - sum(b[0] * b[1] for b in before.values())
assert abs(mix + sum(rate.values()) - total) < 1e-12
assert round(100 * total, 1) == 3.8 and round(100 * mix, 2) == 0.04
assert rate["long"] / total > 0.95
print(f"q11 ok: total {100*total:.2f} pts, mix {100*mix:.2f}, long-slice rate {100*rate['long']:.2f}")
```

Verify: the decomposition adds up exactly; the rescore and the hourly split are the two independent checks.

Pitfalls: rule out the measurement before telling researchers the checkpoint is worse; roll back the config and keep the checkpoint; use the spot check as evidence.

Follow-ups: how would you make the classifier robust to long inputs (chunk and pool, or summarize the tail)? How do you version the whole scoring pipeline?

Why this is likely: this job asks you to "diagnose production issues" in deployed classifiers and to assess "potential measurement bias", and OpenAI MLE onsites are reported to include debugging rounds. Medium confidence for the topic, low for this exact format.

</details>

<a id="q12"></a>

#### Q12. (ML system design, no AI) Post-training researchers want to know whether classifier v2 is better than v1 and whether either one is biased toward responses from a particular policy model. Design the evaluation and write the statistic you would report.

Round: ML system design. AI policy: Not allowed. Type: Concept plus code. Difficulty: Hard. Topic: experimental design, paired bootstrap, measurement bias.

<details>
<summary>Show answer</summary>

Task: an evaluation set, metrics, an uncertainty estimate and a decision rule, plus a bias check across the policy models whose outputs are being scored.

What they grade: a gold set built for the question; paired comparison; clustering in the bootstrap; a precise definition of bias for a measurement classifier.

Approach: start with the gold set. Sample 3,000 conversations stratified by policy model (checkpoints A, B and C, 1,000 each), language and length, because these are the slices researchers compare. Get 3 expert labels per item and aggregate with the EM from Q4; keep the posterior so ambiguous items can be down-weighted or reported separately.

Metrics: accuracy or F1 at the operating threshold, AUROC, and ECE (Q8), each per slice. Compare v1 and v2 on the same items (paired), which cancels item difficulty and gives much tighter intervals than two independent samples. Resample whole conversations, not messages, because messages in one conversation are correlated (cluster bootstrap).

Measurement bias: the classifier is a measuring instrument for comparing policy models, so the dangerous error is one that differs by policy model. For each classifier, compute the error rate (false positive and false negative separately) per policy model, and the difference between models with a bootstrap interval. If v2's false positive rate on checkpoint C's outputs is 3 points higher than on A's, then v2 would make C look worse than it is, regardless of its overall accuracy.

Decision rule: adopt v2 if the paired interval for the overall gain excludes 0, no policy-model gap widens by more than 1 point, and ECE per slice stays under 0.05.

Alternatives: a two-proportion test ignores pairing and clustering; an LLM-graded set is cheaper but inherits the grader's biases, so use it for breadth and the expert set for the decision.

Code (paired cluster bootstrap for the accuracy difference):

```python
import random


def paired_cluster_bootstrap(items, n_boot=2000, seed=0):
    """items: list of (cluster_id, v1_correct, v2_correct). Returns (diff, lo, hi)."""
    by = {}
    for c, a, b in items:
        by.setdefault(c, []).append(b - a)
    clusters = list(by)
    rng = random.Random(seed)
    diff = sum(sum(v) for v in by.values()) / len(items)
    stats = []
    for _ in range(n_boot):
        pick = [by[rng.choice(clusters)] for _ in clusters]
        stats.append(sum(map(sum, pick)) / sum(map(len, pick)))
    stats.sort()
    return diff, stats[int(0.025 * n_boot)], stats[int(0.975 * n_boot) - 1]


rng = random.Random(1)
items = []
for conv in range(500):
    hard = rng.random() < 0.3                       # shared difficulty within a conversation
    for _ in range(3):
        v1 = int(rng.random() < (0.70 if hard else 0.92))
        v2 = v1 if rng.random() < 0.85 else int(rng.random() < (0.78 if hard else 0.95))
        items.append((conv, v1, v2))
d, lo, hi = paired_cluster_bootstrap(items)
assert lo <= d <= hi and hi - lo < 0.05
same = [(c, a, a) for c, a, _ in items]
assert paired_cluster_bootstrap(same)[1:] == (0.0, 0.0)
print(f"q12 ok: diff {d:+.3f} [{lo:+.3f}, {hi:+.3f}]")
```

Verify: identical classifiers give a zero-width interval; the interval contains the point estimate.

Pitfalls: bootstrap conversations, the unit that is independent; report per slice as well as overall; tune the threshold on a separate split from the one you report on.

Follow-ups: how many items per slice do you need to detect a 2-point gap? How often do you refresh the gold set as policy models change?

Why this is likely: the job lists "statistics, and experimental design" and evaluations for "potential measurement bias"; OpenAI MLE reports and guides stress evaluation rigor with uncertainty. Medium confidence.

</details>

### System design: classifiers in production

<a id="q13"></a>

#### Q13. (ML system design, no AI) Researchers use a large LLM grader to label model behavior on post-training samples, and it costs too much to run on everything. Design a distilled classifier that scores every sample, with the cost and latency math and how you prove it is good enough.

Round: ML system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: distillation, teacher and student, cost.

<details>
<summary>Show answer</summary>

Task: a teacher to student pipeline, sizing, a quality bar, and a plan for drift.

What they grade: numbers; soft labels; keeping the teacher's errors out of the student; a clear quality comparison against the teacher and against humans.

Approach: start with the data. Sample about 500,000 items across the traffic the classifier will see (policy checkpoints, languages, lengths), score them with the teacher, and keep the teacher's probabilities, not just the label. Train the student on a mix of cross-entropy on the teacher's soft probabilities (distillation) and a smaller weight on human gold labels where they exist. Soft targets pass on the teacher's uncertainty about ambiguous items.

Numbers (assumptions): 20 million samples a day at 1,500 tokens is 30 billion tokens a day, about 350,000 tokens per second. A teacher that writes a short rationale needs a hundred or more GPUs: prefill for a 70B-parameter model is 2 x 70e9 x 350,000 = 5e16 FLOP/s, about 100 to 125 H100s at 40 to 50% utilization plus decoding. A student encoder of about 300 million parameters at 512 tokens scores roughly 1,000 to 2,000 sequences per second per GPU; 20 million a day is 230 per second on average and about 700 at a 3x peak, so 1 GPU at peak, 2 to 3 with headroom, which cuts cost more than 10x and latency from seconds to 20 to 50 ms per batch.

Proof that it is good enough: on an expert-labeled gold set, compare student, teacher and the human agreement ceiling. Ship if the student is within 1 to 2 points of the teacher on every key slice, calibration error stays below 0.05 per slice, and per-policy-model error gaps (Q12) do not widen. Daily student and teacher agreement on fresh traffic is the cheapest drift alarm.

Alternatives: run the teacher on a 5% sample only (exact quality, but no per-item scores); a small LLM fine-tuned with LoRA (higher quality, 5 to 10x the student's cost); logistic regression on cached embeddings (cheapest, weakest on long context).

Risks: the student copies teacher biases, so audit the teacher on the gold set; shift with each new checkpoint, so keep a teacher-scored sample flowing; rare behaviors, so oversample them.

Why this is likely: this job lists training classifiers "using supervised fine-tuning and distillation" and lists distillation as a plus; OpenAI MLE design rounds are reported as open-ended ML system design. Medium confidence.

</details>

<a id="q14"></a>

#### Q14. (ML system design, no AI) Design the serving system for a suite of 30 behavior classifiers that score sampled production conversations and every evaluation rollout. Cover batching, caching, throughput and cost, and what you would do when a research team needs results within an hour.

Round: ML system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: inference serving, batching, caching, multi-head models.

<details>
<summary>Show answer</summary>

Task: an architecture with capacity math, two traffic classes, and failure handling.

What they grade: dynamic batching tradeoffs; sharing compute across classifiers; caching keyed correctly; priority and isolation; observability.

Approach: share the encoder. If the 30 classifiers run as 30 separate models, each conversation is encoded 30 times. Group classifiers that can share a backbone into one multi-head model: one encoder pass, 30 small heads. That cuts encoder compute by up to 30x; classifiers that need a different backbone run as separate deployments.

Numbers (assumptions): 20 million sampled conversations a day plus eval bursts of 5 million rollouts per checkpoint. A shared encoder at 512 tokens does about 1,500 sequences per second per GPU. Production: 230 per second on average, 700 at peak, so 1 GPU plus a replica. Eval burst: 5 million in under an hour needs 1,400 per second, about 1 GPU of steady work, so 2 to 3 GPUs finish in 20 to 30 minutes with margin.

Batching: dynamic batching with a maximum batch of 64 and a maximum wait of 10 ms for production, larger batches and longer waits for eval jobs; sort by length into buckets to cut padding waste, which can be 30 to 50% for mixed lengths.

Caching: key on (content hash, preprocessing config, classifier suite version). Eval rollouts are often rescored after a single classifier changes; with the multi-head model, recompute only the changed head from cached pooled embeddings when the backbone is unchanged, which makes rescoring nearly free.

Two traffic classes: separate queues with priority, with a reserved share for production so an eval burst cannot starve it, and autoscaling for eval capacity.

Alternatives: one model per classifier (simple ownership, 30x compute); a prompted LLM per classifier (most flexible, 100x cost); the multi-head encoder wins for throughput, with a separate path for classifiers that need long context.

Risks: one head change forcing a backbone retrain, so freeze the backbone where quality allows; silent preprocessing drift (Q11), so version the config with the model.

Observability: per-classifier positive rate, score histograms per slice, p50 and p99 latency, queue depth, cache hit rate, and a fixed replay set scored on every deploy.

Why this is likely: the job's responsibilities name "model serving, batching, caching, throughput, latency, compute utilization, and cost", and candidate guides say OpenAI design rounds lean toward AI infrastructure. Medium confidence.

</details>

<a id="q15"></a>

#### Q15. (ML system design, no AI) You have a corpus of 100 million unlabeled conversations and a budget of 2,000 human labels a week. Design a system that finds new, rare model behaviors that the current classifiers miss, without spending most of the budget on easy examples.

Round: ML system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: novelty mining, active learning, label budgets.

<details>
<summary>Show answer</summary>

Task: a candidate generator, a selection policy for the label budget, and a feedback loop into new classifiers.

What they grade: combining novelty, uncertainty and diversity; budget math; not over-relying on labelers; measuring whether the system finds anything.

Approach: embed everything once with the shared encoder and store the vectors (100 million x 768 floats in float16 is about 150 GB, fine for an approximate nearest neighbor index). Then generate candidates three ways: (1) novelty, the distance to the nearest labeled examples or low local density, which finds content unlike anything seen; (2) uncertainty, scores near the threshold or disagreement between classifier versions, which finds the boundary of known classes; (3) changes, clusters whose size grew sharply after a new checkpoint, which finds new behaviors as they appear.

Selection: from about 50,000 candidates a week, pick 2,000 with a diversity method (k-center greedy over embeddings) so the budget does not go to 500 copies of one cluster. Split the budget: about 50% novelty, 30% uncertainty, 20% random as a control, because the random slice tells you the base rate and keeps the estimates honest.

Reduce labeler load: an LLM pre-labels and clusters candidates and drafts a description of each cluster; humans label cluster samples and confirm or reject the description, so one human decision covers many similar items. Only clusters confirmed as new behaviors get a taxonomy entry and seed labels for a new classifier (then distillation as in Q13).

Numbers: 2,000 labels a week at about 1 minute each is about 33 labeler hours. If 5% of novelty picks turn out to be real new behaviors, that is about 50 a week to review, enough to seed several new classes a month.

Alternatives: pure uncertainty sampling only refines known classes; pure clustering finds big clusters, not rare ones; unsupervised anomaly scores alone surface noise (spam, broken encodings) unless filtered.

Risks: novelty dominated by junk, so filter language, encoding and length first; feedback loops, which the random control slice catches; privacy, so work on approved, de-identified samples.

Measurement: track confirmed new behaviors per 100 labels for each candidate source and shift the budget accordingly.

Why this is likely: an OpenAI MLE phone screen design question asked how to mine novel data from a large unlabeled corpus while limiting reliance on human labelers; here it is framed as model behavior for this team. Medium confidence.

</details>

### Project deep dive

<a id="q16"></a>

#### Q16. (Project deep dive, no AI) Walk me through a classifier you took from an open-ended research question to production. How did you define the label, measure quality with imperfect labels, and set the latency and cost budget, and what would you change now?

Round: Project deep dive. AI policy: Not allowed. Type: Design. Difficulty: Medium. Topic: problem formulation, evaluation, production tradeoffs.

<details>
<summary>Show answer</summary>

Task: a 10 to 15 minute account of one classifier you owned end to end, for an interviewer who stops you at each decision.

What they grade: turning a vague question into a measurable label; evidence behind each quality claim; tradeoffs with numbers; what you learned.

Approach: tell it in five parts with a number for each. The numbers below are examples; use your own.

1. The question. Quote what the researchers asked, for example "is the new checkpoint refusing more harmless requests?", and how you turned it into a label: a written definition, 30 worked examples, and the edge cases you decided.
2. Labels. Say how you got them and how noisy they were: for example 3 raters per item, pairwise agreement of 0.71, and a 400-item expert gold set kept for evaluation (Q4).
3. Model choice. Name what you tried and why the winner won, for example a prompted LLM grader at 0.91 F1 that cost too much per item, and a distilled 300M-parameter encoder at 0.88 F1 that scored 1,500 items per second per GPU (Q13).
4. Evaluation. Per-slice F1 and calibration error, a bootstrap interval, and a check that error rates were similar across the policy models being compared (Q12).
5. Production. The latency budget, what you monitored, and one incident with its root cause and fix (see Q11).

Numbers: have five ready: dataset size, label agreement, the main metric with its interval, throughput or latency, and cost per million items. Expect to be asked for them.

Alternatives: for every decision, name the option you rejected and the number that decided it. "Logistic regression on embeddings was 6 points of F1 lower on long conversations" shows judgment.

Risks: say what could still be wrong: bias in the gold set, drift after new checkpoints, and a score that researchers read differently from how you meant it.

Pitfalls: say "I" for your part and "we" for the team's; keep to one project; prepare one thing you would do differently, with the reason.

Follow-ups: how did researchers use the scores? What happened when the classifier and a human disagreed? What breaks at 10x volume?

Why this is likely: a Blind reply about the OpenAI research engineer loop lists a project deep dive, and this job asks for taking ML projects "from problem formulation and experimentation through production deployment". Low confidence for this round's format at MLE level.

</details>

### Behavioral

<a id="q17"></a>

#### Q17. (Hiring manager round, no AI) Tell me about a time an AI agent's output looked right but was wrong in ML or data work. How did you catch it, and what did you change in how you work with agents?

Round: Hiring manager and behavioral. AI policy: Not allowed. Type: Behavioral. Difficulty: Medium. Topic: AI agent use, verification habits.

<details>
<summary>Show answer</summary>

Task: one specific story with a check that caught the error, the impact avoided, and a lasting change in process.

What they grade: concrete verification habits; ownership of agent output; judgment about what to delegate; speed with rigor, which this job's "fluency in using AI agents" line points to.

Approach: use a structure of situation, delegation, check, catch, change. A strong example for this role:

Situation: I was comparing two versions of a toxicity classifier for a launch review, with three workstreams open, so I delegated the evaluation script to an agent.

Delegation: I gave it the data schema, the metric definitions and the instruction to split by conversation, and asked for a per-slice table.

Check: before reading the results, I ran two sanity checks I always run on eval code: score the old model against itself (the difference must be exactly zero) and shuffle the labels (AUROC must fall to about 0.5). The shuffle check gave 0.62.

Catch: the agent had joined labels to messages on a message index that was reset per file, so about 15% of labels were attached to the wrong message, but from the same conversation, which kept the numbers plausible. The new classifier's 3-point gain shrank to 0.8 points with an interval crossing zero once the join was fixed.

Impact: we did not ship a classifier change justified by a broken join, and the review moved a week later with correct numbers.

Change: I now write the sanity checks before delegating, ask agents for small, reviewable diffs with tests, and require joins on stable ids with row-count assertions before and after.

Pitfalls: pick one specific incident; own the outcome yourself; show a check you run every time, so the catch comes from habit; give the measured impact; describe how you use agents, since the job expects it.

Follow-ups: what do you never delegate? How do you review a 500-line agent diff? How do you decide when an agent's answer is good enough without redoing the work?

Why this is likely: OpenAI's guide says some formats allow AI and others test independent work, the job asks for fluency with AI agents, and OpenAI behavioral rounds are reported to cover collaboration and ownership. Medium confidence.

</details>

## Prep checklist

- [ ] Read OpenAI's interview guide and ask your recruiter which rounds allow AI and whether the ML coding screen uses NumPy, pandas or PyTorch.
- [ ] Practice multi-part general coding in 60 minutes without AI: a scheduler with a rate limiter, grid simulations, an allocator (Q1 to Q3).
- [ ] Implement one-coin Dawid-Skene label aggregation and an item-level split from scratch, then explain the gain with seed spread (Q4).
- [ ] Vectorize 1-NN with the distance expansion and do the memory math for large query batches (Q5).
- [ ] Debug a small transformer classifier: masks, softmax axes, scaling, loss on logits, zero_grad, then add a KV cache (Q6).
- [ ] Derive matmul backward by hand, write a finite-difference check, and explain data and tensor parallel gradients (Q7).
- [ ] Implement ECE and temperature scaling, and report calibration per slice (Q8, Q12).
- [ ] Do one timed agentic session on an unfamiliar repo: plan, small prompts, read every diff, write boundary tests first (Q9, Q10).
- [ ] Rehearse a trace-debugging story that separates a real behavior change from a measurement change (Q11).
- [ ] Prepare design numbers for distillation and classifier serving: tokens per day, sequences per second per GPU, batching and cache keys (Q13 to Q15).
- [ ] Prepare a project deep dive on a classifier you took to production, plus one story about catching wrong agent output (Q16, Q17).

## Sources

- OpenAI interview guide (official): https://openai.com/interview-guide/ (high)
- PracHub, OpenAI MLE phone screen report with scheduler debug, miniGPT debug, matmul backprop and novel-data design: https://prachub.com/interview-experiences/openai-machine-learning-engineer-interview-experience-four-one-hour-rounds-in-a-single-phone-screen (medium)
- PracHub, OpenAI MLE onsite report with 1-NN, infection grid and noisy annotators: https://prachub.com/interview-experiences/openai-machine-learning-engineer-interview-experience-four-technical-problems-told-not-a-match (medium)
- PracHub, OpenAI MLE interview guide: https://prachub.com/interview-guide/openai-machine-learning-engineer-interview-guide (medium)
- PracHub, noisy multi-annotator labels question: https://prachub.com/interview-questions/improve-classifier-with-noisy-multi-annotator-labels (medium)
- 1point3acres, OpenAI MLE screen and onsite report (malloc, matmul): https://www.1point3acres.com/bbs/thread-1182818-1-1.html (medium)
- 1point3acres, OpenAI MLE interview report index: https://www.1point3acres.com/interview/company/openai/machine-learning-engineer (medium)
- Glassdoor, OpenAI Machine Learning Engineer interview reviews: https://www.glassdoor.com/Interview/OpenAI-Machine-Learning-Engineer-Interview-Questions-EI_IE2210885.0,6_KO7,32.htm (medium)
- Dev.to, aggregated OpenAI prompts from 242 candidate reports: https://dev.to/kevin2023code/openai-interview-questions-in-2026-the-prompts-242-candidate-reports-mention-most-30mn (low)
- InterviewLegend, OpenAI agentic coding round: https://interviewlegend.com/guides/companies/openai/coding/the-agentic-coding-round (low)
- Techinterview.org, OpenAI process and AI tool policy by track: https://www.techinterview.org/post/3233474915/openai-interview-process-2026-team-by-team/ (low)
- Blind, ML interview patterns at frontier labs: https://www.teamblind.com/post/been-grinding-mlai-interviews-for-the-past-6-months-oratewjm (low)
- Blind, OpenAI research engineer loop thread: https://www.teamblind.com/post/openai-research-engineer-interview-vhbhacgs (low)
- Company-wise LeetCode lists, practice signal only: https://github.com/liquidslr/leetcode-company-wise-problems (low)
