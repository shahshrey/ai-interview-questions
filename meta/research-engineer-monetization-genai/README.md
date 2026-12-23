# Meta: Research Engineer, Monetization GenAI

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

Meta says interview schedules and prep guides are personalized per role and that the recruiter is the source of truth. No report found names this team, so this estimate comes from Meta's hiring page, recent Research Engineer reports from other Meta teams, recent Machine Learning Engineer reports, and an aggregated report on Meta loops. The role builds and deploys large ML and generative AI systems for monetization, profiles training and inference bottlenecks, owns evaluation and A/B testing, and leads multi-quarter projects, so expect a senior loop.

1. Recruiter screen (20 to 30 minutes, phone or video). Background, level and interest. Some candidates fill in a written Career Profile pre-screen first, which asks how they use AI tools. AI: Not allowed.
2. Hiring manager screen and project deep dive (about 60 minutes, video, no coding). Very detailed questions about your current work; it doubles as team match. AI: Not allowed.
3. Technical screen (45 minutes, CoderPad, no code execution). Usually LeetCode-style problems. Some Meta screens now open with an AI system you built, then AI-assisted coding. AI: Not allowed in the classic version.
4. Classic coding (45 minutes, CoderPad, two problems, no code execution). A recent Research Engineer loop had two of these. AI: Not allowed.
5. AI-enabled coding (60 minutes, CoderPad). A small multi-file project with a built-in assistant (Claude, ChatGPT, Gemini or Meta models). Candidates report that the assistant suggests code in a chat panel and they apply the changes themselves; check this in the CoderPad practice environment. For research loops the "AI coding" label has also meant ML-domain coding. AI: Provided (CoderPad assistant).
6. AI and ML design, usually two rounds (45 minutes each, CoderPad with Mermaid). For a monetization GenAI team expect ads ranking, retrieval or generative creative systems. At senior levels the second design round weighs most on level. AI: Provided (CoderPad assistant).
7. Behavioral (45 minutes). Conflict, ambiguity and scope, plus an AI-oriented behavioral question that shows up in most current Meta loops. AI: Not allowed.
8. Hiring committee and team match before the offer. Candidates report long headcount waits and some downlevels. AI: Not relevant.

All recent rounds found were virtual. Classic algorithm questions are capped at two below (Q1, Q2) because reports still show classic coding at the screen and in one onsite round. The AI-enabled round is covered as multi-file debugging, building and review (Q3 to Q5) and as ML coding (Q6).

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | The auction needs the k highest-scoring ads out of n candidates, best first, with... | Classic algorithm | Classic coding or screen | Not allowed | Medium |
| [Q2](#q2) | Given hourly spend deltas for a campaign, count the contiguous windows that sum to... | Classic algorithm | Classic coding or screen | Not allowed | Medium |
| [Q3](#q3) | A three-file CTR calibration module fails three tests. Find the root causes, fix... | Debug | AI-enabled coding | Provided (CoderPad assistant) | Medium |
| [Q4](#q4) | Extend a generated ad-creative pipeline: drop policy failures and near duplicates... | Build | AI-enabled coding | Provided (CoderPad assistant) | Medium |
| [Q5](#q5) | The assistant wrote a distillation loss that trains a surface ranker from a central... | Review | AI-enabled coding | Provided (CoderPad assistant) | Hard |
| [Q6](#q6) | Implement block-sparse causal attention over a user's event sequence in NumPy and... | Build | AI-enabled coding (ML coding version) | Provided (CoderPad assistant, if run in the AI-enabled round; ask the recruiter) | Hard |
| [Q7](#q7) | Design a system that generates image and video ad variants for advertisers, filters... | Design | AI and ML design | Provided (CoderPad assistant) | Hard |
| [Q8](#q8) | A huge central ads model is too slow to serve. Design how its knowledge reaches the... | Design | AI and ML design | Provided (CoderPad assistant) | Hard |
| [Q9](#q9) | Size a GPU retrieval stage that scores every eligible ad for each request. When is... | Concept plus code | AI and ML design | Provided (CoderPad assistant) | Hard |
| [Q10](#q10) | The next model needs 4x the training FLOPs. From the trainer log, compute MFU and... | Concept plus code | AI and ML design | Provided (CoderPad assistant) | Medium |
| [Q11](#q11) | Design the evaluation that decides whether a generated-creative model can launch... | Concept plus code | AI and ML design | Provided (CoderPad assistant) | Hard |
| [Q12](#q12) | An A/B test shows the share of users who converted up 3% and who clicked down 2%... | Concept plus code | AI and ML design | Provided (CoderPad assistant) | Medium |
| [Q13](#q13) | After a data-mixing change, eval loss regresses on offsite conversions only. Read... | Trace debug | AI and ML design | Provided (CoderPad assistant) | Hard |
| [Q14](#q14) | A ranking model with 2.5x the compute launched and p99 latency blew the budget... | Optimize | AI and ML design | Provided (CoderPad assistant) | Hard |
| [Q15](#q15) | Adapt a foundation LLM to write ad text that follows each advertiser's rules. Choose... | Concept plus code | AI and ML design | Provided (CoderPad assistant) | Hard |
| [Q16](#q16) | Tell me about a time you led a team that shipped AI-written model code. How did you... | Behavioral | Behavioral | Not allowed | Medium |
| [Q17](#q17) | Walk me through a production ML system you led end to end: why that model and... | Behavioral | Hiring manager screen and project deep dive | Not allowed | Hard |

### Classic coding

<a id="q1"></a>

#### Q1. The auction needs the k highest-scoring ads out of n candidates, best first, with ties broken by the smaller ad id. Write top_k_ads(scores, k) where scores is a list of (ad_id, score), and state its complexity. (no AI, as at Meta in classic rounds)

Round: Classic coding or screen. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Heaps and selection.
Related practice: [Kth Largest Element in an Array](https://leetcode.com/problems/kth-largest-element-in-an-array/) (Medium), [Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/) (Medium), [Top K Frequent Words](https://leetcode.com/problems/top-k-frequent-words/) (Medium).

<details>
<summary>Show answer</summary>

Task: Return the k best ad ids in order. n can be large and k small (a few hundred out of many thousands), and output must be deterministic when scores tie.

What they grade: picking the right structure for k much smaller than n, getting tie-breaking right, stating complexity out loud, and testing edge cases by hand because CoderPad will not run the code.

Approach: Keep a min-heap of size k whose root is the weakest ad kept so far. For each candidate, push while the heap is short; otherwise replace the root only if the candidate beats it. That is O(n log k) time and O(k) extra memory. To make "beats" match the tie rule, compare tuples (score, -ad_id): a higher score wins, and on equal scores the smaller ad id has the larger -ad_id, so it wins too. Sort the k survivors at the end, which costs O(k log k).

Alternatives: sorting everything is O(n log n) and simpler, which is fine for small n but wastes work when k is much smaller than n. Quickselect averages O(n) but is O(n squared) in the worst case, reorders the input, and still needs a final sort plus careful tie handling. For a streaming feed of candidates the heap wins because it never holds more than k items.

Code:

```python
import heapq, random

def top_k_ads(scores, k):
    """scores: list of (ad_id, score). Return the k best ad_ids, highest score first.
    Ties break by smaller ad_id so the output is deterministic."""
    if k <= 0:
        return []
    heap = []  # min-heap of (score, -ad_id); root is the weakest kept ad
    for ad_id, s in scores:
        item = (s, -ad_id)
        if len(heap) < k:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            heapq.heapreplace(heap, item)
    return [-neg for s, neg in sorted(heap, reverse=True)]

def brute(scores, k):
    return [a for a, s in sorted(scores, key=lambda x: (-x[1], x[0]))[:k]]

assert top_k_ads([(1, 0.2), (2, 0.9), (3, 0.5)], 2) == [2, 3]
assert top_k_ads([(5, 0.5), (4, 0.5), (6, 0.1)], 2) == [4, 5]
assert top_k_ads([(1, 0.3)], 5) == [1]
assert top_k_ads([], 3) == [] and top_k_ads([(1, 1.0)], 0) == []
random.seed(7)
for _ in range(300):
    n, k = random.randint(0, 40), random.randint(0, 12)
    data = [(i, random.choice([0.1, 0.2, 0.3, random.random()])) for i in range(n)]
    random.shuffle(data)
    assert top_k_ads(data, k) == brute(data, k)
print("ok")
```

Verify: the hand cases cover ties, k larger than n, empty input and k = 0. The randomized check compares against a sort-based reference on 300 inputs with many tied scores.

Pitfalls: cap the heap at k items so memory stays O(k) instead of O(n), compare (score, -ad_id) so tied ads come out by id, and remember that heapq is a min-heap.

Follow-ups: scores arrive as a stream across 16 shards (keep a k-heap per shard, then merge 16 small heaps); k changes per request; ties should break by bid instead of id.

Why this is likely: classic two-problem coding still appears at Meta's screen and in one onsite round for Research Engineers, and Kth Largest and Top K Frequent sit near the top of the crowd-reported Meta lists for the last 30 days. Medium confidence on this exact framing.

</details>

<a id="q2"></a>

#### Q2. Given hourly spend deltas for a campaign (integers, can be negative), count the contiguous windows whose deltas sum to exactly k. Aim for O(n). (no AI, as at Meta in classic rounds)

Round: Classic coding or screen. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Prefix sums and hash maps.
Related practice: [Subarray Sum Equals K](https://leetcode.com/problems/subarray-sum-equals-k/) (Medium), [Continuous Subarray Sum](https://leetcode.com/problems/continuous-subarray-sum/) (Medium), [Subarray Sums Divisible by K](https://leetcode.com/problems/subarray-sums-divisible-by-k/) (Medium).

<details>
<summary>Show answer</summary>

Task: Count pairs of positions (i, j) with i <= j where deltas[i] + ... + deltas[j] == k. Negative values are allowed, which rules out a sliding window.

What they grade: noticing that negatives break the two-pointer idea, the prefix-sum identity, correct initialization of the map, and a dry run.

Approach: Let run be the running sum after each element. A window ending here sums to k exactly when an earlier prefix equals run - k. So keep a hash map from prefix value to how many times it has appeared, seeded with {0: 1} for the empty prefix, and add seen[run - k] to the answer before recording the current run. One pass, O(n) time and O(n) memory.

Alternatives: the double loop over all windows is O(n squared), fine as a first answer to state but too slow for a year of hourly data per campaign across millions of campaigns. A sliding window works only when every value is non-negative, because shrinking the window then always lowers the sum; with refunds and budget changes the deltas go negative, so it gives wrong counts.

Code:

```python
from collections import defaultdict
import random

def count_windows(deltas, k):
    """Number of contiguous windows whose deltas sum to exactly k. O(n) time, O(n) space."""
    seen = defaultdict(int)
    seen[0] = 1
    total = run = 0
    for d in deltas:
        run += d
        total += seen[run - k]
        seen[run] += 1
    return total

def brute(deltas, k):
    n = len(deltas)
    return sum(1 for i in range(n) for j in range(i, n) if sum(deltas[i:j + 1]) == k)

assert count_windows([1, 1, 1], 2) == 2
assert count_windows([3, -3, 3], 3) == 3
assert count_windows([0, 0, 0], 0) == 6
assert count_windows([], 5) == 0
random.seed(1)
for _ in range(500):
    xs = [random.randint(-3, 3) for _ in range(random.randint(0, 25))]
    k = random.randint(-4, 4)
    assert count_windows(xs, k) == brute(xs, k)
print("ok")
```

Verify: [1, 1, 1] with k = 2 gives 2; [3, -3, 3] with k = 3 gives 3 (the windows [3], [3], [3, -3, 3]); all zeros with k = 0 gives n(n+1)/2 = 6; the random test compares against brute force on 500 arrays with negatives.

Pitfalls: seed the map with {0: 1} so windows that start at index 0 count; read seen[run - k] before recording run, or k = 0 double counts; and test with negative values before choosing a method, since a sliding window only works on non-negative input.

Follow-ups: return the longest such window (store the first index of each prefix instead of a count); count windows whose sum is divisible by k (key the map on run mod k); handle a stream that does not fit in memory.

Why this is likely: Meta's traditional screens still draw from Meta-tagged problems, and Subarray Sum Equals K is among the most frequent Meta problems in the crowd-reported six-month list. Medium confidence on this exact framing.

</details>

### AI-enabled coding

<a id="q3"></a>

#### Q3. (AI assistant allowed) A three-file CTR calibration module (calibrate.py, metrics.py, apply.py) fails three tests: a crash on p = 1.0, a ZeroDivisionError on a sparse bucket, and a constant 0.5 predictor scores NE 1.0 instead of the expected 1.048. Find the root causes, fix them, and explain each assistant change you accept.

Round: AI-enabled coding. AI policy: Provided (CoderPad assistant). Type: Debug. Difficulty: Medium. Topic: Calibration and normalized entropy for ads models.

<details>
<summary>Show answer</summary>

Task: The module bins predictions into 10 buckets, learns a per-bucket ratio of actual clicks to predicted clicks, and reports normalized entropy (NE): average log loss divided by the entropy of the background click rate.

```text
calib/
  calibrate.py   # bucket_of, fit_bins, calibrate
  metrics.py     # normalized_entropy
  apply.py       # batch scoring entry point
tests/
  test_calib.py

$ pytest -q tests/test_calib.py
FFF..
FAILED test_top_bucket: IndexError: list index out of range   (p = 1.0)
FAILED test_sparse_bucket: ZeroDivisionError: division by zero
FAILED test_constant_ne: assert 1.0 == pytest.approx(1.0477, abs=1e-3)
3 failed, 2 passed
```

What they grade: running the tests and reading the spec before prompting, one root cause per failure, rejecting a wrong assistant suggestion, and leaving tests that pin each fix.

Approach: My first prompt is "Explain each failing test against the code; do not edit." The three root causes: bucket_of uses int(p * n_bins), so p = 1.0 maps to bucket 10 of 0 to 9; fit_bins divides clicks by predicted clicks for buckets with no traffic; and normalized_entropy computes the background rate from the mean prediction instead of the mean label, so NE drifts whenever the model is miscalibrated, which is when you most need an accurate NE. Then I ask for one small diff per fix and read each diff before typing it in.

The assistant's first metric fix called sklearn.metrics.normalized_entropy. That function does not exist; I checked by asking it to cite the module docs, and it backed off. I kept the plain formula instead. Its bucket fix clipped p to 0.999, which hides the bug and shifts real predictions; I clamped the index to n_bins - 1 instead. For empty buckets I chose ratio 1.0 (keep the raw prediction) over borrowing a neighbor's ratio, because borrowing can create a non-monotone curve.

Code:

```python
import math

def bucket_of(p, n_bins):
    return min(int(p * n_bins), n_bins - 1)          # fix 1: p == 1.0 used to index n_bins

def fit_bins(preds, labels, n_bins=10):
    clicks, imps, psum = [0] * n_bins, [0] * n_bins, [0.0] * n_bins
    for p, y in zip(preds, labels):
        b = bucket_of(p, n_bins)
        clicks[b] += y; imps[b] += 1; psum[b] += p
    # fix 2: an empty bucket keeps the raw prediction (ratio 1.0) instead of dividing by zero
    return [clicks[b] / psum[b] if imps[b] and psum[b] > 0 else 1.0 for b in range(n_bins)]

def calibrate(p, ratios):
    q = p * ratios[bucket_of(p, len(ratios))]
    return min(max(q, 1e-6), 1 - 1e-6)

def normalized_entropy(preds, labels, eps=1e-7):
    n = len(labels)
    ll = -sum(y * math.log(min(max(p, eps), 1 - eps)) +
              (1 - y) * math.log(1 - min(max(p, eps), 1 - eps)) for p, y in zip(preds, labels)) / n
    ctr = sum(labels) / n                              # fix 3: background CTR comes from labels, not predictions
    h = -(ctr * math.log(ctr) + (1 - ctr) * math.log(1 - ctr))
    return ll / h

preds  = [0.02, 0.05, 0.05, 0.10, 0.20, 0.40, 1.00, 0.0]
labels = [0,    0,    1,    0,    0,    1,    1,    0]
r = fit_bins(preds, labels, n_bins=10)
assert len(r) == 10 and all(math.isfinite(x) for x in r)
assert r[9] == 1.0                                     # p = 1.0 lands in the last bucket
assert 0 < calibrate(1.0, r) < 1
assert math.isfinite(normalized_entropy(preds, labels))
ctr = sum(labels) / len(labels)
assert abs(normalized_entropy([ctr] * len(labels), labels) - 1.0) < 1e-9   # predicting the base rate gives NE 1
assert abs(normalized_entropy([0.5] * len(labels), labels) - 1.0477) < 1e-3   # fails with the mean-prediction bug, which gives 1.0
print("ok")
```

Verify: the three failing tests pass and the two passing ones still pass. A constant 0.5 predictor now scores NE about 1.048, worse than the base rate, instead of a misleading 1.0, and the base-rate predictor still scores exactly 1.0, which is the property that makes NE comparable across surfaces.

Pitfalls: clamp the bucket index rather than clipping p to 0.999; confirm every library call the assistant proposes exists before you type it; and compute NE on the same predictions (raw or calibrated) in every dashboard.

Follow-ups: replace binning with isotonic regression and keep it monotone; calibrate per surface and per objective; alert when the aggregate calibration ratio leaves 0.95 to 1.05.

Why this is likely: Meta's hiring page says AI-native interviews test reading, debugging and building on existing code with the built-in assistant, a recent ML engineer report says the assistant gave buggy code twice and catching it mattered, and NE is the standard ads metric from Meta's own click-prediction paper. Medium confidence on this team.

</details>

<a id="q4"></a>

#### Q4. (AI assistant allowed) Extend a generated ad-creative pipeline. Given variants with advertiser_id, variant_id, text, a 64-bit image perceptual hash, policy_ok and a predicted score, keep only policy-passing variants, drop near duplicates within an advertiser (same normalized text, or image hashes within 4 bits), and keep at most cap variants per advertiser by score. The output must not depend on input order.

Round: AI-enabled coding. AI policy: Provided (CoderPad assistant). Type: Build. Difficulty: Medium. Topic: Generative creative pipelines.

<details>
<summary>Show answer</summary>

Task: Add select_variants to an existing pipeline (generate.py writes variants, policy.py sets policy_ok, rank.py sets score). The serving side shows at most cap variants per advertiser, so duplicates waste slots and policy failures must never reach the auction.

What they grade: scoping the change before prompting, ordering the steps correctly (filter, dedup, then cap), determinism, and tests for each rule.

Approach: My delegation plan: first ask the assistant to summarize the three files and the variant schema, then ask for select_variants with the rules above, then ask for tests. While it writes, I explain the order to the interviewer: filter policy first so a failing variant cannot knock out a passing twin, sort best first so a duplicate never displaces its better copy, and stop at cap. Sorting by (-score, variant_id) makes ties and input order irrelevant.

The assistant's first version capped before deduplicating, so an advertiser whose top three variants were the same image ended with one usable slot instead of three. It also keyed dedup on Python's built-in hash of the text, which is salted per process and would differ between workers. I asked for the order to be fixed and replaced the key with normalized text comparison; where a stable bucket is needed, I use a SHA-256 digest.

Alternatives: exact hash dedup only (misses resized or recompressed images); embedding similarity with a threshold (catches more, costs a model call per variant); perceptual hash with a Hamming threshold is the cheap middle and is what the spec asks for. The pairwise check is O(m times cap) per advertiser, fine at cap around 10.

Code:

```python
import hashlib

def norm_text(s):
    return " ".join(s.lower().split())

def hamming64(a, b):
    return bin(a ^ b).count("1")

def select_variants(variants, cap, max_hamming=4):
    """variants: dicts with advertiser_id, variant_id, text, phash (64-bit int),
    policy_ok (bool), score (predicted value). Keep policy-passing variants, drop
    near duplicates within an advertiser (same normalized text, or image phash
    within max_hamming bits), then keep the top `cap` per advertiser by score."""
    by_adv = {}
    for v in variants:
        if v["policy_ok"]:
            by_adv.setdefault(v["advertiser_id"], []).append(v)
    out = []
    for adv in sorted(by_adv):
        kept = []
        # best first, so a duplicate never displaces its better twin; variant_id breaks ties
        for v in sorted(by_adv[adv], key=lambda v: (-v["score"], v["variant_id"])):
            dup = any(norm_text(v["text"]) == norm_text(k["text"]) or
                      hamming64(v["phash"], k["phash"]) <= max_hamming for k in kept)
            if not dup:
                kept.append(v)
            if len(kept) == cap:
                break
        out.extend(kept)
    return out

def stable_bucket(variant_id, n):
    return int.from_bytes(hashlib.sha256(variant_id.encode()).digest()[:8], "big") % n

V = lambda adv, vid, text, ph, ok, s: dict(advertiser_id=adv, variant_id=vid, text=text,
                                           phash=ph, policy_ok=ok, score=s)
vs = [V(1, "a", "Summer sale", 0b0000, True, 0.9),
      V(1, "b", "summer  SALE", 0xFF00, True, 0.8),     # same text after normalization
      V(1, "c", "New arrivals", 0b0011, True, 0.7),     # image 2 bits from "a"
      V(1, "d", "Free shipping", 0xF0F0F0, True, 0.6),
      V(1, "e", "Lose 10 kg fast", 0xABCDEF, False, 0.99),
      V(2, "f", "Fresh coffee", 0x1234, True, 0.5)]
got = select_variants(vs, cap=2)
assert [v["variant_id"] for v in got] == ["a", "d", "f"], [v["variant_id"] for v in got]
assert select_variants(vs, cap=1)[0]["variant_id"] == "a"
assert select_variants(list(reversed(vs)), cap=2) == got   # order of input does not matter
assert stable_bucket("a", 100) == stable_bucket("a", 100)
print("ok")
```

Verify: the test keeps a, drops b (same text after normalization) and c (2 bits from a), keeps d, drops e (policy), keeps f for the second advertiser, and gives the same result for reversed input.

Pitfalls: dedup within each advertiser only, because two shops can share a stock photo; dedup before capping; and check the perceptual hash threshold for false merges on a labeled sample.

Follow-ups: scale to millions of variants (bucket hashes by bit bands so you only compare near neighbors); keep diversity across formats; log every drop with its reason for advertiser support.

Why this is likely: Meta's hiring page describes building on existing code with the CoderPad assistant, current AI-enabled prompts are multi-part builds, and Meta is putting generated images and video into Advantage+ creative and Ads Creative Studio. Medium confidence.

</details>

<a id="q5"></a>

#### Q5. (AI assistant allowed) The assistant wrote a distillation loss that trains a surface ranker (student) from a central model's click probabilities (teacher) plus the real label. Review it like a pull request: find the defects, decide whether to merge, and write the tests that would have caught them.

Round: AI-enabled coding. AI policy: Provided (CoderPad assistant). Type: Review. Difficulty: Hard. Topic: Knowledge distillation for ranking.

<details>
<summary>Show answer</summary>

Task: Review this assistant draft. The student outputs a logit, the teacher gives a probability, and the loss should be alpha times BCE on the label plus (1 - alpha) times BCE on the teacher probability.

```python
import numpy as np

# Assistant draft: distill the central model (teacher) into a surface ranker (student).
def kd_loss(student_logit, teacher_prob, label, alpha=0.5):
    teacher_p = 1 / (1 + np.exp(-teacher_prob))          # D1: teacher_prob is already a probability
    student_p = 1 / (1 + np.exp(-student_logit))
    hard = -(label * np.log(student_p) + (1 - label) * np.log(1 - student_p))       # D2: log(0) at large |logit|
    soft = np.softplus(student_logit) - teacher_p * student_logit                    # D3: np.softplus does not exist
    return np.mean(alpha * hard + alpha * soft)                                      # D4: weights should be alpha and 1 - alpha
```

What they grade: finding every defect with a reason, a clear merge decision, a numerically stable rewrite, and tests that fail on the draft.

Approach: Decision: do not merge. Four defects. D1: the teacher value is already a probability, and the draft applies a sigmoid again, squashing every target toward 0.5 to 0.73, so the student learns from blurred labels. D2: log(sigmoid(z)) underflows to log(0) for large negative logits and returns inf. D3: np.softplus does not exist in NumPy; this is a hallucinated API that only fails when the function first runs, which is why a quick read misses it. D4: both terms use alpha, so the weights sum to 2 alpha instead of 1, which silently changes the effective learning rate when someone tunes alpha.

The rewrite uses one identity: BCE(y, z) = softplus(z) - y z, which works for soft targets too, so mixing the targets is the same as mixing the two losses. softplus comes from np.logaddexp(0, z), which is stable at any magnitude.

Code:

```python
import numpy as np

def softplus(z):
    return np.logaddexp(0.0, z)                 # log(1 + e^z), stable for large |z|

def kd_loss(student_logit, teacher_prob, label, alpha=0.5):
    """Mean of alpha * BCE(label) + (1 - alpha) * BCE(teacher_prob), from the logit.
    BCE(y, z) = softplus(z) - y * z, so both terms share one stable formula."""
    z = np.asarray(student_logit, dtype=float)
    t = np.clip(np.asarray(teacher_prob, dtype=float), 0.0, 1.0)
    y = np.asarray(label, dtype=float)
    target = alpha * y + (1 - alpha) * t        # mixing targets equals mixing the two losses
    return float(np.mean(softplus(z) - target * z))

def grad(student_logit, teacher_prob, label, alpha=0.5):
    z = np.asarray(student_logit, dtype=float)
    target = alpha * np.asarray(label, float) + (1 - alpha) * np.asarray(teacher_prob, float)
    return (1 / (1 + np.exp(-z)) - target) / z.size

z = np.array([-3.0, 0.2, 4.0]); t = np.array([0.05, 0.6, 0.9]); y = np.array([0, 1, 1])
# matches the naive two-term loss where the naive one is finite
p = 1 / (1 + np.exp(-z))
bce = lambda q: -(q * np.log(p) + (1 - q) * np.log(1 - p))
assert abs(kd_loss(z, t, y, 0.3) - np.mean(0.3 * bce(y) + 0.7 * bce(t))) < 1e-12
# finite at extreme logits, where the draft returns inf or nan
assert np.isfinite(kd_loss(np.array([-800.0, 800.0]), np.array([0.0, 1.0]), np.array([0, 1])))
# gradient check
eps = 1e-6
num = [(kd_loss(z + eps * np.eye(3)[i], t, y) - kd_loss(z - eps * np.eye(3)[i], t, y)) / (2 * eps) for i in range(3)]
assert np.allclose(num, grad(z, t, y), atol=1e-8)
# the student matching the teacher exactly minimises the soft term (alpha = 0)
zt = np.log(t / (1 - t))
assert kd_loss(zt, t, y, 0.0) <= kd_loss(zt + 0.1, t, y, 0.0)
assert not hasattr(np, "softplus")
print("ok")
```

Verify: the new loss equals the naive two-term loss where the naive one is finite, stays finite at logits of plus or minus 800, matches a finite-difference gradient, and is minimized at the teacher's logit when alpha is 0.

Pitfalls: check each input's type and range even when the code has the familiar Hinton distillation shape, trace where every sigmoid is applied, and test extreme logits as well as moderate ones.

Follow-ups: teacher predictions are a day stale (log teacher version and freshness, drop or down-weight stale rows); distill representations instead of outputs; choose alpha per surface by offline NE.

Why this is likely: Meta's hiring page says candidates must review and verify assistant output, and Meta's engineering blog describes transferring the central ads model's knowledge to user-facing models through distillation and representation transfer. Medium confidence on this exact task.

</details>

<a id="q6"></a>

#### Q6. Implement block-sparse causal attention over a user's event sequence in NumPy: query block b attends to key blocks b - 1 and b only. Prove it matches a dense masked reference and state the cost.

Round: AI-enabled coding (ML coding version). AI policy: Provided (CoderPad assistant, if run in the AI-enabled round; ask the recruiter). Type: Build. Difficulty: Hard. Topic: Attention for long user sequences.

<details>
<summary>Show answer</summary>

Task: Long engagement histories (thousands of events) make full attention cost O(n squared). Write the block version with the same outputs as a dense implementation that applies the identical visibility mask.

What they grade: correct masking (causal inside the current block, full visibility of the previous block), numerical stability, a dense reference test, and a clear complexity argument.

Approach: Split the sequence into blocks of size B. For query block b, gather keys from blocks b - 1 and b, compute scores, apply a causal mask that only bites inside block b, and use a max-subtracted softmax. After the first block each query sees B + 1 to 2B keys, so time and memory per layer are O(n B) instead of O(n squared). With n = 4,096 and B = 256 that is at most 512 keys per query instead of up to 4,096, about 8x fewer entries than the full n by n matrix, or about 4x fewer than dense causal attention. Requiring n to be a multiple of B keeps every tile full, which is what makes this friendly to GPU kernels; pad the sequence otherwise.

Alternatives: a sliding window of exactly w keys per query has smoother coverage but produces ragged tiles that waste GPU work; global summary tokens plus local blocks capture long-range interests at small extra cost; linear attention removes the window but usually loses accuracy on recommendation data. I would start with blocks and add a few summary tokens if long-range recall drops.

Code:

```python
import numpy as np

def dense_causal_window(q, k, v, window):
    """Reference: position i attends to j with i - window < j <= i. O(n^2) memory."""
    n, d = q.shape
    s = q @ k.T / np.sqrt(d)
    i, j = np.arange(n)[:, None], np.arange(n)[None, :]
    s = np.where((j <= i) & (j > i - window), s, -np.inf)
    w = np.exp(s - s.max(axis=1, keepdims=True))
    return (w / w.sum(axis=1, keepdims=True)) @ v

def block_causal_attention(q, k, v, block):
    """Block-sparse version: query block b attends to key blocks b-1 and b (causal inside).
    After the first block each query sees block + 1 to 2 * block keys, so cost is O(n * block), not O(n^2).
    n must be a multiple of block (pad the sequence otherwise)."""
    n, d = q.shape
    assert n % block == 0, "pad to a multiple of the block size"
    out = np.empty_like(v)
    for b in range(n // block):
        qs = slice(b * block, (b + 1) * block)
        ks = slice(max(0, (b - 1) * block), (b + 1) * block)
        s = q[qs] @ k[ks].T / np.sqrt(d)
        qi = np.arange(qs.start, qs.stop)[:, None]
        kj = np.arange(ks.start, ks.stop)[None, :]
        s = np.where(kj <= qi, s, -np.inf)               # causal; block b-1 is fully visible
        w = np.exp(s - s.max(axis=1, keepdims=True))
        out[qs] = (w / w.sum(axis=1, keepdims=True)) @ v[ks]
    return out

def visible_mask(n, block):
    i, j = np.arange(n)[:, None], np.arange(n)[None, :]
    return (j <= i) & (j // block >= i // block - 1)

rng = np.random.default_rng(0)
n, d, B = 64, 16, 8
q, k, v = (rng.standard_normal((n, d)) for _ in range(3))
out = block_causal_attention(q, k, v, B)
# compare with a dense reference that uses exactly the same visibility mask
s = q @ k.T / np.sqrt(d)
s = np.where(visible_mask(n, B), s, -np.inf)
w = np.exp(s - s.max(axis=1, keepdims=True)); ref = (w / w.sum(axis=1, keepdims=True)) @ v
assert np.allclose(out, ref, atol=1e-10)
# with block >= n it reduces to full causal attention
assert np.allclose(block_causal_attention(q, k, v, n), dense_causal_window(q, k, v, n), atol=1e-10)
# no future leakage: changing the last value row must not change earlier outputs
v2 = v.copy(); v2[-1] += 100
assert np.allclose(block_causal_attention(q, k, v2, B)[:-1], out[:-1])
# after the first block each query sees B + 1 to 2B keys
counts = visible_mask(n, B).sum(axis=1)
assert counts[B:].min() == B + 1 and counts.max() == 2 * B
print("ok", counts[:3], counts[B:B + 3])
```

Verify: block output equals the dense masked reference to 1e-10; with B = n it equals full causal attention; perturbing the last value row does not change earlier outputs (no future leakage); visible key counts are 1, 2, 3 in the first block and B + 1 upward after it.

Pitfalls: apply the causal mask inside the current block, leave the previous block fully visible (masking it leaves the first query of each block attending only to itself), and subtract the row max before the softmax.

Follow-ups: fuse it into one kernel; add learned summary tokens; how block size trades recall of older events against cost.

Why this is likely: an older Research Engineer report from a generative AI team describes an "AI coding" round run as ML-domain coding, while a recent report says it was LeetCode-style, so ask your recruiter which version you get. Meta's engineering blog says its newest ads foundation model replaced full self-attention with block-aligned sparse attention for long user sequences. Low confidence on the round format.

</details>

### AI and ML system design

<a id="q7"></a>

#### Q7. Design a system that generates image and video ad variants for advertisers, filters them for policy and brand safety, chooses which variants to show, and learns from results. Cover the data flow, models, latency and cost.

Round: AI and ML design. AI policy: Provided (CoderPad assistant). Type: Design. Difficulty: Hard. Topic: Generative ad creative systems.

<details>
<summary>Show answer</summary>

Approach: I split the system into an offline creation path and an online selection path, because generation is slow and expensive while ad delivery runs in milliseconds.

Creation (seconds to minutes, async): the advertiser uploads a product image, text and brand kit. A generation service calls an image model for backgrounds, crops and new compositions, a video model for short clips, and an LLM for headline and body variants under the advertiser's rules (Q15). Every output gets a perceptual hash, a policy classifier score, a brand-safety score and an embedding. Variants that fail policy are dropped with a logged reason; near duplicates are removed (Q4). Survivors go to a variant store keyed by advertiser and ad, with model version and prompt recorded for audit. Advertisers can preview and reject, and a rejection is a training signal.

Selection (milliseconds, online): retrieval and ranking already score ads. Each variant becomes a candidate with features from its embedding. Early on there is no data per variant, so I treat choice among one ad's variants as a contextual bandit: Thompson sampling on predicted conversion with a small exploration budget per advertiser, then let ranking take over once variants have enough impressions.

Learning: impressions, clicks and conversions join back to the variant id, which feeds the ranker, the bandit, and a reward model that steers future generation toward variants that work for similar products.

Numbers: if 1 million ads get 8 image variants each per week, that is 8 million generations a week, about 13 a second on average. At an assumed 2 GPU seconds per image, that is roughly 27 GPUs busy on average, so batch the jobs off-peak. Video at 30 seconds per clip costs about 15x per item, so generate video only for ads with enough spend to test it.

Alternatives: generating at request time (fresh but impossible inside a sub-second ad budget); human-only creative (safe, slow); A/B testing every variant (too slow with dozens per ad, which is why a bandit wins).

Risks: misleading claims and brand damage (policy model plus an approved-claims list, human review for sensitive verticals); generated people and likeness issues; feedback loops that converge on clickbait (optimize conversions and advertiser value, not clicks); label leakage from preview rejections.

Why this is likely: Meta is building its newest image and video models into Advantage+ creative and Ads Creative Studio, a recent Research Engineer loop had two AI design rounds, and the job lists generative AI and A/B testing. Medium confidence on the exact prompt.

</details>

<a id="q8"></a>

#### Q8. A huge central ads model is too slow to serve on every request. Design how its knowledge reaches the per-surface ranking models within a tight latency budget, and how you would prove it helped.

Round: AI and ML design. AI policy: Provided (CoderPad assistant). Type: Design. Difficulty: Hard. Topic: Foundation model to production ranker transfer.

<details>
<summary>Show answer</summary>

Approach: The central model trains on data from every surface and objective but is far too expensive to run per candidate. There are three ways to move its knowledge into small rankers that do serve, and I would combine them.

1. Output distillation: the teacher scores training examples offline, and each student trains on a mix of the true label and the teacher's probability (the loss in Q5). Cheap at serving time, since only the student runs. It needs teacher scores for the student's training rows, so teacher inference runs as a batch job.
2. Representation transfer: the teacher produces user and ad embeddings that the student consumes as features. User embeddings depend on long histories, so precompute them when the history changes, store them, and read them at request time. This spends teacher compute off the request path. Meta's Solaris goes further. As ranking narrows a request to its top candidates, async jobs with elastic capacity compute foundation-model embeddings for those user-ad pairs and deliver them just before the final ranker needs them.
3. Shared sequence memory: if the teacher summarizes a user's long event history, export that summary instead of making each student reprocess thousands of events.

Numbers: suppose the student budget is 20 ms per request for 500 candidates. A teacher forward pass that costs 100x the student cannot fit, but a 1 KB user embedding read from a feature store costs about a millisecond. For 2 billion users refreshed about once a day on average, that is roughly 23,000 refreshes a second, a steady batch load you can plan GPUs for.

Alternatives: serve the teacher directly on a small candidate set (best quality, hardest latency); train each surface model alone (simplest, wastes cross-surface data); output distillation only (no serving features to keep fresh, but transfers less than embeddings).

Risks: staleness (embedding freshness SLOs, and a fallback when the embedding is missing); teacher and student training skew; versioning, because a new teacher changes embedding space, so students must retrain or you keep both versions; feedback loops where the teacher learns from traffic the students shaped.

How to prove it helped: offline NE by surface against the student without teacher features; then an online A/B test on conversions and advertiser value, with latency and calibration as guardrails; and a holdout that keeps the old student to measure long-term drift.

Why this is likely: Meta's engineering blog describes its central ads foundation model transferring knowledge to user-facing models through distillation, representation transfer and elastic precomputation, and the job asks for trade-offs between quality, latency, throughput and cost. Medium confidence.

</details>

<a id="q9"></a>

#### Q9. Size a GPU retrieval stage that scores every eligible ad for each request. Assume 100,000 requests a second and 1 million eligible ads per request. When is it compute bound and when is it memory bound, and what changes as the per-pair model grows?

Round: AI and ML design. AI policy: Provided (CoderPad assistant). Type: Concept plus code. Difficulty: Hard. Topic: Retrieval capacity planning.

<details>
<summary>Show answer</summary>

Task: Turn the assumptions into GPU counts for three per-pair model sizes, find the bottleneck, and say what design change fixes it.

What they grade: explicit assumptions, correct FLOP and byte math, the roofline idea (arithmetic intensity against the GPU's ridge point), and a design conclusion.

Approach: Scoring work is requests x candidates x FLOPs per pair. A two-tower dot product with 256-dimensional embeddings costs 512 FLOPs per pair, which is only about 51 TFLOP/s in total, a fraction of one GPU. The limit is memory. Unbatched, each request streams the whole 512 MB candidate matrix from HBM, so one GPU manages about 6,500 requests a second and the fleet needs about 15 GPUs just for bandwidth. Batching 1,024 users into one matrix multiply reads the ad matrix once per batch, but writing all 1 billion scores back to HBM keeps intensity at about 205 FLOP per byte, below the H100 ridge point of about 295, so it is still memory bound. Fusing top-k selection into the kernel so only the best 1,000 per user leave the chip raises intensity to about 1,000, so the work becomes compute bound and fast.

As the per-pair model grows toward ranking quality, compute dominates: 0.5 MFLOP per pair needs about 169 GPUs at 30% utilization, and 5 MFLOP needs about 1,685. So a richer retrieval model is affordable only with kernel and system work, which is why Meta co-designs the model and the hardware.

Code:

```python
# Back-of-envelope sizing for scoring every eligible ad on GPUs. All inputs are stated assumptions.
R = 100_000            # retrieval requests per second at peak (assumption)
C = 1_000_000          # eligible ads scored per request (assumption)
d = 256                # embedding width
PEAK = 989e12          # dense BF16 FLOP/s of one H100 SXM (NVIDIA spec)
UTIL = 0.30            # sustained fraction of peak we plan for
HBM = 3.35e12          # bytes/s HBM bandwidth of one H100 SXM (NVIDIA spec)

def gpus(flops_per_pair):
    return R * C * flops_per_pair / (PEAK * UTIL)

dot = 2 * d                                   # one multiply and one add per dimension
mlp = 500_000                                 # small per-pair interaction MLP, 0.5 MFLOP
big = 5_000_000                               # ranking-sized per-pair model, 5 MFLOP
for name, f in (("dot", dot), ("mlp", mlp), ("big", big)):
    print(f"{name}: {R * C * f / 1e15:9.3f} PFLOP/s -> {gpus(f):8.1f} GPUs (compute only)")

table = 10_000_000 * d * 2                    # 10M ads, BF16
print(f"ad table: {table / 1e9:.2f} GB, fits in one 80 GB GPU")
per_req_bytes = C * d * 2                     # unbatched: stream the candidate matrix per request
print(f"unbatched dot: {HBM / per_req_bytes:.0f} req/s per GPU -> {R / (HBM / per_req_bytes):.1f} GPUs (memory bound)")

U = 1024                                      # users batched into one (U x d) @ (d x C) matmul
flops = 2 * U * C * d
naive_bytes = C * d * 2 + U * d * 2 + U * C * 2      # writes every score back to HBM
fused_bytes = C * d * 2 + U * d * 2 + U * 1000 * 6   # fused top-1000 (id + score) per user
ridge = PEAK / HBM
print(f"intensity naive {flops / naive_bytes:.0f}, fused top-k {flops / fused_bytes:.0f}, ridge {ridge:.0f} FLOP/byte")

assert round(gpus(dot), 2) == 0.17
assert round(gpus(mlp)) == 169 and round(gpus(big)) == 1685
assert round(R / (HBM / per_req_bytes), 1) == 15.3
assert flops / naive_bytes < ridge < flops / fused_bytes
```

Verify: the asserts pin each GPU count and the fused versus naive intensity against the ridge point.

Pitfalls: count bytes moved next to FLOPs, plan for a realistic utilization well below 100%, and include the score write-back in the byte count.

Follow-ups: shard the ad matrix across GPUs; serve in FP8; cut candidates with a coarse index first and compare recall.

Why this is likely: Meta's engineering blog describes its ads retrieval engine scoring every eligible ad with near-ranking quality through model and GPU co-design, and the job asks for latency, throughput and cost trade-offs. Medium confidence on this framing.

</details>

<a id="q10"></a>

#### Q10. The next ads model needs 4x the training FLOPs per example. The trainer log shows 1.2 million examples a second on 1,024 GPUs at 30 GFLOPs forward per example. Compute today's MFU and the run time at 4x FLOPs for three MFU targets, then say where you would look for the missing utilization.

Round: AI and ML design. AI policy: Provided (CoderPad assistant). Type: Concept plus code. Difficulty: Medium. Topic: Training efficiency.

<details>
<summary>Show answer</summary>

Task: Model FLOPs utilization (MFU) is achieved model FLOPs per second divided by the cluster's peak. Use about 3x forward FLOPs for forward plus backward, a peak of 989 dense BF16 TFLOP/s per H100, and 200 billion examples per run.

What they grade: the MFU formula, consistent units, turning MFU into calendar time, and a concrete profiling plan.

Approach: Today: 90 GFLOPs x 1.2 million per second = 108 PFLOP/s, against 1,024 x 989 TFLOP/s = 1.01 EFLOP/s peak, so MFU is about 10.7% and a run takes about 1.9 days. Quadruple the FLOPs per example at the same MFU and the run takes about 7.7 days, too slow to iterate on. At 20% MFU it is about 4.1 days and at 25% about 3.3 days. So doubling MFU is worth as much as doubling the cluster.

Where the utilization goes in recommendation training: embedding lookups and all-to-all communication for sharded embedding tables (overlap communication with dense compute, and pick the sharding plan with a cost model); many small kernels in feature interaction layers (fuse them; reformulating attention-like pieces into one kernel is a known win); input pipeline stalls (check data loader time per step); and low precision not applied to the dense layers. I would take one step's trace from the profiler, sort by time, and fix the top item, then repeat.

Code:

```python
GPUS = 1024
PEAK = 989e12                       # dense BF16 FLOP/s per H100 SXM
fwd = 30e9                          # forward FLOPs per example (from the model profiler)
train = 3 * fwd                     # forward + backward is about 3x forward
throughput = 1.2e6                  # examples/s across the job (from the trainer log)
dataset = 2e11                      # examples per training run

def mfu(flops_per_example, ex_per_s):
    return flops_per_example * ex_per_s / (GPUS * PEAK)

def days(flops_per_example, mfu_target):
    ex_per_s = mfu_target * GPUS * PEAK / flops_per_example
    return dataset / ex_per_s / 86400

base = mfu(train, throughput)
print(f"baseline MFU {base:.1%}, run time {dataset / throughput / 86400:.2f} days")
big = 4 * train
for target in (base, 0.20, 0.25):
    print(f"4x FLOPs at {target:.1%} MFU: {days(big, target):.2f} days")
assert abs(base - 0.1066) < 0.001
assert abs(days(big, base) - 4 * dataset / throughput / 86400) < 1e-6
assert days(big, 0.25) < dataset / throughput / 86400 * 2
```

Verify: MFU reproduces about 10.7%; 4x FLOPs at constant MFU exactly quadruples the time; 25% MFU keeps the bigger model under twice the current run time.

Pitfalls: count model FLOPs, since recomputation inflates hardware FLOPs; quote the dense peak; and add the time lost to restarts to the run estimate.

Follow-ups: how activation checkpointing changes MFU and memory; when to add GPUs instead; how to budget for failures across thousands of GPUs.

Why this is likely: Meta's engineering blog says its newest ads foundation model quadrupled training FLOPs while raising end-to-end efficiency to 20 to 25% MFU, and the job asks you to find training bottlenecks through profiling. Medium confidence.

</details>

### Evaluation and experimentation

<a id="q11"></a>

#### Q11. Design the evaluation that decides whether a generated-creative model can launch. You have an LLM judge for policy and quality, 100 human-labeled variants, and the online ad system. What gates do you set?

Round: AI and ML design. AI policy: Provided (CoderPad assistant). Type: Concept plus code. Difficulty: Hard. Topic: Evaluation of generative models.

<details>
<summary>Show answer</summary>

Task: Build an offline gate, an online test and monitoring for a model whose outputs go straight into paid ads.

What they grade: calibrating the judge before trusting it, separate gates for safety and quality, an online design tied to business metrics, and monitoring after launch.

Approach: Offline, three layers. First, hard checks with no model: format, length, brand present, approved claims only (the checker in Q15). Second, the LLM judge, but only after I measure its agreement with human raters. A judge can score well on agreement while missing many violations, so I gate on Cohen's kappa of at least 0.6 and violation recall of at least 0.95 on the human set, and I grow the human set to a few hundred items stratified by vertical before launch. Third, quality: judge pairwise preference against the current creative on a fixed prompt set, with position swapped to remove order bias.

Online: an A/B test randomized by advertiser, because variants of one advertiser share a budget (Q12). Primary metric is advertiser value per impression (conversions weighted by value); guardrails are policy reports, hide rate, ad load and latency. Then a slow ramp with a holdout.

Monitoring: weekly human audit sample, judge drift checks, and alerts on policy-report rate by vertical.

Code:

```python
from collections import Counter

def cohen_kappa(a, b):
    """Agreement between two raters beyond chance. a, b: equal-length label lists."""
    n = len(a)
    po = sum(x == y for x, y in zip(a, b)) / n
    ca, cb = Counter(a), Counter(b)
    pe = sum(ca[k] * cb[k] for k in set(a) | set(b)) / (n * n)
    return (po - pe) / (1 - pe) if pe < 1 else 1.0

def recall(pred, gold, positive="violation"):
    tp = sum(p == g == positive for p, g in zip(pred, gold))
    return tp / max(1, sum(g == positive for g in gold))

def gate(judge, human, min_kappa=0.6, min_violation_recall=0.95):
    k, r = cohen_kappa(judge, human), recall(judge, human)
    return {"kappa": round(k, 3), "violation_recall": round(r, 3),
            "use_judge": k >= min_kappa and r >= min_violation_recall}

human = ["ok"] * 80 + ["violation"] * 20
judge_good = ["ok"] * 78 + ["violation"] * 2 + ["violation"] * 19 + ["ok"]
judge_lax = ["ok"] * 80 + ["violation"] * 12 + ["ok"] * 8
g, l = gate(judge_good, human), gate(judge_lax, human)
print(g, l)
assert g["use_judge"] is True and g["violation_recall"] == 0.95
assert l["use_judge"] is False and l["violation_recall"] == 0.6
assert abs(cohen_kappa(human, human) - 1.0) < 1e-12
```

Verify: the good judge passes with kappa 0.908 and recall 0.95; the lax judge has a decent kappa of 0.706 but recall 0.6, so it fails, which shows why agreement alone is a weak gate.

Pitfalls: calibrate the judge against human labels first, test on prompts the model never saw in tuning, and randomize by advertiser when advertisers share budgets.

Follow-ups: how many human labels you need for a tight recall estimate; judge model upgrades; per-vertical gates for health and finance.

Why this is likely: the job asks you to establish evaluation frameworks with offline metrics, online experiments and monitoring, Meta's design rounds run with the assistant available, and generated ads carry policy risk. Medium confidence.

</details>

<a id="q12"></a>

#### Q12. An A/B test of a new ranking model shows the share of users who converted up 3% and the share of users who clicked down 2%, both significant. Decide what to ship, check the statistics, and explain how advertiser budgets could fool the test.

Round: AI and ML design. AI policy: Provided (CoderPad assistant). Type: Concept plus code. Difficulty: Medium. Topic: Online experimentation for ads.

<details>
<summary>Show answer</summary>

Task: Each arm has 2 million users: control has 30,000 converting users and 140,000 clickers, treatment has 30,900 and 137,200. Confirm significance, then decide.

What they grade: correct test math, choosing the right primary metric, and spotting interference through shared budgets.

Approach: Both differences hold up: the share of users who converted rises from 1.50% to 1.545% (z about 3.7, 95% CI of the difference from +0.021 to +0.069 points) and the click rate falls from 7.0% to 6.86% (z about -5.5). Fewer clicks with more conversions usually means the model shows ads people act on rather than ads people tap, which is good for advertisers and users. I would ship only if advertiser value and revenue per impression hold and guardrails (ad load, hides, latency) are flat.

Budgets can fool this test. If control and treatment users share each advertiser's daily budget, the treatment can win by spending budget earlier on its users, so control sees fewer good ads and looks worse. At full launch there is no control to take budget from, and the gain shrinks. Fixes: split each advertiser's budget between arms, or randomize at the advertiser level (more variance, needs more advertisers), and compare pacing and spend share between arms as a check.

Alternatives: interleaving gives faster ranking signal but cannot measure budget effects; a long holdout catches slow effects but costs revenue.

Code:

```python
import math

def two_prop(x1, n1, x2, n2):
    """Difference p2 - p1 with a 95% CI (unpooled) and a pooled z statistic."""
    p1, p2 = x1 / n1, x2 / n2
    se = math.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    pp = (x1 + x2) / (n1 + n2)
    z = (p2 - p1) / math.sqrt(pp * (1 - pp) * (1 / n1 + 1 / n2))
    return p2 - p1, (p2 - p1 - 1.96 * se, p2 - p1 + 1.96 * se), z

N = 2_000_000                                   # users per arm
conv = two_prop(30_000, N, 30_900, N)           # users with at least one conversion
ctr = two_prop(140_000, N, 137_200, N)          # users with at least one click
base = {"conversion": 30_000 / N, "click": 140_000 / N}
for name, (diff, ci, z) in (("conversion", conv), ("click", ctr)):
    print(f"{name}: {diff / base[name]:+.1%} relative, diff {diff:+.5f}, "
          f"95% CI [{ci[0]:+.5f}, {ci[1]:+.5f}], z = {z:.2f}")
assert conv[1][0] > 0 and conv[2] > 1.96          # conversions up, significant
assert ctr[1][1] < 0 and ctr[2] < -1.96           # clicks down, significant
assert abs(conv[0] / (30_000 / N) - 0.03) < 1e-9  # +3% relative
assert abs(ctr[0] / (140_000 / N) + 0.02) < 1e-9  # -2% relative
```

Verify: the asserts confirm +3% and -2% relative changes and both z statistics beyond 1.96.

Pitfalls: make conversions the primary metric for a conversion objective, correct for repeated looks if you check daily, and compare spend shares between arms before calling a win. If a user can convert more than once, use per-user conversion counts with a t-test or the delta method; the binomial test assumes 0 or 1 per user. Click-through per impression also needs the delta method, because the impression is not the unit of randomization.

Follow-ups: how many users you need to detect +1%; variance reduction with pre-period covariates; what to do when long-term holdouts disagree.

Why this is likely: the job's minimum qualifications include A/B testing and metric-driven evaluation, and Meta reports its central ads model's gains as conversion and click-through improvements. Medium confidence.

</details>

### Debugging and optimizing production models

<a id="q13"></a>

#### Q13. After a cross-surface data-mixing change, eval NE regresses only on offsite conversions. Read the trace below, find the root cause, and fix it without retraining from scratch.

Round: AI and ML design. AI policy: Provided (CoderPad assistant). Type: Trace debug. Difficulty: Hard. Topic: Training data pipelines and calibration.

<details>
<summary>Show answer</summary>

Task: Explain the regression from this evaluation trace and the config diff, then fix it.

```text
eval  model=v41 (before mix change)  model=v42 (after)
surface        NE      calib  |  NE      calib
facebook_feed  0.8120  1.01   |  0.8113  1.00
instagram      0.8034  0.99   |  0.8029  1.00
offsite_conv   0.8571  1.02   |  0.8934  1.97
overall        0.8240  1.01   |  0.8301  1.21

config diff (data_mix.yaml)
-  offsite_conv: {weight: 1.0}
+  offsite_conv: {weight: 1.0, neg_keep_rate: 0.5}
   loss_reweight: false
```

What they grade: localizing before theorizing, reading calibration next to NE, connecting the config change to a known formula, and a fix you can validate fast.

Approach: The regression is on one surface, so it is not the architecture. On that surface calibration (sum of predictions over sum of labels) jumped from 1.02 to 1.97: the model now predicts about twice as many conversions as happen. The diff explains it: the mix change keeps only half of the offsite negatives but leaves loss reweighting off. A model trained that way learns p' = p / (p + (1 - p) w) with w = 0.5, which is about 2p for rare events. NE punishes miscalibration, so it rises even though ranking order inside the surface may be unchanged.

Fix options: apply the standard correction q = p' / (p' + (1 - p') / w) at serving time for that surface (immediate, no retraining); or turn on loss reweighting with weight 1 / w for kept negatives and fine-tune from the current checkpoint. I would ship the correction now, then fix the config and add a check that fails any mix change that sets a keep rate without reweighting or correction.

Code:

```python
import numpy as np

def correct(p_trained, w):
    """Undo negative downsampling at rate w (keep each negative with probability w):
    q = p / (p + (1 - p) / w)."""
    return p_trained / (p_trained + (1 - p_trained) / w)

def calib(pred, y):
    return pred.sum() / y.sum()          # 1.0 is perfectly calibrated in aggregate

rng = np.random.default_rng(3)
n = 400_000
true_p = rng.beta(1, 60, n)              # offsite conversion rates around 1.6%
y = rng.random(n) < true_p
# The mixing change kept 50% of offsite negatives but forgot the correction,
# so the model learned p' = p / (p + (1 - p) * w) with w = 0.5:
w = 0.5
p_trained = true_p / (true_p + (1 - true_p) * w)
print(f"calibration before fix {calib(p_trained, y):.2f}, after fix {calib(correct(p_trained, w), y):.2f}")
assert calib(p_trained, y) > 1.8
assert abs(calib(correct(p_trained, w), y) - 1.0) < 0.05
assert np.allclose(correct(p_trained, w), true_p)
```

Verify: on synthetic data with the same downsampling, calibration goes from about 1.97 to about 1.0 and the corrected probabilities match the true ones.

Pitfalls: break NE down by surface first (the overall number moved because one surface moved), fix the trained model with a correction or a fine-tune, and read calibration next to AUC, because AUC ignores calibration and would hide this bug.

Follow-ups: per-surface calibration alerts; why conversions with delayed labels need a separate correction; how a bidding system reacts to 2x overprediction (it overbids).

Why this is likely: Meta's engineering blog describes a new cross-surface data-mixing recipe for its central ads model, the downsampling correction formula comes from Meta's own click-prediction paper, and the guide on AI-era interviews asks for a trace or debugging question in the role's domain. Medium confidence.

</details>

<a id="q14"></a>

#### Q14. A ranking model with 2.5x the compute launched and p99 latency blew the serving budget. The profile says the user sequence tower dominates. Cut the cost without losing the quality gain, and show the math.

Round: AI and ML design. AI policy: Provided (CoderPad assistant). Type: Optimize. Difficulty: Hard. Topic: Inference optimization.

<details>
<summary>Show answer</summary>

Task: The model has a user tower over a long event history, an ad tower, and a user-by-ad interaction. It scores 500 candidates per request. Find what to change, in order of payoff.

What they grade: reading the profile before guessing, structural fixes ahead of micro-optimizations, quantified savings, and attention to tail latency rather than averages.

Approach: The profile shows the user tower inside the per-candidate loop: the launch scored each (user, ad) pair as one forward pass, so the 100 MFLOP user tower ran 500 times. Step one fixes the structure: compute the user representation once per request and reuse it for all candidates. That alone cuts compute from 52.5 to 2.6 GFLOP per request, about 20x. Step two: ad embeddings change only when the ad or model changes, so precompute them offline and cache them; per-request compute drops to 0.6 GFLOP, about 88x below the launch. Step three: precompute the user sequence summary when new events arrive instead of on the request path.

After that come the smaller steps: batch candidates into one kernel call, run BF16 or FP8 for the dense layers after checking NE, and fuse small kernels. For p99, keep GPU utilization near 70% rather than 90%: in a simple queue the waiting time grows as rho / (1 - rho), so going from 70% to 85% more than doubles the queueing delay.

Code:

```python
# Per-request compute for scoring n_ads candidates, before and after factoring the model.
U = 100e6        # user/sequence tower FLOPs (attention over the long event history)
A = 4e6          # ad tower FLOPs per ad
X = 1e6          # user x ad interaction FLOPs per pair
n_ads = 500

naive = n_ads * (U + A + X)          # the launch recomputed the user tower inside every pair
factored = U + n_ads * (A + X)       # user tower once per request
cached = U + n_ads * X               # ad embeddings precomputed offline and refreshed
print(f"naive {naive / 1e9:.1f} GFLOP, factored {factored / 1e9:.2f}, "
      f"with cached ad embeddings {cached / 1e9:.2f} ({naive / cached:.0f}x less)")

# p99 headroom: at 70% GPU utilisation an M/M/1-style queue waits rho / (1 - rho) service times.
for rho in (0.5, 0.7, 0.85):
    print(f"utilisation {rho:.0%}: mean queueing delay {rho / (1 - rho):.1f}x service time")

assert naive / cached > 80
assert naive / factored > 20
```

Verify: confirm in an offline replay that scores match the old model to numerical tolerance after the refactor, then shadow traffic and compare p50, p99 and NE before ramping.

Pitfalls: remove the structural waste before quantizing, so the quality gain survives; measure p99 latency; and put the model version in the ad embedding cache key, so a model update never serves stale vectors.

Follow-ups: what to do when user features must be real time; how to set a cache TTL; how to share user representations across surfaces.

Why this is likely: the job asks you to find and resolve bottlenecks in training and inference through profiling and instrumentation, and Meta's engineering blog describes growing its central ads model's complexity 2.5x while using precomputation to stay within latency. Medium confidence.

</details>

<a id="q15"></a>

#### Q15. Adapt a foundation LLM to write ad text that follows each advertiser's rules (length limits, brand name, banned words, approved claims only). Choose between prompting, LoRA and full fine-tuning, and build the rule checker that gates every output.

Round: AI and ML design. AI policy: Provided (CoderPad assistant). Type: Concept plus code. Difficulty: Hard. Topic: LLM adaptation for production.

<details>
<summary>Show answer</summary>

Task: Pick an adaptation method with reasons and numbers, then write a deterministic checker that rejects any output breaking the advertiser's spec.

What they grade: a reasoned choice with cost and quality trade-offs, the training data plan, a hard constraint layer that never trusts the model, and evaluation.

Approach: Start with prompting plus retrieval of the advertiser's approved claims; it is cheap and shows the ceiling. If it falls short on style or rule-following, use LoRA on an open model: it trains well under 1% of the weights, so many adapters (per vertical or per language) can share one base model in serving, and training runs on a few GPUs. Full fine-tuning gives the most control but copies the whole model per variant and costs far more to train and serve; I would use it only if LoRA plateaus on offline quality.

Training data: past ads that passed policy and performed well, paired with their product inputs, with low performers and rejected ads used as negatives for a preference step later. Remove ads with claims that were later disputed.

The checker runs on every output regardless of the model. Any number in the text must come from an approved claim, which stops the model from inventing discounts.

Code:

```python
import re

SPEC = {"headline_max": 40, "body_max": 125,
        "banned": ["guaranteed", "cure", "risk-free", "#1"],
        "approved_claims": ["free returns", "2-year warranty"]}

def check_ad(ad, brand, spec=SPEC):
    """Return a list of violations for one generated ad {headline, body}."""
    v = []
    if len(ad["headline"]) > spec["headline_max"]:
        v.append("headline too long")
    if len(ad["body"]) > spec["body_max"]:
        v.append("body too long")
    text = f'{ad["headline"]} {ad["body"]}'.lower()
    if brand.lower() not in text:
        v.append("brand missing")
    v += [f"banned: {w}" for w in spec["banned"] if re.search(r"(?<!\w)" + re.escape(w) + r"(?!\w)", text)]
    # any number or percentage must come from an approved claim, so the model cannot invent offers
    scrubbed = text
    for c in spec["approved_claims"]:
        scrubbed = scrubbed.replace(c, "")
    if re.search(r"\d", scrubbed):
        v.append("unapproved number")
    return v

good = {"headline": "Acme trail shoes", "body": "Light, grippy and built for mud. Free returns and a 2-year warranty."}
bad = {"headline": "Acme: the #1 shoe, guaranteed to make you faster forever", "body": "Save 70% today only."}
assert check_ad(good, "Acme") == []
problems = check_ad(bad, "Acme")
assert "headline too long" in problems and "banned: guaranteed" in problems
assert "banned: #1" in problems and "unapproved number" in problems
assert check_ad({"headline": "Run more", "body": "Trail shoes."}, "Acme") == ["brand missing"]
assert check_ad({"headline": "Acme secure checkout", "body": "Free returns."}, "Acme") == []   # 'cure' inside 'secure' is not banned
print("ok", problems)
```

Verify: a compliant ad passes; the bad ad fails four rules; a missing brand is caught alone.

Pitfalls: match banned terms on word boundaries, since substring matching rejects "secure" for "cure" and "#10" for "#1"; enforce limits in the checker, fill prices and offers from approved claims, and pair any LLM judge with human labels (calibrate it first, as in Q11).

Follow-ups: constrained decoding instead of reject-and-retry; multilingual rules; measuring retry rate as a cost metric.

Why this is likely: the job's preferred qualifications include LLM and foundation model fine-tuning and adaptation for production, and Meta generates ad text, images and video for advertisers inside Advantage+ creative. Medium confidence.

</details>

### Leadership

<a id="q16"></a>

#### Q16. Tell me about a time you led a team that shipped AI-written model code. How did you review it, what did the assistant get wrong, and what did you change in your team's process?

Round: Behavioral. AI policy: Not allowed. Type: Behavioral. Difficulty: Medium. Topic: Technical leadership and AI use.

<details>
<summary>Show answer</summary>

Task: Give one concrete story with your own actions, a real AI mistake, a measurable result, and a lasting process change.

What they grade: ownership and scope at a senior level, honest judgment about AI output, influence on others, and results with numbers.

Approach: Use STAR, and keep the AI part specific. A strong shape:

Situation: my team of five was moving a ranking feature pipeline to a new training framework, and most of the migration code came from coding assistants.

Task: I owned the design and the launch, and needed the new pipeline to match the old one before we could test anything online.

Action: I set a rule that every assistant-written change ships with a parity test against the old pipeline on a fixed day of data. In my own review I caught a generated feature join that used the event time zone instead of UTC, which shifted about 4% of labels by a day; offline NE looked better because of leakage, which made it dangerous. I asked the author to add a test that fails on any label timestamp after the impression. I also paired with two junior engineers on how to prompt for small diffs and read them line by line.

Result: we launched two weeks later than the first plan but with zero parity regressions, and the leakage test caught two more cases in other teams' pipelines in the next quarter. Our review checklist now has a section for AI-written code: parity test, leakage test, and a named human owner.

Pitfalls: say "I" for your own actions, name a real mistake the AI made, and pick a story with numbers.

Follow-ups: what you do when a senior engineer pushes back on the extra tests; how you decide when AI help is not worth it; how you would mentor someone who over-trusts the assistant.

Why this is likely: an aggregated report on Meta loops says an AI-oriented behavioral question shows up in almost every current loop, Meta's Career Profile pre-screen asks about AI tool use, and the job asks for mentoring and rigorous code review. Medium confidence.

</details>

### Project deep dive

<a id="q17"></a>

#### Q17. Walk me through a production ML system you led end to end: why that model and objective, which ablation changed your mind, what failed in production, and the business impact in numbers.

Round: Hiring manager screen and project deep dive. AI policy: Not allowed. Type: Behavioral. Difficulty: Hard. Topic: Technical depth on your own work.

<details>
<summary>Show answer</summary>

Task: Defend one system you led through about 30 minutes of follow-up questions, covering your own decisions, the evidence behind them and the online result.

What they grade: depth on your own work, whether your decisions rested on evidence, how you handled a production failure, and whether the scope fits the level.

Approach: Prepare one system in six parts, each with a number.

1. Problem and metric. What the product needed, the offline metric (for example NE or recall at k) and the online metric it was meant to move.
2. Baseline. What ran before and how strong it was, so the gain has a reference.
3. Two or three key decisions, each with the alternatives you rejected and why: for example a two-tower retrieval model over a cross-encoder because of a 10 ms budget, or a multi-task head over separate models because of shared sparse features.
4. One ablation table. Three to five rows, with the row that changed your mind called out: a feature you expected to matter that did not, or a loss term that only helped after calibration.
5. One production failure. What broke (training and serving skew, a feature pipeline delay, a calibration drift), how you found it, the root cause and the guard you added.
6. Online result. The A/B result with its confidence interval, the guardrails, and what it meant in revenue or advertiser value.

What hiring managers probe: why not a simpler model, how you know the gain was causal rather than seasonal or a logging change, what you personally built versus the team, and what you would redo with what you know now.

Verify: before the interview, check every number against your notes, and rehearse saying "I don't know" followed by how you would find out, because the questions go one level deeper than your slides.

Pitfalls: build the story around decisions and the evidence for each; name what the team did; give every online win its interval and guardrails; tell the failure in full, because it is the part that shows senior judgment.

Follow-ups: what you would change to scale it 10x; how you would hand it to another team; which metric you would drop if you could keep only one.

Why this is likely: a recent Research Engineer report describes a one-hour hiring manager interview with very detailed questions about current work, and a recent Machine Learning Engineer report asks candidates to expand on one impactful project. Medium confidence.

</details>

## Prep checklist

- [ ] Ask the recruiter which rounds your loop has, which subdomain your ML design round covers, and whether the AI coding round is assistant-based or ML coding.
- [ ] Practice two Meta-tagged LeetCode mediums in 45 minutes without running code, stating complexity and dry-running out loud.
- [ ] Try the CoderPad practice environment in your Career Profile and work a small multi-file repo with an assistant: read first, prompt for small diffs, test every change.
- [ ] Rehearse catching a wrong assistant suggestion, such as a made-up library function or a salted hash, and saying why you rejected it.
- [ ] Write normalized entropy, calibration ratio and the negative-downsampling correction from memory, and know when each moves.
- [ ] Draw an ads funnel (retrieval, ranking, auction) and say where a central foundation model, distillation and precomputed embeddings fit.
- [ ] Do capacity math for one design: FLOPs per request, bytes moved, GPUs needed, and where MFU is lost.
- [ ] Prepare an A/B test story with a metric conflict and know how shared budgets bias ads experiments.
- [ ] Design one generative creative system end to end, including policy checks, a bandit for new variants and a human-calibrated judge.
- [ ] Prepare two project deep dives with decisions, ablations, failures and business impact in numbers.
- [ ] Prepare one STAR story about leading engineers who used AI to write production code.

## Sources

- Meta Careers, hiring process and FAQ on AI-assisted interviews: https://www.metacareers.com/hiring-process
- Meta post announcing AI-enabled coding interviews: https://www.linkedin.com/posts/meta_metacareers-interviewing-softwareengineering-activity-7386046074240737280-wnwA
- Glassdoor, Meta Research Engineer interview reviews: https://www.glassdoor.com/Interview/Meta-Research-Engineer-Interview-Questions-EI_IE40772.0,4_KO5,22.htm
- Glassdoor, Meta Machine Learning Engineer interview reviews: https://www.glassdoor.com/Interview/Meta-Machine-Learning-Engineer-Interview-Questions-EI_IE40772.0,4_KO5,30.htm
- 1Point3Acres, Meta interview trends report: https://www.1point3acres.com/interview/guides/meta-interview-trend-2026q4
- Exponent, Meta ML engineer interview experience with the AI-enabled round: https://www.tryexponent.com/experiences/meta-facebook-senior-machine-learning-engineer-interview-8719a7
- Meta Engineering, scaling the Generative Ads Model (GEM): https://engineering.fb.com/2026/10/13/ml-applications/generative-ads-model-gem-scaling-frontier-ads-ai
- Meta Engineering, next-generation Andromeda ads retrieval: https://engineering.fb.com/2026/10/28/ml-applications/meta-andromeda-next-gen-ads-retrieval-gpu-co-design
- Meta Newsroom, Muse Image 2 and Muse Video 2 for ad tools: https://about.fb.com/news/2026/12/introducing-muse-image-2-muse-video-2-new-ai-features/
- He et al., Practical Lessons from Predicting Clicks on Ads at Facebook (normalized entropy, negative downsampling correction): https://research.facebook.com/publications/practical-lessons-from-predicting-clicks-on-ads-at-facebook/
- NVIDIA H100 specifications (peak BF16 FLOPs and HBM bandwidth): https://www.nvidia.com/en-us/data-center/h100/
- liquidslr, LeetCode company-wise problem lists (Meta): https://github.com/liquidslr/leetcode-company-wise-problems
- AI-era interview research behind the question format: AI-assisted rounds at Meta and peers, and the rules for practical, artifact-based questions.
