# Capital One: Staff AI Engineer (Reinforcement Learning for High-Stakes Financial Decisions)

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

Capital One's AI and ML recruiters describe this loop on the company careers site, and AI Engineer candidate reports from 2026 fill in the details. Every round is on video. The recruiters say the hiring team decides the technical content, so for this team expect reinforcement learning depth (bandits, off-policy evaluation, safe exploration) inside the standard rounds. No report for this exact team was found, so treat the RL content as an estimate.

1. Recruiter screen (about 30 minutes). Background, scope of your AI and ML work, logistics. No coding. AI: not relevant.
2. CodeSignal assessment (70 minutes, 4 questions). Data structures and algorithms, pass/fail, proctored, and you pick when to start within a window of days. AI Engineer reports describe four LeetCode-style problems from easy to hard. AI: not allowed (proctored; no assistant).
3. Hiring manager interview (30 minutes). A deep dive on your past projects. AI Engineer reports describe theory questions on the team's specialty, so expect to defend how you evaluated an RL policy before it went live. AI: not relevant.
4. Power Day, system design (60 minutes). An end-to-end system on modern LLM concepts, shaped by the team. A Senior Lead AI Engineer was asked to design an enterprise agent platform. For this team a sequential decision service is a likely variant. AI: not allowed (none reported).
5. Power Day, coding and AI depth (60 minutes). 30 minutes of live CodeSignal coding, then 30 minutes on the team's AI and ML skills. One Senior Lead AI Engineer got an in-place array problem, then a Flask API bug to fix from given code and tests, then guardrails, agent versus workflow, and latency. AI: not allowed (no assistant reported for AI Engineer roles).
6. Power Day, behavioral (60 minutes). STAR format, ownership, and "why" follow-ups. Engineering candidates in 2026 also report a question on how they use AI at work. AI: not allowed (a spoken interview; no tools in use).
7. Power Day, case study (60 minutes). Built on a public Capital One product. Recent AI Engineer and engineering cases used virtual credit cards and ended in reading code you cannot run. AI: not allowed (none reported).
8. Possible agentic coding round. Since September 2026 engineering Power Days include a CodeSignal round with Claude Code: fix a bug in a large unfamiliar app, then build a feature. No AI Engineer report has it yet, so ask your recruiter. Q4 is a drill in that format. AI: provided (Claude Code in CodeSignal) where it runs.

All four Power Day rounds count equally in the final decision.

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | Process a log of account commands (DEPOSIT acct amt, WITHDRAW acct amt, TRANSFER src... | Classic algorithm | CodeSignal assessment | Not allowed | Medium |
| [Q2](#q2) | A decision service returns codes 0 (approve), 1 (manual review), 2 (decline). Group... | Classic algorithm | Power Day coding and AI depth, live coding | Not allowed | Medium |
| [Q3](#q3) | This Flask endpoint returns the cosine similarity of two embedding vectors, and two... | Debug | Power Day coding and AI depth, debug task | Not allowed | Medium |
| [Q4](#q4) | AI assistant allowed, as in Capital One's agentic round. In this decision-service... | Debug | Agentic coding drill (reported for engineering Power Days) | Provided (Claude Code in CodeSignal) | Medium |
| [Q5](#q5) | You have six months of logged credit-offer decisions (context, offer, logging... | Build | Power Day coding and AI depth, AI depth half | Not allowed | Hard |
| [Q6](#q6) | An AI assistant wrote this off-policy evaluation helper for the team. Review it like... | Review | Power Day coding and AI depth, code review | Not allowed | Medium |
| [Q7](#q7) | The team wants to explore new credit-line increase actions without risking losses.... | Concept plus code | Power Day coding and AI depth, AI depth half | Not allowed | Hard |
| [Q8](#q8) | Rewards for a line-increase policy arrive 12 months later as charge-offs. A teammate... | Concept plus code | Power Day coding and AI depth, AI depth half | Not allowed | Hard |
| [Q9](#q9) | The offline estimate for a candidate policy dropped 4% two weeks ago while the... | Trace debug | Power Day coding and AI depth, AI depth half | Not allowed | Hard |
| [Q10](#q10) | Design the offline gate a new decision policy must pass before it gets any live A/B... | Design | Power Day coding and AI depth, AI depth half | Not allowed | Hard |
| [Q11](#q11) | Design a real-time decision service that runs an RL policy for card authorization... | Design | Power Day system design | Not allowed | Hard |
| [Q12](#q12) | Design an enterprise agent platform that many Capital One teams can use to build LLM... | Design | Power Day system design | Not allowed | Hard |
| [Q13](#q13) | A team wants to serve an 8B model for a customer-facing assistant: 3,000 input... | Optimize | Power Day coding and AI depth, AI depth half | Not allowed | Hard |
| [Q14](#q14) | A team wants an LLM agent to handle card disputes end to end. Decide what should be... | Design | Power Day coding and AI depth, AI fundamentals | Not allowed | Medium |
| [Q15](#q15) | Case round: this virtual card validator breaks five business rules. Without running... | Debug | Power Day case study, code reading | Not allowed | Medium |
| [Q16](#q16) | Tell me about a time you used an AI tool in your ML or RL work and it gave you... | Behavioral | Power Day behavioral | Not allowed | Medium |
| [Q17](#q17) | A bandit that picks credit-line offers has run for a year. After a rate shock the main... | Concept plus code | Power Day coding and AI depth, AI depth half | Not allowed | Hard |

### Coding: assessment and live coding

<a id="q1"></a>

#### Q1. Process a log of account commands (DEPOSIT acct amt, WITHDRAW acct amt, TRANSFER src dst amt) against starting balances and return one result string per command, without mutating the input (online assessment, no AI).

Round: CodeSignal assessment. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Simulation, hash maps.
Related practice: [Simple Bank System](https://leetcode.com/problems/simple-bank-system/) (Medium), [Design Memory Allocator](https://leetcode.com/problems/design-memory-allocator/) (Medium).

<details>
<summary>Show answer</summary>

Task: Return the new balance for a valid deposit or withdrawal, "true" for a valid transfer, and "false" for anything invalid: unknown account, non-positive amount, overdraft, transfer to self, or an unknown command.

What they grade: correct edge cases on the first submit, linear time, clean parsing, and no hidden mutation of shared state.

Approach: Copy the balances into a dict so every lookup is O(1) and the caller's data stays untouched. Parse each command once with split, then validate before you change anything, so a failed transfer never leaves money debited from one side only. The whole run is O(n) in commands with O(a) memory for accounts. Capital One's OA problems in 2026 reports are long stateful simulations (a version-control log, block placement queries), and hidden tests target the edge cases, so spend your first two minutes listing them.

```python
def process(accounts, commands):
    bal = dict(accounts)
    out = []
    for cmd in commands:
        op, *args = cmd.split()
        if op == "DEPOSIT":
            acct, amt = args[0], int(args[1])
            if acct not in bal or amt <= 0:
                out.append("false"); continue
            bal[acct] += amt; out.append(str(bal[acct]))
        elif op == "WITHDRAW":
            acct, amt = args[0], int(args[1])
            if acct not in bal or amt <= 0 or bal[acct] < amt:
                out.append("false"); continue
            bal[acct] -= amt; out.append(str(bal[acct]))
        elif op == "TRANSFER":
            src, dst, amt = args[0], args[1], int(args[2])
            if src not in bal or dst not in bal or src == dst or amt <= 0 or bal[src] < amt:
                out.append("false"); continue
            bal[src] -= amt; bal[dst] += amt; out.append("true")
        else:
            out.append("false")
    return out

accts = {"a": 100, "b": 50}
cmds = ["DEPOSIT a 20", "WITHDRAW b 60", "TRANSFER a b 70", "TRANSFER a a 1",
        "WITHDRAW c 1", "DEPOSIT b -5", "WITHDRAW b 120", "FREEZE a"]
assert process(accts, cmds) == ["120", "false", "true", "false", "false", "false", "0", "false"], process(accts, cmds)
assert accts == {"a": 100, "b": 50}  # input not mutated
assert process({}, []) == []
print("q1 ok")
```

Alternatives: an Account class with methods reads better once follow-ups like TOP n arrive, but it costs code you may not have time for in a 70-minute, four-problem set, so start with the dict. Validating with try/except after changing balances is shorter. Explicit pre-checks before any change keep a transfer atomic, so use them.

Verify: the self-test covers overdraft, self-transfer, unknown account, negative amount, an unknown command, and the empty log. Add one test with a million commands to confirm you never rescan the log.

Pitfalls: mutating the input dict; checking the destination after debiting the source; treating amount 0 as valid; integer parsing of "10.5" if the spec allows cents (ask, then use integer cents).

Follow-ups: add a TOP n command that returns the accounts with the most outgoing volume (keep a running counter and sort only on query); add scheduled payments that fire at a timestamp.

Why this is likely: Capital One's AI and ML interview page describes a 70-minute, four-question data structures and algorithms assessment, and October 2026 experienced-hire OA reports describe log-processing simulations like this one (official page high confidence, problem shape medium).

</details>

<a id="q2"></a>

#### Q2. A decision service returns codes 0 (approve), 1 (manual review), 2 (decline). Group an array of codes in place so all 0s come first, then 1s, then 2s, in one pass and O(1) extra space (Power Day live coding, no AI).

Round: Power Day coding and AI depth, live coding. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Two pointers, in-place partition.
Related practice: [Sort Colors](https://leetcode.com/problems/sort-colors/) (Medium).

<details>
<summary>Show answer</summary>

Task: Partition the array in place with a single pass and constant extra memory, and explain why a counting sort is not what they asked for.

What they grade: the invariant stated before coding, correct pointer moves, and tests on tiny arrays.

Approach: Use three pointers, the Dutch national flag method. Everything before lo is 0, everything between lo and mid is 1, everything after hi is 2, and the region from mid to hi is unexamined. Read decisions[mid]: a 0 swaps to lo and both pointers advance; a 1 just advances mid; a 2 swaps to hi and only hi moves, because the value you swapped in has not been checked yet. The loop ends when mid passes hi. That is one pass and O(1) space.

Alternatives: a counting pass then an overwrite pass is also O(n) and simpler, but it takes two passes and does not extend to records that carry payloads (you would lose the attached application ids). Calling sorted is O(n log n) and allocates a new list, which breaks the in-place requirement.

```python
def partition(decisions):
    # 0 = approve, 1 = review, 2 = decline; one pass, O(1) extra space
    lo, mid, hi = 0, 0, len(decisions) - 1
    while mid <= hi:
        d = decisions[mid]
        if d == 0:
            decisions[lo], decisions[mid] = decisions[mid], decisions[lo]
            lo += 1; mid += 1
        elif d == 1:
            mid += 1
        else:
            decisions[mid], decisions[hi] = decisions[hi], decisions[mid]
            hi -= 1  # do not advance mid: the swapped-in value is unchecked
    return decisions

import random
for _ in range(500):
    xs = [random.randint(0, 2) for _ in range(random.randint(0, 12))]
    assert partition(xs[:]) == sorted(xs)
assert partition([]) == [] and partition([2]) == [2] and partition([2, 0]) == [0, 2]
print("q2 ok")
```

Verify: the randomized test compares against sorted on 500 arrays of length 0 to 12, plus the empty array, a single 2, and [2, 0], which catches the bug of advancing mid after a swap with hi.

Pitfalls: advancing mid after the hi swap; using mid < hi instead of mid <= hi, which skips the last element; forgetting the empty input.

Follow-ups: make it stable for records with ids (not possible in O(1) space with one pass, so explain the trade); generalize to k codes.

Why this is likely: a Senior Lead AI Engineer reported Sort Colors in place in the Power Day coding round in late September 2026, and Capital One's own page describes 30 minutes of live CodeSignal coding (first-hand report, medium confidence).

</details>

<a id="q3"></a>

#### Q3. This Flask endpoint returns the cosine similarity of two embedding vectors, and two of its four tests fail. Find every bug, explain each failure from the code alone, and ship the fix with the tests that prove it (no AI, as at Capital One).

Round: Power Day coding and AI depth, debug task. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: Python API debugging, numerics.

```python
# app.py (Flask), handed to you with tests/test_similarity.py
from flask import Flask, request, jsonify
import numpy as np

app = Flask(__name__)

def cosine(a, b):
    a, b = np.array(a, dtype=int), np.array(b, dtype=int)
    return a.dot(b) / np.linalg.norm(a) * np.linalg.norm(b)

@app.route("/similarity", methods=["POST"])
def similarity():
    body = request.get_json()
    score = cosine(body["a"], body["b"])
    return jsonify({"score": round(float(score), 6)})

# tests/test_similarity.py (two of four fail)
# test_identical      a=[1, 0]     b=[1, 0]      expect 1.0    PASS
# test_orthogonal     a=[1, 0]     b=[0, 1]      expect 0.0    PASS
# test_scaled         a=[0.5, 0.5] b=[2, 2]      expect 1.0    FAIL (got nan)
# test_known          a=[3, 4]     b=[4, 3]      expect 0.96   FAIL (got 24.0)
```

<details>
<summary>Show answer</summary>

Task: Explain both failures, fix all defects including the ones no test hits yet, and add tests for each.

What they grade: reasoning from the failing output back to a line, fixing root causes, and spotting untested defects.

Approach: Start with the numbers the tests give you. test_known returns 24.0: the dot product of [3, 4] and [4, 3] is 24, the norms are both 5, and the code computes 24 / 5 * 5 because division and multiplication bind left to right. The denominator needs parentheses. test_scaled returns nan: dtype=int truncates 0.5 to 0, so a becomes the zero vector and the norm is 0. Embeddings are floats, so cast to float. Then look for what no test covers yet. Mismatched lengths make numpy raise and Flask return a 500. A missing key raises KeyError, another 500. A genuine zero vector still divides by zero. Each should be a 400 with a clear message, because a similarity service that returns NaN feeds silent garbage into ranking.

```python
import math
# Fixed version of the similarity endpoint's core function.
def cosine(a, b):
    if len(a) != len(b):
        raise ValueError("dimension mismatch")
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    if na == 0 or nb == 0:
        raise ValueError("zero vector")
    return dot / (na * nb)

def handle(payload):
    try:
        a, b = payload["a"], payload["b"]
        return 200, {"score": round(cosine(a, b), 6)}
    except (KeyError, TypeError):
        return 400, {"error": "need lists a and b"}
    except ValueError as e:
        return 400, {"error": str(e)}

assert handle({"a": [1, 0], "b": [1, 0]}) == (200, {"score": 1.0})
assert handle({"a": [1, 0], "b": [0, 1]}) == (200, {"score": 0.0})
assert handle({"a": [1, 2], "b": [-1, -2]}) == (200, {"score": -1.0})
assert handle({"a": [3, 4], "b": [4, 3]})[1]["score"] == 0.96
assert handle({"a": [0, 0], "b": [1, 1]})[0] == 400
assert handle({"a": [1], "b": [1, 2]})[0] == 400
assert handle({"a": [1]})[0] == 400
print("q3 ok")
```

The answer above uses pure Python so it runs anywhere. In the real service keep numpy with float64 and the same guards, because a 768-dimension dot product in numpy is far faster per call than a Python loop.

Alternatives: you could rewrite the service in pure Python, but numpy is roughly 100 times faster on 768-dimension vectors, so production keeps numpy with float64 and the real fix is the dtype. A zero vector could return 0.0 instead of a 400. That score looks valid and silently corrupts ranking, so return the 400.

Verify: the identical, orthogonal, opposite and known-value tests pin the formula; the zero-vector, length-mismatch and missing-key tests pin the error paths.

Pitfalls: fixing precedence but keeping dtype=int; silencing the warning with np.nan_to_num, which hides bad inputs; returning 200 with a null score.

Follow-ups: batch 10,000 comparisons per request (normalize once, then one matrix multiply); what tolerance should tests use for float scores.

Why this is likely: the same Senior Lead AI Engineer report describes debugging a Python Flask cosine-similarity API from given code and tests in the Power Day coding round (first-hand report, medium confidence).

</details>

<a id="q4"></a>

#### Q4. AI assistant allowed, as in Capital One's agentic round. In this decision-service repo the propensity test fails. Use the assistant to find and fix the bug, then wire up the per-segment exploration cap from config.yaml.

Round: Agentic coding drill (reported for engineering Power Days). AI policy: Provided (Claude Code in CodeSignal). Type: Debug. Difficulty: Medium. Topic: Epsilon-greedy policy, propensity logging.

```text
decision_service/
  api.py            # POST /decide -> calls policy.choose, then logger.write
  features.py       # builds the context vector from the feature store
  policy.py         # epsilon-greedy over offer scores, returns (action, propensity)
  logger.py         # writes (context, action, propensity, model_version) to the decision log
  config.yaml       # eps: 0.3, segments: {new_to_credit: {eps_cap: 0.05}}  (cap not wired yet)
tests/
  test_policy.py    # test_propensities_match_frequencies FAILS:
                    #   action 1 observed 0.80, logged 1.00
                    #   action 0 observed 0.10, logged 0.30
```

<details>
<summary>Show answer</summary>

Task: Fix the logged propensities so they equal the real probability of each action, then add the eps cap per segment, in about 20 minutes each.

What they grade: orienting before prompting, scoped prompts, reading every diff, running tests, and catching a wrong AI suggestion.

Approach: Spend the first three minutes reading policy.py and the failing test yourself. The test output points straight at the cause. With eps 0.3 and 3 actions, the greedy action should be chosen with probability 0.7 + 0.1 = 0.8 and each other action 0.1, which matches what the test observed. The code logs 1.0 and 0.3 instead, the branch probabilities rather than the action probabilities. Every off-policy estimate built on this log is wrong.

Prompt 1: "In policy.py, choose() returns a propensity. Change only that return value so it equals the probability of the chosen action under the full epsilon-greedy policy. Do not touch api.py or logger.py." Check the diff: one expression changed, nothing else. A typical wrong AI output here is a fix that normalizes the logged propensities in logger.py so they sum to 1 across a batch. The test passes, but it is wrong, because propensity is per decision. Reject it and say why.

Prompt 2: "Read segments.eps_cap from config.yaml, pass it into choose(), and use min(eps, cap). Add a test that a cap of 0 always returns the greedy action with propensity 1.0."

```python
import random

def choose(scores, eps, rng, segment_eps_cap=None):
    """Epsilon-greedy over actions; returns (action, propensity of that action)."""
    k = len(scores)
    if segment_eps_cap is not None:
        eps = min(eps, segment_eps_cap)          # feature: per-segment exploration cap
    greedy = max(range(k), key=lambda a: scores[a])
    a = rng.randrange(k) if rng.random() < eps else greedy
    # bug fix: the logged propensity must be the probability under the full
    # epsilon-greedy policy, not 1.0 for greedy / eps for explored actions
    p = (1 - eps) + eps / k if a == greedy else eps / k
    return a, p

rng = random.Random(7)
scores = [0.2, 0.9, 0.4]
counts = [0, 0, 0]; logged = {}
for _ in range(60000):
    a, p = choose(scores, 0.3, rng)
    counts[a] += 1; logged[a] = p
for a in range(3):
    assert abs(counts[a] / 60000 - logged[a]) < 0.01, (a, counts[a] / 60000, logged[a])
assert abs(sum(logged.values()) - 1) < 1e-9
a, p = choose(scores, 0.3, rng, segment_eps_cap=0.0)
assert (a, p) == (1, 1.0)
print("q4 ok", logged)
```

Alternatives: recomputing the propensity in logger.py would also pass the test, but the logger lacks eps and k, so fix it in policy.py where the decision is made. A full per-segment eps table could replace min(eps, cap). The min matches config.yaml, and a table pays off only when segments need different rates.

Verify: the frequency test draws 60,000 decisions and checks each logged propensity against observed frequency within 0.01, the propensities sum to 1, and the cap test pins the zero-exploration case.

Pitfalls: letting the assistant edit four files for a one-line bug; trusting a green test you did not read.

Follow-ups: ties in scores (the greedy probability must be split); how you would backfill months of logs with bad propensities.

Why this is likely: Calibrd (updated November 2026) and October 2026 candidate reports describe a CodeSignal round with Claude Code where you fix a bug in an unfamiliar codebase and then build a feature; it is reported for engineering tracks, not yet for AI Engineer (low confidence for this role).

</details>

### Reinforcement learning depth

<a id="q5"></a>

#### Q5. You have six months of logged credit-offer decisions (context, offer, logging propensity, reward). Implement IPS, self-normalized IPS and doubly robust estimators for a new policy, and show on simulated data that they recover the true value.

Round: Power Day coding and AI depth, AI depth half. AI policy: Not allowed. Type: Build. Difficulty: Hard. Topic: Off-policy evaluation.

<details>
<summary>Show answer</summary>

Task: Estimate the value of a target policy from data collected by a different policy, and prove the code works on a case with a known answer.

What they grade: correct estimator formulas, a test with known ground truth, and a clear view of bias versus variance.

Approach: IPS reweights each logged reward by the ratio of target to logging probability, which is unbiased when the logging policy gave every action the target might take a non-zero probability. Its variance grows with large ratios. Self-normalized IPS divides by the sum of weights instead of n: slightly biased, much lower variance, and the usual default for reporting. Doubly robust adds a reward model q_hat: it uses the model's prediction for the target policy plus an IPS correction on the model's error. It stays unbiased if either the propensities or the reward model are right, and in practice it has lower variance than IPS.

The simulation below gives the new policy a true value of 0.40. The logging policy favored offer 0, so the plain logged average is 0.27 and answers the wrong question. The reward model is deliberately off by 0.1, and DR still lands near 0.40 because the propensities are correct.

```python
import random

def ips(logs, target):
    return sum(target(x, a) / p * r for x, a, p, r in logs) / len(logs)

def snips(logs, target):
    w = [target(x, a) / p for x, a, p, _ in logs]
    return sum(wi * r for wi, (_, _, _, r) in zip(w, logs)) / sum(w)

def doubly_robust(logs, target, q_hat, actions):
    tot = 0.0
    for x, a, p, r in logs:
        dm = sum(target(x, b) * q_hat(x, b) for b in actions)
        tot += dm + target(x, a) / p * (r - q_hat(x, a))
    return tot / len(logs)

# Synthetic check: two segments, three offers, known true rewards.
rng = random.Random(0)
ACTIONS = [0, 1, 2]
TRUE = {(0, 0): 0.10, (0, 1): 0.30, (0, 2): 0.20, (1, 0): 0.50, (1, 1): 0.20, (1, 2): 0.25}
def logging_p(x, a): return [0.6, 0.2, 0.2][a]            # old policy favours offer 0
def target(x, a): return 1.0 if a == (1 if x == 0 else 0) else 0.0   # new deterministic policy
logs = []
for _ in range(50000):
    x = rng.randint(0, 1)
    a = rng.choices(ACTIONS, [logging_p(x, b) for b in ACTIONS])[0]
    r = 1.0 if rng.random() < TRUE[(x, a)] else 0.0
    logs.append((x, a, logging_p(x, a), r))
truth = 0.5 * TRUE[(0, 1)] + 0.5 * TRUE[(1, 0)]            # 0.40
biased_q = lambda x, a: TRUE[(x, a)] + 0.1                 # reward model that is off by 0.1
for name, v in [("ips", ips(logs, target)), ("snips", snips(logs, target)),
                ("dr", doubly_robust(logs, target, biased_q, ACTIONS))]:
    assert abs(v - truth) < 0.02, (name, v)
    print(name, round(v, 4))
naive = sum(r for *_, r in logs) / len(logs)
assert abs(naive - truth) > 0.05                           # logged average answers the wrong question
print("q5 ok truth", truth, "naive", round(naive, 4))
```

Alternatives: the direct method alone averages q_hat under the target. It has low variance, but it is biased whenever q_hat is wrong, and with the 0.1 offset here it would report 0.50. Switch or clipped IPS bounds the variance at the cost of some bias. Doubly robust is the default because it stays unbiased with correct propensities and borrows the model's variance reduction.

Verify: all three estimators land within 0.02 of 0.40 with 50,000 rows, and the naive average misses by more than 0.05.

Pitfalls: using the target policy's probability in the denominator; ignoring rows where the target puts zero mass (they still count in n for IPS); fitting q_hat on the same rows you evaluate without cross-fitting.

Follow-ups: confidence intervals (bootstrap over rows); what to do when the target puts mass where the logging policy never explored (you cannot estimate it; restrict or collect data).

Why this is likely: the job lists "off-policy and counterfactual evaluation" first among the team's challenges, and Capital One's AI and ML page says the second half of the technical round goes deep on the team's skills (job page high confidence, question format medium).

</details>

<a id="q6"></a>

#### Q6. An AI assistant wrote this off-policy evaluation helper for the team. Review it like a pull request: list every defect by severity, decide whether to merge, and write the fixed version with tests.

Round: Power Day coding and AI depth, code review. AI policy: Not allowed. Type: Review. Difficulty: Medium. Topic: Off-policy evaluation, code security.

```python
# ope.py, generated by an AI assistant (review only, do not merge)
import pickle
import numpy as np

def load_policy(path):
    return pickle.load(open(path, "rb"))

def ips_value(logs, policy_path):
    policy = load_policy(policy_path)          # policy_path comes from the request body
    weights, rewards = [], []
    for i in range(1, len(logs)):
        x, a, p_log, r = logs[i]
        p_new = policy.prob(x, a)
        weights.append(p_new / policy.prob(x, a) if p_log == 0 else p_new / p_log)
        rewards.append(r)
    return np.weighted_mean(rewards, weights)
```

<details>
<summary>Show answer</summary>

Task: Find the planted defects, rank them, reject the merge, and ship a corrected function with one test per defect.

What they grade: catching the security hole first, spotting the hallucinated API, and noticing silent statistical errors.

Approach: Rank the defects by how much damage each can do.

1. Security. pickle.load on a path from the request body runs arbitrary code on the evaluation host. Load policies by id from a model registry.
2. Hallucinated API. NumPy has no weighted_mean, so the first call fails. That also proves nobody ran it.
3. Silent estimator change. The obvious repair, np.average(rewards, weights=w), computes self-normalized IPS, not IPS. Both are valid, but the name says IPS, so pick one on purpose and name it.
4. Off-by-one. range(1, len(logs)) drops the first decision.
5. Hidden support violation. When the logging propensity is 0 the code sets the weight to 1. A zero propensity means the logging policy never takes that action, so the estimate is undefined. Raise an error.
6. No variance signal. Report the effective sample size so a reviewer can see when a handful of rows decide the answer, and offer optional clipping.

Merge decision: reject. Items 1 and 5 are correctness and safety failures in a regulated system.

```python
import json, math

class SupportError(ValueError):
    pass

def load_policy(path, registry):
    # policies come from a signed model registry by id, never pickle from a caller path
    if path not in registry:
        raise KeyError(f"unknown policy {path}")
    return registry[path]

def ips_value(logs, policy, clip=None):
    """Plain IPS over ALL rows; reports effective sample size so reviewers see variance."""
    if not logs:
        raise ValueError("no logs")
    ws, total = [], 0.0
    for x, a, p_log, r in logs:
        if p_log <= 0:
            raise SupportError(f"logged propensity {p_log} for action {a}: no support")
        w = policy.prob(x, a) / p_log
        if clip is not None:
            w = min(w, clip)
        ws.append(w)
        total += w * r
    ess = sum(ws) ** 2 / sum(w * w for w in ws)
    return total / len(logs), ess

class Fixed:
    def __init__(self, table): self.t = table
    def prob(self, x, a): return self.t[(x, a)]

pol = Fixed({(0, 0): 0.0, (0, 1): 1.0})
logs = [(0, 1, 0.5, 1.0), (0, 0, 0.5, 0.0), (0, 1, 0.5, 0.0), (0, 0, 0.5, 1.0)]
v, ess = ips_value(logs, pol)
assert v == 0.5, v                    # first row counted: (2*1 + 2*0)/4
assert abs(ess - 2.0) < 1e-9          # only half the rows carry weight
try:
    ips_value([(0, 1, 0.0, 1.0)], pol); raise AssertionError("support")
except SupportError:
    pass
try:
    load_policy("/tmp/evil.pkl", {"pol-v3": pol}); raise AssertionError("path")
except KeyError:
    pass
v_clip, _ = ips_value([(0, 1, 0.01, 1.0)], pol, clip=10)
assert v_clip == 10.0
print("q6 ok", v, ess)
```

Alternatives: SNIPS could be the default, since it has lower variance and stays inside the reward range. It is biased in small samples, so ship IPS under its own name and add a separate snips_value. For a zero propensity, clipping would keep reports running while hiding a support problem, so the code raises on zero and offers clipping only as an explicit option.

Verify: the four-row test pins the first-row fix (value 0.5) and the ESS of 2; the zero-propensity test, the registry test and the clipping test each map to one defect.

Pitfalls: approving after fixing only the crash; replacing pickle with joblib, which has the same problem.

Follow-ups: how would you unit test a clipped estimator's bias; when is SNIPS the better default.

Why this is likely: the 2026 AI-era format of reviewing AI-written code fits Capital One's Power Day debug tasks, and the content comes from the job's off-policy evaluation duty (format low to medium confidence, content high).

</details>

<a id="q7"></a>

#### Q7. The team wants to explore new credit-line increase actions without risking losses. Implement an exploration rule that only tries actions whose upper confidence bound on loss rate is under a threshold, keeps the baseline always available, and logs correct propensities.

Round: Power Day coding and AI depth, AI depth half. AI policy: Not allowed. Type: Concept plus code. Difficulty: Hard. Topic: Safe exploration, bandits.

<details>
<summary>Show answer</summary>

Task: Restrict exploration to a provably safe set, then explore inside it with logged propensities that later off-policy evaluation can trust.

What they grade: a defensible safety rule, correct handling of unseen actions, and propensities that match the real sampling.

Approach: For each action keep trials and losses. A Hoeffding upper bound on the loss rate is the mean plus sqrt(ln(1/delta) / 2n). An action is safe when that bound is under the threshold. Unseen actions have an infinite bound, so they stay out until a controlled pilot gives them data. The baseline (keep the current line) is always in the set, so the policy can never run out of options. Inside the safe set, run epsilon-greedy and log the probability of the chosen action under that set. For the demo the reward is simplified to 1 minus the loss rate, so greedy picks the lowest-loss action; in production greedy ranks actions by risk-adjusted profit (revenue minus expected loss), and the loss-rate bound is used only as the safe-set filter.

With a 6% threshold and delta 0.05, raise_10pct at 160 losses in 4,000 trials has a bound of about 0.059 and qualifies. raise_25pct at 6 in 40 has a bound near 0.34 and does not. Note the cost: raise_10pct at 800 trials and the same 4% rate would have a bound of 0.083 and be excluded, so safety buys slower learning.

```python
import math, random

def safe_explore(stats, baseline, threshold, eps, delta, rng):
    """stats: action -> (n_trials, n_losses). Explore only where the loss-rate UCB is under threshold."""
    def ucb(a):
        n, l = stats[a]
        if n == 0:
            return math.inf
        return l / n + math.sqrt(math.log(1 / delta) / (2 * n))
    safe = [a for a in stats if a == baseline or ucb(a) <= threshold]
    def mean_reward(a):
        n, l = stats[a]
        return 1 - l / n if n else -1
    greedy = max(safe, key=mean_reward)
    k = len(safe)
    a = rng.choice(safe) if rng.random() < eps else greedy
    p = (1 - eps) + eps / k if a == greedy else eps / k
    return a, p, safe

rng = random.Random(1)
stats = {"keep_line": (5000, 150), "raise_10pct": (4000, 160), "raise_25pct": (40, 6), "new_offer": (0, 0)}
a, p, safe = safe_explore(stats, "keep_line", threshold=0.06, eps=0.1, delta=0.05, rng=rng)
assert set(safe) == {"keep_line", "raise_10pct"}, safe       # 10pct UCB 0.059, 25pct UCB 0.34, unseen excluded
assert 0 < p <= 1
seen = {safe_explore(stats, "keep_line", 0.06, 0.1, 0.05, rng)[0] for _ in range(2000)}
assert seen == {"keep_line", "raise_10pct"}
print("q7 ok", safe)
```

Alternatives: Thompson sampling with a loss constraint learns faster but its safety guarantee is weaker per decision. Conservative bandits that cap cumulative regret against the baseline are another option. Hoeffding is loose for small rates; a Wilson or empirical Bernstein bound admits safe actions sooner.

Verify: the tests check the safe set, that 2,000 draws never leave it, and that propensities are valid.

Pitfalls: letting unseen actions in with a prior that looks safe; logging propensities over all actions instead of the safe set.

Follow-ups: losses arrive months later (use a delayed-feedback proxy and a holdback); how to pick delta with risk partners.

Why this is likely: the job names "safe exploration" and "tail-risk mitigation" as core challenges, and Capital One has published bandit research (job page high confidence, interview format medium).

</details>

<a id="q8"></a>

#### Q8. Rewards for a line-increase policy arrive 12 months later as charge-offs. A teammate proposes adding an immediate bonus for spend so the agent learns faster. Show on a small MDP how that can change the optimal policy, and give a shaping method that cannot.

Round: Power Day coding and AI depth, AI depth half. AI policy: Not allowed. Type: Concept plus code. Difficulty: Hard. Topic: Reward shaping, MDPs.

<details>
<summary>Show answer</summary>

Task: Demonstrate that naive shaping flips the decision toward risk, and that potential-based shaping keeps the optimal policy.

What they grade: a concrete counterexample, the right theorem, and judgment about long-horizon financial rewards.

Approach: Build a two-step MDP. From the start, a high line pays 3 now, then 2 with probability 0.7 or -12 (charge-off) with probability 0.3; a low line pays 1 now, then 1.5 with probability 0.97 or -6 with probability 0.03. With gamma 0.9 the high line is worth 1.02 and the low line 2.15, so the low line wins. Add a naive +2.5 spend bonus on the high line and it rises to 3.52, so value iteration now prefers it. In this MDP the agent takes the high line for the bonus and absorbs the charge-offs that follow.

Potential-based shaping adds F = gamma times Phi(next state) minus Phi(state). The bonuses telescope along any path, so every policy's value shifts by the same amount per start state and the optimal policy cannot change (Ng, Harada and Russell, 1999). Phi can encode domain knowledge, for example a risk-adjusted value estimate per state, to speed learning without changing the answer.

```python
GAMMA = 0.9
# states: 0 start, 1 high line, 2 low line, 3 terminal
# T[s][a] = list of (prob, next_state, reward)
T = {
    0: {"high": [(1.0, 1, 3.0)], "low": [(1.0, 2, 1.0)]},
    1: {"hold": [(0.7, 3, 2.0), (0.3, 3, -12.0)]},     # 30% charge-off
    2: {"hold": [(0.97, 3, 1.5), (0.03, 3, -6.0)]},
    3: {},
}
PHI = {0: 0.0, 1: 4.0, 2: 1.0, 3: 0.0}

def solve(shaping=None):
    V = {s: 0.0 for s in T}
    for _ in range(200):
        for s in T:
            if T[s]:
                V[s] = max(sum(p * (r + bonus(s, a, s2, shaping) + GAMMA * V[s2]) for p, s2, r in outs)
                           for a, outs in T[s].items())
    pol = {s: max(T[s], key=lambda a: sum(p * (r + bonus(s, a, s2, shaping) + GAMMA * V[s2])
                                          for p, s2, r in T[s][a])) for s in T if T[s]}
    return V, pol

def bonus(s, a, s2, shaping):
    if shaping == "spend_bonus":
        return 2.5 if a == "high" else 0.0             # naive: pay for immediate spend
    if shaping == "potential":
        return GAMMA * PHI[s2] - PHI[s]                # F = gamma*Phi(s') - Phi(s)
    return 0.0

_, base = solve()
_, naive = solve("spend_bonus")
_, pot = solve("potential")
assert base[0] == "low" and naive[0] == "high" and pot[0] == "low", (base, naive, pot)
print("q8 ok", base[0], naive[0], pot[0])
```

Alternatives: a learned short-term proxy for charge-off (early delinquency at 90 days) gives faster signal but must be validated against realized losses; constrained RL with a loss budget handles risk explicitly instead of through the reward.

Verify: the asserts show base and potential-shaped policies choose low while the naive bonus chooses high.

Pitfalls: claiming any shaping is safe; using a potential that depends on the action, which breaks the guarantee.

Follow-ups: how do you validate a 90-day proxy against 12-month outcomes; what discount factor fits a monthly decision cadence.

Why this is likely: the job lists "reward shaping" and "long-horizon financial outcomes" explicitly (job page high confidence, interview format medium).

</details>

<a id="q9"></a>

#### Q9. The offline estimate for a candidate policy dropped 4% two weeks ago while the online accept rate stayed flat. Use this weekly log to find the root cause and write a check that would have caught it automatically.

Round: Power Day coding and AI depth, AI depth half. AI policy: Not allowed. Type: Trace debug. Difficulty: Hard. Topic: Logging integrity, off-policy evaluation.

```text
week  decisions  accept_rate  ips_value(uniform target)  avg_logged_propensity  model_version
1     100,000    0.214        0.200                      0.73                   v14
2     100,000    0.217        0.201                      0.73                   v14
3     100,000    0.212        0.199                      0.73                   v14
4     100,000    0.215        0.200                      0.73                   v14
5     100,000    0.213        0.192                      0.86                   v14 (logger refactor merged)
6     100,000    0.209        0.191                      0.86                   v14
alert: offline estimate down 4% for two weeks; online accept rate flat; launch review blocked
```

Policy: epsilon-greedy, eps = 0.2, 4 actions; the target for ips_value is uniform over the 4 actions.

<details>
<summary>Show answer</summary>

Task: Separate a real change in customer behavior from a data pipeline fault, then automate the check.

What they grade: reading the log for the variable that moved, a test based on a known invariant, and a fix that protects every downstream estimate.

Approach: Customer behavior did not change. Accept rate, volume and model version are all flat. What moved in week 5 is the average logged propensity, from 0.73 to 0.86, the same week the logger refactor merged. With eps 0.2 over 4 actions the greedy action has probability 0.85 and the others 0.05, so the true mean propensity is 0.85 times 0.85 plus 0.15 times 0.05, or 0.73. A mean of 0.86 means greedy rows are now logged as 1.0. That shrinks their weights, and IPS for a uniform target falls from 0.200 to 0.192, the 4% drop.

The automatic check uses an identity: under correct logging the expected importance weight pi/mu equals exactly 1 for any target policy. Compute the weekly mean weight and flag weeks more than 4 standard errors from 1.

```python
import math, random

def weight_check(rows, z=4.0):
    """rows: (week, logged_propensity, target_prob). With correct logging E[pi/mu] = 1 exactly."""
    by_week = {}
    for wk, mu, pi in rows:
        by_week.setdefault(wk, []).append(pi / mu)
    report = {}
    for wk, ws in sorted(by_week.items()):
        n = len(ws)
        m = sum(ws) / n
        se = math.sqrt(sum((w - m) ** 2 for w in ws) / (n - 1) / n)
        report[wk] = (round(m, 4), "OK" if abs(m - 1) <= z * se else "LOGGING SUSPECT")
    return report

rng = random.Random(3)
probs = [0.85, 0.05, 0.05, 0.05]          # epsilon-greedy, eps = 0.2 over 4 actions
rows = []
for wk in range(1, 7):
    for _ in range(100000):
        a = rng.choices(range(4), probs)[0]
        mu = probs[a]
        if wk >= 5 and a == 0:
            mu = 1.0                        # week 5 refactor logs 1.0 for the greedy action
        rows.append((wk, mu, 0.25))         # evaluate a uniform target policy
rep = weight_check(rows)
assert all(rep[w][1] == "OK" for w in range(1, 5)), rep
assert rep[5][1] == rep[6][1] == "LOGGING SUSPECT", rep
print("q9 ok", rep)
```

Alternatives: comparing logged propensities to a replay of the policy code catches the same fault exactly but needs the old model versions; a drift test on accept rate would have missed this entirely, because nothing about customers changed.

Verify: weeks 1 to 4 pass, weeks 5 and 6 fail with a mean weight near 0.96.

Pitfalls: blaming non-stationarity because "the market moved"; retraining on the corrupted logs.

Follow-ups: repair weeks 5 and 6 by recomputing propensities from the logged scores and eps; add the check as a pipeline gate.

Why this is likely: AI Engineer Power Day reports include debugging tasks, and the job asks for "auditability" and "robust backtesting" in a non-stationary setting (format medium, content from the job page high).

</details>

<a id="q10"></a>

#### Q10. Design the offline gate a new decision policy must pass before it gets any live A/B traffic, and implement the core of it.

Round: Power Day coding and AI depth, AI depth half. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Evaluation design, off-policy evaluation.

<details>
<summary>Show answer</summary>

Task: Turn off-policy estimates into a pass or fail decision that a risk partner can audit.

What they grade: explicit pass criteria, uncertainty handled honestly, guardrail metrics, and a plan after the gate.

Approach: Four checks, in order. First, support: the target may only put mass on actions the logging policy explored; otherwise the estimate is undefined. Second, sample size: effective sample size of at least 2,000, because a gate decided by 50 heavily weighted rows is noise. Third, value: the 5th percentile of a bootstrap distribution of the SNIPS value must beat the current policy. Fourth, guardrails: the 95th percentile of the estimated loss rate must stay under the agreed limit, even if value improves. Run it on several backtest windows, not one, because the environment is non-stationary.

```python
import random, statistics

def gate(logs, new_pi, old_value, min_ess=2000, guard_max_loss=0.05, n_boot=300, seed=0):
    """logs: (x, a, mu, reward, loss_flag). Pass only if the lower 5% bound beats the old policy
    and the upper 95% bound on loss rate stays under the guardrail."""
    w = [new_pi(x, a) / mu for x, a, mu, _, _ in logs]
    ess = sum(w) ** 2 / sum(v * v for v in w)
    if ess < min_ess:
        return False, {"reason": "ess too low", "ess": round(ess)}
    def snips(idx):
        sw = sum(w[i] for i in idx)
        return (sum(w[i] * logs[i][3] for i in idx) / sw, sum(w[i] * logs[i][4] for i in idx) / sw)
    rng = random.Random(seed)
    n = len(logs)
    boots = [snips([rng.randrange(n) for _ in range(n)]) for _ in range(n_boot)]
    vals = sorted(b[0] for b in boots); losses = sorted(b[1] for b in boots)
    lo_val, hi_loss = vals[int(0.05 * n_boot)], losses[int(0.95 * n_boot)]
    ok = lo_val > old_value and hi_loss < guard_max_loss
    return ok, {"ess": round(ess), "value_lo": round(lo_val, 4), "loss_hi": round(hi_loss, 4)}

rng = random.Random(1)
def mu(x, a): return 0.5
logs = []
for _ in range(8000):
    x = rng.randint(0, 1); a = rng.randint(0, 1)
    p_good = 0.6 if a == x else 0.4
    r = 1.0 if rng.random() < p_good else 0.0
    loss = 1.0 if rng.random() < (0.02 if a == x else 0.04) else 0.0
    logs.append((x, a, 0.5, r, loss))
match = lambda x, a: 1.0 if a == x else 0.0
ok, info = gate(logs, match, old_value=0.5)
assert ok, info
ok2, info2 = gate(logs, match, old_value=0.5, guard_max_loss=0.015)
assert not ok2, info2                     # same uplift, fails the loss guardrail
ok3, info3 = gate(logs[:1000], match, old_value=0.5)
assert not ok3 and info3["reason"] == "ess too low"
print("q10 ok", info, info2, info3)
```

Numbers: in the simulation the new policy has an effective sample size near 4,000 of 8,000 rows, a value lower bound of 0.59 against 0.50, and a loss upper bound of 2.2%. It passes at a 5% loss limit and fails at 1.5%, and a 1,000-row slice fails on sample size alone.

Alternatives: a pure A/B test measures the effect directly but costs real losses for every bad candidate; doubly robust estimates narrow the intervals if the reward model is decent.

Risks: logging bugs (run the weight identity check from Q9 first) and reward delay, where a 12-month outcome needs a validated proxy.

Verify: three asserts cover a pass, a guardrail fail and a sample-size fail.

Follow-ups: after the gate, size the A/B test. Detecting a 1-point lift on a 20% base rate at 80% power needs about 25,600 decisions per arm.

Why this is likely: our 2026 AI-era format calls for an eval-design question on AI/ML roles, and the job asks for "robust backtesting" and "off-policy and counterfactual evaluation" (job page high confidence, format medium).

</details>

### System design

<a id="q11"></a>

#### Q11. Design a real-time decision service that runs an RL policy for card authorization offers at 5,000 decisions per second with a 50 ms p99 budget, full auditability, and safe rollout.

Round: Power Day system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: RL serving, audit logging.

<details>
<summary>Show answer</summary>

Task: Serve the policy within budget, log everything needed to evaluate and audit each decision, and make every change reversible.

What they grade: a latency budget, the decision log schema, model governance, and a kill switch.

Approach: The request path is gateway, feature fetch, policy scoring, guardrail check, response. The policy service is stateless and loads a versioned, approved model artifact. Features come from an online store keyed by account. Guardrails are deterministic rules (regulatory limits, do-not-offer flags) that run after scoring and can override it. Every decision writes one immutable record: request id, feature snapshot or feature hash plus store version, model version, all action scores, the eps used, the chosen action, its propensity, the guardrail outcome and the timestamp. That record is both the audit trail and the training and evaluation data.

Numbers: p99 budget of 50 ms: 5 ms network, 15 ms feature fetch (parallel reads), 10 ms scoring (a gradient-boosted or small neural model on CPU), 5 ms guardrails, 15 ms headroom. 5,000 per second at about 2 ms of CPU each is 10 cores of compute; run 3 zones with N+1 headroom, about 30 cores. The log is about 2 KB per decision, 10 MB per second, roughly 860 GB per day, to a durable stream then a lake with retention set by policy.

Alternatives: scoring inside the authorization service saves a hop, but couples model releases to a payments deploy. A separate service with a 15 ms timeout and a fallback to the baseline action is safer.

Risks: feature skew between training and serving (log what was served); a bad model version (shadow mode, then 1% canary, automatic rollback on guardrail metrics); exploration in sensitive segments (per-segment eps caps, as in Q4).

Follow-ups: how does a reviewer reconstruct why a customer got an offer a year later; what happens when the feature store is down (fall back to the baseline action and log it).

Why this is likely: Capital One's AI and ML page describes a system design round shaped by the team, and the job names "strict regulatory, latency, and auditability constraints" (official page and job page, high confidence for the round, medium for this prompt).

</details>

<a id="q12"></a>

#### Q12. Design an enterprise agent platform that many Capital One teams can use to build LLM agents, with model routing, caching, guardrails and observability built in.

Round: Power Day system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Agent platforms, LLM infrastructure.

<details>
<summary>Show answer</summary>

Task: Give teams one shared way to build agents, so safety, cost and audit controls are built once and reused.

What they grade: clear layers, where guardrails run, how routing and caching cut cost, and how a failed agent run gets debugged.

Approach: Five layers. A gateway handles identity, per-team quotas and data-classification tags. An orchestration runtime runs agent graphs (plan, tool call, observe) with step limits and timeouts. A tool registry exposes approved internal APIs with schemas, scoped credentials and per-tool permission checks, so an agent can only call what its team is cleared for. A model router picks a model per step. A guardrail service checks input (prompt injection, sensitive data) and output (policy, factual grounding against retrieved sources) and can block or escalate to a human. Under all of it, tracing records every step with inputs, outputs, latency, tokens and the model version.

Numbers: if 60% of steps are simple classification or extraction routed to a small model at one tenth the cost of the large one, blended model cost falls by about 54%. A semantic cache with a 20% hit rate on repeated policy questions removes another fifth of calls. Guardrails add 50 to 150 ms per step, so run input checks in parallel with retrieval.

Alternatives: letting each team build its own agents is faster at first but repeats the safety work and leaves no common audit trail. A single general agent for everyone is simpler but cannot meet different data permissions.

Risks: tool misuse through prompt injection (least-privilege tools, confirmation for writes such as moving money); runaway loops (step and token budgets); cache leaks across customers (scope cache keys by tenant and classification).

Follow-ups: how do you decide a workflow should not be an agent at all (see Q14); how do you evaluate a platform change across 40 team agents.

Why this is likely: a Senior Lead AI Engineer reported "Design an Enterprise Agent Platform" in the Power Day system design round in late September 2026, and the job asks you to own "model routing, caching, and orchestration systems" (first-hand report medium, job page high).

</details>

<a id="q13"></a>

#### Q13. A team wants to serve an 8B model for a customer-facing assistant: 3,000 input tokens, 300 output tokens, 40 requests per second at peak. Right-size the GPUs, then compare with a 70B model.

Round: Power Day coding and AI depth, AI depth half. AI policy: Not allowed. Type: Optimize. Difficulty: Hard. Topic: LLM inference sizing.

<details>
<summary>Show answer</summary>

Task: Estimate concurrency, decode throughput and GPU count from first principles, and state what the estimate ignores.

What they grade: KV cache math, knowing decode is memory-bandwidth bound, and honest caveats.

Approach: KV cache per token is 2 (K and V) times layers times KV heads times head dimension times bytes. For an 8B model with 32 layers, 8 KV heads of dimension 128 in 16-bit, that is 128 KiB per token, about 432 MB for a 3,300-token sequence. On an 80 GB GPU at 90% use, minus 16 GB of weights and 6 GB of overhead, about 50 GB is left, or 115 concurrent sequences. Each decode step reads the weights once plus every active KV cache, about 66 GB at 3.35 TB/s, so roughly 20 ms per step and about 5,900 output tokens per second per GPU. Peak demand is 40 times 300, or 12,000 tokens per second, so 3 GPUs, plus one for headroom.

```python
def kv_bytes_per_token(layers, kv_heads, head_dim, dtype_bytes=2):
    return 2 * layers * kv_heads * head_dim * dtype_bytes          # K and V

def plan(params_b, layers, kv_heads, head_dim, ctx_in, ctx_out, peak_rps,
         gpu_mem_gb=80, gpu_bw_tbs=3.35, overhead_gb=6, mem_util=0.9):
    w_gb = params_b * 2                                             # fp16/bf16 weights
    kv_tok = kv_bytes_per_token(layers, kv_heads, head_dim)
    seq_tokens = ctx_in + ctx_out
    kv_free_gb = gpu_mem_gb * mem_util - w_gb - overhead_gb
    max_seqs = int(kv_free_gb * 1e9 // (kv_tok * seq_tokens))
    # decode is memory bound: each step reads weights once plus every active KV cache
    step_s = (w_gb * 1e9 + max_seqs * seq_tokens * kv_tok) / (gpu_bw_tbs * 1e12)
    tok_per_s_gpu = max_seqs / step_s
    gpus = -(-peak_rps * ctx_out // int(tok_per_s_gpu))           # ceil
    return dict(kv_kib_per_token=kv_tok / 1024, max_concurrent=max_seqs,
                step_ms=round(step_s * 1000, 1), decode_tok_s_per_gpu=int(tok_per_s_gpu), gpus=int(gpus))

p = plan(8, 32, 8, 128, ctx_in=3000, ctx_out=300, peak_rps=40)
assert p["kv_kib_per_token"] == 128
assert 110 <= p["max_concurrent"] <= 120, p    # 50 GB free / 432 MB per sequence
assert p["gpus"] == 3, p                          # 12,000 decode tok/s needed
print("q13 ok", p)
print(plan(70, 80, 8, 128, ctx_in=3000, ctx_out=300, peak_rps=40, gpu_mem_gb=4 * 80, gpu_bw_tbs=4 * 3.35))
```

Numbers: the same math for a 70B model with tensor parallelism across 4 GPUs gives 320 KiB per token, about 130 concurrent sequences and about 6,200 tokens per second per 4-GPU replica, so 2 replicas or 8 GPUs, plus headroom. Choose 70B only if the eval gap justifies roughly 3 times the hardware.

Alternatives: 8-bit weights and an 8-bit KV cache roughly double concurrency; prefix caching helps when the 3,000 input tokens share a system prompt.

Pitfalls: ignoring prefill, which is compute bound (3,000 tokens times 40 requests per second is 120,000 prefill tokens per second and can dominate time to first token); assuming full batches at all times.

Verify: the asserts pin 128 KiB per token, 110 to 120 concurrent sequences and 3 GPUs; then load test, because real kernels reach 50 to 70% of peak bandwidth.

Follow-ups: what changes if p99 time to first token must be under 500 ms (split prefill and decode, or add GPUs).

Why this is likely: the job lists "right-sizing models, instance counts, and hardware types given requirements (e.g., context length, token inputs, token outputs)", and a 2026 AI Engineer report describes deep questions on LLM inference parameters (job page high, report medium).

</details>

<a id="q14"></a>

#### Q14. A team wants an LLM agent to handle card disputes end to end. Decide what should be an agent, what should be a fixed workflow, and defend the split on risk, latency and cost.

Round: Power Day coding and AI depth, AI fundamentals. AI policy: Not allowed. Type: Design. Difficulty: Medium. Topic: Agents versus workflows.

<details>
<summary>Show answer</summary>

Task: Split the dispute process into steps and assign each to deterministic code, a single LLM call, or an agent loop, with reasons.

What they grade: judgment over hype, regulatory awareness, and numbers on latency and cost.

Approach: Map the steps first: take the customer's description, classify the dispute reason, gather evidence (transactions, merchant data), check eligibility rules, decide on provisional credit, write the customer letter, and route to an analyst. The eligibility rules, deadlines and credit decisions are legal requirements with fixed logic, so they stay as deterministic workflow code that can be audited line by line. Classification and extraction from free text are single LLM calls with a schema and a confidence threshold. Evidence gathering is the step that benefits from an agent loop, because which records to pull depends on what it finds. Give it read-only tools and a step budget. The letter is an LLM draft from a template, checked by guardrails, and a human approves anything unusual.

Numbers: a fixed workflow with two LLM calls at about 1 second each finishes in about 3 seconds. An end-to-end agent averaging 8 steps at 1.5 seconds each takes about 12 seconds and uses about 4 times the tokens. At 50,000 disputes a month the token difference is large enough to matter, and every extra step is another chance to fail.

Alternatives: full automation by agent is flexible but hard to audit and test; a pure rules engine cannot read free-text claims.

Risks: an agent that grants credit outside the rules (give it read-only tools so it cannot); hallucinated evidence (every claim in the letter must cite a retrieved record).

Follow-ups: how do you evaluate the classifier (labeled set by reason code, per-class recall, with a human review sample); when would you let the agent take a write action.

Why this is likely: the Senior Lead AI Engineer report lists "agent versus workflow" among the AI fundamentals questions, and another AI Engineer report describes weighing an agent against workflows for customer support on cost and trust (first-hand reports, medium confidence).

</details>

### Case and behavioral

<a id="q15"></a>

#### Q15. Case round: this virtual card validator breaks five business rules. Without running it, find each bug, explain which customer it hurts, and give the corrected logic (no AI, as at Capital One).

Round: Power Day case study, code reading. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: Code reading, business rules.

```python
# virtual_card.py (read it; you cannot run it in this round)
def validate(card, txn, today):
    if card["status"] != "ACTIVE":
        return "DECLINE_STATUS"
    y, m = card["exp"]
    if today >= date(y, m, 1):
        return "DECLINE_EXPIRED"
    if card["merchant_lock"] and card["merchant_lock"] != txn["merchant"]:
        return "DECLINE_MERCHANT"
    amt = float(txn["amount"])
    card["spent"] += amt
    if card["spent"] >= card["limit"]:
        return "DECLINE_LIMIT"
    return "APPROVE"
# Business rules: card works through the last day of its expiry month; merchant lock ignores case
# and spaces; a purchase that brings spend exactly to the limit is approved; declined purchases
# never count toward spend; amounts are exact to the cent.
```

<details>
<summary>Show answer</summary>

Task: Trace the code by hand against the stated rules, find every mismatch, and describe the customer impact of each.

What they grade: careful tracing with concrete inputs, tying each bug to a customer outcome, and talking through the fix clearly.

Approach: Walk each rule with a concrete example. Expiry: a card with expiry November 2026 should work on 30 November, but today >= date(2026, 11, 1) declines it all month, so customers lose the last month of their card. Compare (year, month) tuples instead. Merchant lock: "streamflix " with a trailing space or different case is declined although it is the locked merchant; normalize both sides. Limit: the code adds the amount to spent before checking, so a declined purchase still uses up the limit, and every later purchase gets declined too. It also uses >=, which declines a purchase that lands exactly on the limit, against the rule. Check first, add only on approval, and use >. Money: float("20.01") cannot represent cents exactly, so totals drift; use Decimal from the string. Also missing: a negative or zero amount passes. Ask whether refunds come through this path before you decline them.

```python
from datetime import date
from decimal import Decimal

def validate(card, txn, today):
    """Fixed validator. card: status, exp (year, month), merchant_lock, limit (Decimal), spent (Decimal)."""
    if card["status"] != "ACTIVE":
        return "DECLINE_STATUS"
    y, m = card["exp"]
    if (today.year, today.month) > (y, m):                 # valid through the end of the expiry month
        return "DECLINE_EXPIRED"
    lock = card.get("merchant_lock")
    if lock and lock.strip().lower() != txn["merchant"].strip().lower():
        return "DECLINE_MERCHANT"
    amt = Decimal(txn["amount"])                           # string in, exact cents, no float
    if amt <= 0:
        return "DECLINE_AMOUNT"
    if card["spent"] + amt > card["limit"]:                # equal to the limit is allowed
        return "DECLINE_LIMIT"
    card["spent"] += amt                                   # only approved amounts count
    return "APPROVE"

c = {"status": "ACTIVE", "exp": (2026, 11), "merchant_lock": "Streamflix", "limit": Decimal("50.00"), "spent": Decimal("0")}
d = date(2026, 11, 30)
assert validate(c, {"merchant": "streamflix ", "amount": "29.99"}, d) == "APPROVE"
assert validate(c, {"merchant": "Streamflix", "amount": "20.02"}, d) == "DECLINE_LIMIT"
assert c["spent"] == Decimal("29.99")
assert validate(c, {"merchant": "Streamflix", "amount": "20.01"}, d) == "APPROVE"   # exactly at limit
assert validate(c, {"merchant": "Other", "amount": "1"}, d) == "DECLINE_MERCHANT"
assert validate(c, {"merchant": "Streamflix", "amount": "1"}, date(2026, 12, 1)) == "DECLINE_EXPIRED"
assert validate(c, {"merchant": "Streamflix", "amount": "-5"}, d) == "DECLINE_AMOUNT"
print("q15 ok")
```

Alternatives: integer cents are fast and safe when every amount has two decimals. Decimal parses the string directly and stays exact if a currency needs more places, and either one beats float. For spend, the pre-check fits this function. Real card networks place a hold at authorization and settle later, so name a reservation model with holds as the production design.

Verify: walk the exact cases out loud: a purchase that lands exactly on the limit, a declined purchase followed by a valid one, the last day of the expiry month, and a merchant name with different case.

Pitfalls: fixing the limit order but leaving >=; saying "use float rounding" instead of exact decimals.

Follow-ups: the product team wants a monthly limit that resets; how do you make validate safe when two transactions arrive at the same time (a conditional atomic update on spent).

Why this is likely: a Senior Lead AI Engineer and an experienced engineer both reported a virtual credit card case in fall 2026 Power Days, and Calibrd describes Capital One cases that end in debugging code you cannot run (first-hand reports medium, Calibrd low).

</details>

<a id="q16"></a>

#### Q16. Tell me about a time you used an AI tool in your ML or RL work and it gave you something wrong. How did you catch it, and what do you now check every time?

Round: Power Day behavioral. AI policy: Not allowed. Type: Behavioral. Difficulty: Medium. Topic: AI use, verification, ownership.

<details>
<summary>Show answer</summary>

Task: Give one specific STAR story that shows you use AI tools productively and verify their output with rigor, then generalize it into a habit.

What they grade: a concrete situation, your own contribution, the verification step that caught the error, and the "second layer" of reflection Capital One's recruiters ask for.

Approach: Pick a story where the error was subtle and missing it would have cost something real. For example, in the Situation you were building an off-policy evaluation pipeline under a deadline. Task, you owned the estimator code. Action, you asked an assistant to write a doubly robust estimator and it produced clean, plausible code. You did not merge it on sight; you wrote a simulation with a known true value first, and the estimate was 15% high. Reading the diff line by line, you found it had fit the reward model on the same rows it evaluated, leaking information. You switched to cross-fitting and the estimate landed within 1% of the truth. Result, the gate decision it fed changed from pass to fail, which saved a bad launch.

Then the habit: every AI-written estimator or data transform gets a known-answer test before review, you read every line of the diff, and you keep AI tools away from credentials and production configs.

Pitfalls: a story where the AI was simply right; claiming you never use AI; vague results with no number; a team story with no clear "I".

Follow-ups: when do you not use AI at all (regulated decision logic, anything with customer data you cannot send); how do you review a teammate's AI-assisted pull request.

Verify: before the interview, time the story to under 3 minutes and make sure the number and the fix are specific.

Why this is likely: Calibrd (updated November 2026) and a 2026 Blind Senior Lead engineer report say Capital One behavioral rounds now ask how candidates use AI, and the official page stresses ownership and "a second layer of questions" (official page high, AI-use question medium).

</details>

### Reinforcement learning in production

<a id="q17"></a>

#### Q17. A bandit that picks credit-line offers has run for a year. After a rate shock the main arm's repayment reward falls from 0.30 to 0.22, but the policy keeps choosing it. Detect the shift from the reward stream and change the learner so it adapts without leaving the safe set.

Round: Power Day coding and AI depth, AI depth half. AI policy: Not allowed. Type: Concept plus code. Difficulty: Hard. Topic: Non-stationarity, change detection.

<details>
<summary>Show answer</summary>

Task: Build a per-arm change detector with a runnable test on a simulated mean shift, then say how estimates and exploration change once it fires.

What they grade: a detector with a stated false-alarm and delay trade-off, a learner whose memory matches how fast the world moves, and adaptation that never breaks the safety rules.

Approach: A full-history mean weighs a year of old data against weeks of new data. Even with half the rows after the shift, it reads 0.256 while the arm now pays 0.22.

Detect: run a one-sided CUSUM per arm. Freeze the baseline mean after a warmup, add (baseline minus reward minus k) to a sum floored at 0, and alarm past h. Set k to half the smallest drop worth catching (0.04 for a 0.08 drop). Raising h trades delay for fewer false alarms. With h 50 the expected delay is about h / (drop - k) = 50 / 0.04, or roughly 1,250 rows. The seed in the test below alarms after about 700 rows, and across 200 seeds the median is about 1,170 with almost all alarms inside 3,000 rows. It raises no alarm on 10 runs with no shift.

Adapt: switch estimates to a discounted mean with gamma 0.999, which keeps about 1,000 rows of memory and tracks 0.22 after the shift. On an alarm, reset that arm's reward estimate so it is rebuilt from post-shift data, and give the arm extra exploration inside the safe set. Keep its Q7 loss counts and discount them with the same gamma, so the loss bound reflects recent data. In Q7 an arm with no trials has an infinite loss bound and leaves the safe set until a controlled pilot, so zeroed counts would remove the arm. An arm whose bound rises above the threshold drops out, and the baseline stays available.

```python
import random

class Cusum:
    """One-sided CUSUM for a drop in an arm's mean reward.
    Freezes the baseline mean after `warmup` rows; k is half the drop worth catching."""
    def __init__(self, k=0.04, h=50.0, warmup=2000):
        self.k, self.h, self.warmup = k, h, warmup
        self.n, self.mu0, self.s = 0, 0.0, 0.0
    def update(self, r):
        self.n += 1
        if self.n <= self.warmup:
            self.mu0 += (r - self.mu0) / self.n
            return False
        self.s = max(0.0, self.s + (self.mu0 - r) - self.k)
        return self.s > self.h

class DiscountedArm:
    """Exponentially discounted mean: effective memory about 1 / (1 - gamma) rows."""
    def __init__(self, gamma=0.999):
        self.g, self.s, self.w = gamma, 0.0, 0.0
    def update(self, r):
        self.s = self.g * self.s + r
        self.w = self.g * self.w + 1
    def mean(self):
        return self.s / self.w if self.w else 0.0

def run(shift_at=20000, horizon=40000, seed=5):
    rng = random.Random(seed)
    det, arm, cum = Cusum(), DiscountedArm(), [0.0, 0]
    alarm = None
    for t in range(horizon):
        p = 0.30 if t < shift_at else 0.22          # macro shift: repayment rate drops
        r = 1.0 if rng.random() < p else 0.0
        arm.update(r); cum[0] += r; cum[1] += 1
        if alarm is None and det.update(r):
            alarm = t
    return alarm, arm.mean(), cum[0] / cum[1]

alarm, disc, full = run()
assert alarm is not None and 20000 <= alarm < 23000, alarm         # caught within 3,000 rows
assert abs(disc - 0.22) < 0.04, disc                               # discounted mean tracks the new rate
assert abs(full - 0.26) < 0.01, full                               # full-history mean is stale
false = [run(shift_at=10**9, horizon=40000, seed=s)[0] for s in range(10)]
assert sum(a is not None for a in false) == 0, false               # no false alarms with no shift
print("q17 ok alarm at", alarm, "discounted", round(disc, 3), "full", round(full, 3), false)
```

Alternatives: Page-Hinkley needs no frozen baseline, but its running mean is noisy early on and raises false alarms. A sliding window is simple and drops older data all at once. CUSUM plus discounting gives a tunable alarm that auditors can read and smooth tracking between alarms, so it wins.

Verify: the shift is caught after row 20,000 and before 23,000, the discounted mean lands within 0.04 of 0.22, the full mean stays stale near 0.26, and 10 no-shift runs raise zero alarms.

Pitfalls: confusing a logging bug with drift (check the Q9 weight identity first); resetting every arm on one alarm; letting the reset re-admit unsafe arms.

Follow-ups: rewards arrive months late (run CUSUM on an early proxy such as 30-day delinquency); how to pick h with risk partners from a target false-alarm rate per year.

Why this is likely: the job says "environments are non-stationary" and asks for candidates who "respect the complexity of non-stationary environments", and AI Engineer reports describe hiring managers going deep on the team's specialty (job page high confidence, interview format medium).

</details>

## Prep checklist

- [ ] Do two 70-minute timed sets of four CodeSignal-style problems, including one long stateful simulation.
- [ ] Practice in-place array partitions and explain the invariant before you code.
- [ ] Debug a small Flask or FastAPI service from failing tests without running it first, out loud.
- [ ] Implement IPS, SNIPS and doubly robust estimators from memory and test them on simulated data.
- [ ] Be ready to explain safe exploration with a numeric example of a confidence bound.
- [ ] Rehearse potential-based reward shaping and why naive shaping changes the optimal policy.
- [ ] Prepare one end-to-end design for a real-time decision service with a latency budget and an audit log schema.
- [ ] Prepare one agent platform design with routing, caching, guardrails and tracing.
- [ ] Work through KV cache and decode throughput math for one small and one large model.
- [ ] Practice a virtual card case: read code against business rules and name the customer impact of each bug.
- [ ] Prepare one STAR story about catching a wrong AI output, with a number.
- [ ] Ask your recruiter which rounds you get and whether the agentic Claude Code round is included.

## Sources

- Capital One, Insider tips for AI and machine learning interviews: https://www.capitalonecareers.com/insider-tips-for-ai-and-machine-learning-interviews-tech-101-cdev
- Capital One AI research focus areas: https://www.capitalone.com/tech/ai-research
- Capital One machine learning research roundup (bandit research): https://www.capitalone.com/tech/machine-learning/machine-learning-research-roundup
- PracHub, Capital One Senior Lead AI Engineer interview experience (published October 2026): https://prachub.com/interview-experiences/capital-one-senior-lead-ai-engineer-interview-experience-four-power-day-rounds-and-a-virtual-credit-card-case
- FastPrep, Capital One experienced engineer Power Day and OA reports (fall 2026): https://www.fastprep.io/experience/capital-one-experienced-engineer-power-day-and-oa-6-experiences-4h72zskqc3
- Interview Query, Capital One AI Engineer interview guide (updated November 2026): https://www.interviewquery.com/guides/capital-one-ai-engineer
- Glassdoor, Capital One AI Engineer interview reviews: https://www.glassdoor.com/Interview/Capital-One-AI-Engineer-Interview-Questions-EI_IE3736.0,11_KO12,23.htm
- Calibrd, Capital One interview guide (updated November 2026): https://www.calibrd.com/interview-prep/capital-one-interview
- Ng, Harada and Russell, Policy invariance under reward transformations (1999): https://people.eecs.berkeley.edu/~pabbeel/cs287-fa09/readings/NgHaradaRussell-shaping-ICML1999.pdf
- Dudik, Langford and Li, Doubly robust policy evaluation and learning (2011): https://arxiv.org/abs/1103.4601
