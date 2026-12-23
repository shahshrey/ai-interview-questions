# Meta: Software Engineer, Systems ML - Compilers / Kernels

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

Meta personalizes the schedule per role and says the recruiter is the source of truth. This estimate combines Meta's hiring page, 2026 candidate reports for Meta software engineering loops, and older candidate reports for Systems ML and MTIA compiler loops. The search turned up no 2026 report from this exact team, so confirm the format with the recruiter.

1. Recruiter screen (about 30 minutes, phone or video). Background, which compiler or kernel team fits, and level. AI: Not allowed.
2. Technical phone screen (45 minutes, video, CoderPad). Usually two Meta-tagged algorithm problems in about 35 to 40 minutes with no code execution. Some recent screens open with a discussion of a system you built, then AI-assisted coding. AI: Not allowed in most reports.
3. AI-enabled coding (60 minutes, onsite loop, virtual). A multi-file CoderPad project with a built-in assistant and a model picker. Three phases: fix a planted bug, build a feature, then optimize for larger test tiers. Graded on problem solving, code quality, verification of AI output, and communication. AI: Provided (CoderPad AI assistant).
4. Second coding round (45 to 60 minutes). Sources disagree: several 2026 reports say both onsite coding rounds are now AI-enabled, while some guides still describe one classic no-AI round at senior levels. Algorithms show up either way, inside the AI round's optimization phase if not on their own. AI: Unknown, ask the recruiter.
5. System design (45 minutes). Runs in CoderPad with Mermaid diagrams and the same assistant. For infrastructure and compiler roles, expect ML infrastructure design (compile and autotune services, inference runtime scheduling, training step bottlenecks) rather than product architecture. AI: Provided (CoderPad AI assistant).
6. Compiler and kernel depth round (45 minutes, possible). Older reports for this team describe inliner placement, MLIR lowering stages, IR design, and a dependency-ordering coding task. The 2026 reports do not mention it. AI: Not allowed in the reports found.
7. Behavioral (45 minutes). Conflict, growth, ambiguity, driving results, communication, plus an AI-oriented behavioral question that shows up in most 2026 loops. AI: Not allowed.
8. Hiring committee, team match, and offer.

Each question is labelled with the round it fits. Two classic algorithm questions stay in because candidate reports still show Meta-tagged problems at the phone screen.

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | Fix the unit bug in this multi-file profiler-trace analyzer, then add idle-gap detection... | Debug | AI-enabled coding | Provided (CoderPad AI assistant) | Medium |
| [Q2](#q2) | Build an elementwise fusion pass for this toy graph IR, then make it safe for multi-use... | Build | AI-enabled coding | Provided (CoderPad AI assistant) | Hard |
| [Q3](#q3) | The assistant wrote this Triton row-softmax kernel. Review it and find the planted bugs... | Review | AI-enabled coding | Provided (CoderPad AI assistant) | Medium |
| [Q4](#q4) | This CUDA block-sum reduction returns wrong totals and sometimes hangs. Find and fix... | Debug | Compiler and kernel depth | Not allowed | Hard |
| [Q5](#q5) | (Phone screen, no AI) Return the k operators with the largest total time from a profile | Classic algorithm | Phone screen | Not allowed | Medium |
| [Q6](#q6) | (Phone screen, no AI) Order compilation units by their dependencies and report any cycle | Classic algorithm | Phone screen | Not allowed | Medium |
| [Q7](#q7) | Where would you place the inliner in an ML graph compiler pipeline, and what does each... | Design | Compiler and kernel depth | Not allowed | Hard |
| [Q8](#q8) | Walk a PyTorch model from captured graph to accelerator binary through MLIR. What does... | Design | Compiler and kernel depth | Not allowed | Hard |
| [Q9](#q9) | A fused bf16 matmul kernel disagrees with eager PyTorch by up to 24 percent on long... | Debug | Compiler and kernel depth | Not allowed | Medium |
| [Q10](#q10) | Use a roofline to decide whether these three GEMM shapes are compute or memory bound... | Concept plus code | System design | Provided (CoderPad AI assistant) | Medium |
| [Q11](#q11) | Read this torch.compile log from a production job and explain the slowdown. What do... | Trace debug | AI-enabled coding | Provided (CoderPad AI assistant) | Medium |
| [Q12](#q12) | Design a fleet-wide kernel autotuning and compile cache service | Design | System design | Provided (CoderPad AI assistant) | Hard |
| [Q13](#q13) | Design an inference runtime scheduler for a mixed GPU and MTIA fleet with latency SLOs | Design | System design | Provided (CoderPad AI assistant) | Hard |
| [Q14](#q14) | An 8B model trains with fully sharded data parallel on 64 GPUs. Will communication hide... | Design | System design | Provided (CoderPad AI assistant) | Hard |
| [Q15](#q15) | Design the correctness and performance gate for kernels that an AI agent generates... | Design | System design | Provided (CoderPad AI assistant) | Hard |
| [Q16](#q16) | A compiler release cut model throughput by 7 percent in one region. Find the cause and... | Design | System design | Provided (CoderPad AI assistant) | Medium |
| [Q17](#q17) | Tell me about a time an AI tool gave you wrong compiler or kernel code. How did you catch... | Behavioral | Behavioral | Not allowed | Medium |

### AI-enabled coding on existing code

<a id="q1"></a>

#### Q1. Fix the unit bug in this multi-file profiler-trace analyzer, then add idle-gap detection per GPU stream

Round: AI-enabled coding. AI policy: Provided (CoderPad AI assistant). Type: Debug. Difficulty: Medium. Topic: Profiler traces and GPU utilization.

The repo has `trace_io.py` (loads a Chrome trace JSON exported by the PyTorch profiler), `summary.py` and `test_summary.py`. The test `test_top_kernels` fails: it expects gemm at 0.8 ms and 69.6 percent of kernel time, but `kernel_summary` returns 0.0008 ms and a lower share. Here is the current function:

```python
def kernel_summary(events, k):
    total = {}
    for e in events:
        if e.get("ph") == "X":                      # all complete events
            total[e["name"]] = total.get(e["name"], 0) + e["dur"]
    grand = sum(total.values())
    top = sorted(total.items(), key=lambda kv: -kv[1])[:k]
    return [(n, us / 1e6, round(100 * us / grand, 1)) for n, us in top]  # "ms"
```

Phase 2: add `idle_gaps(events, min_gap_us)` that returns gaps on each GPU stream where no kernel runs.

<details>
<summary>Show answer</summary>

Task: make the failing test pass, then add per-stream idle-gap detection with tests.

What they grade: reading the trace format before trusting the code, checking the assistant's diff, test design for overlapping kernels.

Approach: There are two bugs. Chrome trace `ts` and `dur` are in microseconds, so dividing by 1e6 gives seconds, not milliseconds; the fix is dividing by 1000. The filter also counts every complete event, including CPU operator spans like `aten::mm`, which inflates the total and lowers each kernel's share. Filter on `cat == "kernel"`. Ties in the sort are not deterministic by name, so I add the name as a second key.

With the assistant, I would ask it to summarize `trace_io.py` and the test fixture first, then ask only for the filter and unit change. In the diff I check the unit, the category filter, and the tie order. One wrong output I would expect: the assistant computes idle gaps by sorting all kernels on a stream and subtracting each end from the next start. That reports false gaps when kernels overlap, because a short kernel can end before a long one that started earlier. The fix tracks the running maximum end time. Kineto traces put the device in pid and the stream in tid, so a stream is the (pid, tid) pair.

```python
import heapq
from collections import defaultdict

def kernel_summary(events, k):
    total_us = defaultdict(float)
    for e in events:
        if e.get("ph") == "X" and e.get("cat") == "kernel":
            total_us[e["name"]] += e["dur"]
    grand = sum(total_us.values())
    top = heapq.nsmallest(k, total_us.items(), key=lambda kv: (-kv[1], kv[0]))
    return [(name, us / 1000.0, round(100.0 * us / grand, 1)) for name, us in top]

def idle_gaps(events, min_gap_us):
    by_stream = defaultdict(list)
    for e in events:
        if e.get("ph") == "X" and e.get("cat") == "kernel":
            by_stream[(e.get("pid"), e["tid"])].append((e["ts"], e["ts"] + e["dur"]))
    gaps = []
    for stream, spans in by_stream.items():
        spans.sort()
        end = spans[0][1]
        for s, f in spans[1:]:
            if s - end > min_gap_us:
                gaps.append((stream, end, s))
            end = max(end, f)
    return sorted(gaps)

ev = [
    {"ph": "X", "cat": "kernel", "name": "gemm", "pid": 0, "tid": 7, "ts": 0, "dur": 400},
    {"ph": "X", "cat": "kernel", "name": "softmax", "pid": 0, "tid": 7, "ts": 400, "dur": 100},
    {"ph": "X", "cat": "kernel", "name": "gemm", "pid": 0, "tid": 7, "ts": 900, "dur": 400},
    {"ph": "X", "cat": "cpu_op", "name": "aten::mm", "tid": 1, "ts": 0, "dur": 1300},
    {"ph": "X", "cat": "kernel", "name": "nccl_allreduce", "pid": 0, "tid": 9, "ts": 100, "dur": 250},
]
assert kernel_summary(ev, 2) == [("gemm", 0.8, 69.6), ("nccl_allreduce", 0.25, 21.7)]
assert idle_gaps(ev, 300) == [((0, 7), 500, 900)]
assert idle_gaps(ev, 400) == []
```

Verify: the fixture above, an overlap fixture where a short kernel sits inside a long one, an empty trace, and a stream with one kernel.

Pitfalls: trusting the "ms" comment; counting CPU spans as GPU time; computing gaps without a running maximum.

Follow-ups: stream gaps that line up with a CPU span (launch-bound code), and how CUDA graphs would remove them.

Why this is likely: Meta's hiring page describes AI-enabled rounds as reading, debugging and building on existing code, guides describe the bug, build and optimize phases, and the listing asks for profiling and bottleneck work; the trace analyzer as a prompt is an estimate.

</details>

<a id="q2"></a>

#### Q2. Build an elementwise fusion pass for this toy graph IR, then make it safe for multi-use values and graph outputs

Round: AI-enabled coding. AI policy: Provided (CoderPad AI assistant). Type: Build. Difficulty: Hard. Topic: Graph-level compiler passes.

The repo has `ir.py` (nodes are `(name, op, inputs)` tuples in topological order), `passes/fuse.py` with an empty `fuse_elementwise(nodes, outputs)`, and `test_fuse.py`. Phase 1 groups chains of elementwise ops (`add`, `mul`, `relu`, `gelu`, `sub`, `exp`). Phase 2 tests add a value with two users and a value that is also a graph output. Phase 3 runs a 50,000-node graph under a time limit.

<details>
<summary>Show answer</summary>

Task: return fusion groups (lists of node names, more than one node each) that a code generator can turn into single kernels.

What they grade: legality rules for fusion, keeping the pass linear time, tests for the cases that break naive fusion.

Approach: Walk nodes in topological order. An elementwise node joins its producer's group only if the producer is elementwise, has exactly one user, and is not a graph output. The single-user rule matters twice. First, if a fused intermediate has another user, that user needs the value in memory, so fusing saves nothing and can force recomputation. Second, it prevents cycles: if a producer P had a second path to the consumer through a matmul, merging P and the consumer into one kernel would create a cycle between the group and the matmul. With one user, that path cannot exist. Graph outputs must be written to memory, so they end a group.

Building the users map once makes the pass O(nodes plus edges), which meets the phase 3 limit.

With the assistant, I would ask for the users map and test fixtures, and write the legality rule myself. In its diff I check that the rule reads the producer's user count, not the consumer's. One wrong output to watch for: fusing any adjacent elementwise pair, which passes phase 1 and fails both phase 2 tests.

```python
ELEMENTWISE = {"add", "mul", "relu", "gelu", "sub", "exp"}

def fuse_elementwise(nodes, outputs):
    users = {n: [] for n, _, _ in nodes}
    for n, _, ins in nodes:
        for i in ins:
            if i in users:
                users[i].append(n)
    group_of, groups = {}, []
    for n, o, ins in nodes:
        if o not in ELEMENTWISE:
            continue
        prod = next((i for i in ins if i in group_of
                     and len(users[i]) == 1 and i not in outputs), None)
        if prod is not None:
            g = group_of[prod]
        else:
            g = len(groups)
            groups.append([])
        groups[g].append(n)
        group_of[n] = g
    return [g for g in groups if len(g) > 1]

g = [("a", "matmul", ["x", "w"]), ("b", "add", ["a", "bias"]), ("c", "gelu", ["b"]),
     ("d", "mul", ["c", "s"]), ("e", "matmul", ["d", "w2"])]
assert fuse_elementwise(g, outputs={"e"}) == [["b", "c", "d"]]
g2 = g + [("f", "relu", ["c"])]
assert fuse_elementwise(g2, outputs={"e", "f"}) == [["b", "c"]]
assert fuse_elementwise(g, outputs={"e", "c"}) == [["b", "c"]]
```

Alternatives: greedy producer-consumer fusion (above) is simple and linear. A cost-model fusion that allows multi-use fusion with recomputation wins when the recomputed op is cheap and memory bound, which is what TorchInductor does in some cases. I would ship the greedy rule and mention the cost model as the next step.

Verify: the three asserts, a diamond graph, and a timed 50,000-node chain.

Pitfalls: checking the consumer's users; forgetting graph outputs; quadratic user lookups.

Why this is likely: an older candidate report for an MTIA compiler loop describes designing an IR and writing a pass in the interview, and the listing names graph-level optimizations; the multi-file, three-phase shape follows Meta's AI-enabled round format.

</details>

<a id="q3"></a>

#### Q3. The assistant wrote this Triton row-softmax kernel. Review it and find the planted bugs before it ships

Round: AI-enabled coding. AI policy: Provided (CoderPad AI assistant). Type: Review. Difficulty: Medium. Topic: Triton kernels and masking.

```python
@triton.jit
def softmax_kernel(out_ptr, in_ptr, in_row_stride, out_row_stride, n_cols,
                   BLOCK_SIZE: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, BLOCK_SIZE)
    mask = offs < n_cols
    x = tl.load(in_ptr + row * n_cols + offs, mask=mask, other=0.0)
    x = x - tl.max(x, axis=0)
    num = tl.exp(x)
    den = tl.sum(num, axis=0)
    tl.store(out_ptr + row * out_row_stride + offs, num / den)

# launch: BLOCK_SIZE = n_cols; softmax_kernel[(n_rows,)](y, x, x.stride(0), y.stride(0), n_cols, BLOCK_SIZE=BLOCK_SIZE)
```

<details>
<summary>Show answer</summary>

Task: list the defects, explain what each breaks, and give the fixed kernel plus a test that would have caught them.

What they grade: reading masking and stride logic, knowing Triton's constraints, a test that hits the padded lanes.

Approach: There are four problems.

1. `other=0.0` on masked lanes. Padded lanes load 0.0, so each adds exp(0 - max) to the denominator and every row that does not fill the block is under-normalized. When every real value is negative the error grows, because 0.0 also becomes the row max. Padded lanes must load `-inf` so they contribute `exp(-inf) = 0`.
2. The load uses `row * n_cols` instead of `row * in_row_stride`. That is right only for contiguous rows; a sliced or padded tensor reads the wrong data.
3. The store has no mask, so the padded lanes write past the end of the row into the next row or out of bounds.
4. `BLOCK_SIZE = n_cols` breaks when `n_cols` is not a power of two, because `tl.arange` needs a power-of-two range. Use `triton.next_power_of_2(n_cols)`.

The fix: `tl.load(in_ptr + row * in_row_stride + offs, mask=mask, other=-float("inf"))` and `tl.store(..., num / den, mask=mask)`. I can show the first bug without a GPU by emulating one program in NumPy:

```python
import numpy as np

def block_softmax(row, block, other):
    lanes = np.full(block, other, dtype=np.float32)
    lanes[: len(row)] = row
    z = lanes - lanes.max()
    num = np.exp(z)
    return (num / num.sum())[: len(row)]

row = np.array([-3.0, -1.0, -2.0], dtype=np.float32)
ref = np.exp(row - row.max()) / np.exp(row - row.max()).sum()
assert not np.allclose(block_softmax(row, 4, 0.0), ref)
assert np.allclose(block_softmax(row, 4, -np.inf), ref, rtol=1e-6)
```

Verify: compare against `torch.softmax` for widths 1, 7, 1000 and 4096, all-negative rows, a non-contiguous input from slicing, and an output buffer with guard values after each row to catch unmasked stores.

Pitfalls: testing only power-of-two widths, which hides bugs 1, 3 and 4; testing only contiguous inputs, which hides bug 2.

Follow-ups: rows wider than one block (an online softmax that keeps a running max and sum), and which `num_warps` to try.

Why this is likely: Meta says a large share of its production GPU kernels are now written in Triton, and its hiring page says AI-enabled rounds grade reading and debugging code; reviewing AI-written kernel code is an estimate built on both.

</details>

<a id="q4"></a>

#### Q4. This CUDA block-sum reduction returns wrong totals and sometimes hangs. Find and fix the bugs

Round: Compiler and kernel depth. AI policy: Not allowed. Type: Debug. Difficulty: Hard. Topic: CUDA synchronization.

```cuda
__global__ void block_sum(const float* x, float* out, int n) {
    __shared__ float s[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    s[tid] = x[i];
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) {
            s[tid] += s[tid + stride];
            __syncthreads();
        }
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}
```

<details>
<summary>Show answer</summary>

Task: find each bug, say what symptom it causes, and give the fixed kernel.

What they grade: barrier rules, out-of-bounds reasoning, how you would confirm the fix with tools.

Approach: There are three bugs.

1. `__syncthreads()` sits inside `if (tid < stride)`. A barrier must be reached by every thread in the block. Here only half the threads (then a quarter, and so on) reach it, which is undefined behavior: on some hardware and compiler versions it hangs, on others it silently lets threads race ahead.
2. No barrier after the initial write `s[tid] = x[i]`. Thread 0 can read `s[128]` before thread 128 has written it. That gives wrong totals that change from run to run.
3. `x[i]` is read without checking `i < n`. The last block reads past the end of the array, which either adds garbage or faults.

Fixed kernel:

```cuda
__global__ void block_sum(const float* x, float* out, int n) {
    __shared__ float s[256];
    int tid = threadIdx.x;
    int i = blockIdx.x * blockDim.x + tid;
    s[tid] = (i < n) ? x[i] : 0.0f;
    __syncthreads();
    for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
        if (tid < stride) s[tid] += s[tid + stride];
        __syncthreads();
    }
    if (tid == 0) out[blockIdx.x] = s[0];
}
```

The loop assumes `blockDim.x` is a power of two and at most 256, which I would assert on the host side.

Alternatives: for the last 32 values, warp shuffles (`__shfl_down_sync`) avoid shared memory and barriers inside a warp, which is faster. A library reduction (CUB `BlockReduce`) is the production choice unless the reduction is fused into a larger kernel.

Verify: run `compute-sanitizer --tool racecheck` and `--tool synccheck`; test n = 1, n = 255, n = 257 and a large n against a float64 host sum with a relative tolerance, since float addition order changes the last bits.

Pitfalls: moving the barrier only for the loop and missing the one after the load; comparing to the host sum with exact equality.

Why this is likely: the listing asks for CUDA and ROCm kernel programming, and older candidate reports for this team describe a domain round on low-level code; a planted-bug reduction is an estimate of that round's shape.

</details>

### Classic algorithm (phone screen)

<a id="q5"></a>

#### Q5. (Phone screen, no AI) Return the k operators with the largest total time from a profile

Round: Phone screen. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Heaps and selection.
Related practice: [Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/) (Medium), [Kth Largest Element in an Array](https://leetcode.com/problems/kth-largest-element-in-an-array/) (Medium)

You get a list of `(op_name, duration_us)` records, one per call. Return the k op names with the largest total duration, largest first, breaking ties by name.

<details>
<summary>Show answer</summary>

Task: aggregate per name, then select the top k in order.

What they grade: picking the right complexity, handling ties and small k, talking through it without running code.

Approach: First sum durations per name with a hash map, O(n) for n records and m distinct names. Then select. Sorting all m names is O(m log m) and is fine for small m. A size-k heap is O(m log k), which is better when k is much smaller than m, such as the top 10 of 100,000 ops in a large trace. Python's `heapq.nsmallest` with a key of (negative total, name) keeps a size-k heap internally and returns results in order, so ties come out by name.

Quickselect gives average O(m) but returns the top k unordered, so it needs a final O(k log k) sort, and its worst case is O(m squared); random pivots make that unlikely (expected O(m)), and median-of-medians pivots guarantee O(m) at a higher constant. On a phone screen I would code the heap and mention quickselect as the alternative when m is huge and k is close to m.

```python
import heapq
from collections import Counter

def hottest_ops(records, k):
    total = Counter()
    for name, dur in records:
        total[name] += dur
    return heapq.nsmallest(k, total.items(), key=lambda kv: (-kv[1], kv[0]))

recs = [("gemm", 50), ("softmax", 10), ("gemm", 30), ("layernorm", 20),
        ("allreduce", 20), ("softmax", 5)]
assert hottest_ops(recs, 2) == [("gemm", 80), ("allreduce", 20)]
assert hottest_ops(recs, 3) == [("gemm", 80), ("allreduce", 20), ("layernorm", 20)]
assert hottest_ops(recs, 10)[-1] == ("softmax", 15)
assert hottest_ops([], 3) == []
assert hottest_ops(recs, 0) == []
```

Verify: a tie at the k boundary (allreduce and layernorm both at 20), k larger than the number of names, k = 0, and an empty input.

Pitfalls: building a max-heap of all m items and popping k times, which is O(m + k log m) and fine, but then claiming O(m log k); forgetting the tie rule.

Follow-ups: the records arrive as a stream that does not fit in memory (count-min sketch plus a heap for approximate top k), or the totals come from many hosts (merge per-host top lists, with the caveat that exact top k needs more than each host's top k).

Why this is likely: 2026 candidate reports describe Meta phone screens as two Meta-tagged problems with no AI, both linked problems appear on a recent crowd-reported Meta list, and older reports for this team describe Meta-tagged mediums at the screen.

</details>

<a id="q6"></a>

#### Q6. (Phone screen, no AI) Order compilation units by their dependencies and report any cycle

Round: Phone screen. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Topological sort.
Related practice: [Course Schedule](https://leetcode.com/problems/course-schedule/) (Medium)

You get a map from each unit to the units it depends on. Return a build order where every unit comes after its dependencies. If there is a cycle, return the units that cannot be built. The order must be deterministic: when several units are ready, build the smallest name first.

<details>
<summary>Show answer</summary>

Task: topological sort with cycle detection and a deterministic tie rule.

What they grade: correct in-degree bookkeeping, cycle handling, duplicates and nodes that only appear as dependencies.

Approach: Kahn's algorithm. Count each unit's distinct dependencies as its in-degree and build the reverse edges (dependency to users). Start with every unit whose in-degree is zero. Pop one, append it to the order, and decrement each user's in-degree; a user that reaches zero becomes ready. Units left with a positive in-degree are on a cycle or depend on one.

A plain queue gives O(V + E). The smallest-name rule needs a min-heap for the ready set, which makes it O(V log V + E). Depth-first search with three colors also works and finds the cycle path itself, but the deterministic order is easier to reason about with Kahn's algorithm.

```python
import heapq

def build_order(deps):
    nodes = set(deps) | {d for ds in deps.values() for d in ds}
    indeg = {n: 0 for n in nodes}
    users = {n: [] for n in nodes}
    for u, ds in deps.items():
        for d in set(ds):
            indeg[u] += 1
            users[d].append(u)
    ready = [n for n in nodes if indeg[n] == 0]
    heapq.heapify(ready)
    order = []
    while ready:
        n = heapq.heappop(ready)
        order.append(n)
        for u in users[n]:
            indeg[u] -= 1
            if indeg[u] == 0:
                heapq.heappush(ready, u)
    return order, sorted(n for n in nodes if indeg[n] > 0)

order, cyc = build_order({"model": ["attn", "mlp"], "attn": ["matmul"], "mlp": ["matmul", "gelu"]})
assert order == ["gelu", "matmul", "attn", "mlp", "model"] and cyc == []
assert build_order({"a": ["b"], "b": ["c"], "c": ["a"], "d": []}) == (["d"], ["a", "b", "c"])
assert build_order({"x": ["x"]}) == ([], ["x"])
assert build_order({"p": ["q", "q"]}) == (["q", "p"], [])
```

Verify: a chain, a diamond, a self-loop, a duplicated dependency, and a unit that appears only as a dependency.

Pitfalls: deduplicating the reverse edges (for example storing users in a set) but not the in-degree count, which leaves a unit with a positive in-degree forever; forgetting nodes that are never keys.

Follow-ups: build in parallel with p workers (process the ready set in waves, the critical path sets the time), and return one actual cycle path (DFS with a parent stack).

Why this is likely: an older candidate report for this team describes a linker over inter-dependent units as a coding task, Course Schedule is on a recent crowd-reported Meta list, and 2026 reports still describe Meta-tagged problems at the phone screen.

</details>

### Compiler and kernel depth

<a id="q7"></a>

#### Q7. Where would you place the inliner in an ML graph compiler pipeline, and what does each choice cost?

Round: Compiler and kernel depth. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Pass ordering.

<details>
<summary>Show answer</summary>

Task: pick a position for inlining in a pipeline that goes from a captured graph with submodules and custom ops to fused kernels, and defend it.

What they grade: understanding what inlining enables and what it costs, phase ordering, a concrete decision with a fallback.

Approach: Inlining replaces calls (submodules, decomposed composite ops, user functions) with their bodies. It mostly matters for what it enables: constant folding across the call boundary, dead code elimination of unused outputs, common subexpression elimination, and fusion of producer and consumer ops that were in different functions. So it should run early, before those passes.

Option one: inline everything at the start. Every later pass sees the full graph, which gives the most fusion. The cost is graph size: a model with 48 identical transformer layers becomes 48 copies, compile time grows roughly with the number of nodes, and code size and instruction cache pressure grow on the device.

Option two: inline late or never, and compile each repeated block once. Compile time stays small and the binary is compact, but cross-boundary fusion and constant folding are lost, for example a bias add at the end of one block and an activation at the start of the next.

Option three, which I would pick: inline early with a cost model, and keep repeated blocks outlined. Small functions and single call sites inline at once; then run canonicalization, constant folding and dead code elimination, which often shrinks the graph; then make a second inlining decision with the now smaller bodies. Repeated layers stay as one compiled region called N times, like regional compilation in torch.compile.

Numbers: if a full inline of 48 layers takes 10 minutes to compile and one layer takes about 15 seconds, the region approach saves most of the compile time and gives up only the fusion at 47 layer boundaries.

Alternatives: always-inline is simplest and fine for small models; profile-guided inlining picks hot call sites but needs profiles from production runs.

Risks: inlining before shape inference can duplicate dynamic-shape guards; inlining custom ops that the backend implements natively loses the hand-tuned kernel.

Why this is likely: an older candidate report for an MTIA compiler loop quotes the prompt "where would you place the inliner pass, pros and cons"; it is not confirmed in 2026 reports.

</details>

<a id="q8"></a>

#### Q8. Walk a PyTorch model from captured graph to accelerator binary through MLIR. What does each stage own, and where do bugs hide?

Round: Compiler and kernel depth. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: MLIR lowering pipeline.

<details>
<summary>Show answer</summary>

Task: describe the lowering stages, what decision each owns, and the kind of bug that tends to sit at each boundary.

What they grade: a clear split of responsibilities, knowing which information is lost at each step, debugging strategy.

Approach: A typical path has five stages.

1. Capture. TorchDynamo traces Python into an FX graph of torch-level operators, with guards on shapes and dtypes; AOTAutograd (or torch.export) then traces it down to ATen ops and, for training, builds the joint forward and backward graph. This stage owns what is in the graph and what causes a graph break.
2. Import and decomposition. The graph becomes a high-level dialect (for example torch-mlir's Torch dialect, then a tensor-level dialect such as Linalg or StableHLO). Composite ops decompose into a smaller core set. This stage owns semantics: broadcasting, type promotion, in-place ops turned into value semantics.
3. Graph optimization. Fusion, layout choice, constant folding, and dynamic shape handling on tensor ops. This stage owns which ops become one kernel.
4. Tiling and bufferization. Linalg ops are tiled for the target's memory hierarchy, tensors become buffers in memory, and loops are mapped to cores or threads. This stage owns memory traffic and parallelism.
5. Target codegen. Lowering to the target dialect and then LLVM IR or the accelerator's own instruction set, plus the runtime's launch code.

Where bugs hide: type promotion in stage 2 (int8 times float, bf16 accumulate); dynamic shapes in stage 3 (a fusion that is legal only when a dimension is not 1); aliasing in stage 4 (bufferization reusing a buffer that a later op still reads); and target constraints in stage 5 (alignment, tile sizes that do not divide the shape).

Debugging: bisect by stage. Dump IR after each pass (MLIR's `--mlir-print-ir-after-all`), run the same input through eager PyTorch and through a partially lowered pipeline, and find the first stage where outputs diverge. Then shrink the graph to the smallest failing subgraph.

Alternatives: TorchInductor skips MLIR and generates Triton directly from FX, which is faster to iterate on for GPUs; an MLIR path pays off when one compiler serves several targets, including a custom accelerator.

Risks: losing PyTorch semantics in import is the most expensive class of bug, because every later stage is correct on the wrong program.

Why this is likely: an older candidate report for an MTIA compiler loop lists MLIR lowering stages as an interview topic, and the listing names MLIR, LLVM, TVM and XLA.

</details>

<a id="q9"></a>

#### Q9. A fused bf16 matmul kernel disagrees with eager PyTorch by up to 24 percent on long reductions. Find the cause and design the tolerance test

Round: Compiler and kernel depth. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: Numerics.

The kernel passes tests with K = 64 and fails on K = 4096. The inputs are bf16. Eager PyTorch and the kernel both use bf16 inputs.

<details>
<summary>Show answer</summary>

Task: explain why the error grows with K, prove the cause, fix it, and design a test that would have caught it.

What they grade: understanding accumulation precision, a numerical experiment instead of guessing, a tolerance that scales with the problem.

Approach: bf16 has 8 bits of significand precision (7 stored plus one implicit), so each rounding step has relative error up to 2 to the minus 8, about 0.4 percent. If the kernel keeps its accumulator in bf16, every one of the K additions rounds, and once the running sum is large, small products get rounded away. Error grows with K. Tensor cores and cuBLAS accumulate bf16 products in fp32, which is why eager matches the float64 reference closely. The likely bug is an accumulator declared in the input dtype, for example `acc = tl.zeros(..., dtype=tl.bfloat16)` in Triton.

I prove it by emulating both accumulators:

```python
import numpy as np

def to_bf16(x):
    b = np.asarray(x, dtype=np.float32).view(np.uint32).astype(np.uint64)
    b = (b + 0x7FFF + ((b >> 16) & 1)) & 0xFFFF0000
    return b.astype(np.uint32).view(np.float32)

rng = np.random.default_rng(0)
x = to_bf16(rng.standard_normal(4096).astype(np.float32))
w = to_bf16(rng.standard_normal(4096).astype(np.float32))
ref = float(np.dot(x.astype(np.float64), w.astype(np.float64)))
acc32, acc16 = np.float32(0), np.float32(0)
for a, b in zip(x, w):
    acc32 = np.float32(acc32 + a * b)
    acc16 = to_bf16(acc16 + a * b)
err32 = abs(float(acc32) - ref) / abs(ref)
err16 = abs(float(acc16) - ref) / abs(ref)
assert err32 < 1e-4 and err16 > 10 * err32
```

On this seed the fp32 accumulator is off by about 3.5e-7 relative and the bf16 accumulator by about 0.24. Fix: accumulate in fp32 and cast once at the store.

Verify: compare against a float64 reference, not against eager, so you measure each implementation's error; set the tolerance from the dtype and K (for fp32 accumulation with a bf16 output, allow |out - ref| <= K * 2^-24 * sum(|x_i * w_i|) + 2^-8 * |ref|, where the first term bounds the fp32 accumulation and the second bounds the single bf16 rounding at the store, which dominates for small K); test K from 16 to 16,384 and inputs with mixed magnitudes.

Pitfalls: loosening the tolerance until the test passes; testing only small K; comparing two bf16 outputs with exact equality.

Why this is likely: the listing asks for correct, well-tested runtime software, and Meta's KernelEvolve work describes checking generated kernels for correctness before speed; the bf16 accumulator scenario is an estimate.

</details>

<a id="q10"></a>

#### Q10. Use a roofline to decide whether these three GEMM shapes are compute or memory bound on an H100 SXM, then say what to optimize

Round: System design. AI policy: Provided (CoderPad AI assistant). Type: Concept plus code. Difficulty: Medium. Topic: Performance modeling.

Shapes (M x K times K x N, bf16): prefill 4096 x 4096 x 4096; decode with batch 1, so 1 x 4096 x 4096; decode with batch 64, so 64 x 4096 x 4096. Use about 989 TFLOP/s dense bf16 and 3.35 TB/s of HBM bandwidth (H100 SXM).

<details>
<summary>Show answer</summary>

Task: compute arithmetic intensity, compare it to the machine balance, and give the bound and the lever for each shape.

What they grade: correct FLOP and byte counts, the ridge point, turning the result into an action.

Approach: A GEMM does 2MNK FLOPs and, at minimum, moves each operand and the output once: 2(MK + KN + MN) bytes in bf16. Arithmetic intensity is FLOPs divided by bytes. The ridge point is 989e12 / 3.35e12, about 295 FLOP per byte. Above it a kernel can be compute bound; below it, memory bound.

```python
PEAK_FLOPS, PEAK_BW = 989e12, 3.35e12

def roofline(m, n, k, bytes_per=2):
    flops = 2 * m * n * k
    moved = bytes_per * (m * k + k * n + m * n)
    ai = flops / moved
    t = max(flops / PEAK_FLOPS, moved / PEAK_BW)
    return ai, t, "compute" if ai > PEAK_FLOPS / PEAK_BW else "memory"

ai, t, b = roofline(4096, 4096, 4096)
assert b == "compute" and 130e-6 < t < 145e-6   # ai about 1365, about 139 us
ai, t, b = roofline(1, 4096, 4096)
assert b == "memory" and 9.5e-6 < t < 10.5e-6   # ai about 1, about 10 us
ai, t, b = roofline(64, 4096, 4096)
assert b == "memory" and 60 < ai < 64           # still below the ridge
```

Prefill (intensity about 1365): compute bound. Levers are tensor core utilization: tile sizes, warp specialization, keeping the pipeline full, and FP8 if accuracy allows.

Decode batch 1 (intensity about 1): memory bound, about 10 microseconds just to read the 32 MB weight matrix. The levers cut bytes: weight quantization (int8 or int4 halves or quarters the time), fusing the GEMV with neighbors, and batching more requests.

Decode batch 64 (intensity about 62): still memory bound, but the weights are now read once for 64 tokens, so each token costs 64 times less weight traffic. That is the argument for continuous batching in serving.

Verify: compare the model with measured time from a profiler; if a compute-bound kernel reaches less than about 60 to 70 percent of peak, look at occupancy and pipelining, not memory.

Pitfalls: counting FLOPs as MNK instead of 2MNK; using the sparse peak (twice the dense number); ignoring that real kernels re-read tiles, so achieved bytes exceed the minimum.

Why this is likely: the listing asks for profiling, bottleneck identification and low-level tuning, and an older candidate report for a PyTorch compiler role describes an ML systems design round; roofline reasoning is the standard tool for both.

</details>

<a id="q11"></a>

#### Q11. Read this torch.compile log from a production job and explain the slowdown. What do you change?

Round: AI-enabled coding. AI policy: Provided (CoderPad AI assistant). Type: Trace debug. Difficulty: Medium. Topic: torch.compile graph breaks and recompiles.

Throughput is 30 percent below the eager baseline after enabling `torch.compile`. The job ran with `TORCH_LOGS="graph_breaks,recompiles"`. Abridged log:

```
[rank0] Graph break in user code at model.py:88
[rank0]   Reason: Unsupported: Tensor.item
[rank0]   User code traceback:
[rank0]     model.py:88 in forward: n_valid = int(mask.sum().item())
[rank0] Graph break in user code at model.py:91
[rank0]   Reason: Unsupported: call_function print
[rank0] Recompiling function forward in model.py:70
[rank0]   triggered by the following guard failure(s):
[rank0]   - 0/0: tensor 'x' size mismatch at index 1. expected 512, actual 640
[rank0] Recompiling function forward in model.py:70
[rank0]   - 0/1: tensor 'x' size mismatch at index 1. expected 640, actual 384
[rank0] ... (same pattern, 5 more times)
[rank0] torch._dynamo hit config.recompile_limit (8)
[rank0]   function: 'forward' (model.py:70)
```

<details>
<summary>Show answer</summary>

Task: name each problem, its cost, and the fix, in order of impact.

What they grade: reading the log line by line, separating graph breaks from recompiles, fixes that leave model results unchanged.

Approach: There are three problems.

1. Recompiles on sequence length. By default Dynamo marks dimension 1 dynamic after the first mismatch and stops recompiling, so a new compile for every length means the job set dynamic=False (or automatic_dynamic_shapes=False), or user code specializes on x.shape[1], for example by branching on it. I would check that first. Each new length at index 1 fails a static shape guard and triggers a new compile. After the limit of 8, Dynamo stops compiling the function and runs it in eager mode, which explains why throughput ends up below eager: every step pays guard checks and falls back anyway. Fix: remove the specialization or the dynamic=False setting, mark the dimension dynamic (`torch._dynamo.mark_dynamic(x, 1)` before the call, or `torch.compile(dynamic=True)`), or pad lengths to a few buckets (for example multiples of 128) so there are at most a handful of graphs. Buckets usually give faster kernels than fully dynamic shapes; dynamic shapes save padding work. With lengths between 128 and 1024, I would try buckets first.
2. A graph break at `.item()`. Converting a tensor to a Python int forces a device sync and splits the graph in two, so fusion across line 88 is lost. Fix: keep the count as a tensor and use masking, or enable capturing scalar outputs (`torch._dynamo.config.capture_scalar_outputs = True`) if the value is needed for shapes.
3. A graph break at `print`. Remove it or guard it so it only runs outside compiled code.

With the assistant, I would paste the log and ask it to group lines by cause, then check its grouping against the log myself. A wrong output to watch for: suggesting a higher recompile limit. That hides the symptom and keeps compiling a new graph for every length.

Verify: rerun with the same logs and confirm zero graph breaks in forward and at most one compile per bucket; use `torch._dynamo.explain` on a sample batch; compare step time to eager after warm-up, not including compile time.

Pitfalls: measuring the first steps, which include compile time; fixing breaks one by one without checking the recompile count.

Why this is likely: the listing names PyTorch 2 compiler adoption work, and the AI-era research behind this page asks for at least one trace debugging question for ML systems roles; the log is an abridged, constructed example.

</details>

### System design for ML infrastructure

<a id="q12"></a>

#### Q12. Design a fleet-wide kernel autotuning and compile cache service

Round: System design. AI policy: Provided (CoderPad AI assistant). Type: Design. Difficulty: Hard. Topic: Compile and autotune infrastructure.

Thousands of training and inference jobs compile Triton kernels and autotune block sizes at start-up. Start-up takes 20 minutes for large models, and most of it is repeated work.

<details>
<summary>Show answer</summary>

Task: design a service that removes repeated compile and autotune work across the fleet without serving a wrong kernel.

What they grade: a correct cache key, how results stay valid across hardware and versions, numbers, and safety.

Approach: Two caches with different keys.

Compile cache: key is a hash of the kernel source or IR, compiler version, target architecture, and compile options. The value is the compiled binary. A hit skips compilation. This is content-addressed and safe to share.

Autotune cache: key is the kernel identity plus the problem shape bucket, dtype, and the exact hardware SKU and driver version. The value is the winning config (block sizes, warps, stages) and its measured time. Results depend on hardware, so an entry tuned on an H100 serves only H100 jobs, and MI300 and MTIA jobs tune and store their own.

Flow: a job looks up its kernels in a local disk cache, then a regional read-through cache, then a global blob store. On a miss it compiles locally, tunes on its own device, and writes back. A background tuner pre-tunes the most common shapes from fleet telemetry on idle capacity.

Numbers: assume 5,000 distinct kernels per large model, 200 ms per compile, and 30 configs times 20 ms per autotune. A cold start then costs about 5,000 times 0.8 s, roughly 67 minutes of single-threaded work, parallelized down to the 20 minutes seen. Binaries average about 200 KB, so 5,000 kernels are 1 GB per model and architecture; with 50 models and 4 architectures that is about 200 GB, small for blob storage. A 95 percent hit rate cuts start-up to a few minutes.

Alternatives: shipping prebuilt kernels inside the model package is simpler and fully reproducible but misses new shapes; a central compile farm avoids local compiles but adds network latency on the critical path. The shared cache plus local fallback wins because a miss costs the same as a cold start does today.

Risks: cache poisoning or a corrupted binary (sign entries and verify a checksum; run a correctness self-test on the first use of a new entry); stale entries after a compiler fix (include the compiler version in the key); noisy autotune results from a busy device (repeat measurements and keep the median).

Why this is likely: candidate guides say infrastructure roles get system design rather than product architecture, and Meta's Helion and TLX posts describe autotuned Triton kernels; this prompt is an estimate built on both.

</details>

<a id="q13"></a>

#### Q13. Design an inference runtime scheduler for a mixed GPU and MTIA fleet with latency SLOs

Round: System design. AI policy: Provided (CoderPad AI assistant). Type: Design. Difficulty: Hard. Topic: Inference scheduling.

Ranking and recommendation models run on both GPUs and MTIA accelerators. Each model has a p99 latency target, such as 30 ms, and traffic peaks at three times the daily low.

<details>
<summary>Show answer</summary>

Task: decide where each request runs, how requests are batched, and what happens when a device class is saturated or fails.

What they grade: separating placement from per-request scheduling, batching against the latency budget, numbers, failure handling.

Approach: Two layers.

Placement (minutes to hours): decide which models are loaded on which devices. Each model is profiled on each device type for throughput at several batch sizes and p99 latency. A planner solves a packing problem: meet forecast demand per model at the lowest cost, with headroom. Models that fit MTIA well go there first because it is cheaper per query for those workloads; the rest go to GPUs.

Request scheduling (milliseconds): each host runs a queue per model with dynamic batching. The batcher waits until either the batch is full or the oldest request has used a set share of its latency budget. With a 30 ms p99 and a 12 ms model run at batch 64, waiting up to 8 ms leaves room for network and queueing variance.

Numbers: if a model serves 200,000 queries per second at peak, and one MTIA device handles 4,000 queries per second at batch 64 within budget, it needs 50 devices plus 20 percent headroom, so 60. At the daily low, a third of that.

Overload: when queue delay crosses a threshold, first shrink the max wait, then route overflow to the other device class if the model is loaded there, then shed the lowest-priority traffic. Cap each queue's length, because an unbounded queue makes every request miss the SLO.

Alternatives: one shared queue across device types is simpler but mixes very different latency profiles; separate pools with a router that knows each pool's current latency keep p99 predictable. I would pick separate pools.

Risks: a compiler or runtime update changes per-device performance, so profiles go stale (re-profile on each release and alert when measured latency drifts from the profile); a device class fails (keep the most important models loaded on both classes).

Why this is likely: the listing describes runtime scheduling, resource management and SLO work on GPU and accelerator infrastructure, Meta says MTIA chips run in production at large scale, and an older candidate report for a PyTorch compiler role describes an ML system design round.

</details>

<a id="q14"></a>

#### Q14. An 8B model trains with fully sharded data parallel on 64 GPUs. Will communication hide behind compute, and what do you change if it does not?

Round: System design. AI policy: Provided (CoderPad AI assistant). Type: Design. Difficulty: Hard. Topic: Distributed training performance.

Setup: 8 billion parameters, bf16, 8 sequences of 4,096 tokens per GPU per step, H100 GPUs at about 40 percent model FLOP utilization, 400 Gb/s of network per GPU between nodes.

<details>
<summary>Show answer</summary>

Task: estimate compute time and communication volume per step, decide whether overlap can hide communication, and list the levers.

What they grade: the 6 times parameters times tokens rule, the communication pattern of full sharding, overlap reasoning.

Approach: Training costs about 6 FLOPs per parameter per token (2 forward, 4 backward). Per GPU: 6 times 8e9 times 32,768 tokens is about 1.57e15 FLOPs. At 40 percent of 989 TFLOP/s that is about 4.0 seconds.

With full sharding, each step all-gathers the parameters in forward, all-gathers them again in backward, and reduce-scatters the gradients. Each of these moves about the full model size (16 GB in bf16) times (N minus 1) over N per GPU, so about 47 GB per step. At 50 GB/s that is about 0.94 seconds.

```python
params, gpus, tokens = 8e9, 64, 8 * 4096
compute_s = 6 * params * tokens / (989e12 * 0.40)
comm_s = 3 * params * 2 * (gpus - 1) / gpus / 50e9
assert 3.9 < compute_s < 4.0 and 0.9 < comm_s < 1.0
```

Communication is about a quarter of compute, so it can hide if the framework prefetches the next layer's all-gather while the current layer computes, and overlaps each layer's reduce-scatter with the previous layer's backward. Check a profile: if communication kernels sit on the critical path, the overlap is broken.

If it does not hide (for example, smaller batches per GPU make compute shrink while communication stays fixed): use hybrid sharding (shard within a node over NVLink, replicate across nodes, so only gradient reduction crosses the slower network); increase per-GPU tokens with gradient accumulation; or move to tensor or pipeline parallelism for larger models.

Alternatives: plain data parallel keeps a full copy of weights, gradients and optimizer state on every GPU. With mixed-precision Adam that is about 16 bytes per parameter, so about 128 GB for an 8B model, which does not fit on an 80 GB GPU. Some form of sharding is needed here.

Risks: the 40 percent figure is an assumption; stragglers on one node set the pace for all 64 GPUs.

Why this is likely: the listing names distributed compute infrastructure, and Calibrd (2026) notes that infra roles get system design rather than product architecture; the numbers are worked estimates.

</details>

<a id="q15"></a>

#### Q15. Design the correctness and performance gate for kernels that an AI agent generates and proposes for production

Round: System design. AI policy: Provided (CoderPad AI assistant). Type: Design. Difficulty: Hard. Topic: Evaluation design for generated kernels.

An agent searches over Triton and CUDA kernel variants for hot operators and proposes the fastest one. You own the gate that decides what reaches production.

<details>
<summary>Show answer</summary>

Task: define the checks, their order, the pass thresholds, and how the gate itself is tested.

What they grade: correctness before speed, test inputs that catch real failure modes, fair timing, a release path.

Approach: Three stages, cheapest first, and any failure stops the candidate.

1. Static and safety checks. The kernel compiles for every target architecture, uses no undefined behavior flagged by compute-sanitizer, and keeps to the operator's API (shapes, dtypes, strides, in-place semantics).
2. Correctness. Compare against a float64 or trusted eager reference over many shapes: powers of two and not, size 1 dimensions, non-contiguous strides, very large and very small values, and special values (inf, NaN, negative zero). Tolerance comes from the dtype and reduction length, not a global constant. The test also runs with a guard region around the output to catch out-of-bounds writes.
3. Performance. Warm up, then time with device events over many repetitions on an idle, clock-locked device and keep the median. The candidate must beat the current kernel by a set margin (for example 3 percent) on the shapes that account for most production time, and must stay within 1 percent of the current kernel's time on every other shape.

```python
import numpy as np

def check_candidate(fn, ref, shapes, rtol=1.6e-2, atol=1e-5, seed=0):
    rng = np.random.default_rng(seed)
    for shape in shapes:
        x = rng.standard_normal(shape).astype(np.float32)
        for case in (x, x * 1e4, np.where(rng.random(shape) < 0.1, -np.inf, x)):
            want, got = ref(case), fn(case.copy())
            if got.shape != want.shape or not np.allclose(got, want, rtol=rtol, atol=atol, equal_nan=True):
                return False, f"mismatch at shape {shape}"
    return True, "ok"

def ref_softmax(x):
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

def naive_softmax(x):
    e = np.exp(x)
    return e / e.sum(axis=-1, keepdims=True)

with np.errstate(over="ignore", invalid="ignore"):
    assert check_candidate(naive_softmax, ref_softmax, [(1, 7), (3, 128), (64, 4096)])[0] is False
    assert check_candidate(ref_softmax, ref_softmax, [(1, 7), (3, 128), (64, 4096)])[0] is True
```

Testing the gate: keep a set of known-bad kernels (no max subtraction, missing mask, wrong stride, race) and require that the gate rejects all of them on every change.

Rollout: a passing kernel ships behind a flag to a small share of traffic, with model quality metrics watched, before full rollout.

Risks: an agent that sees the tests can overfit to them (hold out a hidden shape set); timing noise can pass a slower kernel (require the margin on repeated runs).

Why this is likely: Meta's KernelEvolve work describes an agent that searches kernel candidates with a correctness and performance harness across several hardware targets, and the listing asks for using AI tools to redesign engineering workflows.

</details>

<a id="q16"></a>

#### Q16. A compiler release cut model throughput by 7 percent in one region. Find the cause and design the rollout that would have caught it

Round: System design. AI policy: Provided (CoderPad AI assistant). Type: Design. Difficulty: Medium. Topic: Performance regressions and staged rollout.

The release went to all regions at once. Only one region, which runs an older accelerator SKU, shows the drop. Rollback is possible but costs a full redeploy.

<details>
<summary>Show answer</summary>

Task: mitigate first, then find the cause, then change the release process.

What they grade: mitigation before diagnosis, a bisect plan, a rollout design with clear gates.

Approach: Mitigate: if 7 percent throughput loss breaks the region's SLO or capacity plan, roll back that region now, or turn off the new compiler behavior with a feature flag if the change was flagged. Then diagnose without time pressure.

Diagnose: the SKU split points to a hardware-specific decision. Compare profiles from the same model on the old and new compiler on that SKU and find which kernels got slower. Usual suspects: a new autotune default that ignores that SKU's smaller shared memory, a fusion that is now too large to fit its registers (so it spills), or a cache key that does not include the SKU, so the region loaded configs tuned for a newer chip. If the kernel diff does not explain it, bisect the compiler commits between the two releases on one machine of that SKU with a fixed benchmark.

Rollout design: stages of 1 percent, 10 percent, then 50 percent of hosts per hardware SKU, not per region, because SKU is what changes compiler output. Each stage runs for a set time and compares throughput, latency and error rates against hosts on the old release. Gates are automatic: a drop of more than 2 percent with statistical confidence halts the rollout and alerts the owner. Every compiler change that affects code generation goes behind a flag so it can be turned off without a redeploy.

Numbers: if the fleet has 4 SKUs and each stage needs 2 hours to get enough samples, a full rollout takes about a day per SKU in parallel. That costs a day of delay and would have limited this incident to 1 percent of one SKU's hosts.

Alternatives: pre-release benchmarking on every SKU catches most regressions earlier and cheaper, but misses workload mixes seen only in production; use both.

Risks: gates that are too sensitive block every release; set thresholds from the normal day-to-day variance of each metric.

Why this is likely: the listing names SLOs, mean time to mitigation, feature flags and staged rollouts as part of the job; the incident itself is an estimate.

</details>

### Working with AI tools

<a id="q17"></a>

#### Q17. Tell me about a time an AI tool gave you wrong compiler or kernel code. How did you catch it, and what do you check now?

Round: Behavioral. AI policy: Not allowed. Type: Behavioral. Difficulty: Medium. Topic: Using and checking AI output.

<details>
<summary>Show answer</summary>

Task: tell one concrete story with a specific wrong output, how you found it, the fix, and the habit it changed.

What they grade: honest use of AI tools, a verification habit with evidence, judgment about when to write the code yourself.

Approach: Use one real story in a situation, action, result shape, about two minutes. A strong outline:

Situation: you used an assistant to write a fused layernorm kernel for a model with an odd hidden size, such as 5,120 columns, under a deadline.

Action: the assistant's kernel passed your first test. That test used only a 4,096-wide input, so you added widths that are not powers of two and a non-contiguous input. The kernel failed: it loaded padded lanes as 0.0, which is fine for the mean, but it did not zero those lanes after subtracting the mean, so each padded lane added mean squared to the variance for rows that did not fill the block. You found it by comparing to a float64 reference per row and seeing errors only in the last block. You masked the centered values with tl.where(mask, x - mean, 0.0), as the Triton layer-norm tutorial does, kept the new tests in the suite, and added a check to your review list.

Result: give a number, such as the kernel shipping with a 1.4 times speedup and no accuracy change on the model's evaluation set, and the regression test catching a later masking bug from someone else.

What you check now: say it as a short list. For kernels: masks and padded lanes, strides, accumulator dtype, and a sanitizer run. For compiler passes: legality conditions, such as users and aliasing. For everything: a test written before reading the AI's code, so the code cannot shape the test.

Also say when you write the code yourself: when no test you can write would catch a wrong answer, or when reading the output takes longer than writing it.

Pitfalls: a story where the AI turned out to be right; claiming you check everything without naming a check; blaming the tool instead of the missing test.

Follow-ups: how you would teach a new teammate to review AI-written kernels, and what you think AI tools are bad at in compiler work today.

Why this is likely: a 2026 quarterly summary of Meta candidate reports describes an AI-oriented behavioral question in almost every loop, and the listing names experience integrating AI tools into engineering work as a preferred qualification.

</details>

## Prep checklist

- [ ] Ask the recruiter whether both onsite coding rounds are AI-enabled and whether a compiler depth round is in the loop.
- [ ] Do two timed Meta-tagged medium problems per day for the phone screen, talking out loud with no code execution.
- [ ] Practice one 60-minute multi-file project with an assistant: fix a bug, extend, optimize, and say what you checked in each diff.
- [ ] Write a Triton softmax and layernorm from memory, then test them on widths that are not powers of two and on non-contiguous inputs.
- [ ] Rehearse the CUDA barrier rules and a warp-shuffle reduction, and run compute-sanitizer on a planted race.
- [ ] Prepare a 5-minute walkthrough of a lowering pipeline you know, with one real bug at a stage boundary.
- [ ] Practice roofline and training-step math without a calculator: ridge point, GEMM intensity, 6 times parameters times tokens.
- [ ] Sketch two ML infrastructure designs in Mermaid: a compile and autotune cache, and an inference scheduler with SLOs.
- [ ] Read a real `TORCH_LOGS` output for graph breaks and recompiles on a model of your own and fix one of each.
- [ ] Prepare one AI-tool story with a specific wrong output and the check that caught it, plus stories for conflict, ambiguity and driving results.

## Sources

- Meta careers, hiring process and AI-enabled interview FAQ: https://www.metacareers.com/hiring-process
- Meta engineering blog, TLX hardware-native GPU compiler: https://engineering.fb.com/2026/11/10/open-source/tlx-a-hardware-native-gpu-compiler-for-production-ml/
- Meta engineering blog, KernelEvolve: https://engineering.fb.com/2026/04/02/developer-tools/kernelevolve-how-metas-ranking-engineer-agent-optimizes-ai-infrastructure/
- Meta careers blog, MTIA in production: https://www.metacareers.com/blog/from-silicon-to-scale-bringing-mtia-to-life/
- 1point3acres, Meta interview trend summary Q4 (aggregated candidate reports): https://www.1point3acres.com/interview/guides/meta-interview-trend-2026q4
- 1point3acres, Meta interview trend summary Q2 (aggregated candidate reports): https://www.1point3acres.com/interview/guides/meta-interview-trend-2026q2
- FastPrep, Meta AI-native coding onsite reports: https://www.fastprep.io/experience/2026-meta-ai-native-coding-interview-experienced-swe-and-mle-onsite-3-experience-1av6vvamu0
- Hello Interview, Meta AI-enabled coding guide: https://www.hellointerview.com/blog/meta-ai-enabled-coding
- Blind, AI native SDE at Meta, E5 vs E6 loop: https://www.teamblind.com/post/ai-native-sde-meta-e5-vs-e6-interview-ur1shuco
- Blind, Meta compiler engineer interview loop (MTIA): https://www.teamblind.com/post/meta-compiler-engineer-interview-loop-what-to-expect-ek6ucy27
- Blind, AI coding during a Meta compiler interview: https://www.teamblind.com/post/ai-coding-during-meta-compiler-interview-hs64zy8j
- Blind, Systems ML interview at Meta: https://www.teamblind.com/post/systems-ml-interview-at-meta-what-to-expect-45rjxoup
- Calibrd, Meta interview guide: https://www.calibrd.com/interview-prep/meta-interview
- DSA Handbook, Meta AI round format: https://dsa.handbook.academy/curriculum/interview-framework/meta-ai-round-format
- Medium, Meta senior engineer interview, E5 and E6 loop: https://medium.com/engineering-playbook/meta-senior-engineer-interview-2026-the-e5-e6-loop-and-the-new-ai-assisted-coding-round-81b1b1c581a2
- Triton tutorial, fused softmax: https://triton-lang.org/main/getting-started/tutorials/02-fused-softmax.html
- Triton tutorial, layer normalization: https://triton-lang.org/main/getting-started/tutorials/05-layer-norm.html
- PyTorch docs, torch.compile troubleshooting: https://docs.pytorch.org/docs/stable/torch.compiler_troubleshooting.html
- NVIDIA CUDA C++ Programming Guide: https://docs.nvidia.com/cuda/cuda-c-programming-guide/
- NVIDIA H100 product page and datasheet: https://www.nvidia.com/en-us/data-center/h100/
- Crowd-reported Meta LeetCode lists (practice links only): https://github.com/liquidslr/leetcode-company-wise-problems
