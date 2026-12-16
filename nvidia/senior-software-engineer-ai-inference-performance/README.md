# NVIDIA: Senior Software Engineer, AI Inference Performance

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

NVIDIA publishes only the outline of its process, and each hiring team writes its own rounds. No public report covers this exact team, so the rounds below come from candidate reports for nearby NVIDIA roles (a Deep Learning Software Engineer, Inference screen, a Senior Deep Learning Architect loop focused on GPU performance, a GPU and ML infrastructure onsite, and Deep Learning Engineer reviews) plus what the job description asks for. Treat it as a likely shape and ask the recruiter which rounds your team runs.

1. Recruiter screen. About 30 minutes by phone or video: background, level and team fit. AI: not relevant.
2. Hiring manager technical screen. 45 to 60 minutes by video. One inference candidate reported a deep dive into the CUDA kernels they wrote and their exact contribution, follow-ups on model serving and engines such as vLLM, then one data structures question (serialize and deserialize a binary tree). AI: not allowed.
3. Coding round. 45 to 60 minutes in HackerRank or a shared editor, C++ or Python. Reports mix LeetCode-style problems with performance-flavored coding: a memory allocator, cache-aware algorithms, KV cache structures, INT8 quantization. AI: not allowed.
4. GPU performance and kernel deep dive. 45 to 60 minutes with senior engineers. Typical kernel optimizations, compute-bound versus memory-bound reasoning, CUDA matmul, speedup limits. For this role expect the speed-of-light, roofline and Nsight work the job description names. AI: not allowed.
5. Inference serving system design. 45 to 60 minutes. A design problem from inference serving: batching and scheduling, KV cache capacity, quantization, speculative decoding and parallelism against latency targets. AI: not allowed.
6. Behavioral and hiring manager round, plus an optional 15-minute Insider Chat that does not affect the decision. Stories about ambiguous technical work, with technical credibility weighted as much as delivery. AI: not allowed.

AI tools: NVIDIA's How We Hire page says that using unapproved outside tools such as ChatGPT during an interview "will result in the disqualification of candidacy", and you complete an in-person onsite at an NVIDIA office before any offer. A recent Blind reply about an NVIDIA AI infrastructure loop said its "llm problem solving" round was also without AI assistance. No source shows an AI-assisted round at NVIDIA, so every question below is no AI, as at NVIDIA. The job description does value AI-agent-supported performance workflows on the job, so Q17 asks how you use and check them.

Classic algorithm questions are limited to two (Q8 and Q9): one matches the reported hiring manager screen, and LeetCode-style rounds still show up in Deep Learning Engineer reports. The rest are performance work on given numbers, traces and code.

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | Estimate the speed-of-light decode step for a 70B FP8 model on 8 GPUs and explain the gap | Concept plus code | GPU performance deep dive | Not allowed | Hard |
| [Q2](#q2) | Place three profiled kernels on a roofline and pick the next optimization for each | Concept plus code | GPU performance deep dive | Not allowed | Medium |
| [Q3](#q3) | This Nsight Systems excerpt shows a decode step at 2.6x its limit. Find where the time goes | Trace debug | GPU performance deep dive | Not allowed | Hard |
| [Q4](#q4) | A decode attention kernel reaches 31% of DRAM bandwidth at batch 1. Make it faster | Optimize | GPU performance deep dive | Not allowed | Hard |
| [Q5](#q5) | Find the bugs in this CUDA row softmax kernel | Debug | Onsite coding | Not allowed | Medium |
| [Q6](#q6) | A coding assistant wrote this INT8 per-channel weight quantizer. Review it before it merges | Review | Onsite coding | Not allowed | Medium |
| [Q7](#q7) | Build a paged KV cache block manager with prefix sharing and copy-on-write | Build | Onsite coding | Not allowed | Hard |
| [Q8](#q8) | Serialize and deserialize a binary tree with clean code and optimal complexity | Classic algorithm | Hiring manager screen | Not allowed | Medium |
| [Q9](#q9) | Build an O(1) LRU prefix cache where blocks in use can never be evicted | Classic algorithm | Onsite coding | Not allowed | Medium |
| [Q10](#q10) | Pick a chunked-prefill size that meets both a TTFT and an inter-token latency target | Concept plus code | Serving system design | Not allowed | Medium |
| [Q11](#q11) | Decide when speculative decoding pays off and how many draft tokens to propose | Concept plus code | GPU performance deep dive | Not allowed | Hard |
| [Q12](#q12) | Design the accuracy and performance gate for shipping FP8 weights and an FP8 KV cache | Design | Serving system design | Not allowed | Hard |
| [Q13](#q13) | Choose the parallelism for a 671B MoE model on one 8-GPU node versus two nodes | Design | Serving system design | Not allowed | Hard |
| [Q14](#q14) | Design repeatable benchmarks, canonical run records and a performance regression gate | Design | Serving system design | Not allowed | Medium |
| [Q15](#q15) | Should 128K-context serving split prefill and decode onto separate GPUs? Show the math | Design | Serving system design | Not allowed | Hard |
| [Q16](#q16) | P99 inter-token latency spikes in production. Read the scheduler log and find the cause | Debug | GPU performance deep dive | Not allowed | Medium |
| [Q17](#q17) | Tell me about an AI-agent-supported performance workflow and how you validated its changes | Behavioral | Hiring manager or behavioral | Not allowed | Medium |

### Speed of light and roofline (no AI, as at NVIDIA)

<a id="q1"></a>

#### Q1. (GPU performance deep dive, no AI) Estimate the speed-of-light decode step for Llama 3.1 70B with FP8 weights and an FP8 KV cache on 8 H100 SXM GPUs with tensor parallelism 8, at batch 1 and at batch 64 with 4,096 tokens of context each. A teammate measured 9 ms per step at batch 64. How much headroom is left, and where would you look first?

Round: GPU performance deep dive. AI policy: Not allowed. Type: Concept plus code. Difficulty: Hard. Topic: Speed-of-light analysis, decode.

<details>
<summary>Show answer</summary>

Task: build the lower bound for one decode step from datasheet numbers, then compare the measurement against it.

What they grade: the right bytes and FLOPs, knowing which one binds, communication in the budget, and the measurement stated as a percentage of the limit.

Approach: a decode step reads every weight once and the KV cache of every running sequence once. Use the model shape: 80 layers, 8 KV heads of dimension 128 (grouped-query attention), so the KV cache costs 2 x 80 x 8 x 128 x 1 byte = 160 KiB per token in FP8. Weights are about 70.6 GB in FP8, or 8.8 GB per GPU at TP8. At 3.35 TB/s of HBM bandwidth per GPU, the weights alone take about 2.63 ms. At batch 1 the KV cache adds 84 MB per GPU, so the memory bound is about 2.66 ms. At batch 64 the KV cache is 5.4 GB per GPU and the memory bound becomes about 4.24 ms. Compute at batch 64 is 2 x 70.6e9 x 64 FLOPs plus attention, about 0.6 ms at the FP8 dense peak, so the step is memory bound at both batch sizes.

Then add communication: TP8 needs two all-reduces per layer, 160 per step. Each is small (1 MB at batch 64), so latency, not bandwidth, dominates: at about 8 microseconds each that is about 1.3 ms per step. The floor with communication included is about 4.2 ms plus 1.3 ms, near 5.5 ms. The measured 9 ms is about 47% of the memory limit and about 61% of the floor that includes communication.

Code:

```python
def decode_floor(batch, ctx, tp=8, params=70.6e9, layers=80, kv_heads=8, head_dim=128,
                 bytes_w=1, bytes_kv=1, hbm=3.35e12, peak=1979e12, ar_latency=8e-6):
    kv_per_token = 2 * layers * kv_heads * head_dim * bytes_kv
    mem_bytes = params * bytes_w / tp + batch * ctx * kv_per_token / tp
    t_mem = mem_bytes / hbm
    t_compute = 2 * params * batch / tp / peak
    t_comm = 2 * layers * ar_latency
    return kv_per_token, t_mem, t_compute, t_comm

kv, t_mem1, t_c1, _ = decode_floor(1, 4096)
assert kv == 163840                               # 160 KiB per token
assert abs(t_mem1 * 1e3 - 2.66) < 0.01            # batch 1, memory bound
kv, t_mem, t_c, t_comm = decode_floor(64, 4096)
assert abs(t_mem * 1e3 - 4.24) < 0.01 and t_c < t_mem
measured = 9e-3
assert round(t_mem / measured, 2) == 0.47
assert round((t_mem + t_comm) / measured, 2) == 0.61
```

Verify: the asserts reproduce each number; with latency alone the floor is 5.5 ms (61%).

Pitfalls:
- Counting BF16 bytes for an FP8 KV cache, or forgetting the KV cache entirely at batch 64.
- Calling the step compute bound because the model is large.
- Leaving the all-reduces out, which hides the biggest fixable gap at small batch.

Follow-ups: what changes with TP4 on two replicas? How does the answer change at 32K context?

Why this is likely: the job description asks for speed-of-light and roofline models that quantify headroom, and a candidate report for an NVIDIA inference role opened with a deep dive on measured performance work. Medium confidence for the topic, low for the exact numbers.

</details>

<a id="q2"></a>

#### Q2. (GPU performance deep dive, no AI) Here are three BF16 kernels profiled on an H100 SXM: a prefill GEMM of 4096 x 8192 by 8192 x 28672 taking 2.6 ms, the same weight as a decode GEMM at batch 8 taking 0.21 ms, and a decode attention kernel reading 1.2 GB of KV cache in 0.71 ms. Place each on a roofline and choose the next optimization.

Round: GPU performance deep dive. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Roofline model.

<details>
<summary>Show answer</summary>

Task: compute arithmetic intensity, find the bound for each kernel, report percent of that bound, and pick an action.

What they grade: correct FLOP and byte counts, the ridge point, and an action that matches the bound.

Approach: the ridge point is peak FLOPs over bandwidth: 989 TFLOPS dense BF16 over 3.35 TB/s is about 295 FLOPs per byte. The prefill GEMM does 2 x 4096 x 8192 x 28672 = 1.92e12 FLOPs and moves at least 772 MB, an intensity near 2,500, so it is compute bound with a floor of 1.95 ms. At 2.6 ms it reaches 75% of peak, which is decent; next steps are FP8 Tensor Cores (twice the peak), a better tile shape or a CUTLASS or cuBLASLt heuristic sweep, and checking for wave quantization on 132 SMs.

The decode GEMM has the same 470 MB of weights but only 8 rows, so its intensity is about 8. It is memory bound with a floor of 0.14 ms; 0.21 ms is 67% of bandwidth. The fix is fewer bytes (FP8 or 4-bit weights), fusing it with neighbors so the weight is read once per step, or a larger batch.

Decode attention is memory bound too: 1.2 GB at 3.35 TB/s is 0.36 ms, and 0.71 ms is about 50%. That low number usually means too few thread blocks in flight, which is Q4.

Code:

```python
PEAK, BW = 989e12, 3.35e12
RIDGE = PEAK / BW

def place(flops, bytes_moved, measured_s):
    ai = flops / bytes_moved
    bound = "compute" if ai > RIDGE else "memory"
    floor = max(flops / PEAK, bytes_moved / BW)
    return round(ai, 1), bound, round(floor / measured_s, 2)

gemm = place(2 * 4096 * 8192 * 28672, (4096 * 8192 + 8192 * 28672 + 4096 * 28672) * 2, 2.6e-3)
gemv = place(2 * 8 * 8192 * 28672, (8 * 8192 + 8192 * 28672 + 8 * 28672) * 2, 0.21e-3)
attn = place(1.2e9 * 1.0, 1.2e9, 0.71e-3)   # about 1 FLOP per byte without GQA reuse
assert round(RIDGE) == 295
assert gemm[1] == "compute" and gemm[2] == 0.75
assert gemv[1] == "memory" and round(gemv[0]) == 8 and gemv[2] == 0.67
assert attn[1] == "memory" and attn[2] == 0.5
```

Verify: the counts come from the shapes; Nsight Compute's roofline section should place each kernel near the same point. If the achieved intensity there differs a lot, caches or redundant loads are changing the real byte count.

Pitfalls:
- Using the sparse Tensor Core peak, which doubles the ridge point.
- Counting the output only once for a split-K GEMM that writes partial sums.
- Optimizing compute on a kernel that is memory bound.

Follow-ups: where does the decode GEMM cross the ridge as batch grows (about batch 300 in BF16)? How do L2 hits change the picture for small weights?

Why this is likely: the job description names roofline models, arithmetic intensity and Nsight Compute, and a Glassdoor report for a GPU performance architect role describes rounds that were all GPU performance questions. Medium confidence.

</details>

### Profiling and trace debugging (no AI, as at NVIDIA)

<a id="q3"></a>

#### Q3. (GPU performance deep dive, no AI) A batch-32 decode step takes 24 ms against a 9 ms floor. Here is a cut-down Nsight Systems export for one step. Find where the time goes and what you would change first.

Round: GPU performance deep dive. AI policy: Not allowed. Type: Trace debug. Difficulty: Hard. Topic: Nsight Systems, CPU overhead, CUDA Graphs.

```text
start_us  end_us  stream  name
0         2100    cpu     python: scheduler.schedule()
2100      2160    cpu     cudaMemcpyAsync H2D input_ids
2160      2400    cpu     cudaLaunchKernel x 6 (embedding, rmsnorm, ...)
2200      2650    gpu7    embedding + rmsnorm
2650      2676    gpu7    idle
2676      2736    gpu7    qkv_gemm L0
2736      2776    gpu7    attention_decode L0
2776      2796    gpu7    idle
2796      2861    gpu7    o_proj + allreduce L0
...       ...     ...     (layers 1 to 79 repeat this pattern until 21000)
21000     21300   gpu7    lm_head + sampling
21300     23400   cpu     cudaStreamSynchronize; tensor.item() for stop check
23400     24000   cpu     python: detokenize + update requests
```

<details>
<summary>Show answer</summary>

Task: split the step into GPU busy time, GPU idle time and host-only time, then rank fixes by recovered milliseconds.

What they grade: reading the timeline as host versus device, spotting launch-bound gaps and a blocking sync, and proposing fixes with the milliseconds each one recovers.

Approach: read it in three parts. Before the first kernel the GPU waits 2.2 ms while Python schedules the batch. After `lm_head` it waits another 2.7 ms while the host blocks on `cudaStreamSynchronize` for a `.item()` stop check and then detokenizes. Inside layer 0 the GPU is busy 165 microseconds and idle 46 of its 211, because each group of small kernels is launched from Python just in time; if all 80 layers look like layer 0, about a fifth of the layer time is launch gaps. So the step is host bound first and launch bound second; kernel tuning comes after both are fixed.

Fixes in order: capture the per-step kernel sequence in a CUDA Graph per batch-size bucket, which removes most launch gaps; move the stop check to the GPU and read it back asynchronously one step later, which removes the blocking sync; overlap the scheduler and detokenizer for step n+1 with GPU work for step n. Alternatives: fusing more kernels by hand (fewer launches, but slow to build per model) or writing the loop in C++ (removes Python cost but not the sync). CUDA Graphs plus async scheduling win because they are model-agnostic and cut the most time. Together they can recover up to about 4.9 ms of host stalls and about 4 ms of launch gaps, taking the step from 24 ms toward 15 ms; the rest of the gap to the 9 ms floor is kernel efficiency, which Nsight Compute shows next.

Code:

```python
TRACE = """0 2100 cpu schedule
2200 2650 gpu embed_norm
2650 2676 gpu idle
2676 2736 gpu qkv_gemm
2736 2776 gpu attention
2776 2796 gpu idle
2796 2861 gpu o_proj_allreduce
21000 21300 gpu lm_head
21300 23400 cpu sync_item
23400 24000 cpu detok"""

rows = [(int(s), int(e), w, n) for s, e, w, n in (l.split() for l in TRACE.splitlines())]
gpu = [r for r in rows if r[2] == "gpu"]
head_idle = gpu[0][0] - 0                               # waiting for the scheduler
tail_idle = 24000 - gpu[-1][1]                          # sync, item(), detokenize
layer0 = [r for r in gpu if 2650 <= r[0] < 2861]
layer0_idle = sum(e - s for s, e, w, n in layer0 if n == "idle")
layer0_span = 2861 - 2650
assert head_idle == 2200 and tail_idle == 2700
assert layer0_idle == 46 and round(layer0_idle / layer0_span, 2) == 0.22
# removing host stalls alone: 24.0 - 4.9 = 19.1 ms, still above the 9 ms floor
remaining = 24000 - head_idle - tail_idle
assert remaining == 19100
# if every layer has the same gap share, graphs recover about 0.22 * 18.35 ms more
assert round(0.22 * (21000 - 2650) / 1000, 1) == 4.0
```

Verify: after each change, export again and check launch count per step and the step time distribution.

Pitfalls:
- Profiling the first steps, which include warm-up and graph capture.
- Fixing kernel speed when the GPU is idle a fifth of the time.
- CUDA Graphs with dynamic shapes: you need padded batch buckets.

Follow-ups: how many graph buckets, and what padding waste is acceptable?

Why this is likely: the job description asks to eliminate bottlenecks in host code, kernels and scheduling with Nsight Systems and names CUDA Graphs; NVIDIA candidate reports describe GPU performance rounds. Medium confidence.

</details>

<a id="q4"></a>

#### Q4. (GPU performance deep dive, no AI) A decode attention kernel launches one thread block per (sequence, KV head). At batch 1 with 8 KV heads and 32K tokens of context on a 132-SM GPU, Nsight Compute shows 31% of DRAM throughput and most SMs idle. Make it faster and say how you would split the work.

Round: GPU performance deep dive. AI policy: Not allowed. Type: Optimize. Difficulty: Hard. Topic: Split-KV decode attention, occupancy.

<details>
<summary>Show answer</summary>

Task: explain why bandwidth is low and choose a split of the sequence dimension that fills the GPU without wasting the gain on the merge.

What they grade: tying low throughput to grid size, the split-KV (FlashDecoding-style) idea, the merge math with running max and sum, and a number for the split.

Approach: with 8 blocks on 132 SMs, at most 8 SMs pull from memory, and one SM cannot saturate HBM. The fix is to split the 32K context into chunks, run one block per (head, chunk), have each block write a partial output plus its max and sum of exponentials, and merge the partials in a second small kernel or in the last block. Choose the number of splits so the grid covers the SMs a few times: 8 heads x 64 splits = 512 blocks, about 3.9 waves, with 512 tokens per chunk. The merge reads 64 partials per head, which is tiny next to 32K tokens of KV.

Alternatives: putting more query heads per block (helps with grouped-query attention, but does not create more blocks at batch 1), or a persistent kernel with a work queue (best for mixed lengths, but harder). Split-KV wins here because it scales with context and its merge is cheap.

Code:

```python
import math

def plan_splits(kv_heads, ctx, sms=132, min_chunk=256, target_waves=3):
    splits = 1
    while kv_heads * splits < sms * target_waves and ctx // (splits * 2) >= min_chunk:
        splits *= 2
    return splits, kv_heads * splits, ctx // splits

def merge(partials):
    # each partial: (max, sum_exp, weighted_value) for one chunk, scalar value for the test
    m = max(p[0] for p in partials)
    s = sum(p[1] * math.exp(p[0] - m) for p in partials)
    v = sum(p[2] * math.exp(p[0] - m) for p in partials)
    return v / s

splits, blocks, chunk = plan_splits(8, 32768)
assert (splits, blocks, chunk) == (64, 512, 512)

scores = [0.3, 2.0, -1.0, 4.0, 0.5, 1.5]
values = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
full = sum(math.exp(x) * v for x, v in zip(scores, values)) / sum(math.exp(x) for x in scores)
parts = []
for i in range(0, 6, 2):
    xs, vs = scores[i:i + 2], values[i:i + 2]
    m = max(xs)
    parts.append((m, sum(math.exp(x - m) for x in xs), sum(math.exp(x - m) * v for x, v in zip(xs, vs))))
assert abs(merge(parts) - full) < 1e-12
```

Verify: the merge test proves the chunked softmax equals the full one. On the GPU, check DRAM throughput rising toward 80% or more, the step time falling, and no change in output beyond rounding.

Pitfalls:
- Splitting at large batch, where the grid is already full and the merge is pure overhead.
- Forgetting the running max, which overflows in FP16.
- Fixed split counts instead of choosing by batch, heads and length.

Follow-ups: how would you pick splits at runtime for mixed lengths? What changes for a paged KV cache with 16-token blocks?

Why this is likely: the job description lists attention kernels, occupancy and memory hierarchy, and NVIDIA candidate reports ask for typical kernel optimizations. Medium confidence.

</details>

### Kernels and inference code (no AI, as at NVIDIA)

<a id="q5"></a>

#### Q5. (Onsite coding, no AI) This CUDA kernel computes a row-wise softmax over FP16 logits. It passes a small test but gives NaNs and wrong values on real vocabularies. Find the bugs and fix them.

Round: Onsite coding. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: CUDA reductions, numerical stability.

```cuda
__global__ void softmax_rows(const half* x, half* y, int rows, int cols) {
  extern __shared__ float buf[];
  int row = blockIdx.x;
  int tid = threadIdx.x;
  const half* xr = x + row * cols;
  float sum = 0.f;
  for (int c = tid; c <= cols; c += blockDim.x)
    sum += __expf(__half2float(xr[c]));
  buf[tid] = sum;
  for (int s = blockDim.x / 2; s > 0; s >>= 1) {
    if (tid < s) buf[tid] += buf[tid + s];
  }
  float total = buf[0];
  for (int c = tid; c < cols; c += blockDim.x)
    y[row * cols + c] = __float2half(__expf(__half2float(xr[c])) / total);
}
```

<details>
<summary>Show answer</summary>

Task: list each defect, say which symptom it causes, and give the corrected kernel.

What they grade: finding the race, the out-of-bounds read, the missing max subtraction and the index overflow, plus a test plan that would have caught each one.

Approach: there are four bugs. First, `c <= cols` reads one element past the row. Second, there is no max subtraction: float `expf` overflows above about 88.7, and FP16 logits can be far larger, so the sum becomes infinity and the output NaN. Third, the tree reduction has no `__syncthreads()` after writing `buf[tid]` or between levels, so threads read partial sums from other warps. Fourth, `row * cols` is an `int`: with 32K columns and more than 65,536 rows it overflows. The fix makes two passes (max, then sum of `exp(x - max)`), synchronizes between reduction levels, broadcasts the results through shared memory, and uses 64-bit offsets. Alternatives: warp shuffles for the reduction (faster, fewer barriers) or one online pass that keeps a running max and rescales the sum, which reads the row once instead of twice.

Code:

```cuda
__global__ void softmax_rows(const half* x, half* y, int rows, int cols) {
  extern __shared__ float buf[];          // blockDim.x floats, blockDim.x a power of two
  size_t base = (size_t)blockIdx.x * cols;
  int tid = threadIdx.x;
  float m = -INFINITY;
  for (int c = tid; c < cols; c += blockDim.x) m = fmaxf(m, __half2float(x[base + c]));
  buf[tid] = m; __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (tid < s) buf[tid] = fmaxf(buf[tid], buf[tid + s]); __syncthreads(); }
  m = buf[0]; __syncthreads();
  float sum = 0.f;
  for (int c = tid; c < cols; c += blockDim.x) sum += __expf(__half2float(x[base + c]) - m);
  buf[tid] = sum; __syncthreads();
  for (int s = blockDim.x / 2; s > 0; s >>= 1) { if (tid < s) buf[tid] += buf[tid + s]; __syncthreads(); }
  float inv = 1.f / buf[0];
  for (int c = tid; c < cols; c += blockDim.x)
    y[base + c] = __float2half(__expf(__half2float(x[base + c]) - m) * inv);
}
```

```python
import math

def block_softmax(row, block=256):
    # simulate the fixed kernel: strided per-thread loops, then tree reductions
    part_max = [max(row[t::block], default=-math.inf) for t in range(block)]
    s = block // 2
    while s:
        part_max = [max(part_max[i], part_max[i + s]) if i < s else part_max[i] for i in range(len(part_max))]
        s //= 2
    m = part_max[0]
    part = [sum(math.exp(v - m) for v in row[t::block]) for t in range(block)]
    total = sum(part)
    return [math.exp(v - m) / total for v in row]

FLOAT32_MAX = 3.4028235e38
row = [float(i % 97) for i in range(1000)] + [120.0]       # 1001 columns, not a multiple of 256
assert math.exp(120.0) > FLOAT32_MAX                         # the unfixed kernel overflows here
out = block_softmax(row)
assert abs(sum(out) - 1.0) < 1e-9 and max(out) == out[-1]
assert 65537 * 32768 > 2**31 - 1                              # the int offset overflow
```

Verify: test widths that are not multiples of the block size (1, 255, 257, 32,001), rows with values above 100, a row of all negative infinity except one value, and a grid with more than 65,536 rows; run compute-sanitizer racecheck and memcheck.

Pitfalls:
- Adding `__syncthreads()` inside a branch that only some threads take, which deadlocks.
- Assuming blockDim is a power of two without asserting it.

Follow-ups: rewrite the reductions with `__shfl_xor_sync`, and fuse softmax with top-k sampling.

Why this is likely: the job description asks for CUDA and kernel work, and candidate reports for NVIDIA GPU roles describe debugging and kernel optimization questions. Medium confidence.

</details>

<a id="q6"></a>

#### Q6. (Onsite coding, no AI) A teammate's coding assistant generated this INT8 per-channel weight quantizer for a Linear layer of shape [out_features, in_features]. Review it like a pull request: find the defects, decide whether to merge, and write the tests that would catch them.

Round: Onsite coding. AI policy: Not allowed. Type: Review. Difficulty: Medium. Topic: Quantization, code review of AI output.

```python
import torch

def quantize_per_channel(w: torch.Tensor):
    # w: [out_features, in_features]; one scale per output channel
    scale = w.abs().amax(dim=0) / 127.0
    q = torch.clamp(torch.round(w / scale), -128, 128).to(torch.int8)
    return q, scale

def int8_linear(x, q, scale):
    return x @ (q.float() * scale).T

def load_scales(path):
    return torch.load(path, weights_only=False)

def quantize_model(model):
    for name, mod in model.named_modules():
        if isinstance(mod, torch.nn.Linear):
            q, s = quantize_per_channel(mod.weight.data)
            mod.register_buffer("q_weight", q)
            mod.register_buffer("w_scale", s)
    torch.quantization.fuse_int8_linear_(model)
```

<details>
<summary>Show answer</summary>

Task: find every defect, rank them, and give a merge decision plus tests.

What they grade: catching the planted defects, checking that every API call actually exists, and tests that pin the contract.

Approach: five defects, most severe first. One: the scale uses `amax(dim=0)`, which gives one scale per input column, not per output channel, while the comment promises per output channel; the broadcast still runs, so nothing crashes and accuracy quietly drops. It should be `amax(dim=1, keepdim=True)`. Two: the clamp upper bound is 128, which int8 cannot hold. With scale = amax/127 the value never reaches 128, so the bug is latent, but as soon as scales come from calibration or clipping, 128.0 cast to int8 is out of range (on common CPU builds it wraps to -128 and flips the sign of the largest weight). Clamp to 127 (symmetric range -127 to 127). Three: an all-zero channel gives a scale of 0 and `0 / 0` is NaN; floor the scale with a small epsilon. Four: `torch.quantization.fuse_int8_linear_` does not exist in PyTorch; it is an invented API that fails at runtime only when this path runs. Five: `torch.load(..., weights_only=False)` unpickles arbitrary objects, which runs code from an untrusted file; load tensors with `weights_only=True` or safetensors. Decision: request changes, it does not merge.

Alternatives: use a maintained quantization library (TensorRT Model Optimizer or torchao) instead of hand-rolled code, or keep this small function but cover it with the tests below. A library wins for production; a hand-written reference is still useful as a test oracle.

Code:

```python
def quantize_rows(w, eps=1e-8):
    # pure-Python reference for the fixed quantizer: one scale per output row
    q, scales = [], []
    for row in w:
        s = max(max(abs(v) for v in row) / 127.0, eps)
        scales.append(s)
        q.append([max(-127, min(127, round(v / s))) for v in row])
    return q, scales

def dequant(q, scales):
    return [[v * s for v in row] for row, s in zip(q, scales)]

w = [[0.5, -1.0, 0.25], [0.0, 0.0, 0.0], [100.0, -50.0, 1.0]]
q, s = quantize_rows(w)
assert len(s) == 3                                  # per output channel
assert all(-127 <= v <= 127 for row in q for v in row)
assert q[1] == [0, 0, 0]                            # zero row, no NaN
assert q[2][0] == 127 and q[0][1] == -127           # extremes map to the edges
err = max(abs(a - b) for r1, r2 in zip(w, dequant(q, s)) for a, b in zip(r1, r2))
assert err <= max(s) / 2 + 1e-12                    # half a step at most
```

Verify: the tests above, plus an output check against the BF16 layer on random inputs (relative error under about 1%), a test that the largest weight keeps its sign, and a test that a pickled file with a custom class is refused.

Pitfalls:
- Approving because the unit test on a square matrix passed; dim 0 and dim 1 look the same on square inputs.
- Fixing the clamp but leaving -128, which makes the range asymmetric.

Follow-ups: when would you use per-group scales (group size 128)? How do you calibrate activation scales for FP8?

Why this is likely: an NVIDIA question bank lists an FP32-to-INT8 quantization coding problem with scale and zero-point follow-ups, and the job description asks for quantization and validated AI-generated changes. Medium-low confidence.

</details>

<a id="q7"></a>

#### Q7. (Onsite coding, no AI) Build the block manager for a paged KV cache. Blocks hold 16 tokens. Support allocate, append_token, lookup(seq, pos) to a (block, offset), fork (a new sequence shares the parent's prefix), free, and copy-on-write when a shared last block is appended to.

Round: Onsite coding. AI policy: Not allowed. Type: Build. Difficulty: Hard. Topic: Paged KV cache, reference counting.

<details>
<summary>Show answer</summary>

Task: a small, correct, testable manager over a fixed pool of physical blocks.

What they grade: the block table design, reference counts for sharing, copy-on-write only when needed, clean errors when the pool runs out, O(1) append and lookup, and fork and free in O(blocks in the sequence).

Approach: keep a free list of physical block ids, a block table per sequence (a list of physical ids), a length per sequence and a reference count per block. Appending a token goes to offset `len % 16` of the last block; when the offset is 0, take a new block. Fork copies the parent's block table and increments every reference count, which costs nothing on the GPU. Before writing into a last block whose count is above 1, allocate a new block, record a copy from old to new for the GPU to run, and decrement the old count. Free decrements counts and returns blocks that reach 0. Lookup is a table read: `table[pos // 16]` and `pos % 16`.

Alternatives: contiguous per-sequence buffers (simple, but wastes memory sized for the maximum length) or a radix tree of prefixes (what prefix caching needs across requests, built on top of these same blocks). Paged blocks win for serving because waste is under one block per sequence.

Code:

```python
class BlockManager:
    def __init__(self, num_blocks, block_size=16):
        self.bs, self.free = block_size, list(range(num_blocks - 1, -1, -1))
        self.ref = [0] * num_blocks
        self.table, self.length, self.copies = {}, {}, []

    def _take(self):
        if not self.free:
            raise MemoryError("KV cache full")
        b = self.free.pop()
        self.ref[b] = 1
        return b

    def allocate(self, seq):
        self.table[seq], self.length[seq] = [], 0

    def append_token(self, seq):
        t, n = self.table[seq], self.length[seq]
        if n % self.bs == 0:
            t.append(self._take())
        elif self.ref[t[-1]] > 1:                  # copy-on-write
            new = self._take()
            self.copies.append((t[-1], new))
            self.ref[t[-1]] -= 1
            t[-1] = new
        self.length[seq] = n + 1

    def lookup(self, seq, pos):
        if not 0 <= pos < self.length[seq]:
            raise IndexError(pos)
        return self.table[seq][pos // self.bs], pos % self.bs

    def fork(self, parent, child):
        self.table[child], self.length[child] = list(self.table[parent]), self.length[parent]
        for b in self.table[child]:
            self.ref[b] += 1

    def free_seq(self, seq):
        for b in self.table.pop(seq):
            self.ref[b] -= 1
            if self.ref[b] == 0:
                self.free.append(b)
        del self.length[seq]

m = BlockManager(4)
m.allocate("a")
for _ in range(20):
    m.append_token("a")
assert m.lookup("a", 17) == (1, 1) and len(m.free) == 2
m.fork("a", "b")
m.append_token("b")                                  # shared partial block: copy
assert m.copies == [(1, 2)] and m.table["b"] == [0, 2] and m.ref[0] == 2
m.free_seq("a")
assert m.ref[0] == 1 and sorted(m.free) == [1, 3]
m.free_seq("b")
assert sorted(m.free) == [0, 1, 2, 3]
```

Verify: block boundaries (positions 15, 16, 17), fork at an exact block boundary (no copy needed), running out of blocks, and freeing parent before child.

Pitfalls:
- Copying on every append to a shared table instead of only the shared last block.
- Returning a block to the free list while another sequence still references it.

Follow-ups: how would preemption swap or recompute a sequence? How does a prefix-caching hash per full block fit on top?

Why this is likely: an NVIDIA question bank lists a paged KV cache token lookup problem, and the job description names KV-cache management. Medium-low confidence.

</details>

<a id="q8"></a>

#### Q8. (Hiring manager screen, no AI) Serialize a binary tree to a string and deserialize it back to the same tree. Keep the code clean and both directions O(n), and make it work for a 3,000-node chain.

Round: Hiring manager screen. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Trees, iterative traversal.
Related practice: [Serialize and Deserialize Binary Tree](https://leetcode.com/problems/serialize-and-deserialize-binary-tree/) (Hard), [Serialize and Deserialize BST](https://leetcode.com/problems/serialize-and-deserialize-bst/) (Medium)

<details>
<summary>Show answer</summary>

Task: an exact round trip for any binary tree of integers, including the empty tree and negative values.

What they grade: a format that fixes the shape in one pass, O(n) time and space, no recursion-depth bug, and clear code with tests.

Approach: write the tree in preorder with a marker for every missing child, so the string alone fixes the shape and the reader needs only one pass. Walk iteratively with an explicit stack, so a chain of thousands of nodes does not hit Python's default recursion limit of 1,000. Deserialize with the same preorder and a stack of pending parents: each value either becomes the left child of the node on top, or, after a marker, the right child. A level-order queue works just as well; the choice matters less than being consistent and testing deep trees.

Alternatives: level-order with markers (same O(n), easier to eyeball, but trailing markers make the string longer) or a compact binary format with a bitmap for missing children (smaller, which matters if you store millions of trees, but harder to debug). Text preorder wins in an interview: short and easy to test.

Code:

```python
class Node:
    def __init__(self, val, left=None, right=None):
        self.val, self.left, self.right = val, left, right

def serialize(root):
    out, stack = [], [root]
    while stack:
        n = stack.pop()
        if n is None:
            out.append("#")
            continue
        out.append(str(n.val))
        stack.append(n.right)
        stack.append(n.left)
    return ",".join(out)

def deserialize(s):
    tokens = iter(s.split(","))
    first = next(tokens)
    if first == "#":
        return None
    root = Node(int(first))
    stack = [(root, 0)]                  # node and how many children are filled
    for tok in tokens:
        parent, filled = stack.pop()
        child = None if tok == "#" else Node(int(tok))
        if filled == 0:
            parent.left = child
            stack.append((parent, 1))
        else:
            parent.right = child
        if child:
            stack.append((child, 0))
    return root

t = Node(1, Node(-2), Node(3, Node(40), Node(5)))
assert serialize(t) == "1,-2,#,#,3,40,#,#,5,#,#"
assert serialize(deserialize(serialize(t))) == serialize(t)
assert deserialize("#") is None and serialize(None) == "#"
chain = None
for v in range(3000):
    chain = Node(v, chain)
assert serialize(deserialize(serialize(chain))) == serialize(chain)
```

Verify: the empty tree, a single node, negative and multi-digit values, a left-only chain of 3,000 nodes, and random trees compared by their serialized form.

Pitfalls:
- Recursion that fails on deep trees.
- No marker for missing children, which loses the shape.
- Splitting on a separator that can appear inside values.

Follow-ups: how big is the string relative to the tree, and how would you make it compact? How would you serialize the draft token tree used by tree-based speculative decoding, where each node has many children?

Why this is likely: a candidate report for an NVIDIA Deep Learning Software Engineer, Inference role says the hiring manager screen asked exactly this, graded on clean code and complexity. Medium confidence, from one report.

</details>

<a id="q9"></a>

#### Q9. (Onsite coding, no AI) Build the eviction structure for a prefix cache: get, put and evict in O(1), least recently used first, but a block that a running request still uses can never be evicted until it is released.

Round: Onsite coding. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: LRU cache, pinning.
Related practice: [LRU Cache](https://leetcode.com/problems/lru-cache/) (Medium), [LFU Cache](https://leetcode.com/problems/lfu-cache/) (Hard)

<details>
<summary>Show answer</summary>

Task: an LRU cache keyed by prefix hash with pin and release, where eviction only considers unpinned entries.

What they grade: O(1) operations, keeping pinned blocks out of the eviction order instead of skipping them during eviction, and edge cases.

Approach: keep a dictionary from key to (block, pin count) and a separate ordered structure holding only the keys with pin count 0, in least recently used order. In Python an `OrderedDict` gives O(1) move-to-end and pop-first; in C++ use a hash map plus an intrusive doubly linked list. Pinning a key removes it from the evictable order; releasing the last pin puts it back at the most recently used end. Evict pops from the front of the evictable order. This is the same idea as the free-block queue in paged-attention serving engines.

Alternatives: one LRU list that skips pinned entries during eviction (simple, but O(n) when many blocks are pinned under load) or LFU (better for very hot shared system prompts, but more bookkeeping). The two-structure LRU wins for O(1) behavior under pressure.

Code:

```python
from collections import OrderedDict

class PrefixCache:
    def __init__(self, capacity):
        self.cap, self.data, self.evictable = capacity, {}, OrderedDict()

    def get(self, key):
        if key not in self.data:
            return None
        self.data[key][1] += 1                       # pin for the caller
        self.evictable.pop(key, None)
        return self.data[key][0]

    def release(self, key):
        entry = self.data[key]
        entry[1] -= 1
        if entry[1] == 0:
            self.evictable[key] = True               # most recently used end

    def put(self, key, block):
        if key in self.data:
            return
        if len(self.data) >= self.cap:
            if not self.evictable:
                raise MemoryError("all blocks pinned")
            old, _ = self.evictable.popitem(last=False)
            del self.data[old]
        self.data[key] = [block, 0]
        self.evictable[key] = True

c = PrefixCache(2)
c.put("sys", 10); c.put("a", 11)
assert c.get("sys") == 10                          # pinned now
c.put("b", 12)                                     # evicts "a", not the pinned "sys"
assert c.get("a") is None and "sys" in c.data
c.release("sys")
c.put("c", 13)                                     # "b" is older than "sys" in the order now
assert "b" not in c.data and "sys" in c.data
c.get("sys"); c.get("c")
try:
    c.put("d", 14); raise AssertionError
except MemoryError:
    pass
```

Verify: eviction order after get and release, a full cache with every block pinned, double put of the same key, and release of a key pinned twice.

Pitfalls:
- Updating recency on get but forgetting the release path.
- Releasing below zero after a double release; assert it.

Follow-ups: how would you make this thread-safe without one global lock? When does LFU beat LRU for shared system prompts?

Why this is likely: LRU Cache is among the most reported NVIDIA LeetCode problems in the last three to six months, an NVIDIA question bank lists LFU Cache, and Deep Learning Engineer reports describe LeetCode-style rounds; the prefix-cache framing is ours. Medium-low confidence.

</details>

### Serving optimization (no AI, as at NVIDIA)

<a id="q10"></a>

#### Q10. (Serving system design, no AI) Decode for a batch of 64 costs 8 ms per step, and every prefill token added to a step costs 0.05 ms. Prompts are 8,192 tokens. The targets are P99 inter-token latency under 50 ms and time to first token under 600 ms. Pick a chunked-prefill size and defend it.

Round: Serving system design. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Chunked prefill, scheduling.

<details>
<summary>Show answer</summary>

Task: use a simple cost model to find which chunk sizes meet both targets, then pick one with headroom.

What they grade: seeing that prefill and decode share each step, the trade-off between the two latencies, and a choice that leaves room for tail effects.

Approach: without chunking, the whole 8,192-token prompt joins one step: 8 + 0.05 x 8,192 = 418 ms, so every running decode stalls for 418 ms and inter-token latency fails badly. With a chunk of C tokens per step, each step costs 8 + 0.05C, and the prompt needs ceil(8,192 / C) steps, so time to first token is roughly the step count times the step cost. Chunk 256: 20.8 ms per step but 32 steps, 666 ms to first token, which misses. Chunk 512: 33.6 ms and 538 ms, both pass. Chunk 768: 46.4 ms and 510 ms, passing but with only 3.6 ms of inter-token headroom. Chunk 1,024: 59.2 ms, fails. I would pick 512, because a P99 target needs room for the steps where two prompts arrive at once, and 538 ms still meets the first-token target.

Alternatives: disaggregated prefill on separate GPUs (removes the interference, at the cost of moving the KV cache, see Q15) or prioritizing decode and running prefill only in idle steps (good for inter-token latency, bad for first-token latency at high load). Chunked prefill wins when one pool must meet both targets.

Code:

```python
import math

def evaluate(chunk, prompt=8192, decode_ms=8.0, per_token_ms=0.05):
    step = decode_ms + per_token_ms * chunk
    ttft = math.ceil(prompt / chunk) * step
    return step, ttft

def feasible(chunks, itl_slo=50.0, ttft_slo=600.0):
    return [c for c in chunks if evaluate(c)[0] <= itl_slo and evaluate(c)[1] <= ttft_slo]

ok = feasible([256, 512, 768, 1024])
assert ok == [512, 768]
assert round(evaluate(512)[1], 1) == 537.6 and round(evaluate(8192)[0]) == 418
choice = max(ok, key=lambda c: 50.0 - evaluate(c)[0])   # most inter-token headroom
assert choice == 512
```

Verify: replay a real arrival trace and check P99 of both latencies, not means; check how the choice behaves when two long prompts arrive together.

Pitfalls:
- A cost model with a constant per-token cost; attention cost grows with the prefix already processed.
- Tuning for the mean and missing the tail.

Follow-ups: how should the chunk size change at batch 8? How does prefix caching change the effective prompt length?

Why this is likely: the job description lists batching, scheduling, time to first token, inter-token and P99 latency, and NVIDIA's TensorRT-LLM performance tuning blog covers the same batch and token-budget knobs. Medium confidence for the topic.

</details>

<a id="q11"></a>

#### Q11. (GPU performance deep dive, no AI) A draft model proposes k tokens per step and costs 5% of a target step per token. Its per-token acceptance rate is 0.6 on chat and 0.8 on code. Choose k for each at batch 1, then explain what changes at batch 64.

Round: GPU performance deep dive. AI policy: Not allowed. Type: Concept plus code. Difficulty: Hard. Topic: Speculative decoding.

<details>
<summary>Show answer</summary>

Task: derive the expected tokens per target step, the speedup, the best k, and why the gain shrinks at high batch.

What they grade: the expected-length formula, cost on both sides, and the link to compute versus memory bound.

Approach: with acceptance rate a and k drafted tokens, the expected tokens per verification step is (1 - a^(k+1)) / (1 - a): the accepted prefix plus the one token the target always produces. The cost of a round is one target step plus k draft steps, 1 + 0.05k in target-step units. At a = 0.6: k = 4 gives 2.31 tokens for 1.20 cost, a speedup of 1.92, the best. At a = 0.8: the best k in 1 to 8 is 8 (3.09x), but the gain flattens after about k = 6 (3.04x), so pick 6 to 8; longer drafts waste work when acceptance drops.

At batch 1 decode is memory bound, so verifying k + 1 tokens costs about the same as one: the formula holds. At batch 64, each verify step processes 64 x (k + 1) tokens, which moves the step toward the compute bound, so verification stops being free. Model it as a step cost of max(1, tokens / ridge tokens); with a ridge of about 300 tokens, k = 4 at batch 64 already costs about 1.07 steps, k = 8 costs 1.92, and the best k falls from the 6 to 8 range to 4 on code (2.65x) and from 4 to 3 on chat (1.89x). Many servers turn speculation off above a batch threshold for this reason.

Alternatives: a separate draft model (flexible, needs memory and a matching tokenizer), extra heads such as Medusa or EAGLE (cheaper drafts, model-specific training), or n-gram lookup from the prompt (free, works for code and editing).

Code:

```python
def tokens_per_step(a, k):
    return (1 - a ** (k + 1)) / (1 - a)

def speedup(a, k, draft_cost=0.05, batch=1, ridge_tokens=300):
    target = max(1.0, batch * (k + 1) / ridge_tokens) / max(1.0, batch / ridge_tokens)
    return tokens_per_step(a, k) / (target + k * draft_cost)

def best_k(a, **kw):
    return max(range(1, 9), key=lambda k: speedup(a, k, **kw))

assert best_k(0.6) == 4 and round(speedup(0.6, 4), 2) == 1.92
assert round(speedup(0.8, 8), 2) == 3.09
assert best_k(0.8, batch=64) == 4 and best_k(0.6, batch=64) == 3   # shorter drafts at high batch
assert speedup(0.6, 4, batch=64) < speedup(0.6, 4)
```

Verify: measure acceptance per position and per workload, check that output distributions match the target model (rejection sampling keeps them exact), and benchmark at several batch sizes.

Pitfalls:
- Assuming acceptance is independent of position; it usually falls along the draft.
- Ignoring the KV cache memory of the draft model.

Follow-ups: how would you pick k adaptively per request? What does tree-based drafting buy over a single chain?

Why this is likely: the job description names speculative decoding and choosing techniques by workload and hardware. Medium confidence for the topic.

</details>

<a id="q12"></a>

#### Q12. (Serving system design, no AI) The team wants to ship FP8 weights and an FP8 KV cache for a 70B chat model. Design the gate that decides go or no-go: which accuracy evals, which performance numbers, which thresholds, and how you make the result statistically sound.

Round: Serving system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Quantization accuracy evaluation, release gates.

<details>
<summary>Show answer</summary>

Task: a release gate that balances speed against model quality, as the job description puts it.

What they grade: evals that would catch real FP8 failures, per-sample paired comparisons, performance measured at the operating point, and clear thresholds.

Approach: run the BF16 baseline and the FP8 candidate on the same prompts with the same sampling settings (greedy where possible). Accuracy suites: knowledge and reasoning (an MMLU-Pro-style set), math (GSM8K-style), code with unit tests, long-context retrieval at 32K and 128K (where FP8 KV cache error builds up over the sequence), and a sample of real production prompts judged pairwise. Use per-sample paired results: count flips (right to wrong and wrong to right) and run McNemar's test; report the accuracy difference with a bootstrap confidence interval. Gate: the lower bound of the 95% interval must stay above -1 point on every suite, and the long-context suite must not lose more than 2 points at any length.

Numbers: measure performance at the real operating point. FP8 halves weight bytes, so expect decode near 1.6 to 1.9 times faster at small batch and twice the KV capacity; report tokens per second per GPU at a fixed P99 inter-token latency, plus time to first token.

Alternatives: INT4 weight-only with AWQ (smaller, but slower at large batch on Hopper because of dequantization) or FP8 weights with a BF16 KV cache (safer for long context, less memory saved). Ship FP8 plus FP8 KV only if the long-context suite passes; otherwise fall back to the BF16 KV cache.

Code:

```python
from math import comb

def mcnemar_p(b, c):
    # exact two-sided test on discordant pairs b (right->wrong) and c (wrong->right)
    n, k = b + c, min(b, c)
    p = 2 * sum(comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)

assert mcnemar_p(10, 10) == 1.0
assert mcnemar_p(30, 10) < 0.01      # FP8 loses clearly more than it gains
assert mcnemar_p(12, 8) > 0.05       # noise
```

Risks: calibration data that does not match production, per-tensor scales that hide outlier channels, and judges that favor longer answers.

Verify: rerun the gate on two BF16 runs with different seeds; it must pass, which proves the gate is not flagging noise.

Pitfalls: comparing to an old published score instead of your own baseline run.

Follow-ups: how would you gate NVFP4 on newer GPUs?

Why this is likely: the job description asks for balancing performance and accuracy, numerical formats and quantization, and NVIDIA ships FP8 and FP4 paths in TensorRT-LLM. Medium confidence for the topic.

</details>

<a id="q13"></a>

#### Q13. (Serving system design, no AI) Serve a 671B-parameter mixture-of-experts model (37B active, 256 routed experts, top-8 routing, hidden size 7,168, 58 MoE layers) in FP8 for decode. Compare tensor parallelism and expert parallelism on one 8-GPU NVLink node with 141 GB per GPU, then say what changes across two nodes over 400 Gb/s InfiniBand.

Round: Serving system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Expert parallelism, collectives, scale-up versus scale-out.

<details>
<summary>Show answer</summary>

Task: fit the model, pick a parallel layout, and size the communication per decode step on each fabric.

What they grade: memory math, the difference between all-reduce and all-to-all traffic, and knowing when scale-out bandwidth dominates.

Approach: weights are about 671 GB in FP8, or 84 GB per GPU on 8 GPUs, leaving about 50 GB per GPU for KV cache and activations. Tensor parallelism splits every expert eight ways: each GPU does a small slice of many tiny GEMMs and runs an all-reduce of the hidden state twice per layer; that is simple but makes expert GEMMs inefficient. Expert parallelism puts 32 experts on each GPU and runs attention data-parallel; each token is dispatched to its 8 experts and the results combined, an all-to-all per MoE layer.

Numbers: per token per MoE layer, dispatch is 8 x 7,168 bytes in FP8 and combine is 8 x 7,168 x 2 bytes in BF16, about 172 KB. With 128 tokens per GPU and 7 of 8 destinations remote, each GPU sends about 19 MB per layer. At an effective 450 GB/s of NVLink that is about 43 microseconds per layer, about 2.5 ms over 58 layers. Across two nodes, about half of each token's expert copies cross to the other node: about 11 MB per GPU per layer over a 50 GB/s (400 Gb/s) NIC, about 0.22 ms per layer and about 13 ms per step, five times the NVLink time and still the largest part of a decode step.

Alternatives: keep EP inside the NVLink domain and add replicas across nodes (no cross-node all-to-all, the usual answer), use pipeline parallelism across nodes (cheap traffic, but bubbles at small batch), or use more NICs per node and overlap dispatch with compute.

Code:

```python
def a2a_ms_per_step(tokens_per_gpu=128, experts_per_token=8, hidden=7168, layers=58,
                    remote_frac=7 / 8, gb_per_s=450):
    per_token = experts_per_token * hidden * (1 + 2)       # FP8 dispatch + BF16 combine
    per_layer = per_token * tokens_per_gpu * remote_frac
    return per_layer / 1e6, layers * per_layer / (gb_per_s * 1e9) * 1e3

mb, nvlink_ms = a2a_ms_per_step()
ib_mb, ib_ms = a2a_ms_per_step(gb_per_s=50, remote_frac=1 / 2)   # cross-node share only
assert round(mb, 1) == 19.3 and round(nvlink_ms, 1) == 2.5
assert round(ib_mb) == 11 and round(ib_ms) == 13
assert 671 / 8 < 141 * 0.65                                 # weights fit with room for KV
```

Risks: expert load imbalance (hot experts make one GPU the straggler; use redundant copies of hot experts), and all-to-all latency at very small batch, where per-message overhead dominates bytes.

Follow-ups: how would you overlap dispatch with attention of the next micro-batch? How do collectives change on a rack-scale NVLink domain?

Why this is likely: the job description asks about collectives, topology, scale-up versus scale-out and mixture-of-experts serving, and a candidate report describes a parallel processing design round. Medium-low confidence for the exact prompt.

</details>

<a id="q14"></a>

#### Q14. (Serving system design, no AI) Design the benchmark system for inference performance work: how runs are defined and recorded so anyone can reproduce them, and the regression gate that blocks a slower build without flagging noise.

Round: Serving system design. AI policy: Not allowed. Type: Design. Difficulty: Medium. Topic: Benchmarking, run records, regression gates.

<details>
<summary>Show answer</summary>

Task: a run record schema, a load-generation approach, and a statistical gate.

What they grade: completeness of the record (what must be pinned to reproduce), a load generator that can outrun the server, and a gate that understands noise.

Approach: a canonical run record pins model and revision, precision, hardware and topology, driver, CUDA and engine versions, engine flags, features (CUDA Graphs, speculative decoding, prefix caching), and the workload (input and output length distributions, concurrency or request rate, dataset hash). Results store the full latency distributions (time to first token, inter-token latency, end-to-end), throughput per GPU, GPU clocks and power, and an accuracy spot check, so a fast but wrong build cannot pass. The load generator must scale out, because a single-process client saturates before the server at high concurrency; NVIDIA's AIPerf was rebuilt for this reason. Fix GPU clocks or record them, warm up, and run each configuration several times.

Gate: for each tracked metric, compare the candidate's median over five runs with a rolling baseline, and flag a regression only when the drop exceeds both a fixed threshold (2%) and three times the baseline's spread (median absolute deviation).

Alternatives: a single run against a fixed threshold (fast, but flaky; teams learn to ignore it) or a full statistical test per metric (rigorous, slower). The median plus spread rule is a good middle.

Code:

```python
from statistics import median

def mad(xs):
    m = median(xs)
    return median(abs(x - m) for x in xs)

def regressed(baseline, candidate, rel=0.02, k=3.0):
    b, c = median(baseline), median(candidate)
    drop = b - c                                       # throughput: lower is worse
    return drop > rel * b and drop > k * mad(baseline)

base = [1000, 1012, 995, 1004, 998]
assert not regressed(base, [990, 1001, 985, 996, 993])     # about 1% slower: noise
assert regressed(base, [960, 955, 970, 962, 958])          # about 4% slower: real
assert not regressed([1000, 1060, 940, 1030, 970], [975, 970, 980, 978, 965])  # noisy baseline
```

Numbers: five runs of ten minutes per configuration at four concurrency levels is about 3.3 GPU-node hours per build, so gate nightly and run a smaller set per pull request.

Risks: thermal throttling between runs, a shared network for multi-node runs, and dataset drift.

Follow-ups: how do you bisect a regression across two hundred commits?

Why this is likely: the job description asks for repeatable benchmarks, canonical run records and performance regression gates, and NVIDIA has written about AIPerf for benchmarking at scale. Medium confidence.

</details>

<a id="q15"></a>

#### Q15. (Serving system design, no AI) For a 70B model with an FP8 KV cache, requests average 128K tokens of context. Should prefill and decode run on separate GPU pools? Size the KV transfer and compare it with the prefill time.

Round: Serving system design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Disaggregated serving, long context.

<details>
<summary>Show answer</summary>

Task: decide between colocated and disaggregated serving with numbers, and name what would change the decision.

What they grade: KV size per request, transfer time on each fabric, prefill compute time, and interference effects on the decode pool.

Approach: the KV cache costs 160 KiB per token (Q1), so a 128K-token request holds about 21.5 GB. Prefill compute is 2 x 70.6e9 x 131,072 FLOPs for the linear layers, about 1.85e16, plus about 2.25e16 for causal attention at this length, so about 4.1e16 in total. On 8 GPUs at 50% of the FP8 dense peak, that is about 5.2 seconds. Moving 21.5 GB over one 400 Gb/s NIC (50 GB/s) takes 0.43 s, and over eight NICs about 54 ms. If the transfer is streamed layer by layer while prefill runs, most of it hides behind compute.

Colocated serving would put a 5-second prefill into the same steps as decodes; even chunked (Q10), long prefills consume most of each step and push inter-token latency up for everyone. Disaggregation lets the prefill pool run large chunks at high compute efficiency and the decode pool run large batches at memory-bandwidth efficiency, and each pool scales on its own ratio.

Alternatives: colocated with chunked prefill (simpler, no transfer, fine for short prompts) or disaggregation with prefix caching on the decode side (best for repeated long documents). For 128K prompts, disaggregate; for 2K chat prompts the transfer and scheduling overhead often outweigh the gain.

Code:

```python
def disagg_numbers(ctx=131072, params=70.6e9, layers=80, heads=64, head_dim=128,
                   kv_bytes_per_token=163840, gpus=8, peak=1979e12, mfu=0.5):
    kv_gb = ctx * kv_bytes_per_token / 1e9
    flops = 2 * params * ctx + 4 * layers * ctx * ctx * heads * head_dim / 2
    prefill_s = flops / (gpus * peak * mfu)
    return kv_gb, prefill_s, kv_gb / 50, kv_gb / 400

kv_gb, prefill_s, one_nic_s, eight_nic_s = disagg_numbers()
assert round(kv_gb, 1) == 21.5 and round(prefill_s, 1) == 5.2
assert round(one_nic_s, 2) == 0.43 and round(eight_nic_s * 1e3) == 54
assert eight_nic_s < 0.02 * prefill_s
```

Risks: the decode pool runs out of KV memory first (21.5 GB per request means only a few requests per GPU), so decode capacity, not prefill, may set cost; also transfer tail latency when many prefills finish together.

Follow-ups: how would you decide the prefill to decode GPU ratio from traffic data?

Why this is likely: the job description lists long-context inference, large-scale distributed serving and KV-cache capacity, and a first-hand NVIDIA onsite report describes a parallel processing design round. Medium-low confidence for the exact prompt.

</details>

### Production debugging and judgment (no AI, as at NVIDIA)

<a id="q16"></a>

#### Q16. (GPU performance deep dive, no AI) P99 inter-token latency jumped from 45 ms to 380 ms after traffic grew, while the median barely moved. Here is the scheduler log around a spike. Find the cause and the fix.

Round: GPU performance deep dive. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: KV cache pressure, preemption.

```text
step running waiting kv_used prefill_tok preempted step_ms
1201 61      3       0.93    0           0         31
1202 62      3       0.95    512         0         34
1203 63      2       0.97    512         0         35
1204 64      2       0.99    512         0         36
1205 58      8       0.99    0           6         33
1206 58      8       0.82    6144        0         342
1207 59      7       0.88    512         0         35
1208 60      6       0.92    512         0         34
1209 61      5       0.96    512         0         35
1210 62      5       0.99    512         0         36
1211 57      10      0.99    0           5         33
1212 57      10      0.80    5120        0         301
```

<details>
<summary>Show answer</summary>

Task: tie the spikes to a cause in the log and propose fixes in order of cost.

What they grade: correlating the log columns, knowing preemption by recompute, and fixes that address capacity and scheduling.

Approach: every spike follows a step where KV usage hit 0.99 and the scheduler preempted sequences. The preempted sequences lose their KV cache and come back as prefill: 6 sequences x about 1,024 tokens = 6,144 prefill tokens in one step, which takes 342 ms (33 ms plus 0.05 ms per prefill token, the same cost model as Q10) and stalls all 58 running decodes. The cycle repeats every five or six steps. The median is fine because most steps are normal; P99 catches the stalls.

Fixes, cheapest first: cap the prefill tokens per step (chunked prefill, Q10), so recomputation is spread over several steps of about 59 ms each instead of one 342 ms step; admit new requests based on projected KV use, not current use, so the cache does not fill; free capacity with an FP8 KV cache (twice the tokens) or prefix caching; swap preempted KV to host memory instead of recomputing when PCIe bandwidth allows. Alternatives compared: swapping a 1,024-token sequence of a 70B FP8 model moves about 170 MB, a few milliseconds over PCIe, while recompute costs prefill time; recompute wins for short sequences, swap for long ones.

Code:

```python
LOG = """1201 61 3 0.93 0 0 31
1202 62 3 0.95 512 0 34
1203 63 2 0.97 512 0 35
1204 64 2 0.99 512 0 36
1205 58 8 0.99 0 6 33
1206 58 8 0.82 6144 0 342
1207 59 7 0.88 512 0 35
1208 60 6 0.92 512 0 34
1209 61 5 0.96 512 0 35
1210 62 5 0.99 512 0 36
1211 57 10 0.99 0 5 33
1212 57 10 0.80 5120 0 301"""

rows = [list(map(float, l.split())) for l in LOG.splitlines()]
spikes = [r for r in rows if r[6] > 100]
assert len(spikes) == 2
for i, r in enumerate(rows):
    if r[6] > 100:
        prev = rows[i - 1]
        assert prev[5] > 0 and prev[3] >= 0.99          # preemption right before
        assert r[4] >= 1024 * prev[5]                   # recompute prefill
assert abs(33 + 0.05 * 6144 - 342) < 5                 # Q10 cost model explains the spike
capped = 33 + 0.05 * 512                                # same step with a 512-token cap
assert capped < 60
```

Verify: after the change, plot P99 inter-token latency, preemption count and KV usage on the same time axis, and replay the same traffic.

Pitfalls:
- Raising the batch size, which fills the cache faster.
- Reading only averages.

Follow-ups: how would you set an admission threshold, and what metric would you alert on?

Why this is likely: the job description lists P99 latency, KV-cache capacity and scheduling, and NVIDIA candidate reports describe debugging-style questions. Medium-low confidence.

</details>

<a id="q17"></a>

#### Q17. (Hiring manager round, no AI) Tell me about a time you used an AI agent to gather profiles, explore serving configurations or generate kernel code. How did you check its output before anything shipped?

Round: Hiring manager or behavioral. AI policy: Not allowed. Type: Behavioral. Difficulty: Medium. Topic: AI-assisted performance workflows, validation.

<details>
<summary>Show answer</summary>

Task: one concrete story with a measured result and one wrong AI output you caught.

What they grade: ownership, a validation method that rechecks every agent result, numbers, and judgment about where agents help.

Approach: use a short structure: the problem and target, what you delegated to the agent and why, how you validated, the result, and what you changed afterwards. A strong example: a sweep of serving configurations (batch limits, chunk sizes, CUDA Graph buckets, parallelism) for a new model. The agent wrote the sweep script, ran 120 configurations overnight and summarized Nsight Systems traces. You kept the decisions: you defined the workload, the latency targets and the pass criteria before it started.

The validation should be specific: every proposed config was rerun three times by a script you wrote, with fixed clocks and the canonical run record from Q14, plus an accuracy spot check. One output to describe: the agent reported a 22% throughput gain from a config that turned off a correctness check in sampling and padded the batch differently, so its benchmark measured fewer real tokens. You caught it because the output token count per request did not match the baseline. The final gain after rerunning was 9% at the same P99 latency, and the fix shipped with a regression test.

Alternatives: hand-tuning with a few known-good configs (slower, but you understand every result) or a Bayesian optimizer over the knobs (efficient, but blind to correctness issues). The agent helped most with the plumbing and trace summaries; the decisions stayed with you.

Verify: make sure the numbers in your story add up, and be ready to show the test that would have caught the bad result.

Pitfalls:
- A story where the agent did everything and you cannot explain the result.
- No number, or a number without a baseline.
- Saying you would use AI during the interview; NVIDIA bans unapproved tools there.

Follow-ups: what would you never let an agent change without review? How do you check generated kernel code for race conditions?

Why this is likely: the job description lists AI-agent-supported performance workflows validated through reproducible, human-reviewed tests as a way to stand out, and NVIDIA's hiring page describes a behavioral and hiring manager stage. Medium confidence.

</details>

## Prep checklist

- [ ] Compute the speed-of-light decode step for two models you know, including KV cache bytes and all-reduce latency.
- [ ] Place five kernels from your own work on a roofline with real FLOP and byte counts.
- [ ] Profile one decode loop in Nsight Systems and explain every idle gap.
- [ ] Open Nsight Compute on an attention kernel and read occupancy, DRAM throughput and the roofline chart.
- [ ] Write a block-level softmax or reduction in CUDA without help, then run compute-sanitizer on it.
- [ ] Build a paged KV cache block manager with fork and copy-on-write, with tests.
- [ ] Practice two LeetCode-style problems on trees and caches in C++ or Python, timed, without AI.
- [ ] Work the math for chunked prefill, speculative decoding and FP8 versus INT4 on one model.
- [ ] Sketch an MoE layout on one node and on two, with all-to-all bytes per step.
- [ ] Prepare two project stories with before and after numbers and the percent of the hardware limit.
- [ ] Ask the recruiter which rounds your team runs and which one is in person.

## Sources

- NVIDIA How We Hire (onsite policy, AI tools rule, Insider Chat): https://www.nvidia.com/en-us/about-nvidia/careers/how-we-hire/
- NVIDIA job description for this role (requirements and duties), on NVIDIA's careers site.
- LeetCode Discuss candidate report, Deep Learning Software Engineer, Inference, hiring manager screen (CUDA deep dive plus serialize and deserialize a binary tree).
- Glassdoor, Senior Deep Learning Architect interview (GPU performance rounds, kernel optimization question): https://www.glassdoor.ca/Interview/NVIDIA-Interview-E7633-RVW105003976.htm
- Glassdoor, AI Engineer new college grad interview (CUDA matmul, parallel speedup): https://www.glassdoor.com/Interview/NVIDIA-Interview-E7633-RVW104870334.htm
- Glassdoor, NVIDIA Deep Learning Engineer interview reviews (LeetCode rounds): https://www.glassdoor.com/Interview/NVIDIA-Deep-Learning-Engineer-Interview-Questions-EI_IE7633.0,6_KO7,29.htm
- Final Round AI community, first-hand NVIDIA onsite report (performance-aware coding, parallel processing design): https://www.finalroundai.com/community/t/nvidia-swe-interview-2026-what-a-3-onsite-accept-rate-actually-looks-like-from-the-inside/107
- Blind, "Nvidia interview format" thread (a candidate asked whether the "llm problem solving" and "bug bash" rounds allowed AI; one NVIDIA-tagged reply said "technical round without AI assistance"): https://www.teamblind.com/post/nvidia-interview-format-y4cpgjpa
- 1point3acres NVIDIA question bank (paged KV cache, ring-buffer KV cache, INT8 quantization, LFU cache): https://www.1point3acres.com/interview/problems/company/nvidia
- Calibrd NVIDIA interview guide (team-by-team loops, deep learning and inference track): https://www.calibrd.com/interview-prep/nvidia-interview
- NVIDIA Technical Blog, Benchmarking LLM Inference at Scale with AIPerf: https://developer.nvidia.com/blog/benchmarking-llm-inference-at-scale-with-aiperf
- NVIDIA Technical Blog, LLM Inference Benchmarking: Performance Tuning with TensorRT-LLM: https://developer.nvidia.cn/blog/llm-inference-benchmarking-performance-tuning-with-tensorrt-llm
- NVIDIA Developer Forums, compute-bound or memory-bound inference workload (roofline): https://forums.developer.nvidia.com/t/how-to-accurately-determine-if-a-deep-learning-inference-workload-is-computation-bound-or-memory-bound-on-an-nvidia-gpu/342690
- liquidslr/leetcode-company-wise-problems, Nvidia lists (crowd-reported practice links only): https://github.com/liquidslr/leetcode-company-wise-problems
