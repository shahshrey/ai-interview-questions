# NVIDIA: Senior AI Researcher, World Foundation Models

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

NVIDIA's How We Hire page says candidates meet the hiring manager, team members and people from other groups by phone, video and in person. Each interview runs 30 to 60 minutes, and an in-person onsite at an NVIDIA office is required before an offer. The page also says that using unapproved outside tools such as ChatGPT during an interview leads to disqualification. A summary of 87 NVIDIA candidate reports says each hiring team writes its own loop, and senior research loops can run to many rounds over several months. No public report covers this team, so the rounds below come from Research Scientist and AI Researcher reports elsewhere at NVIDIA.

1. Recruiter screen (about 30 minutes, phone or video). Background, level, publications and timeline. AI: not relevant.
2. Hiring manager interview (45 to 60 minutes, video). Often technical: your generative-model work, the choices behind it, and fit with the team's roadmap. AI: not allowed.
3. Technical screen (45 to 60 minutes, live). Reports differ: some had coding problems such as binary search with tests run live, some had ML fundamentals, and one remote research loop had no coding. AI: not allowed.
4. Research presentation (45 to 60 minutes, usually at the onsite). A talk on your own work, interrupted with questions down to implementation detail. AI: not allowed.
5. ML debugging (45 to 60 minutes). Debug ML code live in a notebook. For this team, a video diffusion or flow-matching training step is the natural material, though that topic is inferred from the job page. AI: not allowed.
6. Distributed training and efficiency (45 to 60 minutes). Training large models across GPUs and nodes, memory and throughput, plus faster inference through distillation, pruning and compression. AI: not allowed.
7. Research deep dives (several 45 to 60 minute 1:1s). How you would apply a published method to the team's problem, what breaks your method, and where the research should go. AI: not allowed.
8. Culture and behavioral (30 to 60 minutes), plus an optional Insider Chat that does not affect the decision. One candidate said the culture interview was also fairly technical. AI: not allowed.

The job page asks for 3 or more years designing, training and evaluating generative image, video or audio models; hands-on work on perceptual quality and temporal stability, especially for generating humans; advanced Python, PyTorch, C++ and CUDA; and training and debugging large models on many GPUs and nodes. The questions follow those requirements. Coding answers use NumPy so they run on a laptop CPU; the PyTorch change is the same line. One classic algorithm question is included because one NVIDIA Research Scientist screen used binary search; treat it as screen practice, not the core of the loop.

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | Given sorted frame timestamps in milliseconds that may repeat after dropped frames... | Classic algorithm | Technical screen | Not allowed | Medium |
| [Q2](#q2) | This video diffusion training step runs, but the loss plateaus and samples are... | Debug | ML debugging | Not allowed | Medium |
| [Q3](#q3) | A causal video model flickers and drifts at chunk boundaries during long generation... | Debug | ML debugging | Not allowed | Hard |
| [Q4](#q4) | Implement the flow-matching training pair, loss and a few-step Euler sampler for a... | Concept plus code | Technical screen | Not allowed | Medium |
| [Q5](#q5) | A teammate's AI coding assistant wrote this clip sampler, data split and temporal... | Review | ML debugging | Not allowed | Medium |
| [Q6](#q6) | A 512-GPU training run of a video model diverges after about 12,000 steps, and after... | Trace debug | Distributed training and efficiency | Not allowed | Hard |
| [Q7](#q7) | Estimate the memory and compute to train a 14B-parameter video transformer on... | Concept plus code | Distributed training and efficiency | Not allowed | Hard |
| [Q8](#q8) | Distill a 35-step video sampler to 4 steps for faster inference. Choose the method... | Design | Distributed training and efficiency | Not allowed | Hard |
| [Q9](#q9) | You must remove 10% of a video transformer's blocks for faster inference. Write the... | Optimize | Distributed training and efficiency | Not allowed | Medium |
| [Q10](#q10) | Design a side-by-side human evaluation that decides whether a new model generates... | Concept plus code | Research deep dives | Not allowed | Medium |
| [Q11](#q11) | Users report flicker in generated human video, but the automatic quality score did... | Concept plus code | Research deep dives | Not allowed | Medium |
| [Q12](#q12) | Design a benchmark that scores world foundation models for physical AI, with... | Design | Research deep dives | Not allowed | Hard |
| [Q13](#q13) | Pick a published method for motion or pose conditioning and explain how you would... | Design | Research deep dives | Not allowed | Hard |
| [Q14](#q14) | Real video of people touching and manipulating objects is scarce and hard to label... | Design | Research deep dives | Not allowed | Hard |
| [Q15](#q15) | Your experiment improved human motion quality in a 2-week research run. What does it... | Design | Hiring manager interview | Not allowed | Medium |
| [Q16](#q16) | Give a research talk on one generative-model improvement you made, and defend it as... | Design | Research presentation | Not allowed | Hard |
| [Q17](#q17) | The team values using agentic workflows and AI coding companions to speed up... | Behavioral | Culture and behavioral | Not allowed | Medium |

### Screen coding and ML debugging

<a id="q1"></a>

#### Q1. (Technical screen, no AI, as at NVIDIA) Given sorted frame timestamps in milliseconds that may repeat after dropped frames, return the frames inside a time window and the frame nearest to any audio timestamp, in O(log n) per query.

Round: Technical screen. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Binary search, video and audio alignment.
Related practice: [Find First and Last Position of Element in Sorted Array](https://leetcode.com/problems/find-first-and-last-position-of-element-in-sorted-array/) (Medium)

<details>
<summary>Show answer</summary>

Task: Implement `frames_in_window(ts, start, end)` for the half-open window `[start, end)`, `nearest_frame(ts, t)`, and `first_last(ts, t)` for a timestamp that may repeat.

What they grade: correct boundaries with duplicates, a clear tie rule, O(log n) per query, and tests you run yourself, since this screen was reported with tests run live.

Approach: Everything reduces to two searches. `bisect_left(ts, x)` is the first index whose value is at least `x`; `bisect_right` is the first index whose value is greater than `x`. The window is `[bisect_left(start), bisect_left(end))`, which handles repeats and empty windows with no special cases. For the nearest frame, the answer is either the insertion point `i` or `i - 1`. Clamp at both ends, then compare distances and send ties to the earlier frame, a rule you state before coding. Integer milliseconds avoid floating-point ties that differ in the last bit.

Alternatives: a linear scan is O(n) per query, which is too slow for aligning every audio sample to frames in a long clip. If queries arrive sorted, as with audio timestamps, a two-pointer sweep aligns everything in O(n + m) total and beats repeated binary search. Mention it as the follow-up answer.

Code:

```python
from bisect import bisect_left, bisect_right

def frames_in_window(ts, start, end):
    """Indices of frames with start <= ts[i] < end. ts is sorted, may contain duplicates."""
    return range(bisect_left(ts, start), bisect_left(ts, end))

def nearest_frame(ts, t):
    """Index of the frame closest to t; ties go to the earlier frame."""
    i = bisect_left(ts, t)
    if i == 0:
        return 0
    if i == len(ts):
        return len(ts) - 1
    return i if ts[i] - t < t - ts[i - 1] else i - 1

def first_last(ts, t):
    lo, hi = bisect_left(ts, t), bisect_right(ts, t) - 1
    return (lo, hi) if lo <= hi else (-1, -1)

ts = [0, 33, 67, 67, 100, 133]   # milliseconds; 67 repeats after a dropped frame
assert list(frames_in_window(ts, 50, 100)) == [2, 3]
assert list(frames_in_window(ts, 200, 300)) == []
assert nearest_frame(ts, -1) == 0 and nearest_frame(ts, 900) == 5
assert nearest_frame(ts, 50) == 1     # equidistant (17 ms each way): earlier frame wins
assert nearest_frame(ts, 90) == 4
assert first_last(ts, 67) == (2, 3) and first_last(ts, 50) == (-1, -1)
print("n1 ok")
```

Verify: the tests cover a repeated timestamp, an empty window, queries before the first and after the last frame, an exact tie, and a value that is absent.

Pitfalls:
- Off-by-one on the window end (`bisect_right(end)` includes a frame exactly at `end`).
- Forgetting to clamp, so `ts[i]` runs past the end.
- Writing a hand-rolled binary search with `while lo < hi` bugs under pressure; know both the library and the manual version.

Follow-ups: sorted queries with two pointers; variable frame rate; a 10 GB timestamp file that does not fit in memory (binary search on disk by offset).

Why this is likely: a first-hand NVIDIA Research Scientist candidate reported a screen with a binary search problem and a sliding window problem, with tests run to verify, though that report is older and a newer remote research loop had no coding (candidate reports, low to medium confidence).

</details>

<a id="q2"></a>

#### Q2. (ML debugging, no AI, as at NVIDIA) This video diffusion training step runs, but the loss plateaus and samples are noise. Find every bug and fix it.

Round: ML debugging. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: Diffusion training, noise schedules, broadcasting.

<details>
<summary>Show answer</summary>

Task: The model predicts noise (epsilon). Review this step:

```python
def training_step(model, x0, text_emb, alphas_cumprod, opt):
    # x0: (B, C, F, H, W) latent video; alphas_cumprod: (T,)
    B = x0.shape[0]
    T = alphas_cumprod.shape[0]
    t = torch.randint(1, T + 1, (B,), device=x0.device)
    noise = torch.randn_like(x0)
    a = alphas_cumprod[t]
    x_t = a * x0 + (1 - a) * noise
    eps_pred = model(x_t, t, text_emb)
    loss = F.mse_loss(eps_pred, x0)
    opt.zero_grad()
    loss.backward()
    opt.step()
    return loss.item()
```

What they grade: reading shapes before running anything, finding all four bugs, and a test for each that does not need a trained model.

Approach:
1. `randint(1, T + 1)` draws t in [1, T]. Index T is out of range (a device-side assert on GPU) and t = 0 is never trained. Use `randint(0, T)`.
2. `a` has shape (B,) and broadcasts against the last axis, W. It errors when B differs from W and is silently wrong when they match. Reshape to (B, 1, 1, 1, 1).
3. The forward process is `sqrt(a) * x0 + sqrt(1 - a) * noise`. Without the square roots, the variance of x_t drifts far from 1 and the model sees inputs it never sees at sampling time.
4. The target is `noise`, not `x0`, for an epsilon-prediction model.

Code (NumPy reference with tests):

```python
import numpy as np

def make_schedule(T=1000, beta_start=1e-4, beta_end=0.02):
    betas = np.linspace(beta_start, beta_end, T)
    return np.cumprod(1.0 - betas)                    # alpha_bar[t] for t = 0..T-1

def add_noise(x0, noise, t, alpha_bar):
    """x0, noise: (B, C, F, H, W); t: (B,) integer timesteps in [0, T)."""
    a = alpha_bar[t].reshape(-1, *([1] * (x0.ndim - 1)))   # (B,1,1,1,1): broadcast per sample
    return np.sqrt(a) * x0 + np.sqrt(1.0 - a) * noise

def eps_loss(eps_pred, noise):
    return float(np.mean((eps_pred - noise) ** 2))     # target is the noise, not x0

rng = np.random.default_rng(0)
ab = make_schedule()
B, C, F, H, W = 4, 3, 8, 16, 16
x0 = rng.standard_normal((B, C, F, H, W))
noise = rng.standard_normal(x0.shape)
t = np.array([0, 10, 500, 999])
xt = add_noise(x0, noise, t, ab)
assert xt.shape == x0.shape
# each sample uses its own timestep: sample 0 is almost clean, sample 3 almost pure noise
assert np.allclose(xt[0], x0[0], atol=0.05)
assert np.corrcoef(xt[3].ravel(), noise[3].ravel())[0, 1] > 0.99
# variance stays near 1 for unit-variance data at every t
big = rng.standard_normal((1000, 1, 1, 8, 8))
for tt in (0, 250, 999):
    v = add_noise(big, rng.standard_normal(big.shape), np.full(1000, tt), ab).var()
    assert abs(v - 1.0) < 0.05, (tt, v)
assert eps_loss(noise, noise) == 0.0
print("n2 ok")
```

Verify: per-sample timesteps (sample 0 nearly clean, sample 3 nearly pure noise), variance near 1 at three timesteps, and zero loss for a perfect prediction. These run in seconds without a model.

Alternatives: v-prediction or flow matching avoid some of these pitfalls and behave better at high noise. If the team uses them, the same shape and schedule tests apply with a different target.

Pitfalls:
- Fixing the crash in bug 1 and missing the silent broadcast in bug 2.
- Testing with B equal to W, which hides bug 2.

Follow-ups: what happens at the last timestep with this schedule (alpha_bar is not exactly 0, so there is a train and test gap at pure noise); how you would sample t for video (more weight at mid noise levels).

Why this is likely: a first-hand NVIDIA Research Scientist candidate described a round to debug ML code in a notebook, and the job page centres on training generative video models (candidate report plus job page, medium confidence for the format, low for the exact topic).

</details>

<a id="q3"></a>

#### Q3. (ML debugging, no AI, as at NVIDIA) A causal video model flickers and drifts at chunk boundaries during long generation, though training loss looks fine. Here is the attention wrapper. Find the bug.

Round: ML debugging. AI policy: Not allowed. Type: Debug. Difficulty: Hard. Topic: Temporal attention, masking, train and test mismatch.

<details>
<summary>Show answer</summary>

Task: The model generates video chunk by chunk, so training must only let tokens see their own frame and earlier frames.

```python
def causal_video_attention(x, attn, tokens_per_frame):
    # x: (B, F, S, D) latent tokens; S = tokens_per_frame
    B, F_, S, D = x.shape
    seq = x.permute(0, 2, 1, 3).reshape(B, S * F_, D)
    idx = torch.arange(S * F_, device=x.device)
    frame = idx // tokens_per_frame
    allowed = frame[:, None] >= frame[None, :]   # block-causal over frames
    out = attn(seq, mask=allowed)
    return out.reshape(B, F_, S, D)
```

What they grade: connecting a symptom at inference to a training-time leak, proving the leak with a test, and checking the inverse reshape.

Approach: The permute makes the sequence spatial-major: position `j` holds spatial token `j // F_` of frame `j % F_`. The mask assumes frame-major order, where position `j` belongs to frame `j // S`. So the mask is wrong. During training some tokens see future frames, and they learn to rely on information that does not exist when the model generates one chunk at a time. That mismatch shows up as flicker and drift exactly at chunk boundaries, while training loss looks healthy because the model is cheating. The final reshape also skips the inverse permute, so output tokens land in the wrong frames. Fix: flatten frame-major with no permute (`x.reshape(B, F_ * S, D)`), build the mask on that order, and reshape back.

Code (NumPy reference):

```python
import numpy as np

def block_causal_mask(num_frames, tokens_per_frame):
    """Frame-major sequence. True = allowed: a token sees its own frame and earlier frames."""
    frame = np.arange(num_frames * tokens_per_frame) // tokens_per_frame
    return frame[:, None] >= frame[None, :]

def masked_softmax(scores, allowed):
    s = np.where(allowed, scores, -np.inf)
    e = np.exp(s - s.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)

F_, S, D = 3, 2, 4
rng = np.random.default_rng(1)
x = rng.standard_normal((F_, S, D))

# Bug: permute to (S, F) then flatten gives spatial-major order, but the mask assumes frame-major.
true_frame_buggy = np.arange(S * F_) % F_            # actual frame of each token after the permute
mask_buggy = block_causal_mask(F_, S)
leaks = mask_buggy & (true_frame_buggy[None, :] > true_frame_buggy[:, None])
assert leaks.any()                                     # some tokens can see future frames

# Fix: flatten frame-major (no permute), so the mask matches the order.
seq = x.reshape(F_ * S, D)
m = block_causal_mask(F_, S)
assert m[0, 1] and not m[0, 2] and m[5].all()
p = masked_softmax(rng.standard_normal((F_ * S, F_ * S)), m)
seq2 = seq.copy(); seq2[4:] += 10.0                    # change only the last frame
assert np.allclose((p @ seq)[:4], (p @ seq2)[:4])     # earlier frames unaffected: no leak
assert np.array_equal((p @ seq).reshape(F_, S, D).shape, (F_, S, D))
print("n3 ok")
```

Verify: the leak test changes only the last frame and checks that outputs for earlier frames do not move. Run it on the real module with random weights; it needs no training. Add a check that flattening then unflattening returns the input unchanged.

Alternatives: full bidirectional attention within a fixed clip avoids the issue for non-causal models but cannot extend clips. Causal attention at token level (a plain triangle) is wrong in a different way: tokens lose part of their own frame.

Pitfalls:
- Debugging the sampler first, because that is where the symptom appears.
- Trusting validation loss computed with the same leaky mask.

Follow-ups: how to cache keys and values per frame at inference; how the VAE's own temporal causality must match.

Why this is likely: the job page names temporal stability as a core problem, and a first-hand NVIDIA Research Scientist report describes live ML code debugging (job page plus candidate report, medium confidence for the format, low for the topic).

</details>

<a id="q4"></a>

#### Q4. (Technical screen, no AI, as at NVIDIA) Implement the flow-matching training pair, loss and a few-step Euler sampler for a latent video model, and show a test that proves the sampler integrates in the right direction.

Round: Technical screen. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Flow matching, samplers.

<details>
<summary>Show answer</summary>

Task: Use the rectified-flow convention: `x_t = (1 - t) * x_data + t * noise`, so t = 0 is data and t = 1 is noise. The model predicts velocity.

What they grade: a consistent convention end to end, the correct target and sign, and a test that would catch a flipped direction or a broadcasting error.

Approach: Differentiate the path with respect to t: the velocity is `noise - x_data`, constant along each straight path. Training samples t uniformly (or from a distribution weighted toward the middle), builds x_t, and regresses the model's velocity onto that target with mean squared error. Sampling starts from pure noise at t = 1 and steps toward t = 0 with `x = x + (t_next - t) * v(x, t)`. The step is negative, which is where sign bugs hide. To test without a trained model, use a toy where the exact velocity is known: if the data is one fixed latent `x_star`, then along any path `v = (x_t - x_star) / t`. With that oracle, Euler lands exactly on `x_star` for any number of steps, because the paths are straight.

Code:

```python
import numpy as np

def fm_pair(x_data, noise, t):
    """Rectified-flow convention: x_t = (1 - t) x_data + t noise, target velocity = noise - x_data."""
    tb = t.reshape(-1, *([1] * (x_data.ndim - 1)))
    return (1 - tb) * x_data + tb * noise, noise - x_data

def fm_loss(v_pred, v_target):
    return float(np.mean((v_pred - v_target) ** 2))

def euler_sample(velocity, noise, steps):
    """Integrate dx/dt = v from t = 1 (noise) to t = 0 (data)."""
    x, ts = noise, np.linspace(1.0, 0.0, steps + 1)
    for t0, t1 in zip(ts[:-1], ts[1:]):
        x = x + (t1 - t0) * velocity(x, t0)
    return x

rng = np.random.default_rng(0)
x_star = rng.standard_normal((2, 3, 4, 8, 8))          # "data": one fixed latent video per sample
z = rng.standard_normal(x_star.shape)
t = rng.uniform(size=2)
xt, v = fm_pair(x_star, z, t)
assert fm_loss(v, v) == 0.0
assert np.allclose(fm_pair(x_star, z, np.zeros(2))[0], x_star)   # t = 0 is data
assert np.allclose(fm_pair(x_star, z, np.ones(2))[0], z)         # t = 1 is noise
oracle = lambda x, t: (x - x_star) / max(t, 1e-8)                # exact velocity for this toy
for steps in (1, 4, 35):                                          # straight paths: any step count is exact
    assert np.allclose(euler_sample(oracle, z, steps), x_star)
print("n4 ok")
```

Verify: zero loss for the true velocity, both endpoints of the path, and exact recovery with 1, 4 and 35 steps. Flip the sign in the sampler and the test fails.

Alternatives: epsilon-prediction diffusion with a DDIM sampler is the older choice and works, but it needs more steps for the same quality on curved paths. Flow matching gives straighter paths and fits distillation to few steps, which matters for inference cost. Higher-order samplers (Heun) cut error on curved learned paths for twice the model calls per step.

Pitfalls:
- Mixing conventions (t = 0 as noise in the sampler but data in training).
- Broadcasting t of shape (B,) against the last axis.
- Sampling t only near the endpoints, where the task is easiest.

Follow-ups: how classifier-free guidance applies to velocity; why real learned paths curve and how that limits few-step sampling.

Why this is likely: an AI researcher prep guide for NVIDIA describes technical screens on coding and ML fundamentals, and generative video is the core of the job page (prep guide plus job page, low to medium confidence).

</details>

<a id="q5"></a>

#### Q5. (ML debugging, no AI, as at NVIDIA) A teammate's AI coding assistant wrote this clip sampler, data split and temporal score for a human-video dataset. Review it, rank the defects, and fix the ones that would corrupt results.

Round: ML debugging. AI policy: Not allowed. Type: Review. Difficulty: Medium. Topic: Data pipelines, leakage, AI code review.

<details>
<summary>Show answer</summary>

Task: Review this code:

```python
import random, torch
from torchvision.io import read_video

def sample_clip(path, clip_len=16, stride=2):
    frames, _, _ = read_video(path, output_format="TCHW", pts_unit="sec")
    start = random.randint(0, len(frames) - clip_len * stride)
    clip = frames[start:start + clip_len * stride:stride]
    return clip.float() / 127.5 - 1.0

def split(videos, test_frac=0.1):
    random.shuffle(videos)
    n = int(len(videos) * test_frac)
    return videos[n:], videos[:n]

def temporal_score(clip):
    return torch.nn.functional.temporal_ssim(clip[1:], clip[:-1]).mean()
```

What they grade: separating defects that corrupt results from style issues, and tests that prove each fix.

Approach: Defects, worst first:
1. Subject leakage. The split is by video, so the same person appears in train and test. For human generation, test scores then measure memorised identities. Split by subject.
2. An invented API. `torch.nn.functional` has no `temporal_ssim`. The evaluation would crash, or someone would replace it with a hasty stand-in. Use a real metric and test it.
3. Clip bounds. A clip covers `(clip_len - 1) * stride + 1` frames, not `clip_len * stride`, so with stride 2 the last valid start is never drawn. Worse, any video shorter than `clip_len * stride` makes `randint` raise `ValueError` inside a data-loader worker, which can kill a long run.
4. `read_video` decodes the whole file into memory to use 16 frames. It costs throughput while leaving results correct; seek-based decoding fixes it.

Code (fixed sampler and split, with tests):

```python
import random
from collections import defaultdict

def clip_indices(num_frames, clip_len, stride, rng):
    """Frame indices for one clip, or None if the video is too short."""
    span = (clip_len - 1) * stride + 1                  # frames a clip actually covers
    if num_frames < span:
        return None                                      # caller skips or lowers the stride
    start = rng.randint(0, num_frames - span)            # randint is inclusive at both ends
    return list(range(start, start + span, stride))

def subject_split(videos, test_frac, seed=0):
    """Split by person, so no subject appears in both train and test."""
    by_subject = defaultdict(list)
    for v in videos:
        by_subject[v["subject"]].append(v)
    subjects = sorted(by_subject)
    random.Random(seed).shuffle(subjects)
    n_test = max(1, round(len(subjects) * test_frac))
    test = [v for s in subjects[:n_test] for v in by_subject[s]]
    train = [v for s in subjects[n_test:] for v in by_subject[s]]
    return train, test

rng = random.Random(0)
starts = {clip_indices(31, 16, 2, rng)[0] for _ in range(200)}
assert starts == {0}                                   # 31 frames fit exactly one clip at stride 2
assert clip_indices(30, 16, 2, rng) is None            # too short: no crash
idx = clip_indices(100, 16, 2, rng)
assert len(idx) == 16 and idx[-1] - idx[0] == 30 and idx[-1] < 100
vids = [{"id": i, "subject": f"p{i % 7}"} for i in range(70)]
train, test = subject_split(vids, 0.2)
assert len(train) + len(test) == 70
assert not {v["subject"] for v in train} & {v["subject"] for v in test}
print("n5 ok")
```

Verify: a 31-frame video at stride 2 yields exactly one valid clip, a 30-frame video returns None instead of crashing, and train and test share no subject.

Alternatives: padding short videos by repeating the last frame keeps them in the set but teaches the model frozen motion. Lowering the stride for short videos keeps the clip but changes the apparent motion speed, so the stride has to be passed to the model as conditioning. Skipping them is the better choice for a motion-quality model. It loses a little data, and every clip left in the set shows real motion.

Pitfalls:
- Fixing the crash and missing the leakage, which silently inflates every reported number.

Why this is likely: the job page lists using AI coding companions to speed up research as a plus, which makes reviewing their output part of the work, and NVIDIA research candidates report live ML code debugging (job page plus candidate report, medium confidence). The interview itself bans unapproved AI tools, so you review this without one.

</details>

### Distributed training and efficiency

<a id="q6"></a>

#### Q6. (Distributed training and efficiency, no AI, as at NVIDIA) A 512-GPU training run of a video model diverges after about 12,000 steps, and after a restart it hangs. Here is the log. Find the causes and the fixes.

Round: Distributed training and efficiency. AI policy: Not allowed. Type: Trace debug. Difficulty: Hard. Topic: Multi-node debugging, NCCL, loss spikes.

<details>
<summary>Show answer</summary>

Task: Diagnose both failures from this log.

```text
step 11980 loss 0.412 grad_norm 0.91 lr 1.0e-4 tok/s 1.92M
step 11990 loss 0.409 grad_norm 0.88 lr 1.0e-4 tok/s 1.91M
step 12000 loss 0.415 grad_norm 37.6 lr 1.0e-4 tok/s 1.92M
step 12010 loss 1.873 grad_norm 9.12 lr 1.0e-4 tok/s 1.90M
step 12020 loss nan    grad_norm nan  lr 1.0e-4
[restart from step 11000 checkpoint]
step 11000 loss 0.431 grad_norm 0.95
rank 37: dataloader worker 3 decoding shard-0412/clip-88213.mp4
rank 37: still waiting on worker 3 after 600s
rank 0: Watchdog caught collective operation timeout: WorkNCCL(OpType=ALLREDUCE) ran for 1800000 ms
all ranks: process group aborted
```

What they grade: treating the two failures separately, using evidence from the log, and fixes that prevent recurrence.

Approach: Divergence: one step shows grad norm 37.6 against a steady 0.9, then loss and NaN follow. That pattern points to a bad batch or attention-logit growth (or an fp16 overflow if the run uses fp16), and the flat learning rate makes the schedule an unlikely cause. Find the batch at step 12000 by logging sample ids per step, and replay it on one node. Attention logits that grow very large make the softmax almost one-hot, which destabilises training and can cause divergence (bf16 shares fp32's exponent range, so true overflow is mainly an fp16 problem). QK normalisation, as used in ViT-22B, keeps the logits bounded, and clipping the gradient norm at 1.0 stops a single batch from destroying the weights. Add a guard that skips an update when the grad norm jumps far above its recent median, and rolls back after repeated skips.

Hang: rank 37 is stuck decoding one file, so it never reaches the all-reduce, and every other rank waits until the watchdog kills the job after 30 minutes. One corrupt video stops 512 GPUs. Fixes: a decode timeout per sample that skips the file and logs it, validating shards before training, and a shorter collective timeout so the job fails fast and restarts.

Code (the update guard):

```python
import math
from collections import deque

class SpikeGuard:
    """Skip an update when the grad norm jumps far above its recent median; stop after repeats."""
    def __init__(self, window=100, factor=5.0, max_skips=3):
        self.hist, self.factor, self.max_skips, self.skips = deque(maxlen=window), factor, max_skips, 0

    def check(self, grad_norm):
        if not math.isfinite(grad_norm):
            return self._skip()
        if len(self.hist) >= 10:
            med = sorted(self.hist)[len(self.hist) // 2]
            if grad_norm > self.factor * med:
                return self._skip()
        self.hist.append(grad_norm)
        self.skips = 0
        return "step"

    def _skip(self):
        self.skips += 1
        return "rollback" if self.skips > self.max_skips else "skip"

g = SpikeGuard()
assert all(g.check(1.0 + 0.01 * i) == "step" for i in range(20))
assert g.check(40.0) == "skip"                          # one bad batch
assert g.check(1.1) == "step"                           # recovers, counter resets
assert [g.check(float("nan")) for _ in range(4)] == ["skip", "skip", "skip", "rollback"]
print("n6 ok")
```

Verify: replay the step-12000 batch with the guard and QK normalisation; run a fault-injection test where one rank sleeps in the data loader and confirm the job skips the file instead of hanging.

Pitfalls:
- Lowering the learning rate for the whole run to hide one bad batch.
- Restarting repeatedly from the same checkpoint with the same data order, which reproduces the hang.

Alternatives: lowering the learning rate or adding warmup restarts can stop the spike, but it slows the whole run and hides the bad batch. A z-loss on the logits, or a lower Adam beta2 with a higher epsilon, damps spikes in general but changes optimisation for every step. Running the attention softmax in fp32 adds precision but does nothing about logit growth itself. Choose the skip guard plus QK normalisation: it targets the actual cause and the one bad step, at almost no cost per step.

Why this is likely: the job page asks for training and debugging large models on many GPUs and nodes, and a first-hand NVIDIA Research Scientist report lists distributed training in the loop (job page plus candidate report, medium confidence).

</details>

<a id="q7"></a>

#### Q7. (Distributed training and efficiency, no AI, as at NVIDIA) Estimate the memory and compute to train a 14B-parameter video transformer on 93-frame 704 by 1280 clips, and choose a parallelism plan. State every assumption.

Round: Distributed training and efficiency. AI policy: Not allowed. Type: Concept plus code. Difficulty: Hard. Topic: Training memory, FLOPs, sharding.

<details>
<summary>Show answer</summary>

Task: Size optimizer state, activations and step time, then pick sharding and sequence parallelism.

What they grade: correct bytes per parameter, noticing that video sequence length makes attention dominate, and a plan that follows from the numbers.

Approach: Assumptions (not a description of any NVIDIA model): 40 layers, hidden size 5,120, bf16 weights with fp32 Adam, a VAE with 8 times spatial and 4 times temporal compression, and 2 by 2 patches.

Training state is 16 bytes per parameter (bf16 weight and gradient, fp32 master copy and two Adam moments), so 224 GB. Fully sharded across 64 GPUs that is 3.5 GB each, which is easy. Sequence length is the real problem: 24 latent frames of 44 by 80 patches is 84,480 tokens per clip. At that length, attention FLOPs are about 2.5 times the dense matmul FLOPs, so the usual 6 x parameters x tokens estimate undercounts compute by more than 3 times. One sample costs about 62 GPU-seconds on an H100 at 40% utilisation. Even with activation checkpointing that keeps only each layer's input, activations are about 34.6 GB per sample.

Plan: fully sharded data parallel for parameters and optimizer state; context (sequence) parallelism across 4 to 8 GPUs inside a node to split the 84k tokens, which cuts activations per GPU to 4 to 9 GB and keeps attention traffic on NVLink; activation checkpointing; and a flash-attention kernel so attention memory does not grow with the square of the sequence length.

Code:

```python
# Assumptions, not a description of any NVIDIA model: 14B dense transformer,
# 40 layers, hidden 5120, bf16 weights with fp32 Adam, 2x2 patches on the latent.
P, L, D = 14e9, 40, 5120
GPUS = 64

state_bytes = P * (2 + 2 + 4 + 4 + 4)        # bf16 weight + bf16 grad + fp32 master, m, v
per_gpu_state = state_bytes / GPUS           # fully sharded

frames, h, w = 93, 704, 1280                  # input clip
lat_f = 1 + (frames - 1) // 4                 # 4x temporal compression, first frame kept
tokens = lat_f * (h // 8 // 2) * (w // 8 // 2)   # 8x spatial VAE, then 2x2 patches

dense = 6 * P * tokens                        # forward + backward matmuls
attn = 12 * L * tokens ** 2 * D               # QK^T and AV, forward + backward
gpu_flops = 989e12 * 0.40                     # H100 bf16 dense peak at 40% MFU
sec_per_sample = (dense + attn) / gpu_flops

ckpt_act = L * tokens * D * 2                 # checkpoint only each layer's bf16 input

print(f"states {state_bytes/1e9:.0f} GB total, {per_gpu_state/1e9:.1f} GB/GPU on {GPUS}")
print(f"tokens/sample {tokens:,}; attention/dense flops {attn/dense:.1f}x")
print(f"{sec_per_sample:.0f} GPU-seconds/sample; checkpointed activations {ckpt_act/1e9:.1f} GB/sample")
assert round(state_bytes / 1e9) == 224 and round(per_gpu_state / 1e9, 1) == 3.5
assert tokens == 84_480 and round(attn / dense, 1) == 2.5
assert round(sec_per_sample) == 62 and round(ckpt_act / 1e9, 1) == 34.6
```

Verify: measure on 8 GPUs before scaling: peak memory per GPU, achieved FLOPs utilisation, and step time, then compare with the estimate. A gap larger than 30% means an assumption is wrong.

Alternatives: tensor parallelism splits each layer's weights and helps when parameters, not activations, limit memory; here it adds communication without fixing the sequence problem. Lower resolution or fewer frames in early training is the cheapest lever, with a progressive schedule up to full size.

Pitfalls:
- Forgetting attention FLOPs for long sequences.
- Spreading context parallelism across nodes, where the attention exchange becomes network-bound.

Why this is likely: the job page asks for training large models in multi-GPU and multi-node environments, and a first-hand NVIDIA research report lists distributed training as a topic (job page plus candidate report, medium confidence).

</details>

<a id="q8"></a>

#### Q8. (Distributed training and efficiency, no AI, as at NVIDIA) Distill a 35-step video sampler to 4 steps for faster inference. Choose the method, and design how you measure what quality is lost, especially for human motion.

Round: Distributed training and efficiency. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Distillation, few-step sampling, evaluation.

<details>
<summary>Show answer</summary>

Task: Cut inference cost by roughly 9 times in model calls while keeping human faces, hands and motion stable.

Approach: Start from what breaks first when steps drop: fine texture and temporal consistency, because a few large steps cannot follow curved paths. Candidate methods:
1. Progressive distillation: the student learns to match two teacher steps in one, halving steps per round (35 to about 18, 9, then 4 or 5). It is stable, but the rounds add training cost.
2. Consistency distillation: the student maps any point on a path straight to its end. It reaches 1 to 4 steps, and it can lose detail.
3. Distribution matching with an adversarial term: it gives sharp few-step samples but brings GAN instability and can drop modes.

Choose consistency distillation with a light adversarial loss on video features, and keep 4 steps rather than 1 so motion stays coherent. Train on the teacher's own trajectories with the same conditioning, including the classifier-free guidance scale baked into the student, which removes the extra unconditional pass and halves calls again.

Numbers: 35 steps with guidance is 70 model calls per clip; 4 distilled steps with guidance baked in is 4 calls, about 17 times fewer. If one call takes 1.5 seconds, a clip drops from about 105 seconds to about 6.

Measure the loss: a fixed prompt set sliced by content (close-up faces, hands, fast full-body motion, crowds, static scenes); automatic metrics for distribution quality, temporal flicker and prompt alignment; and a side-by-side human study against the teacher, reporting win, tie and loss rates per slice with confidence intervals. Ship only if no human-motion slice loses significantly.

Alternatives: smaller models or lower resolution cut cost without distillation but lose quality everywhere. Caching or skipping layers at some steps is cheaper to build and gives smaller speedups.

Risks: averages hiding failures on hands and fast motion; a learned evaluator that rewards sharpness and misses identity drift; students that copy teacher artifacts.

Why this is likely: the job page lists distillation, pruning and compression for faster inference, and NVIDIA said at GTC 2026 that recent Cosmos models removed layers for faster inference and lower GPU cost (job page plus NVIDIA forum post, medium confidence for the topic).

</details>

<a id="q9"></a>

#### Q9. (Distributed training and efficiency, no AI, as at NVIDIA) You must remove 10% of a video transformer's blocks for faster inference. Write the code that ranks blocks for removal, and explain how you would validate the pruned model.

Round: Distributed training and efficiency. AI policy: Not allowed. Type: Optimize. Difficulty: Medium. Topic: Layer pruning, inference efficiency.

<details>
<summary>Show answer</summary>

Task: Pick blocks to drop with cheap measurements, then prove that quality held.

What they grade: a measurable importance score, protecting fragile layers, and validation that includes temporal and human-specific checks alongside the average.

Approach: Run a calibration set of a few hundred clips across noise levels and record the hidden state entering and leaving each block. A block whose output is nearly the same direction as its input does little: score it as 1 minus the mean cosine similarity between input and output, and drop the lowest scores. Keep the first and last blocks, which usually matter more than the score suggests. Score at several noise levels and take the maximum per block, because a block can be idle at low noise and vital at high noise. After dropping, fine-tune briefly (a few thousand steps) with the original model as a teacher on the outputs, which recovers most of the loss.

Code:

```python
import numpy as np

def block_influence(hiddens):
    """hiddens: list of L+1 arrays (tokens, dim): input to block 0, then each block's output.
    Score = 1 - mean cosine(in, out). Low score: the block barely changes its input."""
    scores = []
    for a, b in zip(hiddens[:-1], hiddens[1:]):
        cos = (a * b).sum(-1) / (np.linalg.norm(a, axis=-1) * np.linalg.norm(b, axis=-1) + 1e-8)
        scores.append(float(1 - cos.mean()))
    return np.array(scores)

def layers_to_drop(scores, k, protect=(0,)):
    order = [i for i in np.argsort(scores) if i not in protect and i != len(scores) - 1]
    return sorted(order[:k])

rng = np.random.default_rng(0)
h = [rng.standard_normal((512, 64))]
for layer in range(8):
    scale = 0.02 if layer in (3, 5) else 1.0          # layers 3 and 5 are almost identity
    h.append(h[-1] + scale * rng.standard_normal((512, 64)))
s = block_influence(h)
assert layers_to_drop(s, 2) == [3, 5]
assert s[3] < 0.01 and s[0] > 0.1
print("n9 ok", np.round(s, 3))
```

Verify: the toy makes blocks 3 and 5 near identity and checks they are selected. On the real model, compare pruned and original on the same prompts and seeds: distribution quality, a temporal flicker score, and a side-by-side human study on faces, hands and fast motion. Measure the speedup end to end, since attention kernels and memory bandwidth decide whether a 10% cut in blocks gives anything close to a 10% cut in latency.

Alternatives: width pruning (heads or MLP channels) keeps depth but needs kernel-friendly shapes to speed anything up; quantization to 8 bits often gives more speed for less quality risk and combines with pruning; distillation into a smaller model gives the largest gain at the highest training cost.

Pitfalls:
- Scoring at one noise level only.
- Reporting parameter reduction instead of measured latency.

Why this is likely: the job page names pruning among its efficiency methods, and NVIDIA said at GTC 2026 that recent Cosmos models removed layers for faster inference (job page plus NVIDIA forum post, medium confidence for the topic).

</details>

### Evaluation and human video quality

<a id="q10"></a>

#### Q10. (Research deep dives, no AI, as at NVIDIA) Design a side-by-side human evaluation that decides whether a new model generates better human video than the current one, and say how a learned evaluator fits in.

Round: Research deep dives. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Human evaluation, statistics, learned evaluators.

<details>
<summary>Show answer</summary>

Task: Turn "looks better" into a decision with a known error rate.

What they grade: a sound protocol, the right statistic, enough samples, and knowing where a learned evaluator can and cannot replace people.

Approach: Prompts: 300 drawn from real use cases, sliced by content (faces, hands, full-body motion, interactions with objects, multiple people). Generate both models with the same prompt and seed policy. Raters see two clips side by side in random left and right order and pick better, worse or tie on three questions asked separately: visual quality, motion realism and prompt adherence. Asking one overall question hides which property changed. Each pair gets 3 raters; track agreement and drop raters who fail planted checks (a clearly broken clip).

Statistic: exclude ties and report the win rate with a Wilson interval, plus the tie rate. In the example below, 560 wins and 440 losses give a 56.0% win rate with a 95% interval of 52.9% to 59.0%, so the preference is real. To detect a 55% win rate against a coin flip at 80% power, you need about 782 non-tie comparisons, so plan for more raw ratings if ties are common.

Code:

```python
import math

def wilson(wins, n, z=1.96):
    p = wins / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half

def n_needed(p_alt, p0=0.5, z_a=1.96, z_b=0.84):
    """Non-tie comparisons needed to tell p_alt from a coin flip (two-sided 5%, 80% power)."""
    return math.ceil(((z_a * math.sqrt(p0 * (1 - p0)) + z_b * math.sqrt(p_alt * (1 - p_alt))) / (p_alt - p0)) ** 2)

# 1,200 side-by-side ratings: new model wins 560, loses 440, ties 200
wins, losses = 560, 440
lo, hi = wilson(wins, wins + losses)
print(f"win rate {wins/(wins+losses):.3f}, 95% CI {lo:.3f} to {hi:.3f}")
assert lo > 0.5                                   # significant preference, ties excluded
assert n_needed(0.55) == 782
```

Learned evaluator: train or adopt a model that predicts these human preferences, check its agreement with held-out human labels per slice, then use it for fast daily comparisons and for choosing which pairs humans should see. People stay the final judge for launches, because learned evaluators drift and can be gamed by sharpness.

Verify: re-run 10% of pairs to measure rater consistency, and check that the position (left or right) does not predict the vote.

Alternatives: absolute 1 to 5 scores are easy to collect but noisy across raters; Elo across many models suits leaderboards rather than a two-model decision.

Pitfalls:
- Cherry-picked prompts.
- Reporting only the aggregate when one slice, such as hands, got worse.

Why this is likely: the job page asks for side-by-side evaluation and artifact diagnosis, and NVIDIA announced a learned evaluator for Cosmos at GTC 2026 (job page plus NVIDIA forum post, medium confidence for the topic).

</details>

<a id="q11"></a>

#### Q11. (Research deep dives, no AI, as at NVIDIA) Users report flicker in generated human video, but the automatic quality score did not move. Build a temporal stability metric, show what it catches, and say where it fails.

Round: Research deep dives. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Temporal metrics, artifact diagnosis.

<details>
<summary>Show answer</summary>

Task: Measure frame-to-frame instability separately from per-frame quality.

What they grade: a metric that matches the artifact, a test that proves it, and honesty about its blind spots.

Approach: Per-frame metrics, and distribution metrics computed on single frames, cannot see flicker, because every frame can look fine alone. Start simple: the temporal second difference `x[t+1] - 2 x[t] + x[t-1]` is zero for static content and for brightness changing at a constant rate, and large for jitter that alternates frame to frame. Its mean energy is a cheap flicker score. The tests below confirm a static clip and a slow fade score near zero and an alternating flicker scores high.

Its blind spot is motion: a person walking changes pixels too, and acceleration produces a second difference that is real motion, not flicker. The stronger version warps frame t onto frame t+1 with optical flow and measures the error only where flow is reliable (outside occlusions), which separates motion from instability. For humans, add identity stability (face-embedding similarity across frames) and keypoint jitter (high-frequency energy in tracked pose keypoints), because faces that subtly change identity and hands that jitter are the artifacts users notice.

Code:

```python
import numpy as np

def flicker_score(video):
    """video: (F, H, W) in [0, 1]. Mean energy of the temporal second difference.
    Zero for static frames and constant-speed brightness change; high for frame-to-frame jitter."""
    d2 = video[2:] - 2 * video[1:-1] + video[:-2]
    return float(np.mean(d2 ** 2))

F, H, W = 16, 8, 8
static = np.full((F, H, W), 0.5)
ramp = np.linspace(0.2, 0.8, F)[:, None, None] * np.ones((F, H, W))     # slow fade
jitter = static + 0.05 * (np.arange(F) % 2)[:, None, None]              # alternating flicker
assert flicker_score(static) == 0.0
assert flicker_score(ramp) < 1e-20
assert flicker_score(jitter) > 0.009
print("n11 ok", flicker_score(jitter))
```

Verify: score real videos (which should score low), then add synthetic flicker at known strengths and confirm the score rises steadily with strength. Finally, check rank correlation with human flicker ratings on 200 clips before you trust it for model selection.

Alternatives: video-level feature distances capture motion statistics but give one number per set, not per clip, so they cannot find which clips flicker. Flow-warped photometric error separates motion from flicker, but it costs an optical-flow pass per frame pair and fails at occlusions and fast motion where flow is wrong. A learned temporal evaluator can match human ratings best but needs labelled flicker data and can be gamed. The second-difference score comes first because it is cheap and per clip, so it finds the bad clips today; flow warping becomes the production metric once its occlusion masks are checked against human ratings.

Pitfalls:
- Optimising the metric directly, which rewards frozen video. Pair it with a motion-amount measure.
- One global score that hides face-only flicker.

Why this is likely: the job page names temporal stability and artifact diagnosis from evaluation results as core work (job page, medium confidence for the topic).

</details>

<a id="q12"></a>

#### Q12. (Research deep dives, no AI, as at NVIDIA) Design a benchmark that scores world foundation models for physical AI, with separate domain and quality scores, and explain how you would keep it from being gamed.

Round: Research deep dives. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Benchmarks, world models, evaluation design.

<details>
<summary>Show answer</summary>

Task: A benchmark that tells robotics and driving teams which model to post-train for their task.

Approach: Two families of scores, reported separately.
1. Quality: visual fidelity, temporal consistency, and prompt or condition adherence, each with a metric checked against human ratings.
2. Domain: does the world behave correctly for the target use? Object permanence (things do not vanish behind occluders), contact and collision (hands do not pass through objects), physics plausibility (dropped objects fall), action following (a commanded robot arm motion happens), and multi-view consistency for driving.

Cases: about 1,000 conditioning inputs across domains (driving, manipulation, humans, smart spaces), each with a checkable property. Many domain checks can be automatic: track objects with a detector and test permanence; run pose estimation and check contacts; compare with a simulator rollout for the same initial state where one exists.

Numbers: 1,000 cases by 4 seeds is 4,000 generations per model. At about 1 minute per clip on one GPU that is roughly 67 GPU-hours per model, cheap enough to run on every candidate checkpoint.

Alternatives: one blended score is easy to rank but hides trade-offs, and teams need different trade-offs. Purely human evaluation is the gold standard but too slow to run per checkpoint, so humans calibrate the automatic checks instead.

Risks and anti-gaming: keep a private held-out split and rotate it; publish per-category scores next to the average; report seed variance; check that automatic detectors work on generated video (they were trained on real video) by spot-checking with people.

Verify: the benchmark should rank models the same way as a downstream test, such as policy success after training on each model's synthetic data. If it does not, the benchmark measures the wrong thing.

Why this is likely: NVIDIA's own Cosmos-Predict2 research page reports benchmark results with domain and quality scores, and the job page asks for evaluation work tied to the team's models (NVIDIA research page plus job page, medium confidence for the topic).

</details>

### Research depth

<a id="q13"></a>

#### Q13. (Research deep dives, no AI, as at NVIDIA) Pick a published method for motion or pose conditioning and explain how you would apply it to the team's human-video problem: what you would change, how you would test it, and what is likely to break.

Round: Research deep dives. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Applying research, conditioning, failure analysis.

<details>
<summary>Show answer</summary>

Task: Show you can move from a paper's setting to this team's setting with a plan and honest risks.

Approach: Choose a method you know deeply, for example pose-sequence conditioning through a lightweight adapter that adds 2D or 3D skeleton features to the video model's tokens, trained while the base model stays frozen. Then walk through four steps.
1. Gap analysis: the paper probably used single-person, front-facing, short clips at low resolution. The team needs long clips, many people, occlusion, interaction with objects and high resolution. Each gap is a risk.
2. Adaptation: condition in the latent space at the model's temporal compression rate (one pose per latent frame, summarising 4 input frames); add a confidence channel so missing or occluded joints do not force wrong limbs; train with dropout on the condition so the model still works without pose.
3. Experiments, cheapest first: a 1-day run on a small model to test the conditioning path; a pose-following metric (run a pose estimator on the output and compare keypoints); then the full model with side-by-side human evaluation against the unconditioned baseline.
4. What breaks: identity drift over long clips, because pose fixes the motion but not the face; hands, because 2D skeletons barely describe fingers; contact, because a skeleton says nothing about what the hand touches; and estimator errors in the training labels, which the model learns as truth.

Numbers: pose-following error should fall clearly (for example a 30% drop in keypoint error) with no loss in side-by-side quality on unconditioned prompts. Otherwise the adapter is hurting the base model.

Alternatives: dense conditioning (depth or segmentation video) gives stronger control but needs dense inputs at inference; text-only motion description needs no extra input but gives weak control.

Risks: overfitting to the pose estimator's style; leakage when evaluation clips share subjects with training clips.

Why this is likely: candidate reports collected for NVIDIA AI Research Scientist roles describe being asked to apply a published method to a problem the team was working on, and the job page centres on human appearance and motion (aggregator plus job page, medium confidence).

</details>

<a id="q14"></a>

#### Q14. (Research deep dives, no AI, as at NVIDIA) Real video of people touching and manipulating objects is scarce and hard to label. Design how you would use synthetic data to improve contact and motion realism without making the model look synthetic.

Round: Research deep dives. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Synthetic data, sim-to-real, human motion.

<details>
<summary>Show answer</summary>

Task: Get the benefits of exact labels from simulation while keeping the real-video look.

Approach: Use synthetic data for what it gives exactly (contact points, object poses, physically valid trajectories) and real data for appearance.
1. Generate rendered clips of digital humans interacting with objects in a simulator, with exact labels: hand and object poses, contact masks, depth.
2. Use the labels as conditioning (contact masks, pose and depth sequences), so the renders shape structure while the pixels the model learns come from real video. A transfer-style model can turn the structure into photoreal video, or the structure can condition training on real clips with estimated labels.
3. Mix data carefully: mostly real clips, with synthetic structure-conditioned clips as a minority, and a domain tag so the model learns which style is which.
4. Use the simulator as an evaluator: for a given initial state, compare generated contact events with the simulated ones.

Numbers: if real clips with good hand and object labels number around 50,000 and the simulator can make a million, keep synthetic samples to about 20 to 30% of each batch at first. Then measure whether contact metrics improve while the realism score on real-only prompts holds. Raise the share only if both hold.

Alternatives: training directly on synthetic pixels is simplest and teaches the rendered look; domain randomisation (varied lighting, textures) narrows the gap but rarely closes it for human skin and cloth; labelling more real video gives the best data at the highest cost.

Risks: simulator physics that is wrong in a consistent way (the model learns the error); a style leak where synthetic artifacts appear in real-style outputs; contact metrics that rely on estimators trained on real video and fail on generated video.

Verify: a held-out real test set of interactions rated by people on contact plausibility, plus automatic interpenetration checks, compared with and without synthetic data at the same compute.

Why this is likely: the job page mentions sim-to-real for human motion and contact, and NVIDIA's GTC 2026 developer post centred on synthetic data for physical AI with Cosmos (job page plus NVIDIA forum post, medium confidence for the topic).

</details>

<a id="q15"></a>

#### Q15. (Hiring manager interview, no AI, as at NVIDIA) Your experiment improved human motion quality in a 2-week research run. What does it take to turn it into a production checkpoint and training recipe that other teams can rely on?

Round: Hiring manager interview. AI policy: Not allowed. Type: Design. Difficulty: Medium. Topic: Research to production, reproducibility.

<details>
<summary>Show answer</summary>

Task: Show that you can harden a research win so it survives scale, other people, and time.

Approach: Five steps.
1. Confirm the win is real: re-run with 3 seeds and compare with a baseline trained with the same compute. Check that the human-evaluation gain holds on a fresh prompt set the change was never tuned on.
2. Reduce the change to the minimum: remove changes that do not contribute (an ablation per component) so the recipe has fewer moving parts.
3. Make it reproducible: pin data manifests by hash, code by commit, config in one file, container image, and random seeds. A colleague should get the same numbers from one command.
4. Scale test: run at production size for long enough to see instabilities (loss spikes often show up only past 10,000 steps), and confirm throughput and memory at the target GPU count.
5. Ship with guards: an evaluation suite that runs on every checkpoint (quality, temporal stability, human slices, safety filters), a model card with known failure cases, and a rollback path to the previous checkpoint.

Numbers: if the research run used 64 GPUs for 2 weeks (about 21,500 GPU-hours) and production training uses 1,024 GPUs, one wasted production week costs about 172,000 GPU-hours. That is why steps 1 and 2 are cheap insurance.

Alternatives: handing over the notebook and config is fast and usually fails at scale; rebuilding the change inside the production codebase from the start is safest but slows research. A middle path is to develop in a fork of the production trainer.

Risks: gains that came from a data change nobody wrote down; evaluation prompts that leaked into tuning; a dependency upgrade that changes numerics.

Verify: a second engineer reproduces the headline number from the recipe alone before it is merged.

Why this is likely: the job page describes hardening research into production checkpoints and recipes and partnering with data, platform and product engineering (job page, medium confidence for the topic).

</details>

<a id="q16"></a>

#### Q16. (Research presentation, no AI, as at NVIDIA) Give a research talk on one generative-model improvement you made, and defend it as the team interrupts: why it works, what you tried that failed, and the exact implementation choices.

Round: Research presentation. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Research communication, depth.

<details>
<summary>Show answer</summary>

Task: A 45 to 60 minute talk, often at the onsite, with questions that go down to the code.

What they grade: a clear problem and claim, evidence that supports the claim, depth when pushed on any detail, and judgment about what you would do next.

Approach: Build the talk around one claim, for example "conditioning on X cut identity drift in long clips by Y%". Structure:
1. Problem and why it matters (2 slides): show the failure on real samples.
2. Idea and why it should work (2 to 3 slides): the intuition, then the maths only where needed.
3. Implementation (2 to 3 slides): architecture change, training details, compute. Expect questions here: why this layer, this loss weight, this schedule.
4. Evidence (3 to 4 slides): baselines with equal compute, ablations removing each part, automatic metrics and human evaluation, and seed variance. Show failure cases too.
5. What did not work (1 slide): two ideas you tried and why they failed. This builds trust fast.
6. Next steps (1 slide): what you would do on this team's models.

Prepare for the questions that sink talks: "is the baseline tuned as well as yours?", "how many seeds?", "what does it cost at inference?", "show me a failure", "what exactly is in this tensor?". Keep backup slides with the training config, data details and extra samples.

Numbers: have 5 to 8 figures ready without notes, such as metric changes with intervals, compute used, dataset size, inference cost, and human-evaluation win rate.

Pitfalls:
- A survey of many projects instead of depth on one.
- Videos that do not play on the room's setup; bring a local copy.
- Claiming credit for a team result without saying which part was yours.

Follow-ups: how the method would interact with distillation or pruning, and how it scales with model size.

Why this is likely: a first-hand NVIDIA Research Scientist candidate reported a research presentation, and aggregated AI Research Scientist reports describe talks of 45 to 60 minutes with deep questions (candidate report plus aggregator, medium confidence).

</details>

<a id="q17"></a>

#### Q17. (Culture and behavioral, no AI, as at NVIDIA) The team values using agentic workflows and AI coding companions to speed up research. How do you use them, and how do you check their output before it touches a training run?

Round: Culture and behavioral. AI policy: Not allowed. Type: Behavioral. Difficulty: Medium. Topic: AI-assisted research, verification.

<details>
<summary>Show answer</summary>

Task: Show real use with discipline, through a specific example.

What they grade: concrete practice, a verification habit that catches real errors, and judgment about what to keep in your own hands.

Approach: Answer with one story and then your rules. Example shape: "I used an assistant to write a multi-node evaluation harness for side-by-side clips. It produced working code in an hour instead of a day. My test on a known pair of clips showed it sampled frames with an off-by-one in the clip window and silently dropped the last frame of every clip, which made temporal scores look better. I added tests for the boundaries and a check against a reference implementation, then rolled it out."

Rules to state:
1. Delegate scaffolding, plotting, data conversion, launch scripts and test writing. Keep loss functions, masking, data splits and metric definitions in your own hands, or review them line by line, because their bugs are silent.
2. Every generated piece gets a test with a known answer before use: a tiny overfit run for training code, a hand-computed case for metrics, a leakage test for splits.
3. Diffs stay small and you can explain every line. Check every API against the docs before accepting it, because invented functions are common.
4. For agentic workflows (for example, an agent that launches ablation sweeps), cap compute per run and require a human check before anything over a set GPU-hour budget.

Close with a number: roughly how much time it saves you, and one class of bug it introduced that you now test for.

Pitfalls:
- Saying you avoid these tools, when the job page lists them as a plus.
- Using them during the interview: NVIDIA's hiring page bans unapproved tools in interviews.

Verify: be ready for "show me the test you would write" for one delegated piece.

Why this is likely: the job page lists experience with agentic workflows and AI coding companions as a way to stand out, and NVIDIA's culture interview was described by one candidate as fairly technical (job page plus candidate report, medium confidence).

</details>

## Prep checklist

- [ ] Ask the recruiter which rounds you will get, whether there is a coding screen, and the format of the research talk.
- [ ] Rehearse a 45-minute research talk on one project twice with hostile questions, with backup slides for configs, data and failures.
- [ ] Do three timed ML debugging drills on given PyTorch code without AI: a diffusion step, an attention mask, a data loader.
- [ ] Implement a flow-matching loss and an Euler sampler from memory, with a test that catches a flipped sign.
- [ ] Do two binary search and two sliding window problems with your own tests, in case the screen uses them.
- [ ] Compute training memory, sequence length and FLOPs for a large video model on paper, including attention.
- [ ] Prepare one debugging story from a real multi-GPU run (a hang, a divergence) with the evidence that found it.
- [ ] Prepare a distillation or pruning plan with how you would measure quality lost on human-motion slices.
- [ ] Design a side-by-side human study with a sample-size calculation and a learned-evaluator check.
- [ ] Read NVIDIA's Cosmos research pages and recent posts, and pick one published method to apply to human video.
- [ ] Prepare one story about using AI coding tools at work and the test that caught their mistake.

## Sources

- https://www.nvidia.com/en-us/about-nvidia/careers/how-we-hire/
- https://www.glassdoor.com/Interview/NVIDIA-Research-Scientist-Interview-Questions-EI_IE7633.0,6_KO7,25.htm
- https://www.interviewquery.com/interview-guides/nvidia-research-scientist
- https://www.datainterview.com/blog/nvidia-ai-researcher-interview (prep guide, medium-low confidence)
- https://dev.to/kevin2023code/nvidia-interview-process-2026-what-87-reports-show-29c0
- https://www.calibrd.com/interview-prep/nvidia-interview (prep guide)
- https://research.nvidia.com/labs/dir/cosmos-predict2
- https://forums.developer.nvidia.com/t/synthetic-data-is-having-a-moment-at-gtc-2026/364214
- https://developer.nvidia.com/blog/develop-custom-physical-ai-foundation-models-with-nvidia-cosmos-predict-2
- https://github.com/liquidslr/leetcode-company-wise-problems (crowd-reported practice tags only)
- https://github.com/NVDLI/generative-ai-with-diffusion-models
- https://nvidia-cosmos.github.io/cosmos-cookbook/
