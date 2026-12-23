# NVIDIA: Senior Software Engineer, Local AI

Likely interview questions based on the public job listing, public hiring guides, and candidate reports. These are estimates, not real or leaked questions.

## Likely interview loop (estimate)

No public candidate report covers the Local AI team. This loop combines NVIDIA's official hiring page, recent first-hand reports from senior software engineers and senior system software engineers on other NVIDIA teams, and the team's public work on TensorRT for RTX and llama.cpp. NVIDIA says the process differs by team, so confirm the rounds with the recruiter.

1. Recruiter screen (20 to 30 minutes, phone or video). Background, level and team fit. AI: not relevant.
2. Technical screen (about 45 minutes, live in a shared editor or HackerRank). Recent senior reports describe a multi-part parsing problem, or an easy-to-medium algorithm problem plus a code review, and one senior system report had short coding in both Python and C++. AI: not allowed.
3. Hiring manager round (30 to 60 minutes, video). A deep dive into projects you owned, your share of the work and your design choices, plus behavioral questions. AI: not allowed.
4. C and C++ fundamentals (45 to 60 minutes). From-scratch work without the standard library in some reports: string handling, a hash map, pointers, memcpy and memmove, sometimes made thread safe. AI: not allowed.
5. Onsite problem solving (45 to 60 minutes). One medium problem, or a simple computation that escalates to streaming, SIMD and cache behavior. NVIDIA requires an in-person onsite before an offer, so expect a whiteboard or an NVIDIA laptop for at least one round. AI: not allowed.
6. Architecture and design (45 to 60 minutes). Design tied to the team's own project. For Local AI the natural topic is on-device inference: fitting models on RTX PCs, engine builds on the user's GPU, and multi-GPU desktops. AI: not allowed.
7. Inference optimization deep dive (45 to 60 minutes, may merge with the design round). Quantization choices and accuracy checks, memory budgets, profiling a slow token loop. AI: not allowed.
8. Behavioral round and Insider Chat. Ownership and work with partners and open-source projects, plus an optional 15 minute Insider Chat that does not affect the decision. AI: not allowed.

NVIDIA's hiring page says that using unapproved outside tools such as ChatGPT during the interview leads to disqualification, so every question below is marked no AI. Two questions are classic algorithm problems, because recent senior reports still show one easy-to-medium problem at the screen and one medium problem at the onsite. The domain topics in rounds 6 and 7 come from the job page and the team's public work, not from a candidate report.

## Questions and answers

### Question index

| # | Question | Type | Round | AI policy | Difficulty |
|---|---|---|---|---|---|
| [Q1](#q1) | Implement an LRU cache for compiled inference engines with a byte budget, O(1) get and... | Classic algorithm | Onsite problem solving | Not allowed | Medium |
| [Q2](#q2) | A model export tool writes repeated layer names as k[text]. Decode them in C++, with a... | Classic algorithm | Technical screen | Not allowed | Medium |
| [Q3](#q3) | Build a token-to-id vocabulary map in C++ with open addressing and no standard... | Build | C and C++ fundamentals | Not allowed | Medium |
| [Q4](#q4) | Write memmove from scratch for tensor buffers that may overlap, with word-sized copies... | Build | C and C++ fundamentals | Not allowed | Medium |
| [Q5](#q5) | Parse this GGUF-style model header from an untrusted byte buffer, with bounds checks... | Build | Technical screen | Not allowed | Medium |
| [Q6](#q6) | An AI assistant wrote this C++ weights loader. Review it as a pull request: find every... | Review | C and C++ fundamentals | Not allowed | Medium |
| [Q7](#q7) | This INT4 dequantization function produces garbage weights. Find the bugs against the... | Debug | C and C++ fundamentals | Not allowed | Medium |
| [Q8](#q8) | The bounded queue between the tokenizer and decode threads hangs at shutdown and... | Debug | Onsite problem solving | Not allowed | Hard |
| [Q9](#q9) | Compute the running mean and variance of activations streamed in chunks. Fix the given... | Optimize | Onsite problem solving | Not allowed | Medium |
| [Q10](#q10) | This per-token trace shows a local 8B model at 56 tokens per second while the GPU is... | Trace debug | Inference optimization deep dive | Not allowed | Hard |
| [Q11](#q11) | Will a 27B dense model run on a 16 GB RTX GPU with an 8K context? Do the memory math... | Design | Architecture and design | Not allowed | Hard |
| [Q12](#q12) | Design how an app builds and caches inference engines on the user's own GPU, so first... | Design | Architecture and design | Not allowed | Hard |
| [Q13](#q13) | Choose between INT4 AWQ, FP8 and NVFP4 for a local 8B model, and design the accuracy... | Concept plus code | Inference optimization deep dive | Not allowed | Medium |
| [Q14](#q14) | A desktop has two RTX GPUs over PCIe and no NVLink. Choose between tensor parallel and... | Design | Architecture and design | Not allowed | Hard |
| [Q15](#q15) | Estimate the decode speedup from multi-token prediction drafts and choose the draft... | Concept plus code | Inference optimization deep dive | Not allowed | Medium |
| [Q16](#q16) | Walk me through an inference optimization you owned and landed in a project other... | Behavioral | Hiring manager round | Not allowed | Medium |

### Coding: classic rounds (no AI, as at NVIDIA)

<a id="q1"></a>

#### Q1. (Onsite problem solving, no AI) Implement an LRU cache for compiled inference engines with a byte budget, O(1) get and put, and a hand-built list instead of std::list.

Round: Onsite problem solving. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Hash map, doubly linked list, cache eviction.
Related practice: [LRU Cache](https://leetcode.com/problems/lru-cache/) (Medium), [Top K Frequent Elements](https://leetcode.com/problems/top-k-frequent-elements/) (Medium).

Given spec:

```text
class EngineCache {
 public:
  explicit EngineCache(size_t budget_bytes);
  int  get(const std::string& key);                           // engine id, or -1 on a miss
  bool put(const std::string& key, size_t bytes, int engine_id);  // false if bytes > budget
};
// Keys look like model|gpu_arch|precision, e.g. "llama8b|sm89|fp8".
// Engines differ in size; put evicts least recently used entries until the new one fits.
// get and put must be O(1). No std::list: build the list yourself.
```

<details>
<summary>Show answer</summary>

Task: Build `EngineCache(budget_bytes)` with `get(key)` and `put(key, bytes, engine_id)`. Keys look like `model|gpu_arch|precision`. Engines differ in size, so `put` evicts least recently used entries until the new one fits.

What they grade: O(1) operations with pointer surgery you write yourself, correct eviction order under a byte budget, and the edge cases (an update of an existing key, an entry larger than the whole budget).

Approach: A hash map from key to node, plus a doubly linked list ordered from most to least recently used. Two sentinel nodes remove the empty-list special cases, so `unlink` and `push_front` are four pointer writes each. `get` moves the node to the front. `put` first removes an existing entry with the same key (its bytes no longer count), then evicts from the tail while `used + bytes > budget`, then inserts at the front. An entry larger than the budget is refused up front, because otherwise the loop would evict everything and still not fit.

Each operation is O(1) on average, and eviction is amortized O(1) because every node is evicted at most once. Memory is one node per engine plus the map.

Alternatives: `std::list` with iterators stored in the map is the usual production answer and is just as fast; the round asks for the hand-built list to see the pointer work. A clock (second chance) cache gives up exact LRU order for no list writes on `get`, which helps when many threads read the cache.

Code:

```cpp
#include <cassert>
#include <cstdio>
#include <string>
#include <unordered_map>

struct Node { std::string key; size_t bytes; int engine_id; Node* prev; Node* next; };

class EngineCache {
 public:
  explicit EngineCache(size_t budget) : budget_(budget) { head_.next = &tail_; tail_.prev = &head_; }
  ~EngineCache() { for (auto& kv : map_) delete kv.second; }
  int get(const std::string& key) {                 // engine id, or -1 on a miss
    auto it = map_.find(key);
    if (it == map_.end()) return -1;
    unlink(it->second); push_front(it->second);
    return it->second->engine_id;
  }
  bool put(const std::string& key, size_t bytes, int engine_id) {
    if (bytes > budget_) return false;
    auto it = map_.find(key);
    if (it != map_.end()) { used_ -= it->second->bytes; unlink(it->second); delete it->second; map_.erase(it); }
    while (used_ + bytes > budget_) evict_lru();
    Node* n = new Node{key, bytes, engine_id, nullptr, nullptr};
    push_front(n); map_[key] = n; used_ += bytes;
    return true;
  }
  size_t used() const { return used_; }
  size_t size() const { return map_.size(); }
 private:
  void unlink(Node* n) { n->prev->next = n->next; n->next->prev = n->prev; }
  void push_front(Node* n) { n->next = head_.next; n->prev = &head_; head_.next->prev = n; head_.next = n; }
  void evict_lru() { Node* n = tail_.prev; unlink(n); used_ -= n->bytes; map_.erase(n->key); delete n; }
  size_t budget_, used_ = 0;
  Node head_{}, tail_{};
  std::unordered_map<std::string, Node*> map_;
};

int main() {
  EngineCache c(100);
  assert(c.put("llama8b|sm89|fp8", 60, 1));
  assert(c.put("phi4|sm89|int4", 30, 2));
  assert(c.get("llama8b|sm89|fp8") == 1);          // now the most recent
  assert(c.put("qwen|sm89|int4", 30, 3));           // 120 > 100, so phi4 (LRU) goes
  assert(c.get("phi4|sm89|int4") == -1 && c.used() == 90);
  assert(c.put("llama8b|sm89|fp8", 70, 4));         // update in place: 30 + 70 = 100
  assert(c.used() == 100 && c.size() == 2 && c.get("llama8b|sm89|fp8") == 4);
  assert(!c.put("huge", 101, 5) && c.size() == 2);  // larger than the budget
  std::puts("q1 ok");
}
```

Verify: eviction order after a `get`, an update that changes size, an exact fit at the budget, and an oversized entry that leaves the cache unchanged. Run it under AddressSanitizer to catch a missed `delete` or a use after free.

Pitfalls: subtract the old size when a key is updated; remove the old copy of the key before evicting anything; keep the key in the node too, so eviction can erase the map entry.

Follow-ups: make it safe for concurrent readers (one mutex first, then sharded maps); persist the cache index to disk so engines survive an app restart.

Why this is likely: a recent first-hand senior software engineer report at NVIDIA describes building a hash map without the standard library in an onsite round, and LRU Cache is second only to Number of Islands on the crowd-reported NVIDIA LeetCode lists for the last three and six months (medium confidence for the format, low for the exact problem; the engine framing is ours).

</details>

<a id="q2"></a>

#### Q2. (Technical screen, no AI) A model export tool writes repeated layer names as k[text]. Decode them in C++, with a cap on the output size so a hostile file cannot exhaust memory.

Round: Technical screen. AI policy: Not allowed. Type: Classic algorithm. Difficulty: Medium. Topic: Stack, string parsing, input limits.
Related practice: [Decode String](https://leetcode.com/problems/decode-string/) (Medium), [Restore IP Addresses](https://leetcode.com/problems/restore-ip-addresses/) (Medium).

Given spec:

```text
bool decode(const std::string& s, size_t max_out, std::string& out);
// k[text] repeats text k times; k may have several digits; patterns nest.
// decode("2[blk.ffn,]", ...) -> "blk.ffn,blk.ffn,"
// decode("3[a2[c]]", ...)    -> "accaccacc"
// Return false on malformed input, or when the output would pass max_out bytes.
// The input comes from user-downloaded model files, so treat it as hostile.
```

<details>
<summary>Show answer</summary>

Task: `decode("2[blk.ffn,]", max_out, out)` gives `blk.ffn,blk.ffn,`. Patterns nest, as in `3[a2[c]]`, which gives `accaccacc`. Return false on malformed input or when the output would pass `max_out` bytes.

What they grade: a correct stack-based parser, multi-digit counts, nesting, malformed input, and the size cap, which is the part that matters for files downloaded by users.

Approach: Keep a stack of string buffers and a parallel stack of counts. Digits build the pending count. `[` pushes the count and a fresh buffer. `]` pops the inner buffer and appends it to the parent `count` times. Any other character goes into the current buffer. Malformed input is a digit not followed by `[`, a `]` with no open bracket, or brackets left open at the end.

The cap: `9[9[9[9[9[9[9[9[x]]]]]]]]` is 25 bytes and expands to 43 million characters. Before each repeat, check `times > (max_out - parent.size()) / inner.size()`, which is the overflow-safe form of `parent + times * inner > max_out`. Because every buffer stays under the cap, peak memory is at most the nesting depth times `max_out`.

Alternatives: recursion is shorter but a deeply nested file can overflow the call stack, so the explicit stack is safer for untrusted input. Computing the decoded length in a first pass, then writing in a second, avoids reallocations but parses twice.

Code:

```cpp
#include <cassert>
#include <cstdio>
#include <string>
#include <vector>

bool decode(const std::string& s, size_t max_out, std::string& out) {
  std::vector<std::string> bufs(1);
  std::vector<size_t> counts;
  size_t k = 0; bool have_k = false;
  for (char ch : s) {
    if (ch >= '0' && ch <= '9') {
      k = k * 10 + (ch - '0'); have_k = true;
      if (k > max_out) return false;
    } else if (ch == '[') {
      if (!have_k) return false;
      counts.push_back(k); bufs.emplace_back(); k = 0; have_k = false;
    } else if (ch == ']') {
      if (have_k || counts.empty()) return false;
      std::string inner = std::move(bufs.back()); bufs.pop_back();
      size_t times = counts.back(); counts.pop_back();
      if (!inner.empty() && times > (max_out - bufs.back().size()) / inner.size()) return false;
      for (size_t i = 0; i < times; ++i) bufs.back() += inner;
    } else {
      if (have_k) return false;                     // digits must be followed by '['
      bufs.back() += ch;
      if (bufs.back().size() > max_out) return false;
    }
  }
  if (have_k || !counts.empty()) return false;
  out = std::move(bufs[0]);
  return true;
}

int main() {
  std::string o;
  assert(decode("3[a]2[bc]", 100, o) && o == "aaabcbc");
  assert(decode("3[a2[c]]", 100, o) && o == "accaccacc");
  assert(decode("2[blk.ffn,]", 100, o) && o == "blk.ffn,blk.ffn,");
  assert(decode("12[x]", 100, o) && o.size() == 12);
  assert(decode("0[a]b", 100, o) && o == "b");
  assert(!decode("9[9[9[9[9[9[9[9[x]]]]]]]]", 1000000, o));
  assert(!decode("3a", 100, o) && !decode("[a]", 100, o) && !decode("2[a", 100, o) && !decode("a]", 100, o));
  std::puts("q2 ok");
}
```

Verify: the samples above, a count of zero, multi-digit counts, every malformed shape, and the expansion bomb with a 1 MB cap.

Pitfalls: accumulate multi-digit counts; check the cap before each repeat, while memory is still free; use the division form of the check so `times * inner.size()` cannot overflow.

Follow-ups: stream the output to a file; report the byte offset of the first malformed character.

Why this is likely: recent first-hand senior reports at NVIDIA describe an easy-to-medium algorithm problem at the screen and string problems without the standard library, and Decode String appears in the crowd-reported NVIDIA lists for the last three months (medium confidence for the format, low for the exact problem; the cap is our twist for files users download).

</details>

### Coding: C and C++ fundamentals (no AI, as at NVIDIA)

<a id="q3"></a>

#### Q3. Build a token-to-id vocabulary map in C++ with open addressing and no standard library containers: insert, lookup, erase and resize.

Round: C and C++ fundamentals. AI policy: Not allowed. Type: Build. Difficulty: Medium. Topic: Hash table, open addressing, memory ownership.

Given spec of the existing code:

```text
// Tokenizer loads a vocabulary of up to 256,000 UTF-8 tokens at startup.
// Lookup by string happens on every encode call; erase happens when a user
// removes added tokens. No std::unordered_map, std::string or std::vector.
class VocabMap {
 public:
  void put(const char* key, int32_t id);          // insert or overwrite
  bool get(const char* key, int32_t* out) const;  // false if missing
  bool erase(const char* key);                    // false if missing
  size_t size() const;
};
// Keys are NUL-terminated and owned by the caller; the map must copy them.
// Target: load factor at most 0.7, capacity a power of two.
```

<details>
<summary>Show answer</summary>

Task: Implement the class with linear probing, tombstones for erase, and resizing, and manage key memory without leaks.

What they grade: probing that terminates, correct erase semantics, a resize that keeps every entry reachable, and clean ownership of copied keys.

Approach: Each slot holds a copied key, its cached hash, the id and a state (empty, full or tombstone). The hash is 64-bit FNV-1a, and the capacity is a power of two, so the index is `hash & (cap - 1)`. Lookup probes forward until it finds the key or an empty slot. Erase cannot just empty a slot, because that would cut the probe chain for later keys, so it marks a tombstone. Insert remembers the first tombstone it passes and reuses it, so a loop of insert and erase on the same key does not fill the table with tombstones.

Resize triggers when live entries plus tombstones would pass 70 percent. If live entries are under half the capacity, the table rehashes at the same size, which clears tombstones; otherwise it doubles. Rehashing moves key pointers instead of copying the strings. Caching the hash makes rehashing cheap and skips most `strcmp` calls on collisions.

Alternatives: separate chaining is simpler to erase from but costs a pointer chase per lookup and an allocation per entry. Robin Hood hashing lowers the worst probe length and allows backward-shift deletion with no tombstones, at the cost of more moves on insert. For a vocabulary that is read-only after load, a perfect hash built once is faster still.

Code:

```cpp
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>

class VocabMap {
 public:
  explicit VocabMap(size_t cap = 8) { init(cap); }
  ~VocabMap() { clear_keys(); delete[] slots_; }
  VocabMap(const VocabMap&) = delete;
  VocabMap& operator=(const VocabMap&) = delete;
  void put(const char* key, int32_t id) {
    if ((count_ + tombs_ + 1) * 10 > cap_ * 7) rehash(count_ * 2 + 2 > cap_ ? cap_ * 2 : cap_);
    size_t h = hash(key), i = h & (cap_ - 1), tomb = SIZE_MAX;
    while (true) {
      Slot& s = slots_[i];
      if (s.state == EMPTY) {
        Slot& t = (tomb != SIZE_MAX) ? slots_[tomb] : s;
        if (tomb != SIZE_MAX) --tombs_;
        t.key = dup(key); t.hash = h; t.id = id; t.state = FULL; ++count_;
        return;
      }
      if (s.state == TOMB) { if (tomb == SIZE_MAX) tomb = i; }
      else if (s.hash == h && std::strcmp(s.key, key) == 0) { s.id = id; return; }
      i = (i + 1) & (cap_ - 1);
    }
  }
  bool get(const char* key, int32_t* out) const {
    size_t i = find(key);
    if (i == SIZE_MAX) return false;
    *out = slots_[i].id; return true;
  }
  bool erase(const char* key) {
    size_t i = find(key);
    if (i == SIZE_MAX) return false;
    delete[] slots_[i].key; slots_[i].key = nullptr; slots_[i].state = TOMB;
    --count_; ++tombs_; return true;
  }
  size_t size() const { return count_; }
  size_t capacity() const { return cap_; }
 private:
  enum State : uint8_t { EMPTY, FULL, TOMB };
  struct Slot { char* key; size_t hash; int32_t id; State state; };
  static size_t hash(const char* s) {
    uint64_t h = 1469598103934665603ull;
    for (; *s; ++s) { h ^= (unsigned char)*s; h *= 1099511628211ull; }
    return (size_t)h;
  }
  static char* dup(const char* s) { size_t n = std::strlen(s) + 1; char* d = new char[n]; std::memcpy(d, s, n); return d; }
  void init(size_t cap) { size_t c = 8; while (c < cap) c <<= 1; cap_ = c; slots_ = new Slot[c](); count_ = tombs_ = 0; }
  size_t find(const char* key) const {
    size_t h = hash(key), i = h & (cap_ - 1);
    for (size_t n = 0; n < cap_; ++n, i = (i + 1) & (cap_ - 1)) {
      const Slot& s = slots_[i];
      if (s.state == EMPTY) return SIZE_MAX;
      if (s.state == FULL && s.hash == h && std::strcmp(s.key, key) == 0) return i;
    }
    return SIZE_MAX;
  }
  void rehash(size_t new_cap) {
    Slot* old = slots_; size_t old_cap = cap_;
    init(new_cap);
    for (size_t i = 0; i < old_cap; ++i) {
      if (old[i].state != FULL) continue;
      size_t j = old[i].hash & (cap_ - 1);
      while (slots_[j].state == FULL) j = (j + 1) & (cap_ - 1);
      slots_[j] = old[i]; ++count_;                 // moves the key pointer
    }
    delete[] old;
  }
  void clear_keys() { for (size_t i = 0; i < cap_; ++i) if (slots_[i].state == FULL) delete[] slots_[i].key; }
  Slot* slots_ = nullptr;
  size_t cap_ = 0, count_ = 0, tombs_ = 0;
};

int main() {
  VocabMap m;
  char buf[32];
  for (int i = 0; i < 1000; ++i) { std::snprintf(buf, sizeof buf, "tok%d", i); m.put(buf, i); }
  assert(m.size() == 1000 && m.size() * 10 <= m.capacity() * 7);
  int32_t v;
  for (int i = 0; i < 1000; ++i) { std::snprintf(buf, sizeof buf, "tok%d", i); assert(m.get(buf, &v) && v == i); }
  for (int i = 0; i < 1000; i += 2) { std::snprintf(buf, sizeof buf, "tok%d", i); assert(m.erase(buf)); }
  assert(m.size() == 500 && !m.get("tok0", &v) && m.get("tok1", &v) && v == 1 && !m.erase("tok0"));
  m.put("tok1", 77); assert(m.get("tok1", &v) && v == 77 && m.size() == 500);
  size_t cap = m.capacity();
  for (int r = 0; r < 100000; ++r) { m.put("churn", r); m.erase("churn"); }
  assert(m.capacity() == cap && m.size() == 500);   // tombstones get reused
  std::puts("q3 ok");
}
```

Verify: 1,000 inserts with the load factor checked, lookups after resizes, erase of half the keys with the other half still reachable, overwrite, a missing key, and 100,000 insert and erase cycles that must not grow the table. Run under AddressSanitizer for leaks and double frees.

Pitfalls: mark erased slots as tombstones so probe chains stay intact; bound every probe loop by the capacity; copy the key bytes into memory the map owns, so later changes to the caller's buffer leave the map intact.

Follow-ups: make lookups lock free for many reader threads; store keys in one arena to cut 256,000 small allocations to one.

Why this is likely: a recent first-hand senior software engineer report at NVIDIA describes designing a simple hash map without any standard library containers, and the job asks for excellent C++ and a strong grasp of data structures (medium confidence).

</details>

<a id="q4"></a>

#### Q4. Write memmove from scratch for tensor buffers that may overlap, with word-sized copies when alignment allows, and test it against the library version.

Round: C and C++ fundamentals. AI policy: Not allowed. Type: Build. Difficulty: Medium. Topic: Pointers, memory overlap, alignment.

Given spec of the existing code:

```text
// The KV cache compactor slides live blocks toward the start of one big
// buffer after a sequence ends. Source and destination ranges often overlap.
// Signature to implement (same contract as the C library):
void* my_memmove(void* dst, const void* src, size_t n);
// Requirements:
//  1. Correct for every overlap: dst before src, dst inside src, equal, n == 0.
//  2. Copy 8 bytes at a time when both pointers allow it; bytes otherwise.
//  3. No undefined behavior from misaligned loads or type punning.
//  4. Return dst.
// The reviewer will ask what changes if two threads compact at the same time.
```

<details>
<summary>Show answer</summary>

Task: Implement `my_memmove`, explain the direction choice, and answer the thread-safety follow-up.

What they grade: picking copy direction from the overlap, alignment handling, avoiding undefined behavior, and a test that compares against `std::memmove` on many random overlaps.

Approach: If `dst` is before `src`, or the ranges do not overlap, copy forward, because every byte is read before anything writes over it. If `dst` lands inside `[src, src + n)`, copy backward from the end, otherwise the first writes would overwrite source bytes not yet read. Compare addresses as `uintptr_t`, because relational comparison of pointers into different objects is unspecified in C++.

For speed, copy single bytes until `dst` is 8-byte aligned. If `src` is then aligned too, copy 8 bytes at a time, then finish the tail byte by byte. Load and store each word through `std::memcpy` into a `uint64_t`; compilers turn that into one load and one store, and it avoids the strict aliasing and alignment problems of casting to `uint64_t*`. A word read gets all 8 source bytes before the write, so a forward word copy stays correct even when the distance is under 8 bytes.

Thread safety: memmove itself has no shared state, so it is safe to call from many threads. Compaction is not safe if one thread moves a block while another reads or writes the same bytes. The fix belongs in the caller: a lock per buffer, or a rule that one thread owns compaction and readers switch to new block offsets only after a release store.

Alternatives: when the pointers have different alignments, a shift-and-merge word copy keeps 8-byte stores, at the cost of more code. Production libraries also use SIMD or `rep movsb` for large copies; for a few kilobytes the simple word loop is close.

Code:

```cpp
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>

void* my_memmove(void* dst, const void* src, size_t n) {
  unsigned char* d = static_cast<unsigned char*>(dst);
  const unsigned char* s = static_cast<const unsigned char*>(src);
  uintptr_t di = (uintptr_t)d, si = (uintptr_t)s;
  if (di == si || n == 0) return dst;
  if (di < si || di >= si + n) {                    // forward
    while (n && ((uintptr_t)d & 7)) { *d++ = *s++; --n; }
    if (((uintptr_t)s & 7) == 0)
      for (; n >= 8; n -= 8, d += 8, s += 8) { uint64_t w; std::memcpy(&w, s, 8); std::memcpy(d, &w, 8); }
    while (n) { *d++ = *s++; --n; }
  } else {                                          // dst inside src: backward
    d += n; s += n;
    while (n && ((uintptr_t)d & 7)) { *--d = *--s; --n; }
    if (((uintptr_t)s & 7) == 0)
      for (; n >= 8; n -= 8) { d -= 8; s -= 8; uint64_t w; std::memcpy(&w, s, 8); std::memcpy(d, &w, 8); }
    while (n) { *--d = *--s; --n; }
  }
  return dst;
}

int main() {
  std::mt19937 rng(7);
  unsigned char a[512], b[512];
  for (int trial = 0; trial < 200000; ++trial) {
    for (int i = 0; i < 512; ++i) a[i] = b[i] = (unsigned char)rng();
    size_t n = rng() % 200, so = rng() % (512 - n), dof = rng() % (512 - n);
    assert(my_memmove(a + dof, a + so, n) == a + dof);
    std::memmove(b + dof, b + so, n);
    assert(std::memcmp(a, b, 512) == 0);
  }
  std::puts("q4 ok");
}
```

Verify: 200,000 random cases cover forward, backward, distance under 8, equal pointers, zero length and every alignment pair, each compared byte for byte with `std::memmove` over the whole buffer, so stray writes outside the range also fail. Also run it under UndefinedBehaviorSanitizer.

Pitfalls: choose the copy direction from the overlap; load and store words through `std::memcpy` so misaligned addresses stay legal; compare addresses as `uintptr_t` values.

Follow-ups: make the compactor move blocks while decode threads keep reading other blocks; what changes for GPU memory, where the copy becomes a device kernel or `cudaMemcpyAsync` within one stream.

Why this is likely: a prep site summarizing NVIDIA systems reports lists memcpy and memmove from scratch followed by a thread-safe version, and a recent senior report at NVIDIA describes in-depth pointer questions (medium confidence).

</details>

<a id="q5"></a>

#### Q5. Parse this GGUF-style model header from an untrusted byte buffer, with bounds checks on every read and clear errors for truncated or hostile files.

Round: Technical screen. AI policy: Not allowed. Type: Build. Difficulty: Medium. Topic: Binary parsing, bounds checks, endianness.

Given spec of the existing code (a simplified subset for the interview):

```text
offset  size        field
0       4           magic: the bytes 'G' 'G' 'U' 'F'
4       4           version: uint32, little endian; only 3 is accepted
8       8           tensor_count: uint64
16      8           kv_count: uint64
24      ...         kv_count entries, each:
                      key:   uint64 length, then that many bytes (no NUL)
                      type:  uint32; 4 = uint32, 6 = float32, 8 = string
                      value: 4 bytes for types 4 and 6;
                             for type 8, uint64 length then the bytes
Any other type id is unsupported in this exercise and must be rejected.
Files come from users' downloads folders, so assume any byte can be hostile.
```

<details>
<summary>Show answer</summary>

Task: Write `parse_header(buf, len, out)` that fills the version, tensor count and key-value pairs, and returns an error code for bad magic, bad version, truncation, unsupported types or absurd counts.

What they grade: bounds checks that cannot overflow, explicit little-endian decoding, early rejection of counts that cannot fit in the buffer, and tests on broken inputs.

Approach: A small reader keeps `pos` and `len`. Each read checks `n > len - pos`, never `pos + n > len`, because a hostile 64-bit length makes `pos + n` wrap around to a small number. Integers are assembled byte by byte with shifts, so the code gives the same answer on any host byte order and never does a misaligned load.

Before the loop, reject a `kv_count` larger than the bytes left divided by 16, the smallest possible entry (an 8-byte key length, a 4-byte type and a 4-byte value). That stops a file that claims 2^60 entries from triggering a huge `reserve`. Strings are copied only after their length passes the check. Each failure returns a distinct code, so a user report can say which field was bad.

Alternatives: memory-mapping the file and pointing into it avoids copies, which matters for gigabytes of tensor data, but the header is small and copying keeps ownership simple. A generated parser from a schema is less code to review, but the interview wants the hand-written checks.

Code:

```cpp
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

enum Err { OK, BAD_MAGIC, BAD_VERSION, TRUNCATED, BAD_TYPE, TOO_MANY };
struct KV { std::string key; uint32_t type; uint32_t u32; float f32; std::string str; };
struct Header { uint32_t version; uint64_t tensors; std::vector<KV> kvs; };

struct Reader {
  const uint8_t* p; size_t len, pos = 0;
  bool bytes(void* dst, size_t n) { if (n > len - pos) return false; std::memcpy(dst, p + pos, n); pos += n; return true; }
  bool u32(uint32_t& v) { uint8_t b[4]; if (!bytes(b, 4)) return false; v = b[0] | b[1] << 8 | b[2] << 16 | (uint32_t)b[3] << 24; return true; }
  bool u64(uint64_t& v) { uint8_t b[8]; if (!bytes(b, 8)) return false; v = 0; for (int i = 7; i >= 0; --i) v = v << 8 | b[i]; return true; }
  bool str(std::string& s) { uint64_t n; if (!u64(n) || n > len - pos) return false; s.assign((const char*)p + pos, n); pos += n; return true; }
};

Err parse_header(const uint8_t* buf, size_t len, Header& h) {
  Reader r{buf, len};
  char magic[4];
  if (!r.bytes(magic, 4)) return TRUNCATED;
  if (std::memcmp(magic, "GGUF", 4) != 0) return BAD_MAGIC;
  uint64_t kv_count;
  if (!r.u32(h.version)) return TRUNCATED;
  if (h.version != 3) return BAD_VERSION;
  if (!r.u64(h.tensors) || !r.u64(kv_count)) return TRUNCATED;
  if (kv_count > (len - r.pos) / 16) return TOO_MANY;
  h.kvs.clear(); h.kvs.reserve(kv_count);
  for (uint64_t i = 0; i < kv_count; ++i) {
    KV kv{};
    if (!r.str(kv.key) || !r.u32(kv.type)) return TRUNCATED;
    if (kv.type == 4) { if (!r.u32(kv.u32)) return TRUNCATED; }
    else if (kv.type == 6) { uint32_t bits; if (!r.u32(bits)) return TRUNCATED; std::memcpy(&kv.f32, &bits, 4); }
    else if (kv.type == 8) { if (!r.str(kv.str)) return TRUNCATED; }
    else return BAD_TYPE;
    h.kvs.push_back(std::move(kv));
  }
  return OK;
}

static void put32(std::vector<uint8_t>& b, uint32_t v) { for (int i = 0; i < 4; ++i) b.push_back(uint8_t(v >> 8 * i)); }
static void put64(std::vector<uint8_t>& b, uint64_t v) { for (int i = 0; i < 8; ++i) b.push_back(uint8_t(v >> 8 * i)); }
static void putstr(std::vector<uint8_t>& b, const char* s) { put64(b, std::strlen(s)); b.insert(b.end(), s, s + std::strlen(s)); }

int main() {
  std::vector<uint8_t> b = {'G', 'G', 'U', 'F'};
  put32(b, 3); put64(b, 291); put64(b, 3);
  putstr(b, "general.architecture"); put32(b, 8); putstr(b, "llama");
  putstr(b, "llama.block_count"); put32(b, 4); put32(b, 32);
  float eps = 1e-5f; uint32_t bits; std::memcpy(&bits, &eps, 4);
  putstr(b, "llama.attention.layer_norm_rms_epsilon"); put32(b, 6); put32(b, bits);
  Header h;
  assert(parse_header(b.data(), b.size(), h) == OK && h.tensors == 291 && h.kvs.size() == 3);
  assert(h.kvs[0].str == "llama" && h.kvs[1].u32 == 32 && h.kvs[2].f32 == eps);
  for (size_t cut = 0; cut < b.size(); ++cut) assert(parse_header(b.data(), cut, h) != OK);
  std::vector<uint8_t> bad = b; bad[0] = 'X'; assert(parse_header(bad.data(), bad.size(), h) == BAD_MAGIC);
  bad = b; bad[4] = 2; assert(parse_header(bad.data(), bad.size(), h) == BAD_VERSION);
  bad = b; for (int i = 16; i < 24; ++i) bad[i] = 0xFF; assert(parse_header(bad.data(), bad.size(), h) == TOO_MANY);
  bad = b; for (int i = 24; i < 32; ++i) bad[i] = 0xFF; assert(parse_header(bad.data(), bad.size(), h) == TRUNCATED);
  std::vector<uint8_t> t = {'G', 'G', 'U', 'F'}; put32(t, 3); put64(t, 0); put64(t, 1);
  putstr(t, "k"); put32(t, 9); put64(t, 0); put32(t, 0);
  assert(parse_header(t.data(), t.size(), h) == BAD_TYPE);
  std::puts("q5 ok");
}
```

Verify: a valid header with all three types; every truncation point of that header returns an error; bad magic, bad version, a huge key-value count, a key length of 2^64 minus 1, and an unsupported type. Fuzz it with libFuzzer for an hour as the real test.

Pitfalls: write bounds checks as `n > len - pos` so they cannot wrap; assemble integers from bytes; check every count against the bytes that remain before allocating for it.

Follow-ups: add the array type with nested element types and a depth limit; validate that tensor offsets point inside the file and do not overlap.

Why this is likely: a recent first-hand senior software engineer report at NVIDIA describes a multi-part screening problem mostly about parsing, and another reports string problems in C and C++ without the standard library; the local model formats this team works with make a binary header a natural version (medium confidence for the format, low for the exact content).

</details>

### Coding: debug and review (no AI, as at NVIDIA)

<a id="q6"></a>

#### Q6. An AI assistant wrote this C++ weights loader. Review it as a pull request: find every defect, rank them, and give the fixed version with tests.

Round: C and C++ fundamentals. AI policy: Not allowed. Type: Review. Difficulty: Medium. Topic: Code review, untrusted input, memory safety.

Given code (the pull request):

```cpp
// Load a weights file. Format: uint32 n_tensors, then per tensor:
// uint32 name_len, name bytes, uint64 n_elems, n_elems float32 values.
#include <cstdio>
#include <cstdint>
#include <filesystem>
#include <vector>

struct Tensor { char name[64]; uint64_t n; float* data; };

std::vector<Tensor> load_weights(const char* path) {
  auto map = std::filesystem::mapped_file(path);
  FILE* f = fopen(path, "rb");
  uint32_t n_tensors;
  fread(&n_tensors, 4, 1, f);
  std::vector<Tensor> out(n_tensors);
  for (uint32_t i = 0; i <= n_tensors; ++i) {
    uint32_t len;
    fread(&len, 4, 1, f);
    fread(out[i].name, 1, len, f);
    out[i].name[len] = '\0';
    fread(&out[i].n, 8, 1, f);
    out[i].data = (float*)malloc(out[i].n * sizeof(float));
    fread(out[i].data, sizeof(float), out[i].n, f);
  }
  fclose(f);
  return out;
}
```

<details>
<summary>Show answer</summary>

Task: Find the defects, rank them by impact, and rewrite the function so a truncated or hostile file fails cleanly.

What they grade: catching the security bugs first, recognizing an API that does not exist, and a fix that comes with tests.

Approach: Ranked findings:

1. Heap buffer overflow. `name_len` comes from the file and `name` is a 64-byte array inside each Tensor, which lives in the vector's heap storage, so a name of 64 bytes or more writes past the array into the next Tensor, and `name[len] = '\0'` writes even further. A downloaded model file can use this to corrupt memory. Fix: cap the length and use `std::string`.
2. Hallucinated API. `std::filesystem::mapped_file` does not exist, so the code does not compile, and the variable is unused anyway. Delete it; if mapping matters, use `mmap` or `CreateFileMapping` behind a small wrapper.
3. Off-by-one. `i <= n_tensors` reads one tensor past the end of `out`.
4. Unchecked sizes. `n * sizeof(float)` can overflow to a small number, `malloc` is unchecked, and `n_tensors` from the file can request four billion entries. Check every count against the bytes left in the file.
5. Unchecked reads. No `fopen` or `fread` result is checked, so a truncated file returns uninitialized data as weights.
6. Leaks and missing header. Raw `malloc` with no `free` leaks on every path, and `<cstdlib>` is missing.

Two smaller notes. The format assumes a little-endian host, which holds on x86 and ARM PCs but should be written down. Reading every float with `fread` is slower than mapping the file, which a follow-up can fix.

Code:

```cpp
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

struct Tensor { std::string name; std::vector<float> data; };

bool load_weights(std::FILE* f, std::vector<Tensor>& out) {
  if (!f || std::fseek(f, 0, SEEK_END) != 0) return false;
  long end = std::ftell(f);
  if (end < 0 || std::fseek(f, 0, SEEK_SET) != 0) return false;
  uint64_t left = (uint64_t)end;
  auto rd = [&](void* p, uint64_t n) { if (n > left || std::fread(p, 1, n, f) != n) return false; left -= n; return true; };
  uint32_t count;
  if (!rd(&count, 4) || count > left / 12) return false;     // each tensor needs at least 12 bytes
  std::vector<Tensor> res(count);
  for (uint32_t i = 0; i < count; ++i) {
    uint32_t len; uint64_t n;
    if (!rd(&len, 4) || len > 256) return false;
    res[i].name.resize(len);
    if (!rd(&res[i].name[0], len) || !rd(&n, 8)) return false;
    if (n > left / sizeof(float)) return false;               // also rules out size overflow
    res[i].data.resize(n);
    if (!rd(res[i].data.data(), n * sizeof(float))) return false;
  }
  out = std::move(res);
  return true;
}

static std::FILE* make(const std::vector<uint8_t>& bytes) {
  std::FILE* f = std::tmpfile();
  std::fwrite(bytes.data(), 1, bytes.size(), f);
  std::rewind(f);
  return f;
}
static void put(std::vector<uint8_t>& b, const void* p, size_t n) { auto c = (const uint8_t*)p; b.insert(b.end(), c, c + n); }

int main() {
  std::vector<uint8_t> b; uint32_t cnt = 2; put(b, &cnt, 4);
  const char* names[2] = {"tok_embd", "out"}; float vals[3] = {1.5f, -2.0f, 0.25f};
  for (int t = 0; t < 2; ++t) {
    uint32_t len = (uint32_t)std::string(names[t]).size(); uint64_t n = t ? 1 : 2;
    put(b, &len, 4); put(b, names[t], len); put(b, &n, 8); put(b, vals + (t ? 2 : 0), n * 4);
  }
  std::vector<Tensor> w;
  std::FILE* f = make(b); assert(load_weights(f, w) && w.size() == 2 && w[0].name == "tok_embd" && w[0].data[1] == -2.0f && w[1].data[0] == 0.25f); std::fclose(f);
  for (size_t cut = 0; cut < b.size(); ++cut) {
    std::vector<uint8_t> c(b.begin(), b.begin() + cut); f = make(c); assert(!load_weights(f, w)); std::fclose(f);
  }
  std::vector<uint8_t> evil; cnt = 1; put(evil, &cnt, 4); uint32_t big = 100000; put(evil, &big, 4);
  evil.resize(evil.size() + 64, 'A'); f = make(evil); assert(!load_weights(f, w)); std::fclose(f);
  std::vector<uint8_t> huge; cnt = 0xFFFFFFFF; put(huge, &cnt, 4); f = make(huge); assert(!load_weights(f, w)); std::fclose(f);
  std::puts("q6 ok");
}
```

Verify: a valid two-tensor file round-trips; every truncation fails; a 100,000-byte name length, a four-billion tensor count and an element count past the file size all fail without large allocations. The test takes a `FILE*` so it can use `tmpfile()`.

Pitfalls: lead with the overflow and leave style for last; confirm that every API the assistant used exists; fix the loop bound and the unchecked counts together.

Follow-ups: map the file and point tensors into the mapping; validate that the file's total size matches the sum of tensor sizes.

Why this is likely: a recent first-hand senior software engineer report at NVIDIA describes code review in both the screen and the onsite, and the job asks for excellent C++ debugging skills; the planted defects follow the AI-era rule of reviewing AI-written code (medium confidence for a review round, low for this content).

</details>

<a id="q7"></a>

#### Q7. This INT4 dequantization function produces garbage weights. Find the bugs against the format spec, fix them, and write the test that would have caught them.

Round: C and C++ fundamentals. AI policy: Not allowed. Type: Debug. Difficulty: Medium. Topic: Bit manipulation, quantization formats, integer promotion.

Given code and symptom:

```cpp
// Spec: n weights, packed two per byte. Element 2k is the LOW nibble of
// byte k and element 2k+1 the HIGH nibble. One float scale per group of
// 32 elements. value = (q - 8) * scale[element / 32]. n may be odd; the
// last high nibble is then padding.
// Symptom: after switching to this function, perplexity on a small model
// jumps from 9 to over 1,000, and every dequantized weight is positive.
void dequant_int4(const uint8_t* packed, const float* scales, size_t n, float* out) {
  for (size_t k = 0; k < n / 2; ++k) {
    uint8_t b = packed[k];
    uint8_t lo = (b >> 4) - 8;
    uint8_t hi = (b & 0x0F) - 8;
    float s = scales[k / 32];
    out[2 * k] = lo * s;
    out[2 * k + 1] = hi * s;
  }
}
```

<details>
<summary>Show answer</summary>

Task: Explain each bug, connect it to the symptom, and fix the function.

What they grade: reading the spec literally, knowing C++ integer promotion and wraparound, and building a pack and unpack round-trip test instead of eyeballing outputs.

Approach: Four bugs:

1. Unsigned wraparound. `(b >> 4) - 8` is computed as an `int`, but storing it in `uint8_t` turns -8 into 248. Every value below 8 becomes a large positive number, which explains why all weights are positive. Keep `q - 8` as an `int`.
2. Swapped nibbles. The spec puts element 2k in the low nibble, but the code reads the high nibble for element 2k. Each pair of weights swaps places.
3. Wrong group index. `k` counts bytes, and each byte holds two elements, so `k / 32` switches scale every 64 elements instead of every 32. The second half of each 64-element run uses the previous group's scale. Index by element: `e / 32`.
4. Dropped tail. With odd `n`, the loop stops at `n / 2` and never writes the last element, which leaves garbage from whatever was in `out`.

Bugs 1 and 3 hurt the model the most, with wrong signs everywhere and half the scales wrong. Bug 2 alone would also break the model but keep magnitudes plausible, which is why a check like "values look like weights" misses it.

The fix loops over elements: byte `e / 2`, low nibble when `e` is even, high nibble when odd, `int` arithmetic, scale `e / 32`. On a GPU the same layout would be unpacked with 32-bit loads of eight nibbles at a time, but correctness comes first, and this reference function becomes the oracle for the fast kernel.

Code:

```cpp
#include <cassert>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

void dequant_int4(const uint8_t* packed, const float* scales, size_t n, float* out) {
  for (size_t e = 0; e < n; ++e) {
    uint8_t b = packed[e / 2];
    int q = (e & 1) ? (b >> 4) : (b & 0x0F);
    out[e] = float(q - 8) * scales[e / 32];
  }
}

static std::vector<uint8_t> pack(const std::vector<int>& q) {
  std::vector<uint8_t> p((q.size() + 1) / 2, 0);
  for (size_t e = 0; e < q.size(); ++e) p[e / 2] |= uint8_t(q[e] << ((e & 1) ? 4 : 0));
  return p;
}

int main() {
  std::mt19937 rng(1);
  for (size_t n : {1u, 2u, 31u, 32u, 33u, 64u, 101u, 4096u}) {
    std::vector<int> q(n);
    for (auto& v : q) v = int(rng() % 16);
    std::vector<float> scales((n + 31) / 32);
    for (auto& s : scales) s = 0.01f * float(1 + rng() % 100);
    std::vector<uint8_t> p = pack(q);
    std::vector<float> out(n, 12345.0f);
    dequant_int4(p.data(), scales.data(), n, out.data());
    for (size_t e = 0; e < n; ++e) assert(out[e] == float(q[e] - 8) * scales[e / 32]);
  }
  uint8_t one = 0x1F; float s1 = 1.0f, o[2];
  dequant_int4(&one, &s1, 2, o);
  assert(o[0] == 7.0f && o[1] == -7.0f);           // low nibble 0xF, high nibble 0x1
  std::puts("q7 ok");
}
```

Verify: random round trips for sizes 1, 2, 31, 32, 33, 64, 101 and 4,096, which cover odd lengths and group boundaries; a hand case with known nibbles that catches the swap; the output buffer is pre-filled with 12345 so an unwritten tail fails.

Pitfalls: keep going after the sign fix, since outputs that look reasonable can still be swapped; test odd sizes, which expose the tail bug, and sizes above 32, which expose the group bug.

Follow-ups: how AWQ-style per-channel scaling and zero points change the formula; how to test a CUDA version of this kernel against the reference on every group size.

Why this is likely: senior system software reports at NVIDIA describe C fundamentals and pointer questions in depth, and the job asks for quantization work and excellent C++ debugging; a quantized-weight bug is a natural debugging prompt for this team (low to medium confidence).

</details>

<a id="q8"></a>

#### Q8. The bounded queue between the tokenizer and decode threads hangs at shutdown and sometimes crashes on an empty pop. Find the concurrency bugs and fix them.

Round: Onsite problem solving. AI policy: Not allowed. Type: Debug. Difficulty: Hard. Topic: Condition variables, producer and consumer, shutdown.

Given code and symptom:

```cpp
// 1 tokenizer thread pushes requests; 2 decode workers pop them; a third
// stage uses a second queue of the same type. Capacity is small (4) so
// memory stays bounded. Reports: (a) the app hangs on exit with workers
// blocked in pop(); (b) rare crash in pop() with front() on an empty deque;
// (c) under load, throughput sometimes drops to zero for seconds.
template <class T> class BoundedQueue {
 public:
  explicit BoundedQueue(size_t cap) : cap_(cap) {}
  void push(T v) {
    std::unique_lock<std::mutex> lk(m_);
    if (q_.size() == cap_) cv_.wait(lk);
    q_.push_back(std::move(v));
    cv_.notify_one();
  }
  T pop() {
    std::unique_lock<std::mutex> lk(m_);
    if (q_.empty()) cv_.wait(lk);
    T v = std::move(q_.front()); q_.pop_front();
    cv_.notify_one();
    return v;
  }
 private:
  std::mutex m_; std::condition_variable cv_; std::deque<T> q_; size_t cap_;
};
```

<details>
<summary>Show answer</summary>

Task: Map each symptom to a bug, fix the class, and prove it with a stress test.

What they grade: knowing why waits need a predicate loop, why one condition variable shared by two kinds of waiters stalls, and a shutdown path that wakes everyone.

Approach: Three bugs:

1. `if` instead of `while` around `wait`. Condition variables allow spurious wakeups, and between the notify and the wakeup another consumer can take the item. The woken thread then calls `front()` on an empty deque, symptom (b). The same bug lets `push` overfill the queue.
2. One condition variable for two conditions. Producers wait for "not full" and consumers for "not empty" on the same `cv_`, and `notify_one` wakes an arbitrary waiter. A pop can wake another consumer instead of the blocked producer, and that consumer goes back to sleep, so the producer never runs: a stall, symptom (c). Use two condition variables, `not_full_` and `not_empty_`, and notify the one the other side waits on.
3. No shutdown. When the tokenizer stops, workers wait in `pop` forever, symptom (a). Add `close()`: set a flag under the lock and `notify_all` on both variables. `pop` returns `false` once the queue is closed and empty, so workers drain remaining items and exit; `push` after close returns `false`.

Notifying after unlocking saves a wakeup that would block on the mutex, but notifying while holding the lock is also correct; correctness here comes from the predicates.

Alternatives: a lock-free ring buffer for one producer and one consumer avoids the mutex, but this queue has two consumers and holds tens of items per second, so a mutex costs microseconds against milliseconds of decode work. `notify_all` on one variable would also fix bug 2, with extra wakeups.

Code:

```cpp
#include <atomic>
#include <cassert>
#include <condition_variable>
#include <cstdio>
#include <deque>
#include <mutex>
#include <thread>
#include <vector>

template <class T> class BoundedQueue {
 public:
  explicit BoundedQueue(size_t cap) : cap_(cap) {}
  bool push(T v) {
    std::unique_lock<std::mutex> lk(m_);
    not_full_.wait(lk, [&] { return closed_ || q_.size() < cap_; });
    if (closed_) return false;
    q_.push_back(std::move(v));
    lk.unlock(); not_empty_.notify_one();
    return true;
  }
  bool pop(T& out) {
    std::unique_lock<std::mutex> lk(m_);
    not_empty_.wait(lk, [&] { return closed_ || !q_.empty(); });
    if (q_.empty()) return false;                   // closed and drained
    out = std::move(q_.front()); q_.pop_front();
    lk.unlock(); not_full_.notify_one();
    return true;
  }
  void close() {
    { std::lock_guard<std::mutex> lk(m_); closed_ = true; }
    not_full_.notify_all(); not_empty_.notify_all();
  }
 private:
  std::mutex m_; std::condition_variable not_full_, not_empty_;
  std::deque<T> q_; size_t cap_; bool closed_ = false;
};

int main() {
  for (int round = 0; round < 20; ++round) {
    BoundedQueue<long> q(4);
    std::atomic<long> sum{0}, got{0};
    std::vector<std::thread> prod, cons;
    for (int p = 0; p < 3; ++p) prod.emplace_back([&, p] { for (long i = 1; i <= 20000; ++i) assert(q.push(i + p)); });
    for (int c = 0; c < 3; ++c) cons.emplace_back([&] { long v; while (q.pop(v)) { sum += v; ++got; } });
    for (auto& t : prod) t.join();
    q.close();
    for (auto& t : cons) t.join();
    long want = 3 * (20000L * 20001 / 2) + 20000L * (0 + 1 + 2);
    assert(got == 60000 && sum == want);
    long v; assert(!q.push(1) && !q.pop(v));
  }
  std::puts("q8 ok");
}
```

Verify: 20 rounds of three producers and three consumers through a queue of capacity 4, with an exact item count and sum, then a clean exit after `close`. Run the same test under ThreadSanitizer, which would flag any access outside the lock.

Pitfalls: fix the wait loops and split the condition variables together; notify both condition variables in `close`; let consumers drain queued items before they exit.

Follow-ups: cancel one request already in the queue; add a timeout so a stuck decode worker is reported instead of hanging the app.

Why this is likely: a prep site summarizing NVIDIA systems reports lists thread-safe follow-ups and spinlocks, and decode pipelines in local inference apps use exactly this tokenizer, decode and output split (low to medium confidence).

</details>

### Coding: performance (no AI, as at NVIDIA)

<a id="q9"></a>

#### Q9. Compute the running mean and variance of activations streamed in chunks. Fix the given version, then make it fast with SIMD lanes and threads without changing the answer.

Round: Onsite problem solving. AI policy: Not allowed. Type: Optimize. Difficulty: Medium. Topic: Numerical stability, streaming, SIMD and cache.

Given code:

```cpp
// Calibration for INT8 and FP8 quantization: activations of one layer
// arrive from the GPU in chunks of 1 to 64 MB, several billion values in
// total. We need the mean and variance per layer at the end.
struct Stats { double n = 0; float sum = 0, sumsq = 0; };
void add(Stats& s, const float* x, size_t len) {
  for (size_t i = 0; i < len; ++i) { s.n += 1; s.sum += x[i]; s.sumsq += x[i] * x[i]; }
}
float mean(const Stats& s) { return s.sum / s.n; }
float var(const Stats& s) { float m = mean(s); return s.sumsq / s.n - m * m; }
// Bug report: on a layer whose activations sit near 1,000 with spread about 1,
// var() returns 0 or a negative number.
```

<details>
<summary>Show answer</summary>

Task: Explain the wrong results, give a stable one-pass method, then show how to split it across SIMD lanes and threads and combine the parts exactly.

What they grade: naming both numerical problems, Welford's update, the merge formula for partial results, and a performance plan tied to memory bandwidth.

Approach: Two problems. First, `float` sums stop growing: once `sum` passes 2^24 times the typical value, adding one more value changes nothing, so billions of values give a sum that is far too small. Second, `E[x^2] - E[x]^2` subtracts two numbers near 1,000,000 to get a number near 1, and float keeps only about 7 significant digits, so the result is noise, often zero or negative.

Welford's method keeps `n`, `mean` and `M2` (the sum of squared deviations from the running mean) in double. Each value updates `delta = x - mean; mean += delta / n; M2 += delta * (x - mean)`. The variance is `M2 / n`. It works on deviations, so a large mean does not cancel anything.

To go fast, break up Welford's dependency chain, which limits speed more than memory bandwidth does. Run 8 independent accumulators, one per SIMD lane or per thread, each on its own slice, and merge them with Chan's formula: for parts A and B, `n = nA + nB`, `delta = meanB - meanA`, `mean = meanA + delta * nB / n`, `M2 = M2A + M2B + delta^2 * nA * nB / n`. Merging is exact up to rounding, so the answer does not depend on the split. At about 50 GB per second of host memory bandwidth, 4 billion floats (16 GB) stream in about a third of a second, which the lane-parallel version can approach and the scalar loop cannot.

Alternatives: two passes (mean first, then squared deviations) are the most accurate but read the data twice, which is impossible when chunks are discarded after use. Kahan summation fixes the first problem but not the cancellation.

Code:

```cpp
#include <cassert>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

struct Welford {
  double n = 0, mean = 0, m2 = 0;
  void add(double x) { n += 1; double d = x - mean; mean += d / n; m2 += d * (x - mean); }
  void merge(const Welford& b) {
    if (b.n == 0) return;
    double tot = n + b.n, d = b.mean - mean;
    mean += d * b.n / tot; m2 += b.m2 + d * d * n * b.n / tot; n = tot;
  }
  double var() const { return n ? m2 / n : 0; }
};

int main() {
  std::mt19937 rng(3); std::normal_distribution<float> nd(1000.0f, 1.0f);
  std::vector<float> x(20000000);
  for (auto& v : x) v = nd(rng);
  long double s = 0; for (float v : x) s += v;
  long double mu = s / x.size(), ss = 0; for (float v : x) ss += (v - mu) * (v - mu);
  double true_var = double(ss / x.size());
  float fsum = 0, fsq = 0; for (float v : x) { fsum += v; fsq += v * v; }
  float fm = fsum / x.size(), naive = fsq / x.size() - fm * fm;
  assert(std::fabs(naive - true_var) > 0.5);       // the given code is badly wrong
  Welford seq; for (float v : x) seq.add(v);
  assert(std::fabs(seq.var() - true_var) < 1e-6 && std::fabs(seq.mean - (double)mu) < 1e-9);
  Welford lanes[8];
  for (size_t i = 0; i < x.size(); ++i) lanes[i % 8].add(x[i]);
  Welford all; for (auto& l : lanes) all.merge(l);
  assert(std::fabs(all.var() - seq.var()) < 1e-9 && all.n == seq.n);
  std::printf("true %.6f naive %.6f welford %.6f\n", true_var, naive, all.var());
  std::puts("q9 ok");
}
```

Verify: 20 million values around 1,000 with spread 1, checked against a two-pass reference in long double; the naive float version must be visibly wrong; 8 interleaved lanes merged must match the sequential result to 1e-9.

Pitfalls: replace the `E[x^2] - E[x]^2` formula along with the float accumulators; include the `delta^2` term when merging partial results.

Follow-ups: per-channel statistics for 4,096 channels; the 99.99th percentile for FP8 scaling, which needs a histogram rather than moments.

Why this is likely: an older first-hand senior system software engineer report at NVIDIA describes a round that started with averaging numbers and escalated to streaming, vectorization, SIMD and cache behavior, and a recent report mentions a medium problem at the onsite (medium to low confidence for the format; the calibration framing is ours).

</details>

<a id="q10"></a>

#### Q10. This per-token trace shows a local 8B model at 56 tokens per second while the GPU is busy only half the time. Find where the time goes and plan fixes with expected gains.

Round: Inference optimization deep dive. AI policy: Not allowed. Type: Trace debug. Difficulty: Hard. Topic: Profiling, launch overhead, CUDA Graphs.

Given trace (one decode step, batch 1, INT4 weights, summarized from a profiler timeline):

```text
t_ms    lane  event                                               duration
0.00    CPU   cudaMemcpy D2H logits, 151,936 x fp32 (608 KB)      0.21 ms
0.21    CPU   CPU top-k and top-p sampling over full vocab         1.90 ms
2.11    CPU   embedding kernel launch                              0.02 ms
2.13    CPU   layer 0: 14 kernel launches                          0.29 ms
2.42    CPU   cudaStreamSynchronize after layer 0                  0.18 ms
2.60    CPU   layer 1: 14 kernel launches                          0.29 ms
2.89    CPU   cudaStreamSynchronize after layer 1                  0.18 ms
...     ...   layers 2 to 31 repeat the same pattern
17.20   CPU   final norm, lm_head, 3 launches                      0.06 ms
17.26   CPU   detokenize and stream text to UI                     0.54 ms
totals  wall 17.8 ms per token; GPU busy 8.9 ms; kernel launches 452;
        launch API time 9.3 ms; stream syncs 32 (5.8 ms blocked)
```

<details>
<summary>Show answer</summary>

Task: Attribute the 17.8 ms, name the bottleneck, and order the fixes by gain, with the expected tokens per second after each.

What they grade: reading CPU and GPU lanes together, recognizing a launch-bound decode loop, and fixes whose gains add up from the numbers given.

Approach: The GPU is busy 8.9 of 17.8 ms, so half the step it waits for the CPU. CPU time splits into 9.3 ms of launch calls (452 launches at about 20 microseconds each), 5.8 ms blocked in 32 per-layer syncs, 2.1 ms copying logits and sampling on the CPU, and about 0.6 ms of other host work. Those sum to 17.8 ms. At batch 1 each kernel is tiny, so the CPU cannot launch as fast as the GPU finishes, and each sync drains the queue so the GPU never runs ahead.

Fixes in order:

1. Remove the per-layer syncs, which add nothing to correctness within one stream. The step becomes about 9.3 + 2.1 + 0.6 = 12.0 ms, since launch time now exceeds GPU time, so about 83 tokens per second.
2. Capture the decode step as a CUDA Graph. Shapes are fixed at batch 1, so keep inputs in static buffers, capture once, and replay with one launch. Launch cost drops from 9.3 ms to about 0.05 ms, and the step becomes GPU bound: 8.9 + 2.1 + 0.6 is about 11.6 ms if sampling stays on the CPU.
3. Sample on the GPU. A top-k and top-p kernel adds about 0.1 ms of GPU time and the copy shrinks to one token id, so the step is about 8.9 + 0.1 + 0.6 = 9.6 ms, roughly 104 tokens per second, 1.85x the start.

After that, the remaining 8.9 ms is GPU time. Compare it with the weight-read floor: about 4.6 GB of INT4 weights at roughly 900 GB per second is 5.1 ms, so kernel fusion and Programmatic Dependent Launch, which lets the next kernel start its prologue before the previous one finishes, are the next targets.

Code:

```python
def step_ms(launch, sync, sample, other, gpu):
    cpu = launch + sync + sample + other
    return max(cpu, gpu + sample + other) if sync == 0 else cpu

base = dict(launch=9.3, sync=5.8, sample=2.1, other=0.6, gpu=8.9)
t0 = step_ms(**base)
t1 = step_ms(**{**base, "sync": 0})
t2 = step_ms(**{**base, "sync": 0, "launch": 0.05})
t3 = step_ms(launch=0.05, sync=0, sample=0.0, other=0.6, gpu=9.0)
for name, t in [("start", t0), ("no syncs", t1), ("graph", t2), ("gpu sampling", t3)]:
    print(f"{name:13s} {t:5.1f} ms  {1000 / t:5.0f} tok/s")
assert abs(t0 - 17.8) < 0.05 and round(1000 / t0) == 56
assert abs(t1 - 12.0) < 0.05 and abs(t2 - 11.6) < 0.05 and abs(t3 - 9.6) < 0.05
assert 1.8 < t0 / t3 < 2.0
floor = 4.6 / 900 * 1000
assert 5.0 < floor < 5.2
print("q10 ok")
```

Verify: re-profile after each change and check that the CPU lane shows one graph launch per token and the GPU lane has no gaps between layers; compare generated tokens before and after with greedy decoding, which must match exactly.

Pitfalls: fix the CPU side first, while the GPU sits idle half the time; keep every buffer a captured graph touches at a fixed address; keep the one sync that guards a host read of device memory.

Follow-ups: how to keep graphs valid as the KV cache grows each token; how batching two users changes which fix matters.

Why this is likely: NVIDIA's blog on local AI agents on Windows PCs describes the team's llama.cpp gains from Programmatic Dependent Launch and other launch-path work, and a new-grad NVIDIA report on a vendor site describes a hiring manager round entirely on LLM inference optimization (low confidence for the format; the trace is ours).

</details>

### Design and inference depth (no AI, as at NVIDIA)

<a id="q11"></a>

#### Q11. Will a 27B dense model run on a 16 GB RTX GPU with an 8K context? Do the memory math for weights, KV cache and overhead, then choose how to make it fit.

Round: Architecture and design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Memory budgets, quantization, offload.

Given assumptions: a 27B dense decoder with 64 layers, grouped-query attention with 8 KV heads of dimension 128, batch 1, 8,192 tokens of context, a GPU with 16 GB and about 900 GB per second of memory bandwidth, and a desktop that also drives the display.

<details>
<summary>Show answer</summary>

Task: Budget the 16 GB, say which configurations fit, and recommend one with its expected decode speed.

What they grade: exact byte math, remembering the KV cache and the display, and a recommendation that trades accuracy, speed and context length with numbers.

Approach: Start with what is not available. The desktop, driver and runtime workspace take roughly 1 to 1.5 GB, so plan on 14.5 GB.

Weights: 27 billion parameters at 16 bits is 54 GB, at 8 bits 27 GB, both out. A 4-bit format with one 16-bit scale per 128 weights costs about 4.125 bits per weight, about 13.9 GB. A mixed 3 to 4 bit format near 3.6 bits per weight is about 12.2 GB.

KV cache: per token, 2 (K and V) times 64 layers times 8 heads times 128 dimensions times 2 bytes is 262,144 bytes, 256 KiB. At 8,192 tokens that is 2 GiB in FP16, or 1 GiB with an 8-bit KV cache. Activations and scratch at batch 1 are a few hundred MB.

Numbers:

```python
GB = 1e9
budget = 16 * GB - 1.5 * GB
def weights(bits): return 27e9 * bits / 8
kv_tok = 2 * 64 * 8 * 128 * 2
kv16, kv8 = kv_tok * 8192, kv_tok * 8192 / 2
act = 0.4 * GB
opts = {
    "4.125-bit, fp16 KV": weights(4.125) + kv16 + act,
    "4.125-bit, fp8 KV": weights(4.125) + kv8 + act,
    "3.6-bit, fp8 KV": weights(3.6) + kv8 + act,
}
for k, v in opts.items():
    print(f"{k:20s} {v / GB:5.2f} GB  fits={v <= budget}")
assert kv_tok == 262144 and abs(kv16 / 2**30 - 2.0) < 1e-9
assert not opts["4.125-bit, fp16 KV"] <= budget
assert not opts["4.125-bit, fp8 KV"] <= budget
assert opts["3.6-bit, fp8 KV"] <= budget
gpu_ms = weights(3.6) / 900e9 * 1000
print(f"decode floor {gpu_ms:.1f} ms, {1000 / gpu_ms:.0f} tok/s")
spill = weights(4.125) + kv8 + act - budget
offload_ms = weights(4.125) / 900e9 * 1000 + spill / 80e9 * 1000
print(f"4.125-bit with {spill / GB:.2f} GB on CPU: {1000 / offload_ms:.0f} tok/s")
assert 70 < 1000 / gpu_ms < 76 and 1000 / offload_ms < 0.8 * 1000 / gpu_ms
print("q11 ok")
```

The 4.125-bit weights with an 8-bit KV cache need about 15.4 GB, just over the budget. The mixed 3.6-bit weights with an 8-bit KV cache need about 13.6 GB and fit with room for a longer context. Decode reads every weight once per token, so the floor is about 12.2 GB over 900 GB per second, about 13.5 ms, near 74 tokens per second.

Alternatives: keep 4.125-bit weights and put a few layers on the CPU. About 0.9 GB spills; at roughly 80 GB per second of system memory bandwidth those layers add about 11 ms per token, which drops speed to about 38 tokens per second. Or cap the context at 4K with 4.125-bit weights and an 8-bit KV cache. That comes to about 14.9 GB, which fits only if the desktop and driver take closer to 1 GB than 1.5 GB, and agents can then hold less in context.

Recommendation: mixed 3.6-bit weights that keep attention and the first and last layers at higher precision, with an 8-bit KV cache, after an accuracy check against the 4-bit version (Q13). Offload stays as the fallback for users with 12 GB cards.

Risks: other apps also use GPU memory, so detect free memory at load time and choose the context size from it; a long context can still exceed the budget, so cap it and tell the user.

Why this is likely: NVIDIA's blog on local AI on Windows PCs describes the team's work running 27B dense models on RTX GPUs, and the job asks for fitting models to RTX and DGX PCs through quantization; the design round in recent NVIDIA reports is built on the team's own project (medium confidence for a design round, low for this exact prompt).

</details>

<a id="q12"></a>

#### Q12. Design how an app builds and caches inference engines on the user's own GPU, so first launch is fast enough and later launches load instantly across driver and GPU changes.

Round: Architecture and design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: JIT engine builds, caching, invalidation.

Given context: the app ships an ONNX model of about 4 GB. The runtime can build a GPU-specific engine on the user's machine in seconds to tens of seconds depending on model size and GPU, and it can save and reload a runtime cache. Users have GPUs from three architecture generations, laptops and desktops, and drivers update every few weeks.

<details>
<summary>Show answer</summary>

Task: Decide when engines are built, what the cache key is, how invalidation and corruption are handled, and what the user sees on first launch.

What they grade: a cache key complete enough to always load the right engine, a first-run plan that keeps the app usable, and failure handling for real PCs (full disks, two app instances, a driver update mid-session).

Approach: Build in three stages. At install or first launch, start a background build for the user's GPU. Until it finishes, run the model on a slower path that needs no build, such as a generic execution provider, and show a short "optimizing for your GPU" notice while the build runs. When the build completes, switch at the next request boundary.

Cache key: hash of the model file, the GPU architecture and device id, driver version, runtime version, precision, and the dynamic shape profile (maximum batch and context). Store engines under a directory named by the key hash, with a small manifest that holds the full key and a checksum.

Writes: build into a temporary file, fsync, then rename into place, which is atomic on the same volume. A file lock per key stops two app instances from building the same engine twice; the second instance waits or uses the slow path.

Load: check the manifest key and checksum before deserializing. On any mismatch or load error, delete the entry and rebuild in the background. Across millions of PCs, disk errors and partial writes will happen.

Numbers: with an engine about the size of the weights, 4 GB per key, and three or four keys over a year of driver updates, keep a byte budget of 12 GB and evict least recently used keys (the same structure as Q1). If the runtime supports weight-stripped engines that are refitted from the shipped weights, the cache entry drops to tens of MB and the budget problem mostly goes away.

Alternatives: shipping prebuilt engines for every architecture and driver combination makes downloads several times larger and still misses new drivers. Building synchronously at first launch is simplest but makes a user wait up to tens of seconds before the first answer, which reads as a broken app.

Risks: a driver update mid-session only shows at next launch, so check the key at startup; antivirus software can lock files during rename, so retry with backoff.

Why this is likely: NVIDIA's blog on TensorRT for RTX describes engines built just in time on the user's GPU and shipped through Windows ML, and recent NVIDIA design rounds are built on the team's own project (medium confidence for a design round, low for this exact prompt).

</details>

<a id="q13"></a>

#### Q13. Choose between INT4 AWQ, FP8 and NVFP4 for a local 8B model, and design the accuracy evaluation that decides whether the chosen format ships.

Round: Inference optimization deep dive. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Quantization formats, evaluation design, paired statistics.

Given context: the model runs on RTX GPUs from three generations; only the newest supports FP4 tensor core math and the two newest support FP8. The FP16 model is the reference. You have 1,000 graded task prompts and a held-out text set.

<details>
<summary>Show answer</summary>

Task: Compare the formats on memory and hardware support, then define the evaluation and the ship rule.

What they grade: format tradeoffs with numbers, an evaluation that compares items in pairs against the reference, and a decision rule fixed before the results come in.

Approach: Memory for 8 billion weights: FP16 is 16 GB, FP8 about 8 GB, INT4 AWQ with one 16-bit scale per 128 weights about 4.1 GB, and NVFP4 with one 8-bit scale per 16 values (4.5 bits per weight) about 4.5 GB. Decode reads all weights per token, so 4-bit formats are close to twice as fast as FP8 at batch 1. FP8 keeps accuracy closest to FP16 but runs on only two generations and needs 8 GB. NVFP4 runs at full speed only on the newest GPUs. INT4 AWQ runs on every generation, because it dequantizes to 16 bits inside the kernel. A reasonable plan ships INT4 AWQ as the default and NVFP4 for the newest GPUs, if both pass the same evaluation.

Evaluation: three measures against FP16 on the same prompts. Task accuracy on the 1,000 graded prompts, compared in pairs, because both models answer the same items and pairing removes item difficulty from the noise. The mean KL divergence between FP16 and quantized next-token distributions on the held-out text, which catches drift before it shows up as wrong answers. Long-context retrieval at 8K tokens, since quantization errors build up over long sequences.

Ship rule, fixed in advance: the 95 percent paired bootstrap interval for the accuracy drop must have its upper end under 1 point, no task category may drop by more than 2 points, and mean KL must stay under a threshold set from FP8 against FP16.

Code:

```python
import math, random

def paired_bootstrap(ref, new, iters=4000, seed=0):
    rng = random.Random(seed)
    n = len(ref)
    diffs = [r - q for r, q in zip(ref, new)]
    point = sum(diffs) / n
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return point, boots[int(0.025 * iters)], boots[int(0.975 * iters) - 1]

def mean_kl(p_rows, q_rows):
    return sum(sum(p * math.log(p / q) for p, q in zip(pr, qr) if p > 0) for pr, qr in zip(p_rows, q_rows)) / len(p_rows)

if __name__ == "__main__":
    rng = random.Random(1)
    ref = [1 if rng.random() < 0.72 else 0 for _ in range(1000)]
    good = [r if rng.random() > 0.005 else 1 - r for r in ref]
    bad = [0 if (r == 1 and rng.random() < 0.06) else r for r in ref]
    pg, lo_g, hi_g = paired_bootstrap(ref, good)
    pb, lo_b, hi_b = paired_bootstrap(ref, bad)
    print(f"good: drop {pg:.3f} CI [{lo_g:.3f}, {hi_g:.3f}]  bad: drop {pb:.3f} CI [{lo_b:.3f}, {hi_b:.3f}]")
    assert hi_g < 0.01 and hi_b > 0.01            # the ship rule: upper end under 1 point
    assert lo_b > 0
    p = [[0.7, 0.2, 0.1]]; same = mean_kl(p, p); off = mean_kl(p, [[0.5, 0.3, 0.2]])
    assert same == 0 and off > 0
    print("q13 ok")
```

Verify: under the ship rule, the bootstrap code passes a format that flips half a percent of answers in either direction and fails one that loses 6 percent of correct answers; KL is zero for identical distributions and positive otherwise.

Pitfalls: compare items in pairs; pair perplexity with task accuracy and KL; write the ship threshold down before the results come in.

Follow-ups: which layers to keep in higher precision when the 4-bit version fails one category; how calibration data choice affects AWQ scales.

Why this is likely: a new-grad NVIDIA report on a vendor site describes an interview round on LLM inference optimization, and the job asks for quantization, distillation and pruning to fit models to RTX PCs; this is the evaluation question the AI-era rules require (low confidence for the format).

</details>

<a id="q14"></a>

#### Q14. A desktop has two RTX GPUs over PCIe and no NVLink. Choose between tensor parallel and layer split for single-user decode of a 27B model, with numbers.

Round: Architecture and design. AI policy: Not allowed. Type: Design. Difficulty: Hard. Topic: Multi-GPU inference, communication cost.

Given assumptions: two GPUs with 16 GB and about 900 GB per second each, PCIe with about 25 GB per second of usable bandwidth between them and roughly 15 microseconds per small transfer including synchronization, a 27B model with 64 layers and hidden size 5,120 in a 4.125-bit format (about 13.9 GB), batch 1.

<details>
<summary>Show answer</summary>

Task: Estimate tokens per second for each split, choose one, and name what changes the answer.

What they grade: knowing that batch-1 decode is limited by memory bandwidth, counting the communication per token for each split, and naming when the choice flips.

Approach: On one GPU the weights barely fit with no KV cache, so two GPUs are needed for room alone. The question is whether the second GPU also adds speed.

Layer split puts layers 0 to 31 on one GPU and 32 to 63 on the other. Each token crosses PCIe once, a 10 KB activation, about 15 microseconds. But the GPUs work one after the other, so at batch 1 the time per token is the same as one GPU reading all the weights: about 15.4 ms, near 65 tokens per second. It adds memory, not speed.

Tensor parallel splits every layer's matrices across both GPUs, so each GPU reads half the weights per token, about 7.7 ms. Each layer needs two all-reduce operations (after attention and after the MLP) of a 10 KB vector. That is 128 small exchanges per token at about 15 microseconds each, about 1.9 ms, and the bytes themselves are negligible. Time per token is about 9.7 ms, near 103 tokens per second, 1.6x the layer split.

Numbers:

```python
w = 27e9 * 4.125 / 8
bw = 900e9
layer_split = w / bw + 15e-6
act = 5120 * 2
tp = (w / 2) / bw + 2 * 64 * (15e-6 + act / 25e9)
print(f"layer split {1 / layer_split:.0f} tok/s, tensor parallel {1 / tp:.0f} tok/s")
assert 60 < 1 / layer_split < 70 and 100 < 1 / tp < 108
assert 1.5 < layer_split / tp < 1.7
slow = (w / 2) / bw + 2 * 64 * (60e-6 + act / 25e9)
assert slow > layer_split * 0.9
print("q14 ok")
```

Alternatives: layer split wins for batch serving, where both GPUs stay busy on different requests in a pipeline, and when the link is slow. The check in the code shows that at 60 microseconds per exchange tensor parallel loses most of its gain, so measure the real all-reduce latency on the target board before choosing. A hybrid keeps tensor parallel inside attention and MLP and avoids it for the small ops.

Recommendation: tensor parallel for single-user chat on a dual-GPU desktop, with the KV cache split by attention heads so each GPU holds half, and layer split as the fallback when the two GPUs differ in memory or speed.

Risks: mismatched GPUs make tensor parallel wait for the slower card every layer; PCIe topology through the chipset can add latency, so detect it and pick the split at load time.

Why this is likely: NVIDIA's blog on local AI on Windows PCs describes tensor parallelism on dual-GPU desktops in llama.cpp as part of the team's work, and recent NVIDIA design rounds are built on the team's project (medium confidence for a design round, low for this exact prompt).

</details>

<a id="q15"></a>

#### Q15. Estimate the decode speedup from multi-token prediction drafts and choose the draft length, given an acceptance rate and the cost of drafting and verifying.

Round: Inference optimization deep dive. AI policy: Not allowed. Type: Concept plus code. Difficulty: Medium. Topic: Speculative decoding, multi-token prediction.

Given assumptions: the model has extra multi-token prediction heads that propose k draft tokens per step; each draft token costs 5 percent of a normal decode step; verifying k drafts in one forward pass costs 1 + 0.1k steps, because extra tokens add some compute even though weights are read once; each draft token is accepted with probability 0.7, independently, and the first rejection ends the run.

<details>
<summary>Show answer</summary>

Task: Derive tokens per step and cost per step, find the best k, and say what moves the answer.

What they grade: the expected accepted length formula, a cost model tied to why decode is memory bound, and judgment about real acceptance rates.

Approach: Each verification step always produces at least one token (the model's own next token after the last accepted draft). With per-token acceptance a and k drafts, the expected tokens per step are 1 + a + a^2 + ... + a^k, which equals (1 - a^(k+1)) / (1 - a). The cost per step is the drafting cost 0.05k plus the verification cost 1 + 0.1k, so 1 + 0.15k. The speedup over plain decoding is the ratio of the two.

With a = 0.7: k = 1 gives 1.7 tokens for 1.15 cost, about 1.48x; k = 2 gives about 1.69x; k = 3 gives 2.53 tokens for 1.45 cost, about 1.75x; k = 4 gives about 1.73x, so the gain peaks at k = 3. Longer drafts add cost for every step while the chance that the fourth draft survives is only 0.7^4, about 0.24.

It works because at batch 1 the GPU spends a decode step mostly reading weights, so checking 4 tokens in one pass costs little more than generating 1. On a busy server at large batch, the GPU is already compute bound and the extra verification compute erases most of the gain.

Code:

```python
def tokens_per_step(a, k):
    return (1 - a ** (k + 1)) / (1 - a)

def speedup(a, k, draft=0.05, verify=0.1):
    return tokens_per_step(a, k) / (1 + (draft + verify) * k)

if __name__ == "__main__":
    a = 0.7
    table = {k: speedup(a, k) for k in range(1, 9)}
    for k, s in table.items():
        print(k, round(tokens_per_step(a, k), 3), round(s, 3))
    best = max(table, key=table.get)
    assert best == 3 and 1.74 < table[3] < 1.76
    assert abs(tokens_per_step(a, 1) - 1.7) < 1e-12
    assert max(range(1, 12), key=lambda k: speedup(0.9, k)) > best
    assert max(range(1, 12), key=lambda k: speedup(0.5, k)) < best
    print("q15 ok")
```

Verify: k = 1 gives exactly 1.7 tokens per step; the best k rises with a higher acceptance rate and falls with a lower one, as the last two asserts check. In a real system, log the measured acceptance per position, because acceptance usually drops for later drafts and that lowers the best k further.

Pitfalls: model rejections explicitly; count verification cost; quote every speedup with the acceptance rate behind it, since code completion and free chat differ a lot.

Follow-ups: pick k per request from recent acceptance; how sampling at temperature above zero changes the acceptance test.

Why this is likely: NVIDIA's blog on local AI on Windows PCs credits the team's llama.cpp work with about 2x on 27B dense models from multi-token prediction and Programmatic Dependent Launch, so a question on the math behind it fits the inference deep dive (low to medium confidence).

</details>

### Behavioral (no AI, as at NVIDIA)

<a id="q16"></a>

#### Q16. Walk me through an inference optimization you owned and landed in a project other people maintain. What was your part, how did you prove the gain, and what pushback did you get?

Round: Hiring manager round. AI policy: Not allowed. Type: Behavioral. Difficulty: Medium. Topic: Ownership, measurement, open-source and partner work.

<details>
<summary>Show answer</summary>

Task: Tell one story in about four minutes that shows what you personally did, numbers before and after, and how you got maintainers or partners to accept the change.

What they grade: a clear split between your work and the team's, measurement that would survive a skeptical reviewer, and how you handled disagreement with people outside your reporting line.

Approach: Pick a change with a number attached, for example "cut time to first token for a 7B model on a 12 GB laptop GPU from 2.4 s to 0.9 s" or "removed a host sync in a runtime's decode loop for a 14 percent gain in tokens per second". Structure it in five parts.

1. Context in two sentences: the project, the users, and the problem they reported.
2. Your part: what you found and built, stated with "I". Name what others did. The hiring manager round in recent NVIDIA reports asks directly about division of labor, so be exact.
3. Proof: the benchmark, the hardware, the number of runs and the spread, and the correctness check (identical greedy outputs, or an accuracy check for numeric changes).
4. Pushback: what a maintainer or partner objected to, such as code complexity, a regression on another backend, or hardware they could not test. Say what you changed in response, for example splitting the patch, adding a flag, or providing CI results on their hardware.
5. Result and follow-through: when it merged, what users saw, and what you would do differently.

Verify: before the interview, check every number in the story against your notes or the public pull request, and prepare the follow-up details: profiler screenshots you can describe, the exact command line, and the reviewer's main objection in their words.

Pitfalls: credit the team's share by name; give every gain a baseline and the hardware; pick a pushback story where the other side had a fair point, because that shows partnership.

Follow-ups: what you would do if a partner's release date forced a riskier change; how you keep a fork in sync when upstream refuses a patch.

Why this is likely: recent first-hand senior reports at NVIDIA describe a hiring manager round on previous projects and division of labor, and the job stresses work with industry partners and contributions to open-source AI projects (medium confidence).

</details>

## Prep checklist

- [ ] Solve 10 to 15 medium problems on caches, stacks and parsing in C++ without autocomplete, and build one hash map and one linked list with no standard library containers.
- [ ] Write memmove, a bounded queue and a binary header parser from scratch, and run each under AddressSanitizer, UndefinedBehaviorSanitizer or ThreadSanitizer.
- [ ] Practice on a whiteboard at least twice, since NVIDIA requires an in-person onsite before an offer.
- [ ] Do three live code review drills on C++ loaders and kernels: plant an overflow, an off-by-one and an API that does not exist, and find them aloud in 20 minutes.
- [ ] Do the memory math for 8B, 14B and 27B models at 4, 8 and 16 bits, with the KV cache at 4K and 8K tokens, on paper in under five minutes each.
- [ ] Profile one local model with Nsight Systems and explain the CPU and GPU lanes, launch gaps and syncs in one token.
- [ ] Build a model with TensorRT for RTX or llama.cpp on your own GPU, and measure tokens per second and time to first token for two quantization formats.
- [ ] Prepare a paired evaluation of a quantized model against its FP16 reference with a bootstrap interval and a ship rule.
- [ ] Be able to derive the expected accepted tokens for speculative decoding and the communication count for tensor parallel decode.
- [ ] Prepare one project story with your exact share of the work, the baseline, the hardware and the pushback you handled.
- [ ] Ask the recruiter which rounds you will get, which language the coding rounds use, and which rounds are in person.

## Sources

- https://www.nvidia.com/en-us/about-nvidia/careers/how-we-hire/
- https://developer.nvidia.com/blog/ (NVIDIA Technical Blog post on building personal AI agents on Windows PCs: llama.cpp gains, dual-GPU tensor parallelism, OpenShell)
- https://developer.nvidia.com/blog/nvidia-tensorrt-for-rtx-introduces-an-optimized-inference-ai-library-on-windows
- https://docs.nvidia.com/deeplearning/tensorrt-rtx/1.2/index.html
- LeetCode Discuss: two recent first-hand senior software engineer reports from other NVIDIA teams (posts 7542688 and 7820756)
- https://www.glassdoor.com/Interview/NVIDIA-Senior-Systems-Software-Engineer-Interview-Questions-EI_IE7633.0,6_KO7,39.htm (first-hand senior system software engineer reports, other teams)
- https://www.calibrd.com/interview-prep/nvidia-interview (prep site, medium confidence)
- https://ihitsuperhuman.medium.com/interview-experience-nvidia-senior-system-software-engineer-2024-30eb979ee025 (older first-hand report, medium to low confidence)
- https://www.linkjob.ai/interview-questions/how-i-nailed-my-nvidia-new-grad-interview-in-2026 (new-grad report on a vendor site, low confidence)
- https://github.com/liquidslr/leetcode-company-wise-problems (crowd-reported company tags, low confidence)
