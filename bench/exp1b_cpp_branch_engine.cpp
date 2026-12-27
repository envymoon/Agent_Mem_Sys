// Direction 1B — Real C++17 Multi-Level Agent Memory Branch-Tree Engine
// Linked directly against official nmslib/hnswlib C++17 headers & real LoCoMo + LongMemEval_S
// all-MiniLM-L6-v2 (384-D) embeddings + real Entity/Session Co-occurrence Graph.
//
// Measures head-to-head:
//   - Exp 1: Large-K Scaling (K = 100, 500, 1000, 2000, 5000 ops at Depth=1):
//            B1_OS_PageCoW_4KB vs. B3_SW_LinearOverlay vs. B4_SW_LocalHNSW_Overlay
//   - Exp 2: Deep Multi-Level Nested Branch Trees (Depth = 1, 2, 4, 6, 8; 250 ops/level):
//            B1_Nested_PageCoW_4KB vs. B3_SW_TreeOverlay_Chained vs. B5_SW_TreeOverlay_BitsetFlat
//            Exposing exact C++ microarchitectural bottlenecks:
//              * Per-hop branch-chain hash probe tax (unprefetched random lookups inside hnswlib)
//              * Dead-hub wasted 1,536-B vector fetches & AVX2 distance evals before filter reject
//              * Multi-level delta scan & inter-level tombstone deduplication cost
//              * 2-hop Entity Graph multi-level EdgePatch lookup overhead
//   - Exp 3: Real Hot-Topic Dead-Hub Stress (10% / 30% / 50% / 70% of real query neighborhood
//            revised/forgotten): Post-Filter Recall@10 collapse vs. In-Traversal Hop/Bandwidth blowup.
//
// Compile:
//   g++ -O3 -march=native -mavx2 -mfma -std=c++17 -pthread \
//       -I/home/antigravity/exp1b_assets/hnswlib \
//       bench/exp1b_cpp_branch_engine.cpp -o /tmp/exp1b_cpp_branch_engine

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <immintrin.h>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <sstream>
#include <string>
#include <sys/resource.h>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <x86intrin.h>

#include "hnswlib/hnswlib.h"

using Clock = std::chrono::steady_clock;

static inline double us_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::micro>(Clock::now() - t0).count();
}

static inline double ms_since(Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

static inline uint64_t rdtsc_now() {
    return __rdtsc();
}

// Fast AVX2+FMA inner product for 384-D float32 unit vectors (distance = 1.0f - dot)
static inline float ip_dist_avx2_384(const float* a, const float* b) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    for (int i = 0; i < 384; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    __m256 sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 lo = _mm256_castps256_ps128(sum);
    __m128 hi = _mm256_extractf128_ps(sum, 1);
    __m128 r = _mm_add_ps(lo, hi);
    r = _mm_hadd_ps(r, r);
    r = _mm_hadd_ps(r, r);
    return 1.0f - _mm_cvtss_f32(r);
}

struct SmapsInfo {
    uint64_t rss_bytes = 0;
    uint64_t private_dirty_bytes = 0;
};

static SmapsInfo read_smaps_rollup() {
    SmapsInfo info;
    std::ifstream f("/proc/self/smaps_rollup");
    std::string line;
    while (std::getline(f, line)) {
        if (line.rfind("Rss:", 0) == 0) {
            uint64_t kb = 0;
            sscanf(line.c_str(), "Rss: %lu", &kb);
            info.rss_bytes = kb * 1024ULL;
        } else if (line.rfind("Private_Dirty:", 0) == 0) {
            uint64_t kb = 0;
            sscanf(line.c_str(), "Private_Dirty: %lu", &kb);
            info.private_dirty_bytes = kb * 1024ULL;
        }
    }
    return info;
}

static long read_minflt() {
    struct rusage ru;
    getrusage(RUSAGE_SELF, &ru);
    return ru.ru_minflt;
}

struct LatencyStats {
    double mean = 0, p50 = 0, p95 = 0, p99 = 0;
};

static LatencyStats summarize_vec(std::vector<double> v) {
    LatencyStats s;
    if (v.empty()) return s;
    double sum = 0.0;
    for (double x : v) sum += x;
    s.mean = sum / v.size();
    std::sort(v.begin(), v.end());
    auto at = [&](double q) {
        size_t idx = std::min(v.size() - 1, static_cast<size_t>(q * v.size()));
        return v[idx];
    };
    s.p50 = at(0.50);
    s.p95 = at(0.95);
    s.p99 = at(0.99);
    return s;
}

struct RealDataset {
    uint32_t dim = 0;
    uint32_t n_parent = 0;
    uint32_t n_branch_pool = 0;
    uint32_t n_queries = 0;
    uint32_t entity_deg = 0;
    std::vector<float> parent_vecs;
    std::vector<float> branch_vecs;
    std::vector<float> query_vecs;
    std::vector<uint32_t> entity_adj;     // n_parent * entity_deg
    std::vector<uint32_t> hot_parent_ids; // n_queries * 16

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[8];
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (hdr[0] != 0x31424D45) return false;
        dim = hdr[1];
        n_parent = hdr[2];
        n_branch_pool = hdr[3];
        n_queries = hdr[4];
        entity_deg = hdr[5];

        parent_vecs.resize(static_cast<size_t>(n_parent) * dim);
        branch_vecs.resize(static_cast<size_t>(n_branch_pool) * dim);
        query_vecs.resize(static_cast<size_t>(n_queries) * dim);
        entity_adj.resize(static_cast<size_t>(n_parent) * entity_deg);
        hot_parent_ids.resize(static_cast<size_t>(n_queries) * 16);

        f.read(reinterpret_cast<char*>(parent_vecs.data()), parent_vecs.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(branch_vecs.data()), branch_vecs.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(query_vecs.data()), query_vecs.size() * sizeof(float));
        f.read(reinterpret_cast<char*>(entity_adj.data()), entity_adj.size() * sizeof(uint32_t));
        f.read(reinterpret_cast<char*>(hot_parent_ids.data()), hot_parent_ids.size() * sizeof(uint32_t));
        return f.good();
    }
};

// One level in a multi-level Agent Memory branch tree (Root -> L1 -> L2 -> ... -> LD)
struct BranchDeltaLevel {
    std::vector<float> new_vecs;     // contiguous M * 384
    std::vector<uint32_t> new_ids;   // external IDs
    std::unordered_set<uint32_t> tombstones;
    std::unordered_map<uint32_t, std::array<uint32_t, 8>> edge_patches;

    size_t payload_bytes() const {
        return new_vecs.size() * sizeof(float)
             + new_ids.size() * sizeof(uint32_t)
             + tombstones.size() * 16
             + edge_patches.size() * 48;
    }
};

// Instrumented hnswlib filter walking a multi-level chained branch tree (Depth levels)
class ChainedBranchFilter : public hnswlib::BaseFilterFunctor {
public:
    const std::vector<const BranchDeltaLevel*>& chain; // leaf -> ... -> L1
    mutable uint64_t calls = 0;
    mutable uint64_t hash_probes = 0;
    mutable uint64_t rejects = 0;
    mutable uint64_t filter_cycles = 0;

    explicit ChainedBranchFilter(const std::vector<const BranchDeltaLevel*>& c) : chain(c) {}

    bool operator()(hnswlib::labeltype label) override {
        uint64_t c0 = rdtsc_now();
        calls++;
        uint32_t id = static_cast<uint32_t>(label);
        for (const auto* lvl : chain) {
            hash_probes++;
            if (lvl->tombstones.find(id) != lvl->tombstones.end()) {
                rejects++;
                filter_cycles += (rdtsc_now() - c0);
                return false;
            }
        }
        filter_cycles += (rdtsc_now() - c0);
        return true;
    }
};

// Strongest pure-software filter ablation: pre-flattened contiguous bitset over Parent IDs
class FlattenedBitsetFilter : public hnswlib::BaseFilterFunctor {
public:
    const std::vector<uint64_t>& bitset; // 1 bit per parent ID (1 = tombstoned)
    mutable uint64_t calls = 0;
    mutable uint64_t rejects = 0;
    mutable uint64_t filter_cycles = 0;

    explicit FlattenedBitsetFilter(const std::vector<uint64_t>& bs) : bitset(bs) {}

    bool operator()(hnswlib::labeltype label) override {
        uint64_t c0 = rdtsc_now();
        calls++;
        uint32_t id = static_cast<uint32_t>(label);
        size_t word = id >> 6;
        bool dead = (word < bitset.size()) && ((bitset[word] >> (id & 63)) & 1ULL);
        if (dead) rejects++;
        filter_cycles += (rdtsc_now() - c0);
        return !dead;
    }
};

// 2-hop Entity Graph traversal on mutated base (B1_OS_PageCoW_4KB)
static uint64_t entity_2hop_base(const uint32_t* adj, uint32_t n_parent, const uint32_t* seeds, int n_seeds) {
    uint64_t acc = 0;
    for (int i = 0; i < n_seeds; i++) {
        uint32_t s = seeds[i] < n_parent ? seeds[i] : (seeds[i] % n_parent);
        const uint32_t* h1 = adj + static_cast<size_t>(s) * 8;
        for (int j = 0; j < 8; j++) {
            uint32_t u = h1[j] < n_parent ? h1[j] : (h1[j] % n_parent);
            const uint32_t* h2 = adj + static_cast<size_t>(u) * 8;
            for (int k = 0; k < 8; k++) acc += h2[k];
        }
    }
    return acc;
}

// 2-hop Entity Graph traversal probing a Depth-level chained EdgePatch map
static uint64_t entity_2hop_chained(
    const uint32_t* base_adj,
    uint32_t n_parent,
    const std::vector<const BranchDeltaLevel*>& chain,
    const uint32_t* seeds,
    int n_seeds,
    uint64_t& edge_hash_probes_out
) {
    auto lookup = [&](uint32_t id) -> const uint32_t* {
        for (const auto* lvl : chain) {
            edge_hash_probes_out++;
            auto it = lvl->edge_patches.find(id);
            if (it != lvl->edge_patches.end()) return it->second.data();
        }
        uint32_t idx = id < n_parent ? id : (id % n_parent);
        return base_adj + static_cast<size_t>(idx) * 8;
    };
    uint64_t acc = 0;
    for (int i = 0; i < n_seeds; i++) {
        const uint32_t* h1 = lookup(seeds[i]);
        for (int j = 0; j < 8; j++) {
            const uint32_t* h2 = lookup(h1[j]);
            for (int k = 0; k < 8; k++) acc += h2[k];
        }
    }
    return acc;
}

// 2-hop Entity Graph traversal probing a single flattened EdgePatch map
static uint64_t entity_2hop_flat(
    const uint32_t* base_adj,
    uint32_t n_parent,
    const std::unordered_map<uint32_t, std::array<uint32_t, 8>>& flat_edges,
    const uint32_t* seeds,
    int n_seeds,
    uint64_t& edge_hash_probes_out
) {
    auto lookup = [&](uint32_t id) -> const uint32_t* {
        edge_hash_probes_out++;
        auto it = flat_edges.find(id);
        if (it != flat_edges.end()) return it->second.data();
        uint32_t idx = id < n_parent ? id : (id % n_parent);
        return base_adj + static_cast<size_t>(idx) * 8;
    };
    uint64_t acc = 0;
    for (int i = 0; i < n_seeds; i++) {
        const uint32_t* h1 = lookup(seeds[i]);
        for (int j = 0; j < 8; j++) {
            const uint32_t* h2 = lookup(h1[j]);
            for (int k = 0; k < 8; k++) acc += h2[k];
        }
    }
    return acc;
}

// Compute exact brute-force Top-10 ground truth over the active branch universe
static std::vector<std::unordered_set<uint32_t>> compute_exact_gt(
    const RealDataset& ds,
    int n_eval_q,
    const std::unordered_set<uint32_t>& dead_ids,
    const std::vector<float>& added_vecs,
    const std::vector<uint32_t>& added_ids
) {
    std::vector<std::unordered_set<uint32_t>> gt(n_eval_q);
    uint32_t n_add = static_cast<uint32_t>(added_ids.size());
    for (int qi = 0; qi < n_eval_q; qi++) {
        const float* q = ds.query_vecs.data() + static_cast<size_t>(qi) * ds.dim;
        std::priority_queue<std::pair<float, uint32_t>> pq; // max-heap of smallest 10 dists
        for (uint32_t pid = 0; pid < ds.n_parent; pid++) {
            if (dead_ids.find(pid) != dead_ids.end()) continue;
            float d = ip_dist_avx2_384(q, ds.parent_vecs.data() + static_cast<size_t>(pid) * ds.dim);
            if (pq.size() < 10) {
                pq.emplace(d, pid);
            } else if (d < pq.top().first) {
                pq.pop();
                pq.emplace(d, pid);
            }
        }
        for (uint32_t ai = 0; ai < n_add; ai++) {
            uint32_t aid = added_ids[ai];
            if (dead_ids.find(aid) != dead_ids.end()) continue;
            float d = ip_dist_avx2_384(q, added_vecs.data() + static_cast<size_t>(ai) * ds.dim);
            if (pq.size() < 10) {
                pq.emplace(d, aid);
            } else if (d < pq.top().first) {
                pq.pop();
                pq.emplace(d, aid);
            }
        }
        while (!pq.empty()) {
            gt[qi].insert(pq.top().second);
            pq.pop();
        }
    }
    return gt;
}

// Helper to run a lambda inside a clean Linux fork() child and return its string JSON payload
template <typename Fn>
static std::string run_in_fork_json(Fn&& fn) {
    int pipefd[2];
    if (pipe(pipefd) != 0) {
        perror("pipe");
        exit(1);
    }
    pid_t pid = fork();
    if (pid == 0) {
        close(pipefd[0]);
        std::string res = fn();
        size_t off = 0;
        while (off < res.size()) {
            ssize_t w = write(pipefd[1], res.data() + off, res.size() - off);
            if (w <= 0) break;
            off += static_cast<size_t>(w);
        }
        close(pipefd[1]);
        _exit(0);
    } else {
        close(pipefd[1]);
        std::string out;
        char buf[4096];
        ssize_t r;
        while ((r = read(pipefd[0], buf, sizeof(buf))) > 0) {
            out.append(buf, static_cast<size_t>(r));
        }
        close(pipefd[0]);
        int st = 0;
        waitpid(pid, &st, 0);
        return out;
    }
}

// Calibrate TSC frequency (cycles per microsecond)
static double calibrate_tsc_per_us() {
    auto t0 = Clock::now();
    uint64_t c0 = rdtsc_now();
    usleep(50000); // 50 ms
    uint64_t c1 = rdtsc_now();
    double dt_us = us_since(t0);
    return static_cast<double>(c1 - c0) / dt_us;
}

// Build a deduplicated pool of real hot parent IDs drawn from actual LoCoMo+LongMemEval top-16 neighborhoods
static std::vector<uint32_t> build_hot_parent_pool(const RealDataset& ds) {
    std::vector<uint32_t> pool;
    std::unordered_set<uint32_t> seen;
    for (int rank = 0; rank < 16; rank++) {
        for (uint32_t qi = 0; qi < ds.n_queries; qi++) {
            uint32_t id = ds.hot_parent_ids[static_cast<size_t>(qi) * 16 + rank];
            if (seen.insert(id).second) pool.push_back(id);
        }
    }
    // Pad with remaining parent IDs if needed for huge K=5000
    for (uint32_t id = 0; id < ds.n_parent && pool.size() < 8000; id++) {
        if (seen.insert(id).second) pool.push_back(id);
    }
    return pool;
}

int main() {
    const std::string bin_path = "/home/antigravity/exp1b_assets/real_agent_mem_384d.bin";
    const std::string out_json = "results/local/exp1b_cpp_engine/results.json";

    RealDataset ds;
    if (!ds.load(bin_path)) {
        std::cerr << "ERROR: Failed to load real dataset binary at " << bin_path << "\n";
        return 1;
    }
    double tsc_per_us = calibrate_tsc_per_us();
    std::cout << "[C++17] Loaded REAL LoCoMo+LongMemEval dataset: N_parent=" << ds.n_parent
              << ", N_branch_pool=" << ds.n_branch_pool
              << ", N_queries=" << ds.n_queries
              << ", dim=" << ds.dim
              << " | TSC=" << std::fixed << std::setprecision(1) << tsc_per_us << " cyc/us\n" << std::flush;

    // Build Parent HNSW (M=16, ef_construction=100, ef_search=100, allow_replace_deleted=true, zero realloc)
    const size_t M = 16;
    const size_t EF_C = 100;
    const size_t EF_S = 100;
    const size_t MAX_ELEM = ds.n_parent + 12000;

    hnswlib::InnerProductSpace space(ds.dim);
    auto t_bld = Clock::now();
    hnswlib::HierarchicalNSW<float> parent_hnsw(&space, MAX_ELEM, M, EF_C, 42, true);
    for (uint32_t i = 0; i < ds.n_parent; i++) {
        parent_hnsw.addPoint(ds.parent_vecs.data() + static_cast<size_t>(i) * ds.dim, i);
    }
    parent_hnsw.setEf(EF_S);
    double build_s = ms_since(t_bld) / 1000.0;

    // Warmup visited_list_pool so clean baseline is steady-state
    for (int qi = 0; qi < 20; qi++) {
        auto r = parent_hnsw.searchKnn(ds.query_vecs.data() + static_cast<size_t>(qi) * ds.dim, 10);
        (void)r.size();
    }
    SmapsInfo sm_parent = read_smaps_rollup();
    double parent_rss_mb = sm_parent.rss_bytes / (1024.0 * 1024.0);
    std::cout << "[C++17] Parent HNSW built in " << std::setprecision(2) << build_s
              << "s | Parent RSS = " << parent_rss_mb << " MB\n" << std::flush;

    const int N_EVAL_Q = 200; // 200 real LoCoMo + LongMemEval (incl. knowledge-update) queries
    auto hot_pool = build_hot_parent_pool(ds);

    // Measure Clean Unfiltered Parent Baseline on 200 real queries
    std::vector<double> base_lats;
    base_lats.reserve(N_EVAL_Q);
    parent_hnsw.metric_hops = 0;
    parent_hnsw.metric_distance_computations = 0;
    uint64_t sink = 0;
    for (int qi = 0; qi < N_EVAL_Q; qi++) {
        const float* q = ds.query_vecs.data() + static_cast<size_t>(qi) * ds.dim;
        auto t0 = Clock::now();
        auto pq = parent_hnsw.searchKnn(q, 10);
        uint32_t seeds[10];
        int ns = 0;
        while (!pq.empty() && ns < 10) { seeds[ns++] = static_cast<uint32_t>(pq.top().second); pq.pop(); }
        sink += entity_2hop_base(ds.entity_adj.data(), ds.n_parent, seeds, ns);
        base_lats.push_back(us_since(t0));
    }
    auto base_stat = summarize_vec(base_lats);
    double base_hops = static_cast<double>(parent_hnsw.metric_hops.load()) / N_EVAL_Q;
    double base_dists = static_cast<double>(parent_hnsw.metric_distance_computations.load()) / N_EVAL_Q;
    std::cout << "[Baseline Clean Parent] q_p50/p95/p99=" << base_stat.p50 << "/" << base_stat.p95 << "/" << base_stat.p99
              << " us | hops/q=" << base_hops << " | dist_evals/q=" << base_dists << "\n" << std::flush;

    std::ostringstream json_out;
    json_out << std::fixed << std::setprecision(3);
    json_out << "{\n";
    json_out << "  \"config\": {\"n_parent\": " << ds.n_parent << ", \"dim\": " << ds.dim
             << ", \"M\": " << M << ", \"ef_c\": " << EF_C << ", \"ef_s\": " << EF_S
             << ", \"n_eval_queries\": " << N_EVAL_Q
             << ", \"parent_rss_mb\": " << parent_rss_mb
             << ", \"tsc_cycles_per_us\": " << tsc_per_us << "},\n";
    json_out << "  \"clean_parent_baseline\": {\"p50_us\": " << base_stat.p50
             << ", \"p95_us\": " << base_stat.p95 << ", \"p99_us\": " << base_stat.p99
             << ", \"mean_us\": " << base_stat.mean
             << ", \"hops_per_q\": " << base_hops
             << ", \"dist_evals_per_q\": " << base_dists << "},\n";

    // =========================================================================
    // EXP 1: Large-K Scaling (K = 100, 500, 1000, 2000, 5000 at Depth = 1)
    // =========================================================================
    std::cout << "\n=== EXP 1: Large-K Scaling (Depth=1, K = 100..5,000 Real LoCoMo+LongMemEval Ops) ===\n" << std::flush;
    std::vector<int> k_list = {100, 500, 1000, 2000, 5000};
    json_out << "  \"exp1_large_k_scaling\": [\n";

    for (size_t ki = 0; ki < k_list.size(); ki++) {
        int K = k_list[ki];
        int n_ret = K / 2;
        int n_ref = K / 4;
        int n_fgt = K - n_ret - n_ref;

        // Build deterministic real-data workload for this K
        std::vector<float> add_vecs(static_cast<size_t>(n_ret + n_ref) * ds.dim);
        std::vector<uint32_t> add_ids(n_ret + n_ref);
        std::vector<uint32_t> del_ids;
        del_ids.reserve(n_ref + n_fgt);
        std::unordered_set<uint32_t> dead_set;

        for (int i = 0; i < n_ret; i++) {
            add_ids[i] = ds.n_parent + i;
            std::memcpy(add_vecs.data() + static_cast<size_t>(i) * ds.dim,
                        ds.branch_vecs.data() + static_cast<size_t>(i) * ds.dim,
                        ds.dim * sizeof(float));
        }
        for (int i = 0; i < n_ref; i++) {
            uint32_t old_id = hot_pool[i];
            del_ids.push_back(old_id);
            dead_set.insert(old_id);
            add_ids[n_ret + i] = ds.n_parent + n_ret + i;
            // Revised belief: blend old memory with real held-out utterance (realistic Reflect revision!)
            const float* vo = ds.parent_vecs.data() + static_cast<size_t>(old_id) * ds.dim;
            const float* vn = ds.branch_vecs.data() + static_cast<size_t>(n_ret + i) * ds.dim;
            float* dst = add_vecs.data() + static_cast<size_t>(n_ret + i) * ds.dim;
            float norm2 = 0.0f;
            for (uint32_t d = 0; d < ds.dim; d++) {
                dst[d] = 0.7f * vo[d] + 0.3f * vn[d];
                norm2 += dst[d] * dst[d];
            }
            float invn = 1.0f / (std::sqrt(norm2) + 1e-9f);
            for (uint32_t d = 0; d < ds.dim; d++) dst[d] *= invn;
        }
        for (int i = 0; i < n_fgt; i++) {
            uint32_t fid = hot_pool[n_ref + i];
            del_ids.push_back(fid);
            dead_set.insert(fid);
        }

        auto gt = compute_exact_gt(ds, N_EVAL_Q, dead_set, add_vecs, add_ids);

        // --- B1: Real C++ Linux 4 KB OS Page CoW ---
        std::string b1_json = run_in_fork_json([&]() {
            SmapsInfo sm0 = read_smaps_rollup();
            long mf0 = read_minflt();
            auto tw0 = Clock::now();
            for (size_t i = 0; i < add_ids.size(); i++) {
                parent_hnsw.addPoint(add_vecs.data() + i * ds.dim, add_ids[i]);
            }
            for (uint32_t did : del_ids) {
                parent_hnsw.markDelete(did);
                uint32_t* row = ds.entity_adj.data() + static_cast<size_t>(did) * 8;
                for (int j = 0; j < 8; j++) row[j] = (did + j + 1) % ds.n_parent;
            }
            double write_ms = ms_since(tw0);
            SmapsInfo sm1 = read_smaps_rollup();
            long mf1 = read_minflt();
            double pd_mb = (sm1.private_dirty_bytes > sm0.private_dirty_bytes)
                         ? (sm1.private_dirty_bytes - sm0.private_dirty_bytes) / (1024.0 * 1024.0) : 0.0;

            parent_hnsw.metric_hops = 0;
            parent_hnsw.metric_distance_computations = 0;
            std::vector<double> lats;
            lats.reserve(N_EVAL_Q);
            double rec_sum = 0.0;
            uint64_t l_sink = 0;
            for (int qi = 0; qi < N_EVAL_Q; qi++) {
                const float* q = ds.query_vecs.data() + static_cast<size_t>(qi) * ds.dim;
                auto tq0 = Clock::now();
                auto pq = parent_hnsw.searchKnn(q, 10);
                uint32_t seeds[10];
                int ns = 0, hits = 0;
                while (!pq.empty() && ns < 10) {
                    uint32_t id = static_cast<uint32_t>(pq.top().second);
                    pq.pop();
                    seeds[ns++] = id;
                    if (gt[qi].count(id)) hits++;
                }
                l_sink += entity_2hop_base(ds.entity_adj.data(), ds.n_parent, seeds, ns);
                lats.push_back(us_since(tq0));
                rec_sum += hits / 10.0;
            }
            auto ls = summarize_vec(lats);
            std::ostringstream os;
            os << std::fixed << std::setprecision(3);
            os << "{\"write_ms\": " << write_ms
               << ", \"private_dirty_mb\": " << pd_mb
               << ", \"minflt\": " << std::max(0L, mf1 - mf0)
               << ", \"p50_us\": " << ls.p50 << ", \"p95_us\": " << ls.p95 << ", \"p99_us\": " << ls.p99
               << ", \"mean_us\": " << ls.mean
               << ", \"hops_per_q\": " << (double)parent_hnsw.metric_hops.load() / N_EVAL_Q
               << ", \"dist_evals_per_q\": " << (double)parent_hnsw.metric_distance_computations.load() / N_EVAL_Q
               << ", \"recall_at_10\": " << std::setprecision(4) << (rec_sum / N_EVAL_Q)
               << ", \"sink\": " << (l_sink & 1) << "}";
            return os.str();
        });

        // --- B3: Software-Only Linear AVX2 Delta Overlay ---
        std::string b3_json = run_in_fork_json([&]() {
            SmapsInfo sm0 = read_smaps_rollup();
            long mf0 = read_minflt();
            auto tw0 = Clock::now();
            BranchDeltaLevel lvl;
            lvl.new_vecs = add_vecs;
            lvl.new_ids = add_ids;
            lvl.tombstones = dead_set;
            for (uint32_t did : del_ids) {
                std::array<uint32_t, 8> e;
                for (int j = 0; j < 8; j++) e[j] = (did + j + 1) % ds.n_parent;
                lvl.edge_patches[did] = e;
            }
            double write_ms = ms_since(tw0);
            SmapsInfo sm1 = read_smaps_rollup();
            long mf1 = read_minflt();
            double pd_mb = (sm1.private_dirty_bytes > sm0.private_dirty_bytes)
                         ? (sm1.private_dirty_bytes - sm0.private_dirty_bytes) / (1024.0 * 1024.0) : 0.0;
            double payload_mb = lvl.payload_bytes() / (1024.0 * 1024.0);

            std::vector<const BranchDeltaLevel*> chain = {&lvl};
            ChainedBranchFilter filt(chain);
            parent_hnsw.metric_hops = 0;
            parent_hnsw.metric_distance_computations = 0;

            std::vector<double> lats;
            lats.reserve(N_EVAL_Q);
            double sum_parent_us = 0, sum_delta_us = 0, sum_ent_us = 0, rec_sum = 0;
            uint64_t edge_probes = 0, l_sink = 0;
            uint32_t n_add = static_cast<uint32_t>(lvl.new_ids.size());

            for (int qi = 0; qi < N_EVAL_Q; qi++) {
                const float* q = ds.query_vecs.data() + static_cast<size_t>(qi) * ds.dim;
                auto tq0 = Clock::now();

                auto tp0 = Clock::now();
                auto pq = parent_hnsw.searchKnn(q, 10, &filt);
                double t_parent = us_since(tp0);

                auto td0 = Clock::now();
                std::vector<std::pair<float, uint32_t>> cands;
                cands.reserve(20);
                while (!pq.empty()) {
                    cands.emplace_back(pq.top().first, static_cast<uint32_t>(pq.top().second));
                    pq.pop();
                }
                // Brute-force AVX2 scan over K new vectors
                std::priority_queue<std::pair<float, uint32_t>> dpq;
                for (uint32_t ai = 0; ai < n_add; ai++) {
                    float d = ip_dist_avx2_384(q, lvl.new_vecs.data() + static_cast<size_t>(ai) * ds.dim);
                    if (dpq.size() < 10) dpq.emplace(d, lvl.new_ids[ai]);
                    else if (d < dpq.top().first) { dpq.pop(); dpq.emplace(d, lvl.new_ids[ai]); }
                }
                while (!dpq.empty()) { cands.push_back(dpq.top()); dpq.pop(); }
                std::nth_element(cands.begin(), cands.begin() + std::min<size_t>(10, cands.size()), cands.end());
                uint32_t seeds[10];
                int ns = std::min<int>(10, static_cast<int>(cands.size()));
                int hits = 0;
                for (int i = 0; i < ns; i++) {
                    seeds[i] = cands[i].second;
                    if (gt[qi].count(seeds[i])) hits++;
                }
                double t_delta = us_since(td0);

                auto te0 = Clock::now();
                l_sink += entity_2hop_chained(ds.entity_adj.data(), ds.n_parent, chain, seeds, ns, edge_probes);
                double t_ent = us_since(te0);

                lats.push_back(us_since(tq0));
                sum_parent_us += t_parent;
                sum_delta_us += t_delta;
                sum_ent_us += t_ent;
                rec_sum += hits / 10.0;
            }
            auto ls = summarize_vec(lats);
            double filt_us_q = (static_cast<double>(filt.filter_cycles) / tsc_per_us) / N_EVAL_Q;
            std::ostringstream os;
            os << std::fixed << std::setprecision(3);
            os << "{\"write_ms\": " << write_ms
               << ", \"private_dirty_mb\": " << pd_mb
               << ", \"payload_mb\": " << payload_mb
               << ", \"minflt\": " << std::max(0L, mf1 - mf0)
               << ", \"p50_us\": " << ls.p50 << ", \"p95_us\": " << ls.p95 << ", \"p99_us\": " << ls.p99
               << ", \"mean_us\": " << ls.mean
               << ", \"parent_hnsw_us\": " << (sum_parent_us / N_EVAL_Q)
               << ", \"filter_us\": " << filt_us_q
               << ", \"delta_scan_us\": " << (sum_delta_us / N_EVAL_Q)
               << ", \"entity_2hop_us\": " << (sum_ent_us / N_EVAL_Q)
               << ", \"hops_per_q\": " << (double)parent_hnsw.metric_hops.load() / N_EVAL_Q
               << ", \"dist_evals_per_q\": " << (double)parent_hnsw.metric_distance_computations.load() / N_EVAL_Q
               << ", \"filter_calls_per_q\": " << (double)filt.calls / N_EVAL_Q
               << ", \"tombstone_rejects_per_q\": " << (double)filt.rejects / N_EVAL_Q
               << ", \"recall_at_10\": " << std::setprecision(4) << (rec_sum / N_EVAL_Q)
               << ", \"sink\": " << (l_sink & 1) << "}";
            return os.str();
        });

        // --- B4: Software-Only Branch-Local HNSW Overlay ---
        std::string b4_json = run_in_fork_json([&]() {
            SmapsInfo sm0 = read_smaps_rollup();
            long mf0 = read_minflt();
            auto tw0 = Clock::now();
            BranchDeltaLevel lvl;
            lvl.tombstones = dead_set;
            for (uint32_t did : del_ids) {
                std::array<uint32_t, 8> e;
                for (int j = 0; j < 8; j++) e[j] = (did + j + 1) % ds.n_parent;
                lvl.edge_patches[did] = e;
            }
            hnswlib::InnerProductSpace lspace(ds.dim);
            hnswlib::HierarchicalNSW<float> local_hnsw(&lspace, add_ids.size() + 64, 16, 64, 101);
            for (size_t i = 0; i < add_ids.size(); i++) {
                local_hnsw.addPoint(add_vecs.data() + i * ds.dim, add_ids[i]);
            }
            local_hnsw.setEf(64);
            double write_ms = ms_since(tw0);
            SmapsInfo sm1 = read_smaps_rollup();
            long mf1 = read_minflt();
            double pd_mb = (sm1.private_dirty_bytes > sm0.private_dirty_bytes)
                         ? (sm1.private_dirty_bytes - sm0.private_dirty_bytes) / (1024.0 * 1024.0) : 0.0;

            std::vector<const BranchDeltaLevel*> chain = {&lvl};
            ChainedBranchFilter filt(chain);
            parent_hnsw.metric_hops = 0;
            parent_hnsw.metric_distance_computations = 0;

            std::vector<double> lats;
            lats.reserve(N_EVAL_Q);
            double sum_parent_us = 0, sum_delta_us = 0, sum_ent_us = 0, rec_sum = 0;
            uint64_t edge_probes = 0, l_sink = 0;

            for (int qi = 0; qi < N_EVAL_Q; qi++) {
                const float* q = ds.query_vecs.data() + static_cast<size_t>(qi) * ds.dim;
                auto tq0 = Clock::now();

                auto tp0 = Clock::now();
                auto pq = parent_hnsw.searchKnn(q, 10, &filt);
                double t_parent = us_since(tp0);

                auto td0 = Clock::now();
                auto dpq = local_hnsw.searchKnn(q, 10);
                std::vector<std::pair<float, uint32_t>> cands;
                cands.reserve(20);
                while (!pq.empty()) { cands.emplace_back(pq.top().first, static_cast<uint32_t>(pq.top().second)); pq.pop(); }
                while (!dpq.empty()) { cands.emplace_back(dpq.top().first, static_cast<uint32_t>(dpq.top().second)); dpq.pop(); }
                std::nth_element(cands.begin(), cands.begin() + std::min<size_t>(10, cands.size()), cands.end());
                uint32_t seeds[10];
                int ns = std::min<int>(10, static_cast<int>(cands.size()));
                int hits = 0;
                for (int i = 0; i < ns; i++) {
                    seeds[i] = cands[i].second;
                    if (gt[qi].count(seeds[i])) hits++;
                }
                double t_delta = us_since(td0);

                auto te0 = Clock::now();
                l_sink += entity_2hop_chained(ds.entity_adj.data(), ds.n_parent, chain, seeds, ns, edge_probes);
                double t_ent = us_since(te0);

                lats.push_back(us_since(tq0));
                sum_parent_us += t_parent;
                sum_delta_us += t_delta;
                sum_ent_us += t_ent;
                rec_sum += hits / 10.0;
            }
            auto ls = summarize_vec(lats);
            std::ostringstream os;
            os << std::fixed << std::setprecision(3);
            os << "{\"write_ms\": " << write_ms
               << ", \"private_dirty_mb\": " << pd_mb
               << ", \"minflt\": " << std::max(0L, mf1 - mf0)
               << ", \"p50_us\": " << ls.p50 << ", \"p95_us\": " << ls.p95 << ", \"p99_us\": " << ls.p99
               << ", \"mean_us\": " << ls.mean
               << ", \"parent_hnsw_us\": " << (sum_parent_us / N_EVAL_Q)
               << ", \"delta_hnsw_us\": " << (sum_delta_us / N_EVAL_Q)
               << ", \"entity_2hop_us\": " << (sum_ent_us / N_EVAL_Q)
               << ", \"hops_per_q\": " << (double)parent_hnsw.metric_hops.load() / N_EVAL_Q
               << ", \"recall_at_10\": " << std::setprecision(4) << (rec_sum / N_EVAL_Q)
               << ", \"sink\": " << (l_sink & 1) << "}";
            return os.str();
        });

        std::cout << "  K=" << std::setw(4) << K << ":\n"
                  << "    B1_PageCoW  : " << b1_json << "\n"
                  << "    B3_SW_Lin   : " << b3_json << "\n"
                  << "    B4_SW_LocHNS: " << b4_json << "\n" << std::flush;

        json_out << "    {\"K\": " << K << ", \"n_retain\": " << n_ret << ", \"n_reflect\": " << n_ref
                 << ", \"n_forget\": " << n_fgt
                 << ", \"B1_OS_PageCoW_4KB\": " << b1_json
                 << ", \"B3_SW_LinearOverlay\": " << b3_json
                 << ", \"B4_SW_LocalHNSW_Overlay\": " << b4_json << "}"
                 << (ki + 1 < k_list.size() ? "," : "") << "\n";
    }
    json_out << "  ],\n";

    // =========================================================================
    // EXP 2: Deep Multi-Level Nested Branch Trees (Depth = 1, 2, 4, 6, 8)
    // Each level adds k_step = 250 ops (125 Retain + 62 Reflect + 63 Forget)
    // =========================================================================
    std::cout << "\n=== EXP 2: Multi-Level Nested Branch Trees (Depth = 1..8, 250 ops/level) ===\n" << std::flush;
    std::vector<int> depths = {1, 2, 4, 6, 8};
    const int K_STEP = 250;
    const int STEP_RET = 125;
    const int STEP_REF = 62;
    const int STEP_FGT = 63;

    // Pre-build the 8 nested levels (deterministic real LoCoMo+LongMemEval branch tree!)
    std::vector<BranchDeltaLevel> all_levels(8);
    uint32_t next_new_id = ds.n_parent;
    size_t pool_cursor = 0;
    size_t hot_cursor = 0;
    for (int d = 0; d < 8; d++) {
        auto& lv = all_levels[d];
        lv.new_vecs.resize(static_cast<size_t>(STEP_RET + STEP_REF) * ds.dim);
        lv.new_ids.resize(STEP_RET + STEP_REF);
        for (int i = 0; i < STEP_RET; i++) {
            lv.new_ids[i] = next_new_id++;
            std::memcpy(lv.new_vecs.data() + static_cast<size_t>(i) * ds.dim,
                        ds.branch_vecs.data() + (pool_cursor++ % ds.n_branch_pool) * ds.dim,
                        ds.dim * sizeof(float));
            std::array<uint32_t, 8> e;
            for (int j = 0; j < 8; j++) e[j] = (lv.new_ids[i] + j * 13) % ds.n_parent;
            lv.edge_patches[lv.new_ids[i]] = e;
        }
        for (int i = 0; i < STEP_REF; i++) {
            // 80% revise hot parent memory; 20% revise an earlier ancestor level's memory (inter-level override!)
            uint32_t old_id = (d > 0 && (i % 5 == 0))
                            ? all_levels[d - 1].new_ids[i % all_levels[d - 1].new_ids.size()]
                            : hot_pool[hot_cursor++ % hot_pool.size()];
            lv.tombstones.insert(old_id);
            uint32_t nid = next_new_id++;
            lv.new_ids[STEP_RET + i] = nid;
            const float* vn = ds.branch_vecs.data() + (pool_cursor++ % ds.n_branch_pool) * ds.dim;
            std::memcpy(lv.new_vecs.data() + static_cast<size_t>(STEP_RET + i) * ds.dim, vn, ds.dim * sizeof(float));
            std::array<uint32_t, 8> e;
            for (int j = 0; j < 8; j++) e[j] = (nid + j * 7) % ds.n_parent;
            lv.edge_patches[old_id] = e;
            lv.edge_patches[nid] = e;
        }
        for (int i = 0; i < STEP_FGT; i++) {
            uint32_t fid = hot_pool[hot_cursor++ % hot_pool.size()];
            lv.tombstones.insert(fid);
            lv.edge_patches[fid] = {0, 0, 0, 0, 0, 0, 0, 0};
        }
    }

    json_out << "  \"exp2_multilevel_branch_tree\": [\n";
    for (size_t di = 0; di < depths.size(); di++) {
        int D = depths[di];

        // Cumulative ground truth at depth D
        std::unordered_set<uint32_t> cum_dead;
        std::vector<float> cum_vecs;
        std::vector<uint32_t> cum_ids;
        for (int d = 0; d < D; d++) {
            for (uint32_t tid : all_levels[d].tombstones) cum_dead.insert(tid);
            cum_vecs.insert(cum_vecs.end(), all_levels[d].new_vecs.begin(), all_levels[d].new_vecs.end());
            cum_ids.insert(cum_ids.end(), all_levels[d].new_ids.begin(), all_levels[d].new_ids.end());
        }
        auto gt = compute_exact_gt(ds, N_EVAL_Q, cum_dead, cum_vecs, cum_ids);

        // Clean recursive nested fork helper for B1_Nested_PageCoW_4KB
        std::function<std::string(int, double, double, long)> nested_fork_fn =
            [&](int d, double acc_pd, double acc_wms, long acc_mf) -> std::string {
            return run_in_fork_json([&]() {
                SmapsInfo sm0 = read_smaps_rollup();
                long mf0 = read_minflt();
                auto tw0 = Clock::now();
                const auto& lv = all_levels[d];
                for (size_t i = 0; i < lv.new_ids.size(); i++) {
                    parent_hnsw.addPoint(lv.new_vecs.data() + i * ds.dim, lv.new_ids[i]);
                }
                for (uint32_t tid : lv.tombstones) {
                    parent_hnsw.markDelete(tid);
                    if (tid < ds.n_parent) {
                        uint32_t* row = ds.entity_adj.data() + static_cast<size_t>(tid) * 8;
                        for (int j = 0; j < 8; j++) row[j] = (tid + j + 1) % ds.n_parent;
                    }
                }
                double wms = ms_since(tw0);
                SmapsInfo sm1 = read_smaps_rollup();
                long mf1 = read_minflt();
                double pd_mb = (sm1.private_dirty_bytes > sm0.private_dirty_bytes)
                             ? (sm1.private_dirty_bytes - sm0.private_dirty_bytes) / (1024.0 * 1024.0) : 0.0;
                double next_pd = acc_pd + pd_mb;
                double next_wms = acc_wms + wms;
                long next_mf = acc_mf + std::max(0L, mf1 - mf0);

                if (d + 1 < D) {
                    return nested_fork_fn(d + 1, next_pd, next_wms, next_mf);
                }
                parent_hnsw.metric_hops = 0;
                parent_hnsw.metric_distance_computations = 0;
                std::vector<double> lats;
                lats.reserve(N_EVAL_Q);
                double rec_sum = 0.0;
                uint64_t l_sink = 0;
                for (int qi = 0; qi < N_EVAL_Q; qi++) {
                    const float* q = ds.query_vecs.data() + static_cast<size_t>(qi) * ds.dim;
                    auto tq0 = Clock::now();
                    auto pq = parent_hnsw.searchKnn(q, 10);
                    uint32_t seeds[10];
                    int ns = 0, hits = 0;
                    while (!pq.empty() && ns < 10) {
                        uint32_t id = static_cast<uint32_t>(pq.top().second);
                        pq.pop();
                        seeds[ns++] = id;
                        if (gt[qi].count(id)) hits++;
                    }
                    l_sink += entity_2hop_base(ds.entity_adj.data(), ds.n_parent, seeds, ns);
                    lats.push_back(us_since(tq0));
                    rec_sum += hits / 10.0;
                }
                auto ls = summarize_vec(lats);
                std::ostringstream os;
                os << std::fixed << std::setprecision(3);
                os << "{\"cum_chain_private_dirty_mb\": " << next_pd
                   << ", \"cum_write_ms\": " << next_wms
                   << ", \"cum_minflt\": " << next_mf
                   << ", \"p50_us\": " << ls.p50 << ", \"p95_us\": " << ls.p95 << ", \"p99_us\": " << ls.p99
                   << ", \"mean_us\": " << ls.mean
                   << ", \"hops_per_q\": " << (double)parent_hnsw.metric_hops.load() / N_EVAL_Q
                   << ", \"dist_evals_per_q\": " << (double)parent_hnsw.metric_distance_computations.load() / N_EVAL_Q
                   << ", \"recall_at_10\": " << std::setprecision(4) << (rec_sum / N_EVAL_Q)
                   << ", \"sink\": " << (l_sink & 1) << "}";
                return os.str();
            });
        };
        std::string b1_tree_json = nested_fork_fn(0, 0.0, 0.0, 0L);

        // --- B3_SW_TreeOverlay_Chained (Walks Depth ancestor levels on every HNSW hop, Delta scan, & Entity hop!) ---
        std::string b3_tree_json = run_in_fork_json([&]() {
            std::vector<const BranchDeltaLevel*> chain; // leaf -> ... -> L1
            size_t total_payload = 0;
            for (int d = D - 1; d >= 0; d--) {
                chain.push_back(&all_levels[d]);
                total_payload += all_levels[d].payload_bytes();
            }
            ChainedBranchFilter filt(chain);
            parent_hnsw.metric_hops = 0;
            parent_hnsw.metric_distance_computations = 0;

            std::vector<double> lats;
            lats.reserve(N_EVAL_Q);
            double sum_parent_us = 0, sum_delta_us = 0, sum_ent_us = 0, rec_sum = 0;
            uint64_t edge_probes = 0, delta_tomb_probes = 0, l_sink = 0;

            for (int qi = 0; qi < N_EVAL_Q; qi++) {
                const float* q = ds.query_vecs.data() + static_cast<size_t>(qi) * ds.dim;
                auto tq0 = Clock::now();

                auto tp0 = Clock::now();
                auto pq = parent_hnsw.searchKnn(q, 10, &filt);
                double t_parent = us_since(tp0);

                auto td0 = Clock::now();
                std::vector<std::pair<float, uint32_t>> cands;
                cands.reserve(24);
                while (!pq.empty()) {
                    cands.emplace_back(pq.top().first, static_cast<uint32_t>(pq.top().second));
                    pq.pop();
                }
                // Walk all D ancestor delta pools, skipping any vector tombstoned by a descendant level!
                std::priority_queue<std::pair<float, uint32_t>> dpq;
                for (int ci = 0; ci < D; ci++) {
                    const auto* lv = chain[ci];
                    size_t n_add = lv->new_ids.size();
                    for (size_t ai = 0; ai < n_add; ai++) {
                        uint32_t aid = lv->new_ids[ai];
                        bool superseded = false;
                        for (int desc = 0; desc < ci; desc++) {
                            delta_tomb_probes++;
                            if (chain[desc]->tombstones.find(aid) != chain[desc]->tombstones.end()) {
                                superseded = true;
                                break;
                            }
                        }
                        if (superseded) continue;
                        float dist = ip_dist_avx2_384(q, lv->new_vecs.data() + ai * ds.dim);
                        if (dpq.size() < 10) dpq.emplace(dist, aid);
                        else if (dist < dpq.top().first) { dpq.pop(); dpq.emplace(dist, aid); }
                    }
                }
                while (!dpq.empty()) { cands.push_back(dpq.top()); dpq.pop(); }
                std::nth_element(cands.begin(), cands.begin() + std::min<size_t>(10, cands.size()), cands.end());
                uint32_t seeds[10];
                int ns = std::min<int>(10, static_cast<int>(cands.size()));
                int hits = 0;
                for (int i = 0; i < ns; i++) {
                    seeds[i] = cands[i].second;
                    if (gt[qi].count(seeds[i])) hits++;
                }
                double t_delta = us_since(td0);

                auto te0 = Clock::now();
                l_sink += entity_2hop_chained(ds.entity_adj.data(), ds.n_parent, chain, seeds, ns, edge_probes);
                double t_ent = us_since(te0);

                lats.push_back(us_since(tq0));
                sum_parent_us += t_parent;
                sum_delta_us += t_delta;
                sum_ent_us += t_ent;
                rec_sum += hits / 10.0;
            }
            auto ls = summarize_vec(lats);
            double filt_us_q = (static_cast<double>(filt.filter_cycles) / tsc_per_us) / N_EVAL_Q;
            double hops_q = static_cast<double>(parent_hnsw.metric_hops.load()) / N_EVAL_Q;
            double dists_q = static_cast<double>(parent_hnsw.metric_distance_computations.load()) / N_EVAL_Q;
            std::ostringstream os;
            os << std::fixed << std::setprecision(3);
            os << "{\"cum_payload_mb\": " << (total_payload / (1024.0 * 1024.0))
               << ", \"p50_us\": " << ls.p50 << ", \"p95_us\": " << ls.p95 << ", \"p99_us\": " << ls.p99
               << ", \"mean_us\": " << ls.mean
               << ", \"parent_hnsw_us\": " << (sum_parent_us / N_EVAL_Q)
               << ", \"filter_us\": " << filt_us_q
               << ", \"filter_share_of_parent_pct\": " << (100.0 * filt_us_q / std::max(sum_parent_us / N_EVAL_Q, 1e-6))
               << ", \"delta_merge_us\": " << (sum_delta_us / N_EVAL_Q)
               << ", \"entity_2hop_us\": " << (sum_ent_us / N_EVAL_Q)
               << ", \"hops_per_q\": " << hops_q
               << ", \"hop_inflation_vs_clean_pct\": " << (100.0 * (hops_q - base_hops) / std::max(base_hops, 1e-6))
               << ", \"dist_evals_per_q\": " << dists_q
               << ", \"filter_calls_per_q\": " << (double)filt.calls / N_EVAL_Q
               << ", \"hnsw_hash_probes_per_q\": " << (double)filt.hash_probes / N_EVAL_Q
               << ", \"entity_hash_probes_per_q\": " << (double)edge_probes / N_EVAL_Q
               << ", \"delta_tomb_probes_per_q\": " << (double)delta_tomb_probes / N_EVAL_Q
               << ", \"tombstone_rejects_per_q\": " << (double)filt.rejects / N_EVAL_Q
               << ", \"recall_at_10\": " << std::setprecision(4) << (rec_sum / N_EVAL_Q)
               << ", \"sink\": " << (l_sink & 1) << "}";
            return os.str();
        });

        // --- B5_SW_TreeOverlay_BitsetFlat (Strongest pure-software ablation: pre-flattened bitset + flat edge map) ---
        std::string b5_tree_json = run_in_fork_json([&]() {
            auto tf0 = Clock::now();
            std::vector<uint64_t> bitset((ds.n_parent + 63) / 64, 0ULL);
            std::unordered_map<uint32_t, std::array<uint32_t, 8>> flat_edges;
            std::unordered_set<uint32_t> dead_all;
            for (int d = 0; d < D; d++) {
                for (uint32_t tid : all_levels[d].tombstones) {
                    dead_all.insert(tid);
                    if (tid < ds.n_parent) bitset[tid >> 6] |= (1ULL << (tid & 63));
                }
                for (const auto& kv : all_levels[d].edge_patches) {
                    flat_edges[kv.first] = kv.second;
                }
            }
            // Flatten active delta vectors into one contiguous array
            std::vector<float> flat_vecs;
            std::vector<uint32_t> flat_ids;
            for (int d = 0; d < D; d++) {
                const auto& lv = all_levels[d];
                for (size_t i = 0; i < lv.new_ids.size(); i++) {
                    if (dead_all.count(lv.new_ids[i])) continue;
                    flat_ids.push_back(lv.new_ids[i]);
                    flat_vecs.insert(flat_vecs.end(),
                                     lv.new_vecs.begin() + i * ds.dim,
                                     lv.new_vecs.begin() + (i + 1) * ds.dim);
                }
            }
            double flatten_ms = ms_since(tf0);

            FlattenedBitsetFilter filt(bitset);
            parent_hnsw.metric_hops = 0;
            parent_hnsw.metric_distance_computations = 0;

            std::vector<double> lats;
            lats.reserve(N_EVAL_Q);
            double sum_parent_us = 0, sum_delta_us = 0, sum_ent_us = 0, rec_sum = 0;
            uint64_t edge_probes = 0, l_sink = 0;

            for (int qi = 0; qi < N_EVAL_Q; qi++) {
                const float* q = ds.query_vecs.data() + static_cast<size_t>(qi) * ds.dim;
                auto tq0 = Clock::now();

                auto tp0 = Clock::now();
                auto pq = parent_hnsw.searchKnn(q, 10, &filt);
                double t_parent = us_since(tp0);

                auto td0 = Clock::now();
                std::vector<std::pair<float, uint32_t>> cands;
                cands.reserve(24);
                while (!pq.empty()) {
                    cands.emplace_back(pq.top().first, static_cast<uint32_t>(pq.top().second));
                    pq.pop();
                }
                std::priority_queue<std::pair<float, uint32_t>> dpq;
                for (size_t ai = 0; ai < flat_ids.size(); ai++) {
                    float dist = ip_dist_avx2_384(q, flat_vecs.data() + ai * ds.dim);
                    if (dpq.size() < 10) dpq.emplace(dist, flat_ids[ai]);
                    else if (dist < dpq.top().first) { dpq.pop(); dpq.emplace(dist, flat_ids[ai]); }
                }
                while (!dpq.empty()) { cands.push_back(dpq.top()); dpq.pop(); }
                std::nth_element(cands.begin(), cands.begin() + std::min<size_t>(10, cands.size()), cands.end());
                uint32_t seeds[10];
                int ns = std::min<int>(10, static_cast<int>(cands.size()));
                int hits = 0;
                for (int i = 0; i < ns; i++) {
                    seeds[i] = cands[i].second;
                    if (gt[qi].count(seeds[i])) hits++;
                }
                double t_delta = us_since(td0);

                auto te0 = Clock::now();
                l_sink += entity_2hop_flat(ds.entity_adj.data(), ds.n_parent, flat_edges, seeds, ns, edge_probes);
                double t_ent = us_since(te0);

                lats.push_back(us_since(tq0));
                sum_parent_us += t_parent;
                sum_delta_us += t_delta;
                sum_ent_us += t_ent;
                rec_sum += hits / 10.0;
            }
            auto ls = summarize_vec(lats);
            double filt_us_q = (static_cast<double>(filt.filter_cycles) / tsc_per_us) / N_EVAL_Q;
            double hops_q = static_cast<double>(parent_hnsw.metric_hops.load()) / N_EVAL_Q;
            double dists_q = static_cast<double>(parent_hnsw.metric_distance_computations.load()) / N_EVAL_Q;
            std::ostringstream os;
            os << std::fixed << std::setprecision(3);
            os << "{\"flatten_fork_ms\": " << flatten_ms
               << ", \"p50_us\": " << ls.p50 << ", \"p95_us\": " << ls.p95 << ", \"p99_us\": " << ls.p99
               << ", \"mean_us\": " << ls.mean
               << ", \"parent_hnsw_us\": " << (sum_parent_us / N_EVAL_Q)
               << ", \"filter_us\": " << filt_us_q
               << ", \"delta_merge_us\": " << (sum_delta_us / N_EVAL_Q)
               << ", \"entity_2hop_us\": " << (sum_ent_us / N_EVAL_Q)
               << ", \"hops_per_q\": " << hops_q
               << ", \"hop_inflation_vs_clean_pct\": " << (100.0 * (hops_q - base_hops) / std::max(base_hops, 1e-6))
               << ", \"dist_evals_per_q\": " << dists_q
               << ", \"tombstone_rejects_per_q\": " << (double)filt.rejects / N_EVAL_Q
               << ", \"recall_at_10\": " << std::setprecision(4) << (rec_sum / N_EVAL_Q)
               << ", \"sink\": " << (l_sink & 1) << "}";
            return os.str();
        });

        std::cout << "  Depth=" << D << " (cum_ops=" << D * K_STEP << "):\n"
                  << "    B1_NestedCoW : " << b1_tree_json << "\n"
                  << "    B3_SW_Chained: " << b3_tree_json << "\n"
                  << "    B5_SW_BitFlat: " << b5_tree_json << "\n" << std::flush;

        json_out << "    {\"depth\": " << D << ", \"cum_ops\": " << (D * K_STEP)
                 << ", \"B1_Nested_PageCoW_4KB\": " << b1_tree_json
                 << ", \"B3_SW_TreeOverlay_Chained\": " << b3_tree_json
                 << ", \"B5_SW_TreeOverlay_BitsetFlat\": " << b5_tree_json << "}"
                 << (di + 1 < depths.size() ? "," : "") << "\n";
    }
    json_out << "  ],\n";

    // =========================================================================
    // EXP 3: Real Hot-Topic Dead-Hub Collapse Stress (10% / 30% / 50% / 70% churn)
    // Shows why immutable-parent HNSW traversal suffers Dead-Hub Bandwidth Waste & Hop Blowup
    // =========================================================================
    std::cout << "\n=== EXP 3: Real Hot-Topic Dead-Hub Collapse Stress (10%..70% of Top-16 Invalidated) ===\n" << std::flush;
    std::vector<int> churn_pcts = {10, 30, 50, 70};
    json_out << "  \"exp3_dead_hub_stress\": [\n";
    for (size_t ci = 0; ci < churn_pcts.size(); ci++) {
        int cp = churn_pcts[ci];
        int n_kill_per_q = std::max(1, (16 * cp + 50) / 100);
        std::unordered_set<uint32_t> dead_set;
        std::vector<uint64_t> bitset((ds.n_parent + 63) / 64, 0ULL);
        for (int qi = 0; qi < N_EVAL_Q; qi++) {
            for (int r = 0; r < n_kill_per_q; r++) {
                uint32_t id = ds.hot_parent_ids[static_cast<size_t>(qi) * 16 + r];
                dead_set.insert(id);
                bitset[id >> 6] |= (1ULL << (id & 63));
            }
        }
        std::vector<float> empty_v;
        std::vector<uint32_t> empty_id;
        auto gt = compute_exact_gt(ds, N_EVAL_Q, dead_set, empty_v, empty_id);

        // (a) Post-filter with fixed k_fetch = 20 (shows Recall@10 collapse!)
        parent_hnsw.metric_hops = 0;
        parent_hnsw.metric_distance_computations = 0;
        double post_rec = 0.0;
        int post_underfilled = 0;
        std::vector<double> post_lats;
        for (int qi = 0; qi < N_EVAL_Q; qi++) {
            const float* q = ds.query_vecs.data() + static_cast<size_t>(qi) * ds.dim;
            auto t0 = Clock::now();
            auto pq = parent_hnsw.searchKnn(q, 20);
            std::vector<std::pair<float, uint32_t>> kept;
            while (!pq.empty()) {
                uint32_t id = static_cast<uint32_t>(pq.top().second);
                if (!dead_set.count(id)) kept.emplace_back(pq.top().first, id);
                pq.pop();
            }
            std::sort(kept.begin(), kept.end());
            int got_n = std::min<int>(10, static_cast<int>(kept.size()));
            if (got_n < 10) post_underfilled++;
            int hits = 0;
            for (int i = 0; i < got_n; i++) if (gt[qi].count(kept[i].second)) hits++;
            post_rec += hits / 10.0;
            post_lats.push_back(us_since(t0));
        }
        auto post_s = summarize_vec(post_lats);

        // (b) In-traversal Bitset Filter (preserves Recall@10, but exposes Dead-Hub wasted vector fetches & hops!)
        FlattenedBitsetFilter filt(bitset);
        parent_hnsw.metric_hops = 0;
        parent_hnsw.metric_distance_computations = 0;
        double intr_rec = 0.0;
        std::vector<double> intr_lats;
        for (int qi = 0; qi < N_EVAL_Q; qi++) {
            const float* q = ds.query_vecs.data() + static_cast<size_t>(qi) * ds.dim;
            auto t0 = Clock::now();
            auto pq = parent_hnsw.searchKnn(q, 10, &filt);
            int hits = 0;
            while (!pq.empty()) {
                if (gt[qi].count(static_cast<uint32_t>(pq.top().second))) hits++;
                pq.pop();
            }
            intr_rec += hits / 10.0;
            intr_lats.push_back(us_since(t0));
        }
        auto intr_s = summarize_vec(intr_lats);
        double hops_q = static_cast<double>(parent_hnsw.metric_hops.load()) / N_EVAL_Q;
        double dists_q = static_cast<double>(parent_hnsw.metric_distance_computations.load()) / N_EVAL_Q;
        double rejects_q = static_cast<double>(filt.rejects) / N_EVAL_Q;
        double wasted_kb_q = (rejects_q * (ds.dim * sizeof(float))) / 1024.0; // 1,536 B fetched & computed BEFORE reject!

        std::cout << "  Churn=" << std::setw(2) << cp << "% (dead=" << dead_set.size() << "): "
                  << "PostFilter(k=20) R@10=" << std::setprecision(4) << (post_rec / N_EVAL_Q)
                  << " (underfilled=" << post_underfilled << "/200) | "
                  << "InTraversal R@10=" << (intr_rec / N_EVAL_Q)
                  << ", p50=" << std::setprecision(1) << intr_s.p50 << "us"
                  << ", hops=" << hops_q << " (+" << (100.0 * (hops_q - base_hops) / base_hops) << "%)"
                  << ", dists=" << dists_q << " (+" << (100.0 * (dists_q - base_dists) / base_dists) << "%)"
                  << ", rejects=" << rejects_q << "/q (wasted " << wasted_kb_q << " KB vec reads/q!)\n" << std::flush;

        json_out << "    {\"hot_churn_pct\": " << cp
                 << ", \"total_dead_nodes\": " << dead_set.size()
                 << ", \"post_filter_k20\": {\"recall_at_10\": " << std::setprecision(4) << (post_rec / N_EVAL_Q)
                 << ", \"underfilled_queries\": " << post_underfilled
                 << ", \"p50_us\": " << std::setprecision(3) << post_s.p50 << "}"
                 << ", \"in_traversal_filter\": {\"recall_at_10\": " << std::setprecision(4) << (intr_rec / N_EVAL_Q)
                 << ", \"p50_us\": " << std::setprecision(3) << intr_s.p50
                 << ", \"p99_us\": " << intr_s.p99
                 << ", \"hops_per_q\": " << hops_q
                 << ", \"hop_inflation_pct\": " << (100.0 * (hops_q - base_hops) / base_hops)
                 << ", \"dist_evals_per_q\": " << dists_q
                 << ", \"dist_inflation_pct\": " << (100.0 * (dists_q - base_dists) / base_dists)
                 << ", \"tombstone_rejects_per_q\": " << rejects_q
                 << ", \"wasted_vec_read_kb_per_q\": " << wasted_kb_q << "}}"
                 << (ci + 1 < churn_pcts.size() ? "," : "") << "\n";
    }
    json_out << "  ]\n";
    json_out << "}\n";

    std::ofstream outf(out_json);
    outf << json_out.str();
    outf.close();
    std::cout << "\n[C++17] ALL DONE (sink=" << (sink & 1) << "). Saved to " << out_json << "\n";
    return 0;
}
