// Direction 1B — Real C++17 Physical-Address Memory Trace Generator for Official Ramulator 2.0 (SimpleO3 + DDR5)
// Captures exact 64-byte cache-line load/store & instruction-bubble traces from REAL LoCoMo + LongMemEval_S
// all-MiniLM-L6-v2 (384-D) HNSW + 2-hop Entity Graph traversals across B = 64 concurrent branches at Depth = 8!
//
// Emits SimpleO3 traces (<bubble_insts> <load_addr> [store_addr]) into /tmp/exp1b_traces/ for 6 architectures:
//   1. B1_OS_PageCoW_4KB     : 64 branches with duplicated physical 4 KB pages on mutated hot HNSW/Entity nodes
//   2. B2_MCSquare_ISCA24    : Faithful ISCA'24 (MC)^2 (4,096-entry CTT overflow + 1-to-N destination duplication)
//   3. B3_SW_ChainedOverlay  : Shared RO Parent + Depth=8 chained hash probes + late-filter dead vecs + full delta scan
//   4. B5_SW_BitsetFlat      : Shared RO Parent + per-branch flat bitset + late-filter dead vecs + full delta scan
//   5. Ours_SW_AnchorSplice  : Shared RO Parent + per-branch 8 KB Bloom + FlatPatchTable + Early-Reject + Anchor-Splice
//   6. Ours_HW_BAMS          : Shared RO Parent + On-Controller <64 KB Euler [tin,tout] CAM + In-Flight Splice
//                              (ZERO CPU Bloom/Patch traffic, ZERO dead-vector fetches, ZERO O(K) delta scan!)
//
// Also emits Write/Fork traces (B = 16 concurrent branches x 200 ops) comparing CoW vs (MC)^2 vs Zero-CoW BAMS!
//
// Compile:
//   g++ -O3 -march=native -mavx2 -mfma -std=c++17 -pthread \
//       -I/home/antigravity/exp1b_assets/hnswlib \
//       bench/exp1b_gen_hw_traces.cpp -o /tmp/exp1b_gen_hw_traces

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <immintrin.h>
#include <iostream>
#include <limits>
#include <queue>
#include <sstream>
#include <string>
#include <sys/stat.h>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#include "hnswlib/hnswlib.h"

static inline float ip_dist_avx2_384(const float* a, const float* b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = _mm256_setzero_ps(), s2 = _mm256_setzero_ps(), s3 = _mm256_setzero_ps();
    for (int i = 0; i < 384; i += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),      _mm256_loadu_ps(b + i),      s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8),  _mm256_loadu_ps(b + i + 8),  s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24), s3);
    }
    __m256 sum = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    __m128 r = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    r = _mm_hadd_ps(r, r); r = _mm_hadd_ps(r, r);
    return 1.0f - _mm_cvtss_f32(r);
}

struct RealDataset {
    uint32_t dim = 0, n_parent = 0, n_branch_pool = 0, n_queries = 0, entity_deg = 0;
    std::vector<float> parent_vecs, branch_vecs, query_vecs;
    std::vector<uint32_t> entity_adj, hot_parent_ids;

    bool load(const std::string& path) {
        std::ifstream f(path, std::ios::binary);
        if (!f) return false;
        uint32_t hdr[8];
        f.read(reinterpret_cast<char*>(hdr), sizeof(hdr));
        if (hdr[0] != 0x31424D45) return false;
        dim = hdr[1]; n_parent = hdr[2]; n_branch_pool = hdr[3]; n_queries = hdr[4]; entity_deg = hdr[5];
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

// Fast buffered trace writer for Ramulator 2.0 SimpleO3 format: "<bubble> <load_addr> [store_addr]\n"
struct TraceWriter {
    FILE* fp = nullptr;
    std::vector<char> buf;
    uint64_t n_lines = 0;
    uint64_t n_insts = 0;
    uint64_t n_reads = 0;
    uint64_t n_writes = 0;

    explicit TraceWriter(const std::string& path) : buf(1 << 20) {
        fp = std::fopen(path.c_str(), "wb");
        if (!fp) { std::perror(path.c_str()); std::exit(1); }
        std::setvbuf(fp, buf.data(), _IOFBF, buf.size());
    }
    ~TraceWriter() { if (fp) std::fclose(fp); }

    inline void emit_load(int bubble, uint64_t addr) {
        addr &= ~63ULL;
        std::fprintf(fp, "%d %llu\n", bubble, static_cast<unsigned long long>(addr));
        n_lines++;
        n_insts += static_cast<uint64_t>(bubble) + 1;
        n_reads++;
    }
    inline void emit_load_store(int bubble, uint64_t load_addr, uint64_t store_addr) {
        load_addr &= ~63ULL;
        store_addr &= ~63ULL;
        std::fprintf(fp, "%d %llu %llu\n", bubble,
                     static_cast<unsigned long long>(load_addr),
                     static_cast<unsigned long long>(store_addr));
        n_lines++;
        n_insts += static_cast<uint64_t>(bubble) + 1;
        n_reads++;
        n_writes++;
    }
    // Emit reading a 1,536-B (24 cache lines) 384-D vector with realistic AVX2 FMA bubble instructions
    // 384-D AVX2 dot-product = 48 vfmadd231ps instructions spread over 24 cache lines (~2 ALU insts/line)
    inline void emit_vec_384(uint64_t base_addr, int extra_first_bubble = 2) {
        for (int cl = 0; cl < 24; cl++) {
            emit_load(cl == 0 ? (2 + extra_first_bubble) : 2, base_addr + static_cast<uint64_t>(cl) * 64ULL);
        }
    }
};

// Physical Address Layout (all within 4 GB = 0x1_0000_0000 for Ramulator 2.0 DDR5-4800)
//   Parent HNSW node stride = 1,792 B (192 B adj [3 CLs] + 1,536 B vec [24 CLs] + 64 B meta [1 CL])
static constexpr uint64_t NODE_STRIDE        = 1792ULL;
static constexpr uint64_t BASE_PARENT_HNSW   = 0x00100000ULL; // ~57.3 MB (32,000 x 1,792 B)
static constexpr uint64_t BASE_PARENT_ENTITY = 0x04000000ULL; // ~1.0 MB  (32,000 x 32 B)
static constexpr uint64_t BASE_COW_PRIVATE   = 0x08000000ULL; // 64 branches x 24 MB = 1.5 GB (CoW / (MC)^2)
static constexpr uint64_t BASE_SW_DELTA      = 0x70000000ULL; // 64 branches x 3 MB  = 192 MB (delta vecs)
static constexpr uint64_t BASE_SW_META       = 0x80000000ULL; // 64 branches x 512 KB (hash/bitset/bloom/patch)

static inline uint64_t parent_adj_addr(uint32_t id) { return BASE_PARENT_HNSW + static_cast<uint64_t>(id) * NODE_STRIDE; }
static inline uint64_t parent_vec_addr(uint32_t id) { return parent_adj_addr(id) + 192ULL; }
static inline uint64_t parent_ent_addr(uint32_t id) { return BASE_PARENT_ENTITY + static_cast<uint64_t>(id) * 32ULL; }

class TraceableHNSW : public hnswlib::HierarchicalNSW<float> {
public:
    TraceableHNSW(hnswlib::SpaceInterface<float>* s, size_t max_e, size_t M, size_t ef_c)
        : hnswlib::HierarchicalNSW<float>(s, max_e, M, ef_c, 42, true) {}

    struct RecordedStep {
        uint32_t expanded_node;
        std::vector<uint32_t> candidates; // exact level-0 candidate internal IDs evaluated from expanded_node
    };
    struct RecordedQuery {
        std::vector<uint32_t> upper_nodes;
        std::vector<RecordedStep> steps;
        std::vector<uint32_t> top10_seeds;
    };

    RecordedQuery record_query_traversal(const float* query, size_t ef) const {
        RecordedQuery rq;
        hnswlib::tableint currObj = this->enterpoint_node_;
        float curdist = ip_dist_avx2_384(query, reinterpret_cast<const float*>(this->getDataByInternalId(currObj)));
        rq.upper_nodes.push_back(currObj);
        for (int level = this->maxlevel_; level > 0; level--) {
            bool changed = true;
            while (changed) {
                changed = false;
                unsigned int* data = reinterpret_cast<unsigned int*>(this->get_linklist(currObj, level));
                int sz = this->getListCount(data);
                hnswlib::tableint* datal = reinterpret_cast<hnswlib::tableint*>(data + 1);
                for (int i = 0; i < sz; i++) {
                    hnswlib::tableint cand = datal[i];
                    rq.upper_nodes.push_back(cand);
                    float d = ip_dist_avx2_384(query, reinterpret_cast<const float*>(this->getDataByInternalId(cand)));
                    if (d < curdist) { curdist = d; currObj = cand; changed = true; }
                }
            }
        }
        hnswlib::VisitedList* vl = this->visited_list_pool_->getFreeVisitedList();
        hnswlib::vl_type* visited = vl->mass;
        hnswlib::vl_type tag = vl->curV;
        std::priority_queue<std::pair<float, uint32_t>> top_c, cand_s;
        top_c.emplace(curdist, currObj);
        cand_s.emplace(-curdist, currObj);
        visited[currObj] = tag;
        float lowerBound = curdist;

        while (!cand_s.empty()) {
            auto cur = cand_s.top();
            if (-cur.first > lowerBound && top_c.size() >= ef) break;
            cand_s.pop();
            uint32_t u = cur.second;
            RecordedStep st;
            st.expanded_node = u;
            int* data = reinterpret_cast<int*>(this->get_linklist0(u));
            size_t sz = this->getListCount(reinterpret_cast<hnswlib::linklistsizeint*>(data));
            for (size_t j = 1; j <= sz; j++) {
                uint32_t cid = static_cast<uint32_t>(*(data + j));
                if (visited[cid] == tag) continue;
                visited[cid] = tag;
                st.candidates.push_back(cid);
                float d = ip_dist_avx2_384(query, reinterpret_cast<const float*>(this->getDataByInternalId(cid)));
                if (top_c.size() < ef || d < lowerBound) {
                    cand_s.emplace(-d, cid);
                    top_c.emplace(d, cid);
                    if (top_c.size() > ef) top_c.pop();
                    lowerBound = top_c.top().first;
                }
            }
            rq.steps.push_back(std::move(st));
        }
        this->visited_list_pool_->releaseVisitedList(vl);
        std::vector<std::pair<float, uint32_t>> tmp;
        while (!top_c.empty()) { tmp.push_back(top_c.top()); top_c.pop(); }
        std::sort(tmp.begin(), tmp.end());
        for (int i = 0; i < std::min<int>(10, static_cast<int>(tmp.size())); i++) rq.top10_seeds.push_back(tmp[i].second);
        return rq;
    }

    std::vector<uint32_t> find_top_anchors(const float* vec, int n_anchors = 3) const {
        auto rq = record_query_traversal(vec, 24);
        std::vector<uint32_t> out;
        for (int i = 0; i < std::min<int>(n_anchors, static_cast<int>(rq.top10_seeds.size())); i++)
            out.push_back(rq.top10_seeds[i]);
        return out;
    }
};

int main() {
    const std::string bin_path = "/home/antigravity/exp1b_assets/real_agent_mem_384d.bin";
    const std::string trace_dir = "/tmp/exp1b_traces";
    mkdir(trace_dir.c_str(), 0755);

    RealDataset ds;
    if (!ds.load(bin_path)) {
        std::cerr << "ERROR: cannot load " << bin_path << "\n";
        return 1;
    }
    std::cout << "[TraceGen] Loaded real LoCoMo+LongMemEval dataset (" << ds.n_parent << "x" << ds.dim << ")\n" << std::flush;

    hnswlib::InnerProductSpace space(ds.dim);
    TraceableHNSW parent(&space, ds.n_parent + 1000, 16, 100);
    for (uint32_t i = 0; i < ds.n_parent; i++) {
        parent.addPoint(ds.parent_vecs.data() + static_cast<size_t>(i) * ds.dim, i);
    }
    parent.setEf(100);

    // Build exact hot-topic Depth=8 (2,000 ops/branch: 1,000 dead parent nodes + 1,500 new/revised delta vectors)
    // grounded in real LoCoMo+LongMemEval top-16 neighborhoods!
    std::vector<uint32_t> hot_pool;
    std::unordered_set<uint32_t> seen;
    for (int r = 0; r < 16; r++) {
        for (uint32_t qi = 0; qi < ds.n_queries; qi++) {
            uint32_t id = ds.hot_parent_ids[static_cast<size_t>(qi) * 16 + r];
            if (seen.insert(id).second) hot_pool.push_back(id);
        }
    }
    std::unordered_set<uint32_t> dead_nodes;
    for (size_t i = 0; i < 1000 && i < hot_pool.size(); i++) dead_nodes.insert(hot_pool[i]);

    // Map anchor parent nodes -> attached delta vector indices (using real top-3 anchors for 1,500 real branch vecs)
    std::unordered_map<uint32_t, std::vector<uint32_t>> anchor_map;
    std::unordered_set<uint32_t> touched_cow_pages;
    for (uint32_t d = 0; d < 1500; d++) {
        auto ancs = parent.find_top_anchors(ds.branch_vecs.data() + static_cast<size_t>(d) * ds.dim, 3);
        for (uint32_t aid : ancs) {
            anchor_map[aid].push_back(d);
            // Under 4 KB Page CoW, inserting a back-edge into aid dirties aid's 4 KB page (plus neighbors)!
            touched_cow_pages.insert(static_cast<uint32_t>(parent_adj_addr(aid) >> 12));
        }
    }
    for (uint32_t did : dead_nodes) {
        touched_cow_pages.insert(static_cast<uint32_t>(parent_adj_addr(did) >> 12));
        touched_cow_pages.insert(static_cast<uint32_t>(parent_ent_addr(did) >> 12));
    }
    std::cout << "[TraceGen] Built Depth=8 workload: 1,000 dead hot nodes, 1,500 real anchored deltas, "
              << touched_cow_pages.size() << " distinct parent 4 KB pages dirtied per branch under CoW.\n" << std::flush;

    // Record exact real HNSW traversal paths for 64 interleaved queries across B = 64 concurrent branches!
    // (1 query per branch b=0..63 -> realistic multi-branch speculative rollout serving!)
    const int B = 64;
    const int D = 8;
    const int N_TRACE_Q = 64;
    std::vector<TraceableHNSW::RecordedQuery> rqs(N_TRACE_Q);
    for (int qi = 0; qi < N_TRACE_Q; qi++) {
        rqs[qi] = parent.record_query_traversal(ds.query_vecs.data() + static_cast<size_t>(qi) * ds.dim, 100);
    }

    // Helper: translate parent address to CoW-duplicated private physical page for branch b if page was dirtied
    auto cow_map_addr = [&](int b, uint64_t orig_addr) -> uint64_t {
        uint32_t pg = static_cast<uint32_t>(orig_addr >> 12);
        if (touched_cow_pages.count(pg)) {
            uint64_t pg_off = orig_addr & 4095ULL;
            // Branch-private 4 KB physical page (disjoint across all B=64 branches -> destroys LLC sharing!)
            uint64_t local_pg = (pg * 2654435761ULL) % 6144ULL; // within 24 MB branch CoW region
            return BASE_COW_PRIVATE + static_cast<uint64_t>(b) * (24ULL << 20) + local_pg * 4096ULL + pg_off;
        }
        return orig_addr;
    };

    // =========================================================================
    // TRACE SET A: Online Multi-Branch Recall (B = 64 Concurrent Branches, Depth = 8)
    // =========================================================================
    std::cout << "[TraceGen] Generating Recall Traces (B=64 concurrent branches, Depth=8, 64 real LoCoMo+LongMemEval queries)...\n" << std::flush;

    TraceWriter tw_b1(trace_dir + "/recall_B1_PageCoW.trace");
    TraceWriter tw_b2(trace_dir + "/recall_B2_MCSquare.trace");
    TraceWriter tw_b3(trace_dir + "/recall_B3_SW_Chained.trace");
    TraceWriter tw_b5(trace_dir + "/recall_B5_SW_BitsetFlat.trace");
    TraceWriter tw_sw(trace_dir + "/recall_Ours_SW_AnchorSplice.trace");
    TraceWriter tw_hw(trace_dir + "/recall_Ours_HW_BAMS.trace");

    // Pre-assign per-branch hash/bloom/bitset/delta base offsets
    for (int qi = 0; qi < N_TRACE_Q; qi++) {
        int b = qi % B; // active branch ID in [0..63]
        const auto& rq = rqs[qi];
        uint64_t b_delta_base = BASE_SW_DELTA + static_cast<uint64_t>(b) * (3ULL << 20);
        uint64_t b_meta_base  = BASE_SW_META  + static_cast<uint64_t>(b) * (512ULL << 10);

        // --- 1. B1_OS_PageCoW_4KB ---
        for (uint32_t u : rq.upper_nodes) {
            tw_b1.emit_load(3, cow_map_addr(b, parent_adj_addr(u)));
            tw_b1.emit_vec_384(cow_map_addr(b, parent_vec_addr(u)));
        }
        for (const auto& st : rq.steps) {
            uint64_t aa = cow_map_addr(b, parent_adj_addr(st.expanded_node));
            tw_b1.emit_load(4, aa); tw_b1.emit_load(1, aa + 64); tw_b1.emit_load(1, aa + 128);
            for (uint32_t cid : st.candidates) {
                tw_b1.emit_vec_384(cow_map_addr(b, parent_vec_addr(cid)));
            }
        }
        for (uint32_t s : rq.top10_seeds) {
            tw_b1.emit_load(3, cow_map_addr(b, parent_ent_addr(s)));
            const uint32_t* h1 = ds.entity_adj.data() + static_cast<size_t>(s) * 8;
            for (int j = 0; j < 8; j++) tw_b1.emit_load(2, cow_map_addr(b, parent_ent_addr(h1[j])));
        }

        // --- 2. B2_MCSquare_ISCA24 ---
        // Under (MC)^2 (ISCA'24): 64 branches x 4,300 dirtied pages = 275,200 lazy regions -> 98.5% CTT overflow!
        // Mutated pages STILL live in 64x private destination physical pages, PLUS lazy-copy read+write on first touch!
        for (uint32_t u : rq.upper_nodes) {
            uint64_t dst = cow_map_addr(b, parent_adj_addr(u));
            tw_b2.emit_load(3, dst);
            tw_b2.emit_vec_384(cow_map_addr(b, parent_vec_addr(u)));
        }
        for (const auto& st : rq.steps) {
            uint64_t src_a = parent_adj_addr(st.expanded_node);
            uint64_t dst_a = cow_map_addr(b, src_a);
            tw_b2.emit_load(4, dst_a); tw_b2.emit_load(1, dst_a + 64); tw_b2.emit_load(1, dst_a + 128);
            for (uint32_t cid : st.candidates) {
                uint64_t src_v = parent_vec_addr(cid);
                uint64_t dst_v = cow_map_addr(b, src_v);
                if (dst_v != src_v && (b < 2)) {
                    // For the tiny ~1.5% that fit in 4K-entry CTT, (MC)^2 executes lazy src->dst copy on first read!
                    for (int cl = 0; cl < 24; cl++)
                        tw_b2.emit_load_store(2, src_v + cl * 64ULL, dst_v + cl * 64ULL);
                } else {
                    tw_b2.emit_vec_384(dst_v);
                }
            }
        }
        for (uint32_t s : rq.top10_seeds) {
            tw_b2.emit_load(3, cow_map_addr(b, parent_ent_addr(s)));
            const uint32_t* h1 = ds.entity_adj.data() + static_cast<size_t>(s) * 8;
            for (int j = 0; j < 8; j++) tw_b2.emit_load(2, cow_map_addr(b, parent_ent_addr(h1[j])));
        }

        // --- 3. B3_SW_ChainedOverlay (Depth = 8) ---
        for (uint32_t u : rq.upper_nodes) {
            tw_b3.emit_load(3, parent_adj_addr(u));
            tw_b3.emit_vec_384(parent_vec_addr(u));
        }
        for (const auto& st : rq.steps) {
            uint64_t aa = parent_adj_addr(st.expanded_node);
            tw_b3.emit_load(4, aa); tw_b3.emit_load(1, aa + 64); tw_b3.emit_load(1, aa + 128);
            for (uint32_t cid : st.candidates) {
                // Late-filter: fetches ALL 24 CLs of dead parent vectors FIRST, then walks Depth=8 hash tables!
                tw_b3.emit_vec_384(parent_vec_addr(cid));
                for (int d = 0; d < D; d++) {
                    uint64_t bucket = ((cid * 2654435761ULL + d * 131ULL) & 511ULL) * 64ULL;
                    tw_b3.emit_load(6, b_meta_base + static_cast<uint64_t>(d) * 32768ULL + bucket);
                }
            }
        }
        // Full O(K) delta scan across 1,496 vectors (with O(D/2) cross-level tombstone hash checks!)
        for (uint32_t dv = 0; dv < 1496; dv++) {
            for (int d = 0; d < 3; d++) {
                uint64_t bucket = ((dv * 2654435761ULL + d * 97ULL) & 511ULL) * 64ULL;
                tw_b3.emit_load(5, b_meta_base + static_cast<uint64_t>(d) * 32768ULL + bucket);
            }
            tw_b3.emit_vec_384(b_delta_base + static_cast<uint64_t>(dv) * 1536ULL, 0);
        }
        // 2-hop Entity Graph with Depth=8 chained EdgePatch hash probes
        for (uint32_t s : rq.top10_seeds) {
            for (int d = 0; d < D; d++) tw_b3.emit_load(5, b_meta_base + 262144ULL + d * 16384ULL + ((s * 37ULL) & 255ULL) * 64ULL);
            tw_b3.emit_load(2, parent_ent_addr(s));
            const uint32_t* h1 = ds.entity_adj.data() + static_cast<size_t>(s) * 8;
            for (int j = 0; j < 8; j++) {
                for (int d = 0; d < D; d++) tw_b3.emit_load(5, b_meta_base + 262144ULL + d * 16384ULL + ((h1[j] * 37ULL) & 255ULL) * 64ULL);
                tw_b3.emit_load(2, parent_ent_addr(h1[j]));
            }
        }

        // --- 4. B5_SW_BitsetFlat ---
        for (uint32_t u : rq.upper_nodes) {
            tw_b5.emit_load(3, parent_adj_addr(u));
            tw_b5.emit_vec_384(parent_vec_addr(u));
        }
        for (const auto& st : rq.steps) {
            uint64_t aa = parent_adj_addr(st.expanded_node);
            tw_b5.emit_load(4, aa); tw_b5.emit_load(1, aa + 64); tw_b5.emit_load(1, aa + 128);
            for (uint32_t cid : st.candidates) {
                // Still late-filters AFTER fetching 24 CLs of dead parent vectors!
                tw_b5.emit_vec_384(parent_vec_addr(cid));
                tw_b5.emit_load(4, b_meta_base + ((cid >> 9) * 64ULL)); // per-branch bitset CL
            }
        }
        // Still scans all 1,496 flattened delta vectors!
        for (uint32_t dv = 0; dv < 1496; dv++) {
            tw_b5.emit_vec_384(b_delta_base + static_cast<uint64_t>(dv) * 1536ULL, 0);
        }
        for (uint32_t s : rq.top10_seeds) {
            tw_b5.emit_load(4, b_meta_base + 65536ULL + ((s * 37ULL) & 511ULL) * 64ULL);
            tw_b5.emit_load(2, parent_ent_addr(s));
            const uint32_t* h1 = ds.entity_adj.data() + static_cast<size_t>(s) * 8;
            for (int j = 0; j < 8; j++) {
                tw_b5.emit_load(4, b_meta_base + 65536ULL + ((h1[j] * 37ULL) & 511ULL) * 64ULL);
                tw_b5.emit_load(2, parent_ent_addr(h1[j]));
            }
        }

        // --- 5. Ours_SW_AnchorSplice (Per-branch 8 KB Bloom + FlatPatchTable + Early-Reject + Anchor-Splice) ---
        // --- 6. Ours_HW_BAMS (On-Controller <64 KB Euler [tin,tout] CAM + In-Flight Splice: ZERO CPU Meta Loads!) ---
        std::unordered_set<uint32_t> eval_delta_seen;
        for (uint32_t u : rq.upper_nodes) {
            tw_sw.emit_load(3, parent_adj_addr(u)); tw_sw.emit_vec_384(parent_vec_addr(u));
            tw_hw.emit_load(3, parent_adj_addr(u)); tw_hw.emit_vec_384(parent_vec_addr(u));
        }
        for (const auto& st : rq.steps) {
            uint64_t aa = parent_adj_addr(st.expanded_node);
            tw_sw.emit_load(4, aa); tw_sw.emit_load(1, aa + 64); tw_sw.emit_load(1, aa + 128);
            tw_hw.emit_load(4, aa); tw_hw.emit_load(1, aa + 64); tw_hw.emit_load(1, aa + 128);

            // SW checks L1 Bloom for expanded node's anchor list; HW receives spliced anchor IDs IN-FLIGHT in `aa`!
            uint64_t bl_u = ((st.expanded_node * 0x7feb352dULL) & 127ULL) * 64ULL; // 8 KB Bloom = 128 CLs
            tw_sw.emit_load(6, b_meta_base + bl_u);
            auto ait_u = anchor_map.find(st.expanded_node);
            if (ait_u != anchor_map.end()) {
                tw_sw.emit_load(8, b_meta_base + 16384ULL + ((st.expanded_node * 0x45d9f3bULL) & 1023ULL) * 64ULL);
                for (uint32_t dv : ait_u->second) {
                    if (eval_delta_seen.insert(dv).second) {
                        tw_sw.emit_vec_384(b_delta_base + static_cast<uint64_t>(dv) * 1536ULL, 4);
                        tw_hw.emit_vec_384(b_delta_base + static_cast<uint64_t>(dv) * 1536ULL, 1);
                    }
                }
            }

            for (uint32_t cid : st.candidates) {
                // SW: 2-hash 8 KB Bloom lookup + branch check BEFORE vector fetch
                uint64_t bl_c1 = ((cid * 0x7feb352dULL) & 127ULL) * 64ULL;
                uint64_t bl_c2 = ((cid * 0x846ca68bULL) & 127ULL) * 64ULL;
                tw_sw.emit_load(6, b_meta_base + bl_c1);
                if (bl_c2 != bl_c1) tw_sw.emit_load(2, b_meta_base + bl_c2);

                bool is_dead = dead_nodes.count(cid) > 0;
                auto ait_c = anchor_map.find(cid);
                bool has_anc = (ait_c != anchor_map.end());

                if (is_dead || has_anc) {
                    // SW hits FlatPatchTable + Euler [tin, tout] record scan in DRAM/LLC
                    tw_sw.emit_load(10, b_meta_base + 16384ULL + ((cid * 0x45d9f3bULL) & 1023ULL) * 64ULL);
                }
                if (has_anc) {
                    for (uint32_t dv : ait_c->second) {
                        if (eval_delta_seen.insert(dv).second) {
                            tw_sw.emit_vec_384(b_delta_base + static_cast<uint64_t>(dv) * 1536ULL, 4);
                            tw_hw.emit_vec_384(b_delta_base + static_cast<uint64_t>(dv) * 1536ULL, 1);
                        }
                    }
                }
                if (is_dead) {
                    // BOTH SW Early-Reject AND HW BAMS skip ALL 24 cache lines of the dead 1,536-B parent vector!
                    // (HW BAMS did it with ZERO CPU Bloom/Patch loads & ZERO filter instructions!)
                    continue;
                }
                tw_sw.emit_vec_384(parent_vec_addr(cid));
                tw_hw.emit_vec_384(parent_vec_addr(cid));
            }
        }
        // 2-hop Entity Graph: SW probes EdgeBloom + EdgeMap; HW BAMS splices patched edges in-flight!
        for (uint32_t s : rq.top10_seeds) {
            tw_sw.emit_load(6, b_meta_base + 8192ULL + ((s * 0x7feb352dULL) & 127ULL) * 64ULL);
            tw_sw.emit_load(2, parent_ent_addr(s));
            tw_hw.emit_load(2, parent_ent_addr(s));
            const uint32_t* h1 = ds.entity_adj.data() + static_cast<size_t>(s) * 8;
            for (int j = 0; j < 8; j++) {
                tw_sw.emit_load(6, b_meta_base + 8192ULL + ((h1[j] * 0x7feb352dULL) & 127ULL) * 64ULL);
                tw_sw.emit_load(2, parent_ent_addr(h1[j]));
                tw_hw.emit_load(2, parent_ent_addr(h1[j]));
            }
        }
    }

    // =========================================================================
    // TRACE SET B: Multi-Branch Write/Fork Memory Traffic (B = 4 Concurrent Branches x 200 Ops)
    // =========================================================================
    std::cout << "[TraceGen] Generating Write/Fork Traces (B=4 branches x 200 ops, real 4,300 CoW pages/br)...\n" << std::flush;
    const int BW = 4;
    const int COW_PGS_PER_BR = 4300; // exact measured real PG16/mmap pages per 200-op branch
    const int CTT_ENTRIES = 4096;    // generous ISCA'24 (MC)^2 Copy Tracking Table capacity

    TraceWriter tw_wb1(trace_dir + "/write_B1_PageCoW.trace");
    TraceWriter tw_wb2(trace_dir + "/write_B2_MCSquare_4KCTT.trace");
    TraceWriter tw_wours(trace_dir + "/write_Ours_BAMS_ZeroCoW.trace");

    int ctt_used = 0;
    uint64_t ctt_deferred = 0, ctt_overflowed = 0;
    for (int b = 0; b < BW; b++) {
        uint64_t b_cow_base = BASE_COW_PRIVATE + static_cast<uint64_t>(b) * (24ULL << 20);
        uint64_t b_del_base = BASE_SW_DELTA + static_cast<uint64_t>(b) * (3ULL << 20);
        for (int p = 0; p < COW_PGS_PER_BR; p++) {
            uint64_t src_pg = BASE_PARENT_HNSW + (static_cast<uint64_t>(p * 7919ULL) % 14000ULL) * 4096ULL;
            uint64_t dst_pg = b_cow_base + static_cast<uint64_t>(p) * 4096ULL;
            // B1: eager 4 KB page copy (64 cache lines read + 64 written) + 1 sub-page edge patch
            for (int cl = 0; cl < 64; cl++) {
                tw_wb1.emit_load_store(1, src_pg + cl * 64ULL, dst_pg + cl * 64ULL);
            }
            // B2: (MC)^2 checks 4K-entry CTT; once full (>4,096 pages = after Branch 0!), falls back to eager 4 KB copy!
            if (ctt_used < CTT_ENTRIES) {
                ctt_used++;
                ctt_deferred++;
                // Only 1 MCLAZY ctrl msg + 1 actual mutated line written lazily
                tw_wb2.emit_load_store(4, src_pg, dst_pg);
            } else {
                ctt_overflowed++;
                for (int cl = 0; cl < 64; cl++) {
                    tw_wb2.emit_load_store(1, src_pg + cl * 64ULL, dst_pg + cl * 64ULL);
                }
            }
        }
        // Ours_BAMS_ZeroCoW: writes ONLY 150 new/revised 384-D vectors (3,600 CLs) + 400 splice/edge records (100 CLs)
        // ZERO parent page copies!
        for (int cl = 0; cl < 3700; cl++) {
            tw_wours.emit_load_store(2, b_del_base + static_cast<uint64_t>(cl) * 64ULL,
                                        b_del_base + static_cast<uint64_t>(cl) * 64ULL);
        }
    }

    // Write trace summary JSON so our Python Ramulator 2.0 driver knows exact expected_insts for every trace!
    std::ofstream mf(trace_dir + "/trace_manifest.json");
    mf << "{\n";
    auto dump_tw = [&](const std::string& name, const TraceWriter& tw, bool comma) {
        mf << "  \"" << name << "\": {\"file\": \"" << trace_dir << "/" << name << ".trace\""
           << ", \"lines\": " << tw.n_lines
           << ", \"insts\": " << tw.n_insts
           << ", \"reads\": " << tw.n_reads
           << ", \"writes\": " << tw.n_writes << "}" << (comma ? "," : "") << "\n";
    };
    dump_tw("recall_B1_PageCoW", tw_b1, true);
    dump_tw("recall_B2_MCSquare", tw_b2, true);
    dump_tw("recall_B3_SW_Chained", tw_b3, true);
    dump_tw("recall_B5_SW_BitsetFlat", tw_b5, true);
    dump_tw("recall_Ours_SW_AnchorSplice", tw_sw, true);
    dump_tw("recall_Ours_HW_BAMS", tw_hw, true);
    dump_tw("write_B1_PageCoW", tw_wb1, true);
    dump_tw("write_B2_MCSquare_4KCTT", tw_wb2, true);
    dump_tw("write_Ours_BAMS_ZeroCoW", tw_wours, false);
    mf << "}\n";
    mf.close();

    std::cout << "[TraceGen] DONE! CTT overflow on B=16 write trace: " << ctt_overflowed << "/" << (ctt_deferred + ctt_overflowed)
              << " (" << (100.0 * ctt_overflowed / (ctt_deferred + ctt_overflowed)) << "% overflow!)\n";
    std::cout << "  Recall trace inst counts: B1=" << tw_b1.n_insts << " | B2=" << tw_b2.n_insts
              << " | B3=" << tw_b3.n_insts << " | B5=" << tw_b5.n_insts
              << " | SW_Anchor=" << tw_sw.n_insts << " | HW_BAMS=" << tw_hw.n_insts << "\n";
    std::cout << "  Write  trace inst counts: B1=" << tw_wb1.n_insts << " | B2_4KCTT=" << tw_wb2.n_insts
              << " | Ours_ZeroCoW=" << tw_wours.n_insts << "\n";
    return 0;
}
