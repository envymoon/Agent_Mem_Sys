# Repository Data Index & Quick Verification Guide (Advisor Q&A)

**Repository:** `envymoon/Agent_Mem_Sys` · **Branch:** `claude/gifted-maxwell-td8cnz`  
**All raw L4 data directory:** `results/colab/L4/`

Use this sheet during advisor Q&A to open the exact raw file or run a 1-line command to verify any hardware number shown in `docs/Agent_Mem_Sys_Hardware_Profiling.pptx`.

---

## 1. Hardware Platform & Disk Baseline (Slide 2)
- **Files:**
  - `results/colab/L4/preflight/inventory.json` — GPU (`NVIDIA L4`), VRAM (`23034 MiB`), PCIe (`Gen3 x16`), TDP (`72.00 W`), driver (`580.82.07`), CPU (`12` cores Xeon 2.2 GHz), RAM (`53.0 GB`), FS (`overlay`).
  - `results/colab/L4/preflight/fio_seqread.json`, `fio_randread.json`, `fio_fsyncwrite.json` — cloud disk I/O baseline (`4.8 GB/s` seq read, `59k IOPS` 4k rand read, `412 IOPS` / `2.4 ms` 4k write+fsync).
  - `results/colab/L4/preflight/cache_check.json` — verifies overlayfs `fadvise` block-device read caveat (`cold_dev_read_mb = 0`).
- **Quick command:**
  ```bash
  jq '{gpu, vram_mb, pcie_gen, pcie_width, power_limit_w, driver, cores, ram_gb, data_fs}' results/colab/L4/preflight/inventory.json
  ```

## 2. GPU Throughput Baseline (`llama-bench`) & VRAM Allocation (Slide 3)
- **Files:**
  - `results/colab/L4/rates_gptoss20b/llama_bench.json` — `gpt-oss-20b` MXFP4 `pp512` (`3646.9 → 2873.9 tok/s`) & `tg64` (`83.4 → 72.7 tok/s`) across KV depth `0 → 16384`.
  - `results/colab/L4/rates_q14b/llama_bench.json` — `Qwen3-14B` Q4_K_M `pp512` (`1636.5 → 936.5 tok/s`) & `tg64` (`27.7 → 21.4 tok/s`) across KV depth `0 → 16384`.
  - `results/colab/L4/l1_gptoss20b_mem0-pg_async_think5_t100/llm.load.json` — exact CUDA0 buffer sizes (`model:CUDA0 = 10949.4 MiB`, `KV:CUDA0 = 786.0 MiB`, `compute:CUDA0 = 123.0 MiB`).
  - `results/colab/L4/q14b_mem0-pg_base_t50/llm.load.json` — exact CUDA0 buffer sizes (`model:CUDA0 = 8161.8 MiB`, `KV:CUDA0 = 5120.0 MiB`, `compute:CUDA0 = 174.1 MiB`).
- **Quick command:**
  ```bash
  jq -r '.[] | "\(.n_depth)\t\(if .n_prompt>0 then "pp512" else "tg64" end)\t\(.avg_ts)"' results/colab/L4/rates_gptoss20b/llama_bench.json
  cat results/colab/L4/q14b_mem0-pg_base_t50/llm.load.json
  ```

## 3. CUDA Kernel Breakdown — Nsight Systems (`nsys`) (Slide 4)
- **Files:**
  - `results/colab/L4/kprof_gptoss20b_mem0-local_async_think5/kernel_profile.json` (and `.md`)
  - `results/colab/L4/kprof_gptoss20b_mem0-pg_async_think5/kernel_profile.json`
  - `results/colab/L4/kprof_gptoss20b_mem0-qdrant_async_think5/kernel_profile.json`
  - `results/colab/L4/kprof_gptoss20b_rag-pg_async_think5/kernel_profile.json`
- **What's inside:** Total kernel time, window duration, launch count, alignment %, kernel category shares (`MXFP4 MoE`, `Q8_0 dense`, `flash_attn`), top individual kernels (including 200k-vocab `lm_head` at `2.41 ms/launch`), and D2H `memcpy` (`88 ms` total).
- **Quick command:**
  ```bash
  cat results/colab/L4/kprof_gptoss20b_mem0-local_async_think5/kernel_profile.md
  ```

## 4. GPU Microarchitectural Counters — Nsight Compute (`ncu`) (Slide 5)
- **Files:**
  - `results/colab/L4/kprof_ncu/tg.csv` — decode (`llama-bench -p 0 -n 32`) SpeedOfLight raw CSV (DRAM `85.1%` MXFP4, `67.6%` Q8_0, Tensor `0%`, Warp Occupancy `83%`/`75%`).
  - `results/colab/L4/kprof_ncu/pp.csv` — prefill (`llama-bench -p 1024 -n 0`) SpeedOfLight raw CSV (SM `55.3%`, Tensor `28.3%`, DRAM `25.5%`, Theoretical Warp Occupancy `16.7%`).
- **Quick command:**
  ```bash
  head -n 25 results/colab/L4/kprof_ncu/tg.csv
  head -n 25 results/colab/L4/kprof_ncu/pp.csv
  ```

## 5. CUDA Graph & Launch Overhead 2×2 Ablation (Slide 6)
- **Files:**
  - `results/colab/L4/ablate_stall_gptoss20b_mem0-pg_graph1_json1_t20/` (`llm_calls.jsonl`, `hw.jsonl`, `llm.cmd`)
  - `results/colab/L4/ablate_stall_gptoss20b_mem0-pg_graph1_json0_t20/`
  - `results/colab/L4/ablate_stall_gptoss20b_mem0-pg_graph0_json1_t20/`
  - `results/colab/L4/ablate_stall_gptoss20b_mem0-pg_graph0_json0_t20/`
- **Quick command:**
  ```bash
  python3 analysis/ablation_report.py results/colab/L4
  ```

## 6. GPU Power, SM Frequency Throttling, Memory BW Util & Host CPU/RSS (Slide 7)
- **Files:**
  - `results/colab/L4/<run_name>/hw.jsonl` — 4 Hz JSONL snapshots; each line contains:
    - `gpu[0].util` (%), `gpu[0].mem_bw_util` (%), `gpu[0].mem_mb` (VRAM MiB), `gpu[0].power_w` (W), `gpu[0].sm_mhz` (MHz), `gpu[0].pcie_tx_kbs` / `pcie_rx_kbs`
    - `procs.llm_server.{cpu, rss_mb}`, `procs.harness.{cpu, rss_mb}`
- **Quick command (reproduces Slide 7 table live):**
  ```bash
  python3 -c '
  import json, statistics as st
  for n in ["l1_gptoss20b_mem0-local_async_think5_t100", "lme_gptoss20b_mem0-pg_i366_t0_async_think5", "q14b_mem0-pg_base_t50"]:
      rows = [json.loads(l) for l in open(f"results/colab/L4/{n}/hw.jsonl")]
      g = [r["gpu"][0] for r in rows]
      print(n, "gpu%", round(st.mean(x["util"] for x in g),1), "memBW%", round(st.mean(x["mem_bw_util"] for x in g),1),
            "pwrW", round(st.mean(x["power_w"] for x in g),1), "maxW", round(max(x["power_w"] for x in g),1),
            "smMHz", round(st.mean(x["sm_mhz"] for x in g)), "minMHz", min(x["sm_mhz"] for x in g))
  '
  ```

## 7. Concurrent GPU Slots (`-np 2`) & KV Overflow Behavior (Slide 8)
- **Files:**
  - `results/colab/L4/l1_gptoss20b_mem0-*_{sync,async_think5}_t100/breakdown_multi.json`
  - `results/colab/L4/lme_gptoss20b_mem0-*_i{70,233,366}_t0{,_async_think5}/breakdown_multi.json`
  - `results/colab/L4/q14b_mem0-pg_{base,noprefix,tight_ram8192,tight_ram0}_t50/llm_calls.jsonl` (shows `finish: null` truncation on 56–70% of calls in `tight_*`).
- **Quick command:**
  ```bash
  python3 analysis/ablation_report.py results/colab/L4
  ```

## 8. PCIe Gen3 x16 & Host-DRAM / File Transfer Rates (Slide 9)
- **Files:**
  - `results/colab/L4/kv_q14b_ram8192/kv_tier.json` & `kv_q14b_ram0/kv_tier.json`
  - `results/colab/L4/kv_gptoss20b_ram8192/kv_tier.json` & `kv_gptoss20b_ram0/kv_tier.json`
- **What's inside:** `rows[].median.{kv_bytes, gpu_hit_ms, ram_hit_ms, ssd_warm_ms, ssd_cold_ms, save_ms}`. Effective bandwidth = `(kv_bytes / 1e9) / (ms / 1e3)` GB/s.
- **Quick command:**
  ```bash
  jq '.rows[] | {L, mb: (.median.kv_bytes/1e6|round), ram_ms: .median.ram_hit_ms, ram_gbps: ((.median.kv_bytes/1e9)/(.median.ram_hit_ms/1e3)), save_ms: .median.save_ms}' results/colab/L4/kv_q14b_ram8192/kv_tier.json
  ```

## 9. Storage I/O & Backend Footprint Scaling (`1k → 100k`) (Slide 11)
- **Files:**
  - `results/colab/L4/l5_scale_rag-pg/scale.json`
  - `results/colab/L4/l5_scale_mem0-pg/scale.json`
  - `results/colab/L4/l5_scale_mem0-qdrant/scale.json`
  - `results/colab/L4/l5_scale_mem0-local/scale.json`
- **Quick command:**
  ```bash
  python3 analysis/hierarchy_report.py results/colab/L4
  ```

## 10. 5-Subsystem Hardware Supplement: DRAM BW, Loopback TCP, CPU Ctx-Switch, PCIe DMA & Deep `ncu` (Slides 2, 5, 8, 9, 10)
- **Files:**
  - `results/colab/L4/hw_full_prof/hw_full_prof.json` — Host DRAM STREAM bandwidth (`1t/4t/12t`), loopback TCP RTT & 256 MB bulk throughput (`6.01 GB/s`), `perf` PMU probe, live 10-turn per-process `user_s/sys_s/vol_cs/nonvol_cs/threads` and `/proc/net/dev` loopback traffic.
  - `results/colab/L4/hw_full_prof/nsys_kv_stats.txt` — `nsys` CUDA API & GPU MemOps summary (`cudaHostRegister` 339.1 ms, H2D 1,990 MB / 220.6 ms = 9.02 GB/s, D2H 1,336 MB / 122.2 ms = 10.93 GB/s).
  - `results/colab/L4/hw_full_prof/ncu_deep_tg8k.csv` — Deep `ncu` at 8k KV decode (L1/L2 hit%, achieved occupancy, regs/thread, SMEM/block).
  - `results/colab/L4/hw_full_prof/ncu_deep_pp.csv` — Deep `ncu` at 1k prefill (`mul_mat_q<MXFP4>`: 240 regs/thread + 49,408 B SMEM → 1 block/SM = 16.7% occupancy cap).
- **Quick commands:**
  ```bash
  cat results/colab/L4/hw_full_prof/hw_full_prof.json
  cat results/colab/L4/hw_full_prof/nsys_kv_stats.txt
  ```


---

## 11. Graphiti (External Neo4j JVM Graph DB) Hardware Telemetry (S4, S5, S9–S11, S13)

- **Raw Files**:
  - `results/colab/L4/l1_gptoss20b_graphiti_sync_t100/{hw.jsonl,spans.jsonl,breakdown_multi.json}` (LoCoMo 100t)
  - `results/colab/L4/lme_gptoss20b_graphiti_i0_t60/{hw.jsonl,spans.jsonl,breakdown_multi.json}` (LongMemEval 60t)
  - `results/colab/L4/l1_gptoss20b_graphiti_sync_t20/{hw.jsonl,spans.jsonl}` (LoCoMo 20t)
- **Key Verified Numbers**:
  - **GPU (NVML 4 Hz)**: LME 60t Util `88.1%`, MemBW `82.7%` (peak `100%`), Power `70.2 / 77.6 W`, SM Clock `1,412 / 915 MHz`, PCIe `11.09 / 6.10 GB/s`; LoCoMo 100t Util `85.5%`, MemBW `83.4%`, Power `70.1 / 78.3 W`, SM Clock `1,443 / 945 MHz`.
  - **CPU**: Sys `12.6–12.7%` (max `72.0%`), `llm_server` `111–113%`, `neo4j` mean `4.1–4.9%`, **peak `840–851%` (8.5 cores)**.
  - **Host DRAM**: **`neo4j` peak RSS `2,736–2,944 MB`** (`3.8×` Postgres `785 MB`, `12.7×` `rag-pg` `232 MB`), `minflt` `43,829–56,084` (`0` majflt).
  - **Storage**: `neo4j` disk write `20.3 MB` (100t LoCoMo) / `22.5 MB` (60t LME). (`nsys` kernel trace and `l5_scale` 100k were not run for `graphiti`.)

---

## 12. Background memory-write path only (current deck: `docs/Agent_Mem_Sys_Hardware_Profiling.{pptx,html}`)
- **Derived file:** `results/colab/L4/_analysis/mem_phase_hw.json` (built by `python3 analysis/mem_phase_hw.py`; deck by `python3 analysis/build_bgwrite_deck.py`).
- **Method:** every `hw.jsonl` sample (4 Hz) is assigned to the `spans.jsonl` span that contains it (`agent.memorize` = BG_WRITE, `agent.retrieve` = BG_READ, `agent.generate` = foreground, excluded). Raw inputs per run: `spans.jsonl`, `hw.jsonl`, `llm_calls.jsonl`, `breakdown_multi.json`.
- **Runs:** `l1_gptoss20b_<sys>_sync_t100` (5 systems), `lme_gptoss20b_<sys>_{i0_t60,i70_t0,i233_t0,i366_t0}` (graphiti: i0_t60 only).
- **Quick commands:**
  ```bash
  jq '.l1_sync_t100.graphiti.phase_hw.BG_WRITE | {seconds, gpu_util_mean, gpu_power_w_mean, cpu_neo4j_max, rss_neo4j_max}' results/colab/L4/_analysis/mem_phase_hw.json
  jq '.l1_sync_t100["mem0-pg"].ops["agent.memorize(chat)"]' results/colab/L4/_analysis/mem_phase_hw.json
  ```
- **Removed from the deck (foreground decode, not write path):** llama-bench, nsys/ncu kernel profiles, CUDA-Graph, `-np 2` (raw data still in repo §2–§7, §10).
