# L4  2026-12-03 05:41:53Z  (idle (queue empty))

- code `8026c39 Colab L4: ablate_stall (4 cells), q14b rates/kv_tier, 4 of 5 q14b runs`, runtime up 1.48 h (~3.4 CU)
- queue: ['l1', 'score budget # after l1', 'lme', 'score budget # after lme', 'kprof', 'l1 # async', 'score budget # after async l1', 'lme # async', 'score budget # after async lme', 'kprof # retry', 'l1 # async retry', 'score budget # after async l1 retry', 'lme # async retry', 'score budget # after async lme retry', 'ablate_stall', 'q14b_kv']  done: ['pilot', 'l1', 'score budget # after l1', 'lme', 'score budget # after lme', 'kprof # retry', 'l1 # async retry', 'score budget # after async l1 retry', 'lme # async retry', 'score budget # after async lme retry', 'ablate_stall', 'q14b_kv']  gave up: ['kprof', 'l1 # async', 'score budget # after async l1', 'lme # async', 'score budget # after async lme']
- now: line `None` attempt 0, run `None`, suite alive False, last write 0.5 min ago
- finished runs (59): ablate_stall_gptoss20b_mem0-pg_graph0_json0_t20, ablate_stall_gptoss20b_mem0-pg_graph0_json1_t20, ablate_stall_gptoss20b_mem0-pg_graph1_json0_t20, ablate_stall_gptoss20b_mem0-pg_graph1_json1_t20, kprof_gptoss20b_mem0-local_async_think5, kprof_gptoss20b_mem0-pg_async_think5, kprof_gptoss20b_mem0-qdrant_async_think5, kprof_gptoss20b_rag-pg_async_think5, kv_q14b_ram0, kv_q14b_ram8192, l1_gptoss20b_graphiti_sync_t100, l1_gptoss20b_graphiti_sync_t20, l1_gptoss20b_mem0-local_async_think5_t100, l1_gptoss20b_mem0-local_sync_t100, l1_gptoss20b_mem0-local_sync_t20, l1_gptoss20b_mem0-pg_async_think5_t100, l1_gptoss20b_mem0-pg_sync_t100, l1_gptoss20b_mem0-pg_sync_t20, l1_gptoss20b_mem0-qdrant_async_think5_t100, l1_gptoss20b_mem0-qdrant_sync_t100, l1_gptoss20b_mem0-qdrant_sync_t20, l1_gptoss20b_rag-pg_async_think5_t100, l1_gptoss20b_rag-pg_sync_t100, l1_gptoss20b_rag-pg_sync_t20, lme_gptoss20b_graphiti_i0_t60, lme_gptoss20b_mem0-local_i0_t60, lme_gptoss20b_mem0-local_i233_t0, lme_gptoss20b_mem0-local_i233_t0_async_think5, lme_gptoss20b_mem0-local_i366_t0, lme_gptoss20b_mem0-local_i366_t0_async_think5, lme_gptoss20b_mem0-local_i70_t0, lme_gptoss20b_mem0-local_i70_t0_async_think5, lme_gptoss20b_mem0-pg_i0_t60, lme_gptoss20b_mem0-pg_i233_t0, lme_gptoss20b_mem0-pg_i233_t0_async_think5, lme_gptoss20b_mem0-pg_i366_t0, lme_gptoss20b_mem0-pg_i366_t0_async_think5, lme_gptoss20b_mem0-pg_i70_t0, lme_gptoss20b_mem0-pg_i70_t0_async_think5, lme_gptoss20b_mem0-qdrant_i0_t60, lme_gptoss20b_mem0-qdrant_i233_t0, lme_gptoss20b_mem0-qdrant_i233_t0_async_think5, lme_gptoss20b_mem0-qdrant_i366_t0, lme_gptoss20b_mem0-qdrant_i366_t0_async_think5, lme_gptoss20b_mem0-qdrant_i70_t0, lme_gptoss20b_mem0-qdrant_i70_t0_async_think5, lme_gptoss20b_rag-pg_i0_t60, lme_gptoss20b_rag-pg_i233_t0, lme_gptoss20b_rag-pg_i233_t0_async_think5, lme_gptoss20b_rag-pg_i366_t0, lme_gptoss20b_rag-pg_i366_t0_async_think5, lme_gptoss20b_rag-pg_i70_t0, lme_gptoss20b_rag-pg_i70_t0_async_think5, q14b_mem0-pg_base_t50, q14b_mem0-pg_noprefix_t50, q14b_mem0-pg_tight_ram0_t50, q14b_mem0-pg_tight_ram8192_t50, q14b_rag-pg_base_t50, rates_q14b
- backup: {'mode': 'download+ack', 'ok': True, 'why': '101 acked', 'missing': ['q14b_mem0-pg_noprefix_t50']}
- stop: None; 1.35 h since start, cap 5.0 h
- disk free 211.3 GB, RAM avail 47.2 GB, GPU NVIDIA L4, 0 %, 16056 MiB, 23034 MiB, 32.39 W

## problems

none

## supervisor events

    [2026-12-03 04:21:26Z] bootstrap: gpu=['NVIDIA L4'] OUT=/content/results/L4 PROFILE=gptoss20b DL_PROFILES=gptoss20b cap=5 h keepalive=pid 2126
    [2026-12-03 04:39:19Z] setup attempt 1: rc=0 in 17.6 min
    [2026-12-03 04:39:19Z] supervisor up: OUT=/content/results/L4 SYNC= queue=['l1', 'score budget # after l1', 'lme', 'score budget # after lme', 'kprof', 'l1 # async', 'score budget # after async l1', 'lme # async', 'score budget # after async lme', 'kprof # retry', 'l1 # async retry', 'score budget # after async l1 retry', 'lme # async retry', 'score budget # after async lme retry', 'ablate_stall', 'q14b_kv']
    [2026-12-03 04:39:21Z] start 'ablate_stall' attempt 1/3 at cafde2c Colab status: setup for ablate_stall + q14b_kv
    [2026-12-03 04:49:51Z] finished 'ablate_stall'
    [2026-12-03 04:49:52Z] start 'q14b_kv' attempt 1/3 at cafde2c Colab status: setup for ablate_stall + q14b_kv
    [2026-12-03 05:41:52Z] finished 'q14b_kv'
    [2026-12-03 05:41:53Z] queue empty at 8026c39 Colab L4: ablate_stall (4 cells), q14b rates/kv_tier, 4 of 5 q14b runs; waiting up to 15 min for new lines in colab/queue.txt

## suite.log (tail)

    | 8192 | 5821 | 50 | 866 | 830 | 706 | 1380 | 1280 |
    | 12288 | 9512 | 55 | 1272 | 1157 | 949 | 4937 | 1920 |
    /root/llama.cpp/build/bin/llama-server -m /root/models/Qwen3-14B-Q4_K_M.gguf --alias local --port 8000 --host 127.0.0.1 -c 32768 -np 1 -ngl 99 -ctk f16 -ctv f16 -fa on --fit off --kv-unified --cache-ram 0 --slot-save-path /opt/svc/data/kv_slots/ --metrics --jinja --no-webui -t 12 -lv 4 --load-mode auto
    LLM (Qwen3-14B-Q4_K_M.gguf, PROFILE=q14b) up
    {"load_wall_s": 6.27586817741394, "offloaded": "41/41", "buffers_mib": {"model:CPU_Mapped": 417.3, "model:CUDA0": 8161.8, "KV:CUDA0": 5120.0, "compute:CUDA0": 174.1, "compute:CUDA_Host": 72.1}, "n_ctx_slot": 32768}
    proxy up
    [04:57:20] === kv_q14b_ram0
    L=  1024 rep0 recompute=629 gpu=42 ram=629(cache_n=0) ssd_cold=136 ssd_warm=122 ms kv=160MB
    L=  1024 rep1 recompute=612 gpu=42 ram=644(cache_n=0) ssd_cold=137 ssd_warm=121 ms kv=160MB
    L=  1024 rep2 recompute=618 gpu=42 ram=638(cache_n=0) ssd_cold=137 ssd_warm=123 ms kv=160MB
    L=  2048 rep0 recompute=1287 gpu=43 ram=1307(cache_n=0) ssd_cold=257 ssd_warm=198 ms kv=320MB
    L=  2048 rep1 recompute=1296 gpu=43 ram=1310(cache_n=0) ssd_cold=229 ssd_warm=193 ms kv=320MB
    L=  2048 rep2 recompute=1288 gpu=43 ram=1308(cache_n=0) ssd_cold=224 ssd_warm=194 ms kv=320MB
    L=  4096 rep0 recompute=2682 gpu=46 ram=2701(cache_n=0) ssd_cold=410 ssd_warm=348 ms kv=640MB
    L=  4096 rep1 recompute=2673 gpu=46 ram=2697(cache_n=0) ssd_cold=401 ssd_warm=337 ms kv=640MB
    L=  4096 rep2 recompute=2655 gpu=46 ram=2680(cache_n=0) ssd_cold=447 ssd_warm=345 ms kv=640MB
    L=  8192 rep0 recompute=5795 gpu=51 ram=5853(cache_n=0) ssd_cold=824 ssd_warm=663 ms kv=1280MB
    L=  8192 rep1 recompute=5822 gpu=51 ram=5838(cache_n=0) ssd_cold=751 ssd_warm=619 ms kv=1280MB
    L=  8192 rep2 recompute=5804 gpu=51 ram=5824(cache_n=0) ssd_cold=751 ssd_warm=624 ms kv=1280MB
    L= 12288 rep0 recompute=9443 gpu=56 ram=9479(cache_n=0) ssd_cold=1208 ssd_warm=1029 ms kv=1920MB
    L= 12288 rep1 recompute=9461 gpu=56 ram=9497(cache_n=0) ssd_cold=1274 ssd_warm=1029 ms kv=1920MB
    L= 12288 rep2 recompute=9484 gpu=56 ram=9476(cache_n=0) ssd_cold=1201 ssd_warm=1039 ms kv=1920MB
    | L | recompute | gpu hit | RAM cache | SSD cold | SSD warm | save | KV MB |
    |---|---|---|---|---|---|---|---|
    | 1024 | 618 | 42 | 638 | 137 | 122 | 247 | 160 |
    | 2048 | 1288 | 43 | 1308 | 229 | 194 | 428 | 320 |
    | 4096 | 2673 | 46 | 2697 | 410 | 345 | 715 | 640 |
    | 8192 | 5804 | 51 | 5838 | 751 | 624 | 1594 | 1280 |
    | 12288 | 9461 | 56 | 9479 | 1208 | 1029 | 3455 | 1920 |
    /root/llama.cpp/build/bin/llama-server -m /root/models/Qwen3-14B-Q4_K_M.gguf --alias local --port 8000 --host 127.0.0.1 -c 32768 -np 2 -ngl 99 -ctk f16 -ctv f16 -fa on --fit off --kv-unified --cache-ram 8192 --slot-save-path /opt/svc/data/kv_slots/ --metrics --jinja --no-webui -t 12 -lv 4 --load-mode auto
    LLM (Qwen3-14B-Q4_K_M.gguf, PROFILE=q14b) up
    {"load_wall_s": 27.19747281074524, "offloaded": "41/41", "buffers_mib": {"model:CPU_Mapped": 417.3, "model:CUDA0": 8161.8, "KV:CUDA0": 5120.0, "compute:CUDA0": 174.3, "compute:CUDA_Host": 72.3}, "n_ctx_slot": 32768}
    proxy up
    [05:03:35] === q14b_rag-pg_base_t50 (rag-pg) PROFILE=q14b
    [05:10:16] done q14b_rag-pg_base_t50: {"n_turns": 50, "n_qa": 0, "count": 50, "total_s": 369.455999451}
    [05:10:16] === q14b_mem0-pg_base_t50 (mem0-pg) PROFILE=q14b
    [05:16:54] done q14b_mem0-pg_base_t50: {"n_turns": 50, "n_qa": 0, "count": 91, "total_s": 368.87161194500004}
    /root/llama.cpp/build/bin/llama-server -m /root/models/Qwen3-14B-Q4_K_M.gguf --alias local --port 8000 --host 127.0.0.1 -c 9216 -np 2 -ngl 99 -ctk f16 -ctv f16 -fa on --fit off --kv-unified --cache-ram 8192 --slot-save-path /opt/svc/data/kv_slots/ --metrics --jinja --no-webui -t 12 -lv 4 --load-mode auto
    LLM (Qwen3-14B-Q4_K_M.gguf, PROFILE=q14b) up
    {"load_wall_s": 6.282844305038452, "offloaded": "41/41", "buffers_mib": {"model:CPU_Mapped": 417.3, "model:CUDA0": 8161.8, "KV:CUDA0": 1440.0, "compute:CUDA0": 151.1, "compute:CUDA_Host": 49.1}, "n_ctx_slot": 9216}
    proxy up
    [05:17:03] === q14b_mem0-pg_tight_ram8192_t50 (mem0-pg) PROFILE=q14b
    [05:23:32] done q14b_mem0-pg_tight_ram8192_t50: {"n_turns": 50, "n_qa": 0, "count": 33, "total_s": 359.51810741500003}
    /root/llama.cpp/build/bin/llama-server -m /root/models/Qwen3-14B-Q4_K_M.gguf --alias local --port 8000 --host 127.0.0.1 -c 9216 -np 2 -ngl 99 -ctk f16 -ctv f16 -fa on --fit off --kv-unified --cache-ram 0 --slot-save-path /opt/svc/data/kv_slots/ --metrics --jinja --no-webui -t 12 -lv 4 --load-mode auto
    LLM (Qwen3-14B-Q4_K_M.gguf, PROFILE=q14b) up
    {"load_wall_s": 6.2768354415893555, "offloaded": "41/41", "buffers_mib": {"model:CPU_Mapped": 417.3, "model:CUDA0": 8161.8, "KV:CUDA0": 1440.0, "compute:CUDA0": 151.1, "compute:CUDA_Host": 49.1}, "n_ctx_slot": 9216}
    proxy up
    [05:23:41] === q14b_mem0-pg_tight_ram0_t50 (mem0-pg) PROFILE=q14b
    [05:30:10] done q14b_mem0-pg_tight_ram0_t50: {"n_turns": 50, "n_qa": 0, "count": 25, "total_s": 359.30963587599945}
    /root/llama.cpp/build/bin/llama-server -m /root/models/Qwen3-14B-Q4_K_M.gguf --alias local --port 8000 --host 127.0.0.1 -c 32768 -np 2 -ngl 99 -ctk f16 -ctv f16 -fa on --fit off --kv-unified --cache-ram 0 --slot-save-path /opt/svc/data/kv_slots/ --metrics --jinja --no-webui -t 12 -lv 4 --load-mode auto
    LLM (Qwen3-14B-Q4_K_M.gguf, PROFILE=q14b) up
    {"load_wall_s": 6.27185320854187, "offloaded": "41/41", "buffers_mib": {"model:CPU_Mapped": 417.3, "model:CUDA0": 8161.8, "KV:CUDA0": 5120.0, "compute:CUDA0": 174.3, "compute:CUDA_Host": 72.3}, "n_ctx_slot": 32768}
    proxy up
    [05:30:19] === q14b_mem0-pg_noprefix_t50 (mem0-pg) PROFILE=q14b
    [05:41:11] done q14b_mem0-pg_noprefix_t50: {"n_turns": 50, "n_qa": 0, "count": 94, "total_s": 621.9219494449999}
    /root/llama.cpp/build/bin/llama-server -m /root/models/gpt-oss-20b-MXFP4.gguf --alias local --port 8000 --host 127.0.0.1 -c 32768 -np 2 -ngl 99 -ctk f16 -ctv f16 -fa on --fit off --kv-unified --cache-ram 8192 --slot-save-path /opt/svc/data/kv_slots/ --metrics --jinja --no-webui -t 12 -lv 4 --load-mode auto
    LLM (gpt-oss-20b-MXFP4.gguf, PROFILE=gptoss20b) up
    {"load_wall_s": 10.476198434829712, "offloaded": "25/25", "buffers_mib": {"model:CPU_Mapped": 586.8, "model:CUDA0": 10949.4, "KV:CUDA0": 786.0, "compute:CUDA0": 123.0, "compute:CUDA_Host": 55.5}, "n_ctx_slot": 32768}
    proxy up
    [05:41:24] suite done -> /content/results/L4
