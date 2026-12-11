#!/usr/bin/env python3
"""Phase-attributed hardware state for Agent Memory Systems (background path only).

In sync runs each turn executes sequentially:
    agent.retrieve  -> agent.generate (foreground answer)  -> agent.memorize (background write)
We use span intervals (spans.jsonl, t0_ns + wall_ms, same monotonic clock as hw.jsonl t_ns)
to assign every 4 Hz hw.jsonl sample to exactly one phase:
    BG_WRITE  = agent.memorize   (memory extraction LLM calls, embedding, NLP, DB writes)
    BG_READ   = agent.retrieve   (embedding + vector/graph/DB search)
    FG_ANSWER = agent.generate   (foreground answer, reported only as a reference / excluded)
    COLD      = cold.start
    IDLE      = everything else
Output: results/colab/L4/_analysis/mem_phase_hw.json
"""
import json, os, sys, statistics as st
from collections import defaultdict

ROOT = os.path.join(os.path.dirname(__file__), '..', 'results', 'colab', 'L4')
SYSTEMS = ['rag-pg', 'mem0-pg', 'mem0-qdrant', 'mem0-local', 'graphiti']
RUNSETS = {
    'lme_i0_t60': 'lme_gptoss20b_{s}_i0_t60',          # same LongMemEval conversation, 60 turns, all 5 systems
    'l1_sync_t100': 'l1_gptoss20b_{s}_sync_t100',      # synthetic 100 turns, all 5 systems
    'lme_i70_t0': 'lme_gptoss20b_{s}_i70_t0',          # memory-size sweep (graphiti not run)
    'lme_i233_t0': 'lme_gptoss20b_{s}_i233_t0',
    'lme_i366_t0': 'lme_gptoss20b_{s}_i366_t0',
}
PHASE_OF = {'agent.memorize': 'BG_WRITE', 'agent.retrieve': 'BG_READ',
            'agent.generate': 'FG_ANSWER', 'cold.start': 'COLD'}
PROCS = ['llm_server', 'embed_server', 'harness', 'postgres', 'qdrant', 'neo4j']
BACKEND = {'rag-pg': ['postgres'], 'mem0-pg': ['postgres'], 'mem0-qdrant': ['qdrant'],
           'mem0-local': ['harness'], 'graphiti': ['neo4j']}


def load_jsonl(p):
    with open(p) as f:
        for l in f:
            l = l.strip()
            if l:
                try:
                    yield json.loads(l)
                except Exception:
                    pass


def mean(x):
    return round(st.mean(x), 3) if x else None


def pct(x, q):
    if not x:
        return None
    x = sorted(x)
    return round(x[min(len(x) - 1, int(q * len(x)))], 3)


def analyze(run_dir, system):
    spans = [s for s in load_jsonl(os.path.join(run_dir, 'spans.jsonl')) if s.get('name') in PHASE_OF]
    ivs = sorted((s['t0_ns'], s['t0_ns'] + int(s['wall_ms'] * 1e6), PHASE_OF[s['name']]) for s in spans)
    hw = list(load_jsonl(os.path.join(run_dir, 'hw.jsonl')))
    t_first = ivs[0][0] if ivs else 0
    t_last = max(e for _, e, _ in ivs) if ivs else 0

    acc = defaultdict(lambda: defaultdict(list))
    io_delta = defaultdict(lambda: defaultdict(float))   # phase -> proc -> bytes written (block layer)
    dt_phase = defaultdict(float)
    j = 0
    prev = None
    last_io = None
    pending = []
    for h in hw:
        t = h['t_ns']
        if t < t_first or t > t_last:
            prev = h
            continue
        while j < len(ivs) and ivs[j][1] < t:
            j += 1
        ph = 'IDLE'
        # spans are non-overlapping in sync mode except nesting; check neighbours
        for k in range(max(0, j - 2), min(len(ivs), j + 3)):
            a, b, p = ivs[k]
            if a <= t <= b:
                ph = p
                break
        A = acc[ph]
        g = (h.get('gpu') or [{}])[0]
        for key in ('util', 'mem_bw_util', 'power_w', 'sm_mhz', 'mem_mb'):
            if g.get(key) is not None:
                A['gpu_' + key].append(g[key])
        if g.get('pcie_tx_kbs') is not None:
            A['pcie_h2d_mbs'].append(g.get('pcie_rx_kbs', 0) / 1024)  # NVML rx = host->device
            A['pcie_d2h_mbs'].append(g.get('pcie_tx_kbs', 0) / 1024)
        sy = h.get('sys', {})
        A['sys_cpu'].append(sy.get('cpu', 0))
        A['ram_used_mb'].append(sy.get('ram_used_mb', 0))
        for p in PROCS:
            pr = h.get('procs', {}).get(p)
            if pr:
                A['cpu_' + p].append(pr.get('cpu', 0))
                A['rss_' + p].append(pr.get('rss_mb', 0))
        if prev is not None:
            dt = (t - prev['t_ns']) / 1e9
            if 0 < dt < 2:
                dt_phase[ph] += dt
        pending.append(ph)
        if 'io' in h:
            if last_io is not None and (t - last_io['t_ns']) < 3e9:
                share = 1.0 / len(pending)
                for p in PROCS:
                    a = h['io'].get('procs', {}).get(p, {})
                    b = last_io['io'].get('procs', {}).get(p, {})
                    if a and b:
                        dw = max(0, a.get('write_bytes', 0) - b.get('write_bytes', 0))
                        dr = max(0, a.get('rchar', 0) - b.get('rchar', 0))
                        for pp in pending:
                            io_delta[pp][p] += dw * share
                            io_delta[pp][p + '_rchar'] += dr * share
            last_io = h
            pending = []
        prev = h

    out = {}
    for ph, A in acc.items():
        d = {'n_samples': len(A['sys_cpu']), 'seconds': round(dt_phase[ph], 1)}
        for k, v in A.items():
            d[k + '_mean'] = mean(v)
            if k.startswith(('cpu_', 'gpu_util', 'gpu_power', 'pcie', 'sys_cpu')):
                d[k + '_p95'] = pct(v, 0.95)
                d[k + '_max'] = round(max(v), 3)
            if k.startswith('rss_'):
                d[k + '_max'] = round(max(v), 1)
        sec = max(dt_phase[ph], 1e-9)
        d['disk_wr_MB'] = {p: round(io_delta[ph][p] / 2**20, 2) for p in PROCS}
        d['disk_wr_MBps'] = {p: round(io_delta[ph][p] / 2**20 / sec, 3) for p in PROCS}
        d['rchar_MB'] = {p: round(io_delta[ph][p + '_rchar'] / 2**20, 2) for p in PROCS}  # read() incl. sockets
        out[ph] = d

    # op-level breakdown (from breakdown_multi.json, produced by the harness)
    bm = json.load(open(os.path.join(run_dir, 'breakdown_multi.json')))
    ops = bm.get('ops', {})
    keep = ['wall', 'p50', 'p95', 'max', 'n', 'DB', 'Embedding', 'NLP', 'LLM decode', 'LLM prefill+queue',
            'LLM queue', 'other', 'n_llm', 'n_embed', 'prompt_tok', 'completion_tok', 'llm_busy_ms',
            'io_wchar', 'io_rchar', 'io_wr_bytes', 'io_postgres_wr', 'io_qdrant_wr', 'io_neo4j_wr', 'io_harness_wr',
            'pg_calls', 'pg_exec_ms', 'pg_blks_hit', 'pg_blks_read', 'pg_wal_bytes', 'pg_wal_sync', 'pg_wal_sync_ms']
    opsel = {k: {kk: v.get(kk) for kk in keep if kk in v} for k, v in ops.items()
             if k.startswith(('agent.memorize', 'agent.retrieve', 'agent.generate', 'cold.start'))}

    # memory-extraction LLM calls: chat calls whose start falls inside an agent.memorize span
    mem_iv = [(a, b) for a, b, p in ivs if p == 'BG_WRITE']
    n_mem_llm = n_fg_llm = 0
    mem_llm_ms = fg_llm_ms = 0.0
    mem_tok_in = mem_tok_out = 0
    n_emb_bg = 0
    for c in load_jsonl(os.path.join(run_dir, 'llm_calls.jsonl')):
        t0 = c.get('t0_ns', 0)
        inmem = any(a <= t0 <= b for a, b in mem_iv)
        if c.get('kind') == 'chat':
            if inmem:
                n_mem_llm += 1; mem_llm_ms += c.get('wall_ms', 0)
                mem_tok_in += c.get('prompt_tokens') or 0; mem_tok_out += c.get('completion_tokens') or 0
            else:
                n_fg_llm += 1; fg_llm_ms += c.get('wall_ms', 0)
        elif c.get('kind') == 'embed' and inmem:
            n_emb_bg += 1
    return {
        'run': os.path.basename(run_dir), 'system': system, 'async': bm.get('async'),
        'n_turns': bm.get('n_turns'), 'footprint_bytes': bm.get('footprint'),
        'phase_hw': out, 'ops': opsel,
        'bg_llm': {'n_memory_llm_calls': n_mem_llm, 'memory_llm_ms': round(mem_llm_ms, 1),
                   'memory_prompt_tok': mem_tok_in, 'memory_completion_tok': mem_tok_out,
                   'n_other_llm_calls': n_fg_llm, 'other_llm_ms': round(fg_llm_ms, 1),
                   'n_embed_calls_in_memorize': n_emb_bg},
        'backend_procs': BACKEND[system],
    }


def main():
    res = {}
    for rs, pat in RUNSETS.items():
        res[rs] = {}
        for s in SYSTEMS:
            d = os.path.join(ROOT, pat.format(s=s))
            if not os.path.isdir(d):
                print('missing', d); continue
            res[rs][s] = analyze(d, s)
    od = os.path.join(ROOT, '_analysis'); os.makedirs(od, exist_ok=True)
    p = os.path.join(od, 'mem_phase_hw.json')
    json.dump(res, open(p, 'w'), indent=1)
    print('wrote', p)
    # compact console table
    for rs in res:
        print('\n##', rs)
        for s, r in res[rs].items():
            m = r['ops'].get('agent.memorize(chat)', {}); g = r['ops'].get('agent.generate(chat)', {})
            rt = r['ops'].get('agent.retrieve(chat)', {})
            W = r['phase_hw'].get('BG_WRITE', {}); R = r['phase_hw'].get('BG_READ', {}); F = r['phase_hw'].get('FG_ANSWER', {})
            be = r['backend_procs'][0]
            print(f"{s:12s} mem wall {m.get('wall',0):8.0f} (p95 {m.get('p95',0):7.0f}) gen {g.get('wall',0):6.0f} ret {rt.get('wall',0):5.0f} | "
                  f"memLLM n={r['bg_llm']['n_memory_llm_calls']} | BGW s={W.get('seconds')} gpu {W.get('gpu_util_mean')} "
                  f"P {W.get('gpu_power_w_mean')} sysCPU {W.get('sys_cpu_mean')} be_cpu {W.get('cpu_'+be+'_mean')}/{W.get('cpu_'+be+'_max')} "
                  f"be_rss {W.get('rss_'+be+'_max')} be_wr {W.get('disk_wr_MB',{}).get(be)}MB "
                  f"| BGR gpu {R.get('gpu_util_mean')} be_cpu {R.get('cpu_'+be+'_mean')} | FG gpu {F.get('gpu_util_mean')}")


if __name__ == '__main__':
    main()
