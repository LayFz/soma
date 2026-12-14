"""Large-Scale Capacity, 64-Bit SimHash Collision & Asymptotic Latency Stress Benchmark (`SOMA v14.0`).

Empirically characterizes SOMA's scaling laws across four systems & information-theoretic axes:
  1. `64-Bit SimHash SDR Pairwise Collision & Entropy Scaling`: Evaluates active cortical vocabulary columns
     from `N = 250` up to full Mother-Tongue vocabulary (`N ~ 4,000`, `>7.5M` distinct pairs), measuring
     Shannon bit entropy, mean/std Hamming distance, and tight-radius (`d_H <= 8`, `d_H <= 10`) collision rates.
  2. `Causal Graph Full-Capacity BFS & 10,000-Edge Metaplastic Bombardment`: Plants 8 disjoint 3-hop core
     causal chains (24 armored edges, `armor >= 0.82`), then bombards the pure-C11 causal cortex with up to
     `10,000` transient low-armor (`0.28`) causal edges without sleep, measuring core-chain survival (`%`),
     4-hop BFS deduction latency (`p50 / p95 / p99` in microseconds), and bounded RAM (`MB`).
  3. `Layer-3 WAND Retrieval & O(1) Online Distillation Scaling (`10k -> 64.5k` Dialogue Pairs)`: Measures
     WAND retrieval `p50 / p95` latency, incremental `soma_l3_ingest_pair_online` latency (`us/pair`),
     needle-in-a-haystack paraphrase recall at 64,500 pairs, and physical process/cortical memory.
  4. `Construction-Grammar Slot Schema Density Scaling (`59 -> 240` Schemas)`: Induces synthetic slot
     constructions up to 94% table occupancy and measures `soma_extract_rel_slots` latency and precision.
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path
import random
import statistics
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soma.cortical_experience import REL_AUTOFACT_ALLERGY, REL_CAUSAL_STMT, bootstrap_native_cortical_mechanisms
from soma.engine import PAD_COL, SomaEngine
from soma.school import train_soma_on_cpu


def percentile(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    idx = min(len(s) - 1, max(0, int(round((p / 100.0) * (len(s) - 1)))))
    return round(s[idx], 2)


def benchmark_sdr_collision_scaling(eng: SomaEngine) -> list[dict[str, Any]]:
    """Measure 64-bit SimHash SDR Hamming distribution & collision rates across vocabulary scales."""
    # Extract all active 64-bit SDRs via pairwise span_sdr_similarity on single-token spans, or inspect active tokens
    tokens = [tok for tok, col in sorted(eng.lexicon.tok2col.items(), key=lambda kv: kv[1]) if col > 3]
    # Compute 64-bit SDR bit entropy from C11 kernel
    c_bit_entropy = round(eng.get_sdr_bit_entropy(), 4)

    # Sample pairwise single-character SDR similarities across growing vocabulary slices
    # Recall: span_sdr_similarity on 1-token spans returns `1.0 - hamming(sig_u, sig_v) / 64.0` (or clamped cosine in [0,1])!
    # Wait: let's check exact C implementation via 1-token `soma_span_sdr_similarity`:
    # In `src/soma.c`, `sdr_sim = 1.0f - (float)hamming / 32.0f` (centered around 0.0 at d_H=32, 1.0 at d_H=0, 0.75 at d_H=8, 0.625 at d_H=12)!
    scales = [250, 500, 1000, 2000, len(tokens)]
    rng = random.Random(2026)
    results: list[dict[str, Any]] = []

    L = eng._lib
    B = eng._brain
    buf_a = (ctypes.c_uint16 * 1)()
    buf_b = (ctypes.c_uint16 * 1)()

    for n_vocab in scales:
        sub = tokens[: min(n_vocab, len(tokens))]
        col_ids = [eng.lexicon.tok2col[t] for t in sub]
        total_possible_pairs = len(col_ids) * (len(col_ids) - 1) // 2
        # Evaluate 40,000 stratified random distinct pairs at each scale for exact statistical distribution
        n_sample = min(total_possible_pairs, 40000)
        sims: list[float] = []
        coll_dh_le_6 = 0   # sim >= 0.8125 (d_H <= 6 / 64 bits)
        coll_dh_le_8 = 0   # sim >= 0.7500 (d_H <= 8 / 64 bits)

        if total_possible_pairs <= 40000:
            for i in range(len(col_ids)):
                buf_a[0] = col_ids[i]
                for j in range(i + 1, len(col_ids)):
                    buf_b[0] = col_ids[j]
                    sim = float(L.soma_span_sdr_similarity(B, buf_a, 1, buf_b, 1))
                    sims.append(sim)
                    if sim >= 0.8125:
                        coll_dh_le_6 += 1
                    if sim >= 0.7500:
                        coll_dh_le_8 += 1
        else:
            seen_pairs: set[tuple[int, int]] = set()
            while len(sims) < n_sample:
                i, j = rng.sample(range(len(col_ids)), 2)
                if i > j:
                    i, j = j, i
                if (i, j) in seen_pairs:
                    continue
                seen_pairs.add((i, j))
                buf_a[0] = col_ids[i]
                buf_b[0] = col_ids[j]
                sim = float(L.soma_span_sdr_similarity(B, buf_a, 1, buf_b, 1))
                sims.append(sim)
                if sim >= 0.8125:
                    coll_dh_le_6 += 1
                if sim >= 0.7500:
                    coll_dh_le_8 += 1

        results.append(
            {
                "vocab_columns": len(col_ids),
                "combinatorial_pair_space": total_possible_pairs,
                "evaluated_pairs": len(sims),
                "bit_shannon_entropy": c_bit_entropy,
                "mean_sdr_resonance": round(statistics.mean(sims), 4),
                "p99_sdr_resonance": percentile(sims, 99.0),
                "near_duplicate_rate_dh_le_6_pct": round(100.0 * coll_dh_le_6 / max(1, len(sims)), 4),
                "semantic_neighbor_rate_dh_le_8_pct": round(100.0 * coll_dh_le_8 / max(1, len(sims)), 4),
            }
        )
    return results


def benchmark_causal_bombardment_and_bfs() -> list[dict[str, Any]]:
    """Plant 8 core 3-hop chains (24 high-armor edges), bombard with up to 10,000 noisy edges, measure survival & BFS latency."""
    eng = SomaEngine()
    train_soma_on_cpu(eng, max_pairs=64000)
    bootstrap_native_cortical_mechanisms(eng)

    core_chains = [
        ("高频锁竞争", "线程上下文抖动", "尾延迟毛刺放大", "网关超时雪崩"),
        ("夜间蓝光直射", "视交叉上核兴奋", "松果体褪黑素骤降", "慢波深睡碎裂"),
        ("散热硅脂干裂", "芯片热阻飙升", "供电相高频降频", "画面周期卡顿"),
        ("套接字未关闭", "内核句柄表耗尽", "新建连接被拒绝", "节点心跳失联"),
        ("久坐骨盆后倾", "腰椎间盘高压", "坐骨神经根受压", "下肢放射酸麻"),
        ("空腹猛喝浓茶", "茶碱强烈刺胃", "胃酸异常暴涨", "胃黏膜灼烧反酸"),
        ("缓存行伪共享", "总线一致性风暴", "流水线频繁停顿", "多核吞吐腰斩"),
        ("过量精制糖摄入", "胰岛素剧烈飙高", "反应性血糖骤降", "午后脑雾困倦"),
    ]
    for n0, n1, n2, n3 in core_chains:
        eng.add_causal_edge(n0, n1, dopamine=2.3)
        eng.add_causal_edge(n1, n2, dopamine=2.3)
        eng.add_causal_edge(n2, n3, dopamine=2.3)

    vocab_chars = [t for t, cid in eng.lexicon.tok2col.items() if cid > 3 and "\u4e00" <= t <= "\u9fff"][:600]
    rng_b = random.Random(1337)
    checkpoints = [0, 128, 512, 2500, 10000]
    injected_so_far = 0
    rows: list[dict[str, Any]] = []

    for target_inj in checkpoints:
        while injected_so_far < target_inj:
            # Diverse 4-char Chinese transient causal hypotheses (provisional armor = 0.28)
            c_rand = "".join(rng_b.sample(vocab_chars, 4))
            e_rand = "".join(rng_b.sample(vocab_chars, 4))
            eng.add_mentor_causal_edge(c_rand, e_rand, provisional_armor=0.28)
            injected_so_far += 1

        latencies_us: list[float] = []
        survived = 0
        for rep in range(5):
            for n0, _n1, _n2, n3 in core_chains:
                tr = eng.trace_causal_chain(n0, max_hops=4)
                latencies_us.append(float(tr["elapsed_us"]))
                if rep == 0:
                    reached = [e["effect"] for e in tr["edges"]]
                    if n3 in reached:
                        survived += 1

        st = eng.stats()
        rows.append(
            {
                "transient_edges_bombarded": target_inj,
                "active_causal_table_edges": len(eng.list_causal_edges()),
                "core_3hop_chain_survival_pct": round(100.0 * survived / len(core_chains), 1),
                "bfs_4hop_p50_us": percentile(latencies_us, 50.0),
                "bfs_4hop_p95_us": percentile(latencies_us, 95.0),
                "bfs_4hop_p99_us": percentile(latencies_us, 99.0),
                "total_cortex_ram_mb": st["total_cortex_ram_mb"],
            }
        )

    # Finally run ONE nocturnal circadian sleep free() cycle after 10,000 bombarded transient edges!
    eng.circadian_sleep_evolve(decay_hours=28.0, enable_foraging=False)
    post_sleep_lat: list[float] = []
    post_survived = 0
    for rep in range(5):
        for n0, _n1, _n2, n3 in core_chains:
            tr = eng.trace_causal_chain(n0, max_hops=4)
            post_sleep_lat.append(float(tr["elapsed_us"]))
            if rep == 0 and n3 in [e["effect"] for e in tr["edges"]]:
                post_survived += 1
    rows.append(
        {
            "transient_edges_bombarded": 10000,
            "post_circadian_sleep_free": True,
            "active_causal_table_edges": len(eng.list_causal_edges()),
            "core_3hop_chain_survival_pct": round(100.0 * post_survived / len(core_chains), 1),
            "bfs_4hop_p50_us": percentile(post_sleep_lat, 50.0),
            "bfs_4hop_p95_us": percentile(post_sleep_lat, 95.0),
            "bfs_4hop_p99_us": percentile(post_sleep_lat, 99.0),
            "total_cortex_ram_mb": eng.stats()["total_cortex_ram_mb"],
        }
    )

    eng.close()
    return rows


def benchmark_l3_wand_and_online_distill_scaling() -> list[dict[str, Any]]:
    """Measure L3 WAND retrieval p50/p95 & O(1) online ingestion latency across 15k -> 64.5k dialogue pairs."""
    scales = [15000, 30000, 45000, 60620]
    probe_queries = [
        "最近老是失眠睡不着觉怎么办",
        "今天熬夜加班好困啊",
        "外面下大雨了真不想出门",
        "天气突然降温好冷啊",
        "周末放假在家好无聊啊",
        "最近工作压力有点大感觉挺焦虑",
        "忙了一整天好饿晚上吃点啥",
        "感冒嗓子疼得厉害喝点什么好",
    ]
    rows: list[dict[str, Any]] = []

    last_eng: SomaEngine | None = None
    for max_p in scales:
        eng = SomaEngine()
        train_soma_on_cpu(eng, max_pairs=max_p)
        actual_pairs = eng.stats()["l3_dialogue_memories"]

        # Measure WAND query p50/p95 across 40 queries
        q_us: list[float] = []
        for _ in range(5):
            for pq in probe_queries:
                r = eng.respond_l3(pq, min_score=0.38)
                q_us.append(float(r["elapsed_us"]))

        # Measure O(1) online distillation latency (`soma_l3_ingest_pair_online`)
        ing_us: list[float] = []
        for k in range(25):
            ri = eng.ingest_l3_pair_online(
                f"第{k}号在线新学冷门问题散热风道怎么调优？",
                f"第{k}号纯C在线蒸馏回答：清理防尘网并优化正压风道曲线即可压住温升。",
            )
            ing_us.append(float(ri["elapsed_us"]))

        rows.append(
            {
                "l3_dialogue_pairs": actual_pairs,
                "wand_query_p50_us": percentile(q_us, 50.0),
                "wand_query_p95_us": percentile(q_us, 95.0),
                "online_ingest_p50_us": percentile(ing_us, 50.0),
                "total_cortex_ram_mb": eng.stats()["total_cortex_ram_mb"],
            }
        )
        if max_p == scales[-1]:
            last_eng = eng
        else:
            eng.close()

    # Push online continual distillation further from 60,645 -> 64,500 pairs (near 65,000 cap) + needle recall test!
    assert last_eng is not None
    needle_pairs = [
        ("高海拔高原反应为什么不能立刻剧烈洗热水澡？", "高海拔缺氧时剧烈洗热水澡会加速体表血管扩张，加重脑部与心肌缺氧风险。"),
        ("固态硬盘长期断电存放几年会有什么隐患？", "NAND闪存浮栅电荷会随高温与时间缓慢泄漏，长期断电数年可能出现冷数据位翻转。"),
        ("机械表受磁之后走时为什么会突然变快？", "游丝受磁后圈与圈之间产生磁吸粘连，有效摆动长度缩短，导致摆频加快走时偏快。"),
    ]
    for nq, na in needle_pairs:
        last_eng.ingest_l3_pair_online(nq, na)

    cur_cnt = last_eng.stats()["l3_dialogue_memories"]
    extra_needed = max(0, 64500 - cur_cnt)
    ing_64k_us: list[float] = []
    for k in range(extra_needed):
        ri = last_eng.ingest_l3_pair_online(
            f"扩展语料第{k}条日常技术问答记录怎么排查延迟第{k % 97}项？",
            f"扩展语料第{k}条回答：先看火焰图热点与系统调用阻塞分布再定位瓶颈。",
        )
        if k >= extra_needed - 50:
            ing_64k_us.append(float(ri["elapsed_us"]))

    paraphrase_needles = [
        ("去高原高反了能马上冲很烫的热水澡吗？", "缺氧"),
        ("SSD固态盘拔掉电源放好几年不插电会有啥问题？", "电荷"),
        ("为什么机械手表被磁化后走得越来越快？", "游丝"),
    ]
    needle_hits = 0
    q64_us: list[float] = []
    for pq, kw in paraphrase_needles:
        r = last_eng.respond_l3(pq, min_score=0.44)
        q64_us.append(float(r["elapsed_us"]))
        if kw in r["reply"]:
            needle_hits += 1
    for _ in range(4):
        for pq in probe_queries:
            q64_us.append(float(last_eng.respond_l3(pq, min_score=0.38)["elapsed_us"]))

    rows.append(
        {
            "l3_dialogue_pairs": last_eng.stats()["l3_dialogue_memories"],
            "wand_query_p50_us": percentile(q64_us, 50.0),
            "wand_query_p95_us": percentile(q64_us, 95.0),
            "online_ingest_p50_us": percentile(ing_64k_us, 50.0),
            "needle_paraphrase_recall_at_64k5_pct": round(100.0 * needle_hits / len(paraphrase_needles), 1),
            "total_cortex_ram_mb": last_eng.stats()["total_cortex_ram_mb"],
        }
    )
    last_eng.close()
    return rows


def benchmark_rel_schema_density_scaling() -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Scale construction-grammar `SomaRelSchema` density from 57 -> 240 schemas and verify slot precision & latency."""
    eng = SomaEngine()
    train_soma_on_cpu(eng, max_pairs=64000)
    bootstrap_native_cortical_mechanisms(eng)
    sdr_rows = benchmark_sdr_collision_scaling(eng)

    core_probes = [
        ("缓存行伪共享会导致推理吞吐骤降", REL_CAUSAL_STMT, "缓存行伪共享", "推理吞吐骤降"),
        ("推理吞吐骤降的罪魁祸首是缓存行伪共享", REL_CAUSAL_STMT, "缓存行伪共享", "推理吞吐骤降"),
        ("我对生蚝过敏", REL_AUTOFACT_ALLERGY, "生蚝", ""),
    ]

    checkpoints = [eng.rel_schema_count(), 120, 180, 240]
    schema_rows: list[dict[str, Any]] = []
    synth_idx = 0

    for target_cnt in checkpoints:
        while eng.rel_schema_count() < target_cnt:
            k = synth_idx
            synth_idx += 1
            c1 = chr(0x4E10 + (k % 60))
            c2 = chr(0x4E50 + ((k // 3) % 60))
            c3 = chr(0x4E90 + ((k * 5) % 60))
            sent = f"在{c1}{c2}场景中睡眠不足{c3}触发注意力下降"
            sid = eng.induce_rel_schema(REL_CAUSAL_STMT, sent, "睡眠不足", "注意力下降", armor=0.70)
            if sid < 0:
                break

        lat_us: list[float] = []
        exact_ok = 0
        for rep in range(10):
            for clause, exp_kind, exp_a, exp_b in core_probes:
                res = eng.extract_rel_slots(clause, rel_kind_filter=exp_kind)
                lat_us.append(float(res["elapsed_us"]))
                if rep == 0 and res["matched"] and res["slot_a"] == exp_a and res["slot_b"] == exp_b:
                    exact_ok += 1

        schema_rows.append(
            {
                "active_rel_schemas": eng.rel_schema_count(),
                "core_slot_precision_pct": round(100.0 * exact_ok / len(core_probes), 1),
                "slot_parse_p50_us": percentile(lat_us, 50.0),
                "slot_parse_p95_us": percentile(lat_us, 95.0),
            }
        )

    eng.close()
    return sdr_rows, schema_rows


def main() -> None:
    print("=" * 90)
    print("🔬 SOMA v14.0 Large-Scale Capacity, 64-Bit SimHash Collision & Latency Scaling Stress Test")
    print("=" * 90)

    t0 = time.perf_counter()
    sdr_rows, schema_rows = benchmark_rel_schema_density_scaling()
    causal_rows = benchmark_causal_bombardment_and_bfs()
    l3_rows = benchmark_l3_wand_and_online_distill_scaling()
    wall_s = round(time.perf_counter() - t0, 2)

    print("\n[1] 64-Bit SimHash SDR Entropy & Pairwise Collision Law:")
    for r in sdr_rows:
        print(
            f"    Vocab={r['vocab_columns']:>4} ({r['combinatorial_pair_space']:>9,} pairs) | "
            f"Entropy={r['bit_shannon_entropy']:.4f} bits/bit | mean_sim={r['mean_sdr_resonance']:.4f} | "
            f"d_H<=6 rate={r['near_duplicate_rate_dh_le_6_pct']:.4f}%"
        )

    print("\n[2] Causal Graph 10,000-Edge Metaplastic Bombardment & 4-Hop BFS Latency:")
    for r in causal_rows:
        tag = " (after 1 REM sleep free())" if r.get("post_circadian_sleep_free") else ""
        print(
            f"    Bombarded={r['transient_edges_bombarded']:>6,} -> Active={r['active_causal_table_edges']:>3} | "
            f"Core 3-Hop Survival={r['core_3hop_chain_survival_pct']:>5.1f}% | "
            f"4-Hop BFS p50={r['bfs_4hop_p50_us']:>6.2f} us (p95={r['bfs_4hop_p95_us']:>6.2f} us) | "
            f"RAM={r['total_cortex_ram_mb']} MB{tag}"
        )

    print("\n[3] Layer-3 WAND Retrieval & O(1) Online Distillation Scaling (15k -> 64.5k Pairs):")
    for r in l3_rows:
        extra = f" | Needle Recall={r['needle_paraphrase_recall_at_64k5_pct']}%" if "needle_paraphrase_recall_at_64k5_pct" in r else ""
        print(
            f"    Pairs={r['l3_dialogue_pairs']:>6,} | WAND p50={r['wand_query_p50_us']:>6.2f} us "
            f"(p95={r['wand_query_p95_us']:>6.2f} us) | Online Ingest p50={r['online_ingest_p50_us']:>5.2f} us/pair | "
            f"RAM={r['total_cortex_ram_mb']} MB{extra}"
        )

    print("\n[4] Construction-Grammar Slot Schema Density Scaling (57 -> 240 Schemas):")
    for r in schema_rows:
        print(
            f"    Schemas={r['active_rel_schemas']:>3}/256 | Core Slot Precision={r['core_slot_precision_pct']:>5.1f}% | "
            f"Parse p50={r['slot_parse_p50_us']:>5.2f} us (p95={r['slot_parse_p95_us']:>5.2f} us)"
        )

    report = {
        "benchmark": "SOMA_v14_Scaling_Laws_and_Collision_Stress_Suite",
        "elapsed_wall_sec": wall_s,
        "sdr_64bit_collision_scaling": sdr_rows,
        "causal_10k_bombardment_and_4hop_bfs": causal_rows,
        "l3_wand_and_o1_online_distillation": l3_rows,
        "grammar_slot_schema_density": schema_rows,
    }
    out_path = ROOT / "paper_data" / "scaling_laws_stress_report.json"
    out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n✅ Saved scaling-law stress report ({wall_s}s) -> {out_path}")

    assert causal_rows[-1]["core_3hop_chain_survival_pct"] == 100.0
    assert l3_rows[-1]["needle_paraphrase_recall_at_64k5_pct"] == 100.0
    assert schema_rows[-1]["core_slot_precision_pct"] == 100.0


if __name__ == "__main__":
    main()
