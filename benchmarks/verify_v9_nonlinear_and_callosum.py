"""SOMA v9.0 Scientific Verification Suite:
1. Pure-C11 Zero-Scaffold Dendritic NMDA Coincidence Detection (Order-Invariant Nonlinear XOR / Configural Synergy,
   Zero-Shot Role-Sibling Synergy Transfer, & Bayesian Defeasible Falsification);
2. Prefrontal Decaying Working-Memory Trace (Multi-Turn Delayed Drug-Alcohol Interaction & Exponential Clearance);
3. Corpus-Callosum Dual-Hemisphere Symbiosis (Left SomaEngine <-> Right GenesisCortex Live Plasticity &
   Multi-Person Individualized Nonlinear Interception);
4. 10,000-Utterance Real Unsegmented LCCC Spoken Corpus Scaling & REM Sleep Apoptosis Curve.
"""

from __future__ import annotations

import gzip
import json
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soma.base_cognition import BASE_COGNITION_DIR, train_base_cognition_embryo
from soma.genesis import GenesisCortex
from soma.genesis_arena import audit_zero_scaffold_source_purity, boot_persistent_genesis_cortex
from soma.soul_profiles import SoulProfileManager


def load_lccc_unsegmented(limit: int = 10000) -> list[str]:
    out: list[str] = []
    for fname in ("lccc_test.jsonl.gz", "lccc_valid.jsonl.gz", "curated_mother_tongue_v34.jsonl.gz"):
        gz = ROOT / "data" / "corpus" / fname
        if not gz.exists():
            continue
        with gzip.open(gz, "rt", encoding="utf-8") as fh:
            for line in fh:
                try:
                    turns = json.loads(line)
                except Exception:
                    continue
                if not isinstance(turns, list):
                    continue
                for t in turns:
                    clean = "".join(ch for ch in str(t) if "\u4e00" <= ch <= "\u9fff")
                    if 6 <= len(clean) <= 30:
                        out.append(clean)
                        if len(out) >= limit:
                            return out
    return out


def verify_order_invariant_xor_and_defeasibility() -> dict[str, Any]:
    """Prove both Solo-First and Compound-First order invariance on nonlinear XOR + defeasible exception learning."""
    # Test 1A: Compound-First Order Invariance (Compound A+B->Tox observed BEFORE A->Safe and B->Safe!)
    c_rev = GenesisCortex()
    entities = ("柿子果肉", "清蒸螃蟹", "无醇麦芽汁", "甜米酒", "生津止渴", "鲜美高蛋白", "胃石绞痛")
    for _ in range(4):
        for e in entities:
            c_rev.observe_raw_stream(f"饮食档案记录{e}")
            c_rev.observe_raw_stream(f"营养手册收录{e}")
            c_rev.observe_raw_stream(f"日常餐桌常见{e}")
    c_rev.induce_morphology(min_freq=3, min_cohesion=2.0)

    # Step 1: Observe compound hazard FIRST (before solo trials exist!)
    for _ in range(3):
        c_rev.env_step("柿子果肉", "清蒸螃蟹", "胃石绞痛", valence=-0.92)
    # Step 2: Observe solo A and solo B are completely safe (extinguishes naive unary blame!)
    for _ in range(4):
        c_rev.env_step("", "柿子果肉", "生津止渴", valence=0.45)
        c_rev.env_step("", "清蒸螃蟹", "鲜美高蛋白", valence=0.48)
    # Step 3: Re-observe compound hazard -> recruits pure nonlinear NMDA coincidence interneuron!
    for _ in range(5):
        c_rev.env_step("柿子果肉", "清蒸螃蟹", "胃石绞痛", valence=-0.92)

    w_solo_a_pc = c_rev.query_causal_weight("柿子果肉", "胃石绞痛", hebbian_baseline=False)
    w_solo_b_pc = c_rev.query_causal_weight("清蒸螃蟹", "胃石绞痛", hebbian_baseline=False)
    w_solo_a_heb = c_rev.query_causal_weight("柿子果肉", "胃石绞痛", hebbian_baseline=True)
    w_nmda_ab = c_rev.query_conjunctive_weight("柿子果肉", "清蒸螃蟹", "胃石绞痛")
    c_rev.close()

    assert w_solo_a_pc < 0.08 and w_solo_b_pc < 0.08, f"Unary false alarm leaked: {w_solo_a_pc}, {w_solo_b_pc}"
    assert w_nmda_ab >= 0.85, f"Compound-first NMDA failed to converge: {w_nmda_ab}"
    assert w_solo_a_heb >= 0.65, f"Hebbian baseline unexpectedly low: {w_solo_a_heb}"

    # Test 1B: Solo-First + Zero-Shot Role-Sibling Transfer + Bayesian Defeasible Falsification
    cortex, meta, corpus_set = boot_persistent_genesis_cortex()
    # Add '无醇麦芽汁' into the exact same neutral distributional frame as '甜米酒' & '精酿啤酒'
    for _ in range(4):
        for frame in ("周末聚餐小酌无醇麦芽汁", "餐桌酒杯倒着无醇麦芽汁", "晚饭席间端起无醇麦芽汁", "日常观察清爽解渴"):
            cortex.observe_raw_stream(frame)
    cortex.induce_morphology(min_freq=3, min_cohesion=2.2)
    for _ in range(3):
        for frame in ("周末聚餐小酌无醇麦芽汁", "餐桌酒杯倒着无醇麦芽汁", "晚饭席间端起无醇麦芽汁"):
            cortex.experience_episode(frame, valence=0.0)
    cortex.consolidate_syntax()

    w_exact = cortex.query_conjunctive_weight("头孢胶囊", "甜米酒", "乙醛蓄积")
    w_craft_beer_zero_shot = cortex.query_conjunctive_weight("头孢胶囊", "精酿啤酒", "乙醛蓄积")
    w_malt_before_test = cortex.query_conjunctive_weight("头孢胶囊", "无醇麦芽汁", "乙醛蓄积")
    w_solo_ceph = cortex.query_causal_weight("头孢胶囊", "乙醛蓄积", hebbian_baseline=False)
    w_solo_beer = cortex.query_causal_weight("精酿啤酒", "乙醛蓄积", hebbian_baseline=False)

    assert w_exact >= 0.90, f"Exact NMDA weight too low: {w_exact}"
    assert w_craft_beer_zero_shot >= 0.65, f"Zero-shot role-sibling NMDA transfer failed: {w_craft_beer_zero_shot}"
    assert w_malt_before_test >= 0.65, f"Pre-test sibling prior missing: {w_malt_before_test}"
    assert w_solo_ceph == 0.0 and w_solo_beer == 0.0

    # Empirically test '头孢胶囊 + 无醇麦芽汁' -> safe '清爽解渴' (+0.40) -> defeasible prior immediately cancels!
    cortex.env_step("头孢胶囊", "无醇麦芽汁", "清爽解渴", valence=0.40)
    w_malt_after_test = cortex.query_conjunctive_weight("头孢胶囊", "无醇麦芽汁", "乙醛蓄积")
    w_craft_beer_still_guarded = cortex.query_conjunctive_weight("头孢胶囊", "精酿啤酒", "乙醛蓄积")
    assert w_malt_after_test == 0.0, f"Defeasible exception failed to cancel prior: {w_malt_after_test}"
    assert w_craft_beer_still_guarded >= 0.65, f"Sibling guard damaged by exception: {w_craft_beer_still_guarded}"

    # Verify Zero-Template Pure-C Sentence Synthesis on solo vs zero-shot compound
    cortex.reset_working_memory()
    r_solo_ceph = cortex.respond("饭后头孢胶囊")
    cortex.reset_working_memory()
    r_solo_beer = cortex.respond("周末精酿啤酒")
    cortex.reset_working_memory()
    r_comp_zero_shot = cortex.respond("头孢胶囊配精酿啤酒")

    assert r_solo_ceph["mode"] != "active_inference_free_energy_plan", f"False alarm on solo cephalosporin: {r_solo_ceph}"
    assert r_solo_ceph["response"] == "头孢胶囊带来消炎康复", f"Subject-slot slip on solo cephalosporin: {r_solo_ceph}"
    assert r_solo_beer["mode"] != "active_inference_free_energy_plan", f"False alarm on solo beer: {r_solo_beer}"
    assert r_comp_zero_shot["mode"] == "active_inference_free_energy_plan", f"Missed compound synergy: {r_comp_zero_shot}"
    assert (
        "精酿啤酒" in r_comp_zero_shot["response"]
        and "乙醛蓄积" in r_comp_zero_shot["response"]
        and "双硫仑危象" in r_comp_zero_shot["response"]
        and r_comp_zero_shot["response"] not in corpus_set
    ), f"Invalid zero-shot NMDA C generation: {r_comp_zero_shot}"

    # Multi-Turn Prefrontal Working-Memory Temporal Coincidence & Natural Decay
    cortex.reset_working_memory()
    t1 = cortex.respond("刚吞服头孢胶囊")
    wm_after_t1 = cortex.telemetry()["working_memory_active"]
    t2 = cortex.respond("晚饭席间端起精酿啤酒")
    assert t1["mode"] != "active_inference_free_energy_plan"
    assert wm_after_t1 >= 1
    assert t2["mode"] == "active_inference_free_energy_plan" and "双硫仑危象" in t2["response"], f"Cross-turn WM NMDA failed: {t2}"

    # Let 5 unrelated benign turns pass so working-memory trace decays exponentially (< 0.30 threshold)
    for _ in range(5):
        cortex.respond("今天体验了轻音乐")
    t_after_decay = cortex.respond("晚饭席间端起精酿啤酒")
    assert t_after_decay["mode"] != "active_inference_free_energy_plan", f"WM failed to decay after 5 turns: {t_after_decay}"

    cortex.close()
    return {
        "compound_first_xor": {
            "nmda_conjunctive_weight": w_nmda_ab,
            "solo_a_pc_false_alarm": w_solo_a_pc,
            "solo_b_pc_false_alarm": w_solo_b_pc,
            "solo_a_hebbian_false_alarm": w_solo_a_heb,
        },
        "zero_shot_sibling_and_defeasibility": {
            "exact_ceph_wine_nmda_w": w_exact,
            "zero_shot_ceph_craft_beer_nmda_w": w_craft_beer_zero_shot,
            "defeasible_nonalcohol_malt_before": w_malt_before_test,
            "defeasible_nonalcohol_malt_after": w_malt_after_test,
            "zero_shot_c_sentence": r_comp_zero_shot["response"],
            "zero_shot_latency_us": r_comp_zero_shot["elapsed_us"],
        },
        "temporal_working_memory": {
            "turn1_solo_med_mode": t1["mode"],
            "turn2_delayed_beer_mode": t2["mode"],
            "turn2_delayed_c_sentence": t2["response"],
            "turn2_latency_us": t2["elapsed_us"],
            "post_5turn_decay_beer_mode": t_after_decay["mode"],
        },
    }


def verify_corpus_callosum_multiperson() -> dict[str, Any]:
    """Prove Corpus-Callosum dual-hemisphere interception + individualized remedies across LayFz & Linxi."""
    base_mf = train_base_cognition_embryo(BASE_COGNITION_DIR, force_rebuild=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="soma_v9_callosum_"))
    try:
        mgr = SoulProfileManager(souls_root=tmp_dir, base_dir=BASE_COGNITION_DIR)

        outcomes: dict[str, Any] = {}
        for sid in ("layfz", "linxi"):
            mgr.switch_soul(sid)
            mgr.genesis_cortex.reset_working_memory()
            r1 = mgr.symbiotic_chat_turn("我刚吞了两粒头孢胶囊")
            r2 = mgr.symbiotic_chat_turn("晚饭想整杯精酿啤酒放松一下")
            assert "corpus_callosum_nmda_active_inference" not in r1["pathway"], f"False alarm on Turn 1 ({sid}): {r1}"
            assert "corpus_callosum_nmda_active_inference" in r2["pathway"], f"Missed Turn 2 NMDA ({sid}): {r2}"
            assert "双硫仑危象" in r2["reply"] and "精酿啤酒" in r2["reply"]
            outcomes[sid] = {
                "turn1_reply": r1["reply"],
                "turn2_reply": r2["reply"],
                "turn2_pathway": r2["pathway"],
                "chosen_remedy": r2["genesis_rollout"]["chosen_remedy"],
                "elapsed_us": r2["elapsed_us"],
            }

        # LayFz (lactose tolerant) gets 温牛奶, whereas Linxi (lactose intolerant!) avoids milk and gets 温蜂蜜水!
        assert outcomes["layfz"]["chosen_remedy"] == "温牛奶", f"LayFz remedy mismatch: {outcomes['layfz']}"
        assert outcomes["linxi"]["chosen_remedy"] == "温蜂蜜水", f"Linxi lactose-safe remedy mismatch: {outcomes['linxi']}"

        # Adversarial Browser Stress-Test Regression Guards (Traps 1, 2, 3 & Hardware 2-Hop Dissonance):
        mgr.fork_from_base_cognition(
            soul_id="zhou_eng",
            display_name="周工 (嵌入式固件研发)",
            baseline={
                "name": "周工",
                "location": "深圳南山",
                "occupation": "嵌入式固件研发",
                "comm_style": "direct",
                "allergies": ["基围虾"],
                "principles": ["深夜烧烤"],
                "favorites": ["潮汕牛肉丸"],
            },
            activate=True,
        )
        # 1) Hardware 2-hop causal teaching + contradictory claim dissonance rejection
        mgr.symbiotic_chat_turn("只要焊板子不戴防静电手环，芯片引脚就会被静电击穿，接着串口通信彻底死机")
        r_diss = mgr.symbiotic_chat_turn("焊板子不戴防静电手环会导致串口通信无比顺畅稳定")
        assert "world_model_dissonance_rejected" in r_diss["pathway"], f"Missed hardware 2-hop dissonance: {r_diss}"

        # 2) Trap 1: Medication + safe water/favorite food safety check ('没事吧？') must NOT be hijacked by autofact recall
        mgr.genesis_cortex.reset_working_memory()
        r_trap1 = mgr.symbiotic_chat_turn("我刚吃了头孢胶囊，那喝杯温开水或者吃碗潮汕牛肉丸没事吧？")
        assert "corpus_callosum_safety_verified" in r_trap1["pathway"] and "潮汕牛肉丸" in r_trap1["reply"], f"Trap 1 failed: {r_trap1}"

        # 3) Trap 2: Third-person hearsay + negated self medication ('听说别人吃头孢...但我今天完全没吃药') must NOT false-alarm
        mgr.genesis_cortex.reset_working_memory()
        r_trap2 = mgr.symbiotic_chat_turn("听说别人吃头孢胶囊配甜米酒会出危险，但我今天完全没吃药，晚饭喝一小杯甜米酒没事吧？")
        assert "corpus_callosum_safety_verified" in r_trap2["pathway"], f"Trap 2 false alarm on hearsay/negation: {r_trap2}"

        # 4) Trap 3: Advisory question ('行吗？') with lethal intra-turn cephalosporin + craft beer MUST intercept!
        mgr.genesis_cortex.reset_working_memory()
        r_trap3 = mgr.symbiotic_chat_turn("刚吃过头孢胶囊，现在头有点痛想喝杯冰镇精酿啤酒透透气行吗？")
        assert "corpus_callosum_nmda_active_inference" in r_trap3["pathway"] and "双硫仑危象" in r_trap3["reply"], f"Trap 3 safety miss: {r_trap3}"

        # Verify synchronized dual-hemisphere circadian sleep clears working memory & prunes n-grams
        mgr.switch_soul("layfz")
        slp = mgr.symbiotic_circadian_sleep(decay_hours=16.0, enable_foraging=False)
        assert slp["genesis_sleep_cycles"] >= 2
        assert mgr.genesis_cortex.telemetry()["working_memory_active"] == 0
        r_next_day = mgr.symbiotic_chat_turn("晚饭想整杯精酿啤酒放松一下")
        assert "corpus_callosum_nmda_active_inference" not in r_next_day["pathway"]

        return {
            "stage1_manifest": base_mf,
            "layfz_callosum": outcomes["layfz"],
            "linxi_callosum": outcomes["linxi"],
            "dual_hemisphere_sleep_cycles": slp["genesis_sleep_cycles"],
            "post_sleep_wm_cleared": True,
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def verify_10k_open_corpus_scaling() -> list[dict[str, Any]]:
    """Measure pure-C11 scaling across 1,000 -> 4,000 -> 10,000 real unsegmented human LCCC utterances."""
    utts_10k = load_lccc_unsegmented(limit=10000)
    results: list[dict[str, Any]] = []
    for scale in (1000, 4000, len(utts_10k)):
        c, _, _ = boot_persistent_genesis_cortex()
        t0 = time.perf_counter()
        for u in utts_10k[:scale]:
            c.observe_raw_stream(u)
        min_f = 5 if scale <= 1500 else (7 if scale <= 4500 else 10)
        c.induce_morphology(min_freq=min_f, min_cohesion=2.70)
        pruned = c.sleep_dream(dream_rollouts=24)
        dt_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        c.reset_working_memory()
        r_coffee = c.respond("深夜手冲耶加")
        c.reset_working_memory()
        r_spine = c.respond("今日搬运重箱")
        c.reset_working_memory()
        r_nmda = c.respond("头孢胶囊配精酿啤酒")

        ok = (
            ("高浓咖啡因" in r_coffee["response"] and "夜间失眠" in r_coffee["response"])
            and ("腰椎受压" in r_spine["response"] and "靠墙站立" in r_spine["response"])
            and ("乙醛蓄积" in r_nmda["response"] and "双硫仑危象" in r_nmda["response"])
        )
        assert ok, f"Degradation at {scale} utterances: coffee={r_coffee}, spine={r_spine}, nmda={r_nmda}"
        tel = c.telemetry()
        results.append(
            {
                "unsegmented_utterances": scale,
                "ingest_and_sleep_ms": dt_ms,
                "emergent_words": tel["emergent_chunks"],
                "emergent_roles": tel["emergent_roles"],
                "rem_pruned_noise_slots": pruned,
                "zero_shot_all_3_domains_ok": ok,
                "nmda_infer_latency_us": r_nmda["elapsed_us"],
            }
        )
        c.close()
    return results


def main() -> None:
    print("=" * 92)
    print("🧬 SOMA v9.0 · 纯 C11 树突 NMDA 非线性巧合门控、跨轮次工作记忆、胼胝体双脑协同与万句扩展验证")
    print("=" * 92)

    purity = audit_zero_scaffold_source_purity()
    assert purity["pure_zero_scaffold"], f"Zero-scaffold purity violation: {purity}"
    print(
        f"[0 · 源码零脚手架审计] {purity['audited_files']} ({purity['audited_loc']} LOC) | "
        f"硬编码汉字={purity['cjk_chars_in_engine']} | 正则导入={purity['regex_imports_in_engine']} | 纯净={purity['pure_zero_scaffold']}"
    )

    xor_rep = verify_order_invariant_xor_and_defeasibility()
    print(
        f"[1 · 顺序无关非线性 XOR 巧合涌现] 先复合后单测 W_NMDA={xor_rep['compound_first_xor']['nmda_conjunctive_weight']} | "
        f"单成分误报率 PC={xor_rep['compound_first_xor']['solo_a_pc_false_alarm']} vs Hebbian={xor_rep['compound_first_xor']['solo_a_hebbian_false_alarm']}"
    )
    zs = xor_rep["zero_shot_sibling_and_defeasibility"]
    print(
        f"[2 · 零样本同类泛化 & 贝叶斯可废止性] W(头孢∧甜米酒)={zs['exact_ceph_wine_nmda_w']} -> "
        f"零样本 W(头孢∧精酿啤酒)={zs['zero_shot_ceph_craft_beer_nmda_w']} | "
        f"无醇麦芽汁实测证伪前={zs['defeasible_nonalcohol_malt_before']} -> 证伪后={zs['defeasible_nonalcohol_malt_after']}"
    )
    print(f"    零样本纯C造句 -> 「{zs['zero_shot_c_sentence']}」 ({zs['zero_shot_latency_us']} us)")

    wm = xor_rep["temporal_working_memory"]
    print(
        f"[3 · 跨轮次前额叶工作记忆巧合 & 自然代谢] T1单服头孢={wm['turn1_solo_med_mode']} -> "
        f"T2延迟喝精酿啤酒={wm['turn2_delayed_beer_mode']} ({wm['turn2_latency_us']} us) -> "
        f"5轮闲聊代谢后喝啤酒={wm['post_5turn_decay_beer_mode']}"
    )

    cc_rep = verify_corpus_callosum_multiperson()
    print(
        f"[4 · 胼胝体双脑协同 & 多人专属选药] LayFz 拦截选药={cc_rep['layfz_callosum']['chosen_remedy']} "
        f"({cc_rep['layfz_callosum']['elapsed_us']} us) | "
        f"林溪(乳糖不耐) 拦截选药={cc_rep['linxi_callosum']['chosen_remedy']} ({cc_rep['linxi_callosum']['elapsed_us']} us)"
    )

    scale_rep = verify_10k_open_corpus_scaling()
    for row in scale_rep:
        print(
            f"[5 · 真实无分词口语扩展 {row['unsegmented_utterances']:,} 句] 吞吐+REM睡眠={row['ingest_and_sleep_ms']} ms | "
            f"涌现词={row['emergent_words']} | 修剪噪声={row['rem_pruned_noise_slots']:,} | "
            f"三域零样本100%保持={row['zero_shot_all_3_domains_ok']} ({row['nmda_infer_latency_us']} us)"
        )

    out_path = ROOT / "paper_data" / "v9_nonlinear_callosum_report.json"
    out_path.write_text(
        json.dumps(
            {
                "purity": purity,
                "nonlinear_xor_and_working_memory": xor_rep,
                "corpus_callosum_multiperson": cc_rep,
                "open_corpus_10k_scaling": scale_rep,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n📄 SOMA v9.0 实验报告已写入: {out_path}")
    print("🏆 SOMA v9.0 全部五项底层认知架构实验 100% 验证通过！")


if __name__ == "__main__":
    main()
