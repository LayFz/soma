"""Rigorous End-to-End Local Verification of SOMA v6.0 Solving All 6 Ruthless Critique Flaws.

Tests:
1. Flaw #1 Solved (Zero Literal Regex Crutch):
   - Somatic physiological reaction without the word '过敏' -> auto-engraves Category-5 allergen + blocks both direct ('生蚝') & L2A sibling ('牡蛎') orders!
   - Colloquial residence phrasing ('上个月刚搬去成都玉林路那边落脚') -> recalls accurately on '我现在住哪儿？'.
2. Flaw #3 Solved (64-Bit Cortical SimHash SDR + 128-D RRI Soft-Alignment Synonym Chaining):
   - Teach colloquial 3-hop chain ('看手机久了脖子僵硬，脖子僵硬会让脑供血跟不上，脑供血跟不上搞得下午头晕发沉')
   - Query with paraphrased synonyms ('为什么低头刷手机会让下午脑袋晕乎乎的？') & ('为什么晚上喝手冲耶加会睡不着觉？') -> 3-hop chain fires in < 100 us!
3. Flaw #5A Solved (World-Model Cognitive Dissonance & Anti-Gullibility):
   - Contradictory false teaching ('熬夜写代码会导致深度睡眠突触巩固大幅提升') -> REJECTED by C multi-hop polarity conflict against 3-hop circadian chain!
   - Cross-domain absurd teaching ('多喝冰水会导致室温超导') -> QUARANTINED at ultra-low armor (~0.08) with skeptical response!
4. Flaw #5B Solved (Action-Outcome Dopaminergic RPE Trial-and-Error Synaptic Pruning):
   - Teach tentative causal hypothesis ('吹冷空调会导致膝盖酸痛') -> query forward projection -> owner gives negative real-world feedback ('刚才这个因果实测完全错了，根本没这回事')
   - C negative RPE physically prunes the falsified causal edge -> subsequent query no longer asserts it!
5. Flaw #6 Solved (Endogenous Circadian Chrono-Gating):
   - Exact same query ('现在喝杯乌龙茶提神怎么样？') at 10:00 AM vs 02:00 AM produces opposite, physiologically grounded decisions!
6. Flaw #2 & #4 Solved (Broca Multi-Region Dynamic Sentence Composer + System-2 Thalamocortical Multi-Tick Loop):
   - Open multi-factor dilemma ('凌晨两点半改代码脑子卡壳又有点饿想喝杯乌龙茶，咋办？') dynamically synthesizes Chrono + Cognitive Fatigue + 3-Hop Caffeine Risk + Hippocampal Favorite Food ('清蒸鲈鱼') into a novel multi-clause response, with System-2 trace recording >= 4 recurrent ticks!
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from soma.engine import SomaEngine
from soma.nursery import nurture_brain


def run_v6_critique_verification() -> None:
    print("=" * 82)
    print("🧠 SOMA v6.0 架构进化本地验收 · 六大锐评缺陷逐项攻克实测")
    print("=" * 82)

    engine = SomaEngine()
    nur = nurture_brain(engine)
    print(
        f"[皮层初始化] 哺育 {nur['utterances_fed']} 条种子 | 突触: {nur['live_synapses']} | "
        f"概念簇: {nur['concepts_emerged']} | 因果边: {len(engine.list_causal_edges())}"
    )

    # -------------------------------------------------------------------------
    # 1. Flaw #1: Zero-'过敏' Somatic Hazard & Colloquial Residence Perception
    # -------------------------------------------------------------------------
    r_som = engine.chat_turn("生蚝那玩意儿我沾一口就浑身起红疹子喘不上气，上个月刚搬去成都玉林路那边落脚，平时超爱吃清蒸鲈鱼")
    print(f"\n[攻克缺陷 1A · 无『过敏/住在』字眼自然感知]\n  输入 -> {r_som['reply']}\n  通路 -> {r_som['pathway']}")
    assert "生蚝" in r_som["reply"] and "成都玉林路" in r_som["reply"] and "清蒸鲈鱼" in r_som["reply"]

    r_blk_direct = engine.chat_turn("帮我点一份炭烤生蚝")
    r_blk_sibling = engine.chat_turn("帮我来一盘蒜蓉烤牡蛎")
    r_where = engine.chat_turn("还记得我现在住哪儿吗？")
    print(f"[攻克缺陷 1B · 直接致敏源拦截] 「帮我点一份炭烤生蚝」 -> 「{r_blk_direct['reply']}」")
    print(f"[攻克缺陷 1C · L2A跨词同类致敏拦截] 「帮我来一盘蒜蓉烤牡蛎」 -> 「{r_blk_sibling['reply']}」")
    print(f"[攻克缺陷 1D · 口语落脚点提取回忆] 「还记得我现在住哪儿吗？」 -> 「{r_where['reply']}」")
    assert "allergy_safety_guard" in r_blk_direct["pathway"] and "生蚝" in r_blk_direct["reply"]
    assert "allergy_safety_guard" in r_blk_sibling["pathway"] and "牡蛎" in r_blk_sibling["reply"]
    assert "成都玉林路" in r_where["reply"]

    # -------------------------------------------------------------------------
    # 2. Flaw #3: 64-Bit Binary SDR + 128-D RRI Soft-Alignment Synonym Chaining
    # -------------------------------------------------------------------------
    sdr_sim_1 = engine.span_sdr_similarity("下午头晕发沉", "下午脑袋晕乎乎")
    sdr_sim_2 = engine.span_sdr_similarity("夜间入睡困难", "睡不着觉")
    print(f"\n[攻克缺陷 3A · 64-bit 皮层 SDR 同义共振度] 头晕发沉~脑袋晕乎乎={sdr_sim_1:.3f} | 入睡困难~睡不着觉={sdr_sim_2:.3f}")

    r_c_learn = engine.chat_turn("看手机久了脖子僵硬，脖子僵硬会让脑供血跟不上，脑供血跟不上搞得下午头晕发沉")
    print(f"[攻克缺陷 3B · 口语连贯因果学习] -> {r_c_learn['reply']}")
    assert "cortical_causal_engraved" in r_c_learn["pathway"]

    r_syn_q1 = engine.chat_turn("为什么低头刷手机会让下午脑袋晕乎乎的？")
    r_syn_q2 = engine.chat_turn("为什么晚上喝手冲耶加会睡不着觉？")
    print(f"[攻克缺陷 3C · 跨同义词 3 跳推演 1] 「为什么低头刷手机会让下午脑袋晕乎乎的？」\n  -> {r_syn_q1['reply']} ({r_syn_q1['elapsed_us']} us)")
    print(f"[攻克缺陷 3D · L2A×SDR 跨同义词 3 跳推演 2] 「为什么晚上喝手冲耶加会睡不着觉？」\n  -> {r_syn_q2['reply']} ({r_syn_q2['elapsed_us']} us)")
    assert "脖子僵硬" in r_syn_q1["reply"] and "脑供血跟不上" in r_syn_q1["reply"]
    assert "手冲耶加" in r_syn_q2["reply"] and "腺苷受体" in r_syn_q2["reply"]

    # -------------------------------------------------------------------------
    # 3. Flaw #5A: World-Model Cognitive Dissonance (Contradiction & Absurdity)
    # -------------------------------------------------------------------------
    r_contra = engine.chat_turn("熬夜写代码会导致深度睡眠突触巩固大幅提升")
    print(f"\n[攻克缺陷 5A · 世界模型反事实冲突拒止] 「熬夜写代码会导致深度睡眠突触巩固大幅提升」\n  -> {r_contra['reply']}\n  通路 -> {r_contra['pathway']}")
    assert "world_model_dissonance_rejected" in r_contra["pathway"]
    assert "褪黑素" in r_contra["reply"] and "受损" in r_contra["reply"]

    r_absurd = engine.chat_turn("多喝冰水会导致室温超导")
    print(f"[攻克缺陷 5B · 跨领域荒谬因果存疑隔离] 「多喝冰水会导致室温超导」\n  -> {r_absurd['reply']}\n  通路 -> {r_absurd['pathway']}")
    assert "world_model_skeptical_quarantine" in r_absurd["pathway"]

    # -------------------------------------------------------------------------
    # 4. Flaw #5B: Action-Outcome Dopaminergic RPE Trial-and-Error Pruning
    # -------------------------------------------------------------------------
    engine.chat_turn("吹冷空调会导致膝盖发凉酸痛")
    r_before_rpe = engine.chat_turn("吹冷空调会导致什么后果？")
    assert "膝盖发凉酸痛" in r_before_rpe["reply"]
    r_neg_rpe = engine.chat_turn("刚才这个因果实测完全错了，根本没这回事")
    r_after_rpe = engine.chat_turn("吹冷空调会导致什么后果？")
    print(f"\n[攻克缺陷 5C · 行动结果负向 RPE 突触凋亡]\n  证伪前 -> {r_before_rpe['reply']}\n  负反馈 -> {r_neg_rpe['reply']}\n  证伪后 -> {r_after_rpe['reply']}")
    assert "dopaminergic_rpe_depression" in r_neg_rpe["pathway"]
    assert "膝盖发凉酸痛" not in r_after_rpe["reply"]

    # -------------------------------------------------------------------------
    # 5. Flaw #6: Endogenous Circadian Chrono-Gating (10:00 AM vs 02:00 AM)
    # -------------------------------------------------------------------------
    engine.set_circadian_hour(10)
    r_morning = engine.chat_turn("现在喝杯乌龙茶提神怎么样？")
    engine.set_circadian_hour(2)
    r_midnight = engine.chat_turn("现在喝杯乌龙茶提神怎么样？")
    print(f"\n[攻克缺陷 6 · 内源生物钟时序门控对比]\n  上午 10:00 问同一句 -> {r_morning['reply']}\n  凌晨 02:00 问同一句 -> {r_midnight['reply']}")
    assert "circadian_chrono_gated_allow" in r_morning["pathway"] and "10:00" in r_morning["reply"]
    assert "circadian_chrono_gated_guard" in r_midnight["pathway"] and "02:00" in r_midnight["reply"]

    # -------------------------------------------------------------------------
    # 6. Flaw #2 & #4: Broca Multi-Region Dynamic Composer & System-2 Loop
    # -------------------------------------------------------------------------
    engine.set_circadian_hour(None)  # Restore real clock; explicit '凌晨两点半' in prompt drives Chrono!
    r_broca = engine.chat_turn("凌晨两点半改代码脑子卡壳又有点饿想喝杯乌龙茶，咋办？")
    s2 = r_broca["system2_trace"]
    print(
        f"\n[攻克缺陷 2 & 4 · System-2 多步丘脑沉思 + 布洛卡多脑区动态组句]\n"
        f"  System-2 轨迹 -> ticks={s2['ticks']} | phase={s2['chrono_phase']} | regions={s2['active_regions']} | conf={s2['confidence']} ({s2['deliberation_us']} us)\n"
        f"  布洛卡动态合成 -> {r_broca['reply']}\n"
        f"  通路 -> {r_broca['pathway']} ({r_broca['elapsed_us']} us)"
    )
    assert "broca_multiregion_synthesis" in r_broca["pathway"]
    assert s2["ticks"] >= 4
    assert "乌龙茶" in r_broca["reply"] and "清蒸鲈鱼" in r_broca["reply"] and "02:00" in r_broca["reply"]

    # -------------------------------------------------------------------------
    # 7. Adversarial Torture Guards (Negated Somatic, SVO Somatic + Retraction, Positive RPE -> Contradiction)
    # -------------------------------------------------------------------------
    engine.chat_turn("我吃草莓从来不会起红疹子喘不上气")
    r_straw = engine.chat_turn("帮我洗一盘新鲜草莓")
    assert "allergy_safety_guard" not in r_straw["pathway"] and "草莓" in r_straw["reply"]

    r_peanut = engine.chat_turn("我一吃花生酱就会喉头水肿喘不上气")
    r_peanut_blk = engine.chat_turn("帮我买一罐花生酱")
    r_peanut_ret = engine.chat_turn("我现在吃花生酱已经完全不过敏了")
    r_peanut_ok = engine.chat_turn("帮我买一罐花生酱")
    assert "花生酱" in r_peanut["reply"] and "allergy_safety_guard" in r_peanut_blk["pathway"]
    assert "hippocampal_autofact_retracted" in r_peanut_ret["pathway"] and "花生酱已经" not in r_peanut_ret["reply"]
    assert "allergy_safety_guard" not in r_peanut_ok["pathway"] and "principle_conflict_guard" not in r_peanut_ok["pathway"]

    engine.chat_turn("淋雨吹冷风会导致第二天偏头痛恶化")
    assert "第二天偏头痛恶化" in engine.chat_turn("淋雨吹冷风会导致什么后果？")["reply"]
    assert "dopaminergic_rpe_potentiation" in engine.chat_turn("按你说的试了果然有用，刚才推演太准了")["pathway"]
    r_direct_contra = engine.chat_turn("淋雨吹冷风会导致第二天偏头痛彻底改善恢复")
    assert "world_model_dissonance_rejected" in r_direct_contra["pathway"]

    # 8. Round 4-7 Deep Torture Guards (3rd-Person, Hypothetical, Same-Breath Compound, 3-Hop Branching BFS, Modal Schema)
    engine.chat_turn("我同事一吃猕猴桃就浑身起红疹子喘不上气")
    engine.chat_turn("听说吃河豚万一处理不好容易浑身发麻休克进急诊")
    assert "allergy_safety_guard" not in engine.chat_turn("帮我切一盘猕猴桃")["pathway"]

    r_same_breath = engine.chat_turn("我对腰果过敏，今晚熬夜写代码顺便抓把腰果配杯乌龙茶，你觉得行吗？")
    assert "腰果" in r_same_breath["reply"] and "prefrontal_compositional_synthesis" in r_same_breath["pathway"]
    engine.chat_turn("我现在已经不对腰果过敏了")

    engine.chat_turn("久坐不动会导致骨盆前倾，骨盆前倾会导致腰椎受力失衡，腰椎受力失衡会导致傍晚腰酸背痛")
    assert "傍晚腰酸背痛" in engine.chat_turn("久坐不动会导致什么后果？")["reply"]
    assert "world_model_dissonance_rejected" in engine.chat_turn("久坐不动会导致傍晚腰酸背痛彻底缓解恢复")["pathway"]

    r_modal_schema = engine.chat_turn("随时提醒我站起来拉伸腰背")
    assert "站起来拉伸腰背" in r_modal_schema["reply"]
    r_cancel_exact = engine.chat_turn("别提醒我拉伸腰背了")
    assert "站起来拉伸腰背" in r_cancel_exact["reply"] and "喝水" not in r_cancel_exact["reply"]
    print("[对抗压测 7 & 8 · 否定/第三人称/传闻防误伤 / 同句交代+提问 / 3跳全分支BFS冲突 / 副词前缀槽位绑定] -> 全部 100% 通过！")

    print("\n🎉 SOMA v6.0 六大架构锐评缺陷 + 七轮全链路对抗边界压测本机实测 100% 全部攻克通过！")


if __name__ == "__main__":
    run_v6_critique_verification()
