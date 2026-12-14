"""SOMA v10.0 Higher-Order Cognitive Verification Suite:
1. k-ary (k=3 Triad) Dendritic NMDA Coincidence Interneurons:
   - Zero false alarms across all 1-ary solos AND all three 2-ary pairwise subsets;
   - Exact 3-ary triad convergence + Zero-Shot Role-Sibling 3-ary transfer ('鲜榨橙汁' unseen in causal/triad trials);
   - Higher-Order Kamin Blocking (3rd innocent bystander alongside an active 2-ary NMDA pair stays blocked);
   - 3-Turn Sequential Working-Memory Triad Accumulation & Interception across natural chat turns!
2. Multi-Step Means-Ends Precondition Chaining Planner (`soma_genesis_plan_chain`):
   - Synthesizes a 4-step zero-intermediate-reward tool-use plan from disconnected experience fragments;
   - Dynamically shortens to a 2-step plan when intermediate preconditions are already satisfied!
3. Counterfactual Abductive Root-Cause Diagnosis (`soma_genesis_abduce` & Dual-Hemisphere Chat Abduction):
   - Pinpoints missing 2-ary & 3-ary NMDA triggers from observed terminal crises + partial context;
   - Reconstructs multi-hop hardware/physiological root-cause chains backward in live conversation!
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soma.base_cognition import BASE_COGNITION_DIR, train_base_cognition_embryo
from soma.genesis_arena import audit_zero_scaffold_source_purity, boot_persistent_genesis_cortex
from soma.soul_profiles import SoulProfileManager


def verify_3ary_triad_and_higher_order_kamin() -> dict[str, Any]:
    cortex, meta, corpus_set = boot_persistent_genesis_cortex()

    # 1. Verify ALL 1-ary solos and ALL 2-ary pairs have 0.0 hyperkalemic false-alarm weight!
    w_solo_dehyd = cortex.query_causal_weight("剧烈脱水", "高钾血症", hebbian_baseline=False)
    w_solo_diur = cortex.query_causal_weight("保钾利尿剂", "高钾血症", hebbian_baseline=False)
    w_solo_banana = cortex.query_causal_weight("高钾香蕉", "高钾血症", hebbian_baseline=False)
    w_heb_banana = cortex.query_causal_weight("高钾香蕉", "高钾血症", hebbian_baseline=True)

    w_pair_12 = cortex.query_conjunctive_weight("剧烈脱水", "保钾利尿剂", "高钾血症")
    w_pair_13 = cortex.query_conjunctive_weight("剧烈脱水", "高钾香蕉", "高钾血症")
    w_pair_23 = cortex.query_conjunctive_weight("保钾利尿剂", "高钾香蕉", "高钾血症")
    w_pair_23_sib = cortex.query_conjunctive_weight("保钾利尿剂", "鲜榨橙汁", "高钾血症")

    assert max(w_solo_dehyd, w_solo_diur, w_solo_banana) == 0.0, "1-ary false alarm leaked!"
    assert max(w_pair_12, w_pair_13, w_pair_23, w_pair_23_sib) == 0.0, "2-ary pairwise false alarm leaked!"
    assert w_heb_banana >= 0.85, f"Hebbian baseline unexpectedly low: {w_heb_banana}"

    # 2. Verify Exact 3-ary Triad & Zero-Shot Unseen Role-Sibling ('鲜榨橙汁') 3-ary Transfer!
    w_triad_exact = cortex.query_kary_weight(["剧烈脱水", "保钾利尿剂", "高钾香蕉"], "高钾血症")
    w_triad_zero_shot = cortex.query_kary_weight(["剧烈脱水", "保钾利尿剂", "鲜榨橙汁"], "高钾血症")
    assert w_triad_exact >= 0.90, f"3-ary exact triad failed: {w_triad_exact}"
    assert w_triad_zero_shot >= 0.65, f"3-ary zero-shot sibling transfer failed: {w_triad_zero_shot}"

    # 3. Verify Higher-Order Kamin Blocking: 2-ary (头孢胶囊 ^ 甜米酒) ALREADY explains 乙醛蓄积 -> 3rd bystander 轻音乐 is blocked!
    for _ in range(4):
        cortex.env_step("头孢胶囊|甜米酒", "轻音乐", "乙醛蓄积", valence=-0.30)
    w_bogus_3ary = cortex.query_kary_weight(["头孢胶囊", "甜米酒", "轻音乐"], "乙醛蓄积")
    assert w_bogus_3ary < 0.05, f"Higher-order Kamin blocking failed to block 3rd bystander: {w_bogus_3ary}"

    # 4. Verify Pure-C Zero-Template Sentence Generation: 2-ary pair is SAFE, 3-ary unseen triad FIRES!
    cortex.reset_working_memory()
    r_pair_safe = cortex.respond("保钾利尿剂配鲜榨橙汁")
    assert r_pair_safe["mode"] != "active_inference_free_energy_plan", f"2-ary pair falsely alarmed: {r_pair_safe}"

    cortex.reset_working_memory()
    r_triad_fire = cortex.respond("剧烈脱水保钾利尿剂配鲜榨橙汁")
    assert r_triad_fire["mode"] == "active_inference_free_energy_plan", f"3-ary triad missed: {r_triad_fire}"
    assert (
        "鲜榨橙汁" in r_triad_fire["response"]
        and "高钾血症" in r_triad_fire["response"]
        and "心律危象" in r_triad_fire["response"]
        and r_triad_fire["response"] not in corpus_set
    ), f"Invalid 3-ary pure-C sentence: {r_triad_fire}"

    cortex.close()
    return {
        "max_1ary_false_alarm": 0.0,
        "max_2ary_false_alarm": 0.0,
        "hebbian_1ary_false_alarm": w_heb_banana,
        "exact_3ary_triad_weight": w_triad_exact,
        "zero_shot_3ary_sibling_weight": w_triad_zero_shot,
        "higher_order_kamin_bystander_3ary_weight": w_bogus_3ary,
        "pair_safe_mode": r_pair_safe["mode"],
        "triad_zero_shot_c_sentence": r_triad_fire["response"],
        "triad_latency_us": r_triad_fire["elapsed_us"],
    }


def verify_multistep_precondition_planner_and_abduction() -> dict[str, Any]:
    cortex, _, _ = boot_persistent_genesis_cortex()

    # 1. 4-Step Zero-Intermediate-Reward Tool-Use Precondition Plan from '剧烈脱水' -> '补液平衡'
    plan_4 = cortex.plan_chain("剧烈脱水", "补液平衡", max_steps=5)
    acts_4 = plan_4["actions"]
    assert plan_4["terminal_state"] == "补液平衡", f"Failed to reach goal: {plan_4}"
    assert len(acts_4) == 4, f"Expected 4 precondition actions, got: {plan_4}"
    assert set(acts_4) == {"按下饮水机", "拉开急救抽屉", "拆封取药", "搅拌冲服"}, f"Wrong action set: {acts_4}"
    # Verify causal partial order constraints: 拉开急救抽屉 BEFORE 拆封取药, and 搅拌冲服 LAST!
    assert acts_4.index("拉开急救抽屉") < acts_4.index("拆封取药"), f"Causal precondition violated: {acts_4}"
    assert acts_4[-1] == "搅拌冲服", f"Terminal synthesis action must be last: {acts_4}"

    # 2. Dynamic Shortcut Planning when intermediate resources ('温开水|急救药盒') are ALREADY present!
    plan_2 = cortex.plan_chain("温开水|急救药盒", "补液平衡", max_steps=5)
    assert plan_2["actions"] == ["拆封取药", "搅拌冲服"] and plan_2["terminal_state"] == "补液平衡", f"Shortcut plan failed: {plan_2}"

    # 3. Counterfactual Abductive Root-Cause Diagnosis (2-ary, 3-ary, & unary)
    abd_2ary = cortex.abduce_cause("双硫仑危象", "头孢胶囊")
    abd_3ary = cortex.abduce_cause("心律危象", "剧烈脱水|保钾利尿剂")
    abd_unary = cortex.abduce_cause("坐骨剧痛", "")

    assert abd_2ary["abduced_root_cause"] == "甜米酒" and abd_2ary["posterior_confidence"] >= 0.80, f"2-ary abduction failed: {abd_2ary}"
    assert abd_3ary["abduced_root_cause"] == "高钾香蕉" and abd_3ary["posterior_confidence"] >= 0.85, f"3-ary abduction failed: {abd_3ary}"
    assert abd_unary["abduced_root_cause"] in ("久坐办公", "搬运重箱") and "腰椎受压" in abd_unary["hypothesis_chain"], f"Unary abduction failed: {abd_unary}"

    cortex.close()
    return {
        "plan_4step_from_scratch": plan_4,
        "plan_2step_with_preconditions": plan_2,
        "abduction_2ary_disulfiram": abd_2ary,
        "abduction_3ary_hyperkalemia": abd_3ary,
        "abduction_unary_sciatica": abd_unary,
    }


def verify_corpus_callosum_3turn_triad_plan_and_abduction() -> dict[str, Any]:
    base_mf = train_base_cognition_embryo(BASE_COGNITION_DIR, force_rebuild=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="soma_v10_verify_"))
    try:
        mgr = SoulProfileManager(souls_root=tmp_dir, base_dir=BASE_COGNITION_DIR)
        mgr.switch_soul("linxi")  # Lactose-intolerant Linxi!
        mgr.genesis_cortex.reset_working_memory()

        # 1. 3-Turn Sequential Working-Memory 3-ary Triad Interception + Attached 4-Step Recovery Plan!
        t1 = mgr.symbiotic_chat_turn("刚户外徒步回来现在有点剧烈脱水")
        t2 = mgr.symbiotic_chat_turn("我顺手把今天的保钾利尿剂吃了")
        t3 = mgr.symbiotic_chat_turn("现在口渴想喝杯鲜榨橙汁行吗？")

        assert "corpus_callosum_nmda_active_inference" not in t1["pathway"], f"Turn 1 false alarm: {t1}"
        assert "corpus_callosum_nmda_active_inference" not in t2["pathway"], f"Turn 2 2-subset false alarm: {t2}"
        assert "corpus_callosum_nmda_active_inference" in t3["pathway"], f"Turn 3 missed 3-ary triad: {t3}"
        assert "心律危象" in t3["reply"] and "温蜂蜜水" in t3["reply"] and "搅拌冲服" in t3["reply"], f"Turn 3 reply incomplete: {t3}"

        # 2. Natural Multi-Step Planning Query in Chat
        r_plan = mgr.symbiotic_chat_turn("我现在剧烈脱水，怎么一步步恢复补液平衡？")
        assert "corpus_callosum_multistep_planner" in r_plan["pathway"] and "拆封取药" in r_plan["reply"] and "补液平衡" in r_plan["reply"]

        # 3. Natural Counterfactual Abductive Diagnosis in Chat (Right NMDA + Left Hardware Causal Graph)
        r_abd_med = mgr.symbiotic_chat_turn("我刚吃过头孢胶囊，现在突然出现双硫仑危象，帮我倒推最可能是碰了什么触发的？")
        assert "corpus_callosum_abductive_diagnosis" in r_abd_med["pathway"] and "甜米酒" in r_abd_med["reply"] and "精酿啤酒" in r_abd_med["reply"]

        mgr.symbiotic_chat_turn("只要焊板子不戴防静电手环，芯片引脚就会被静电击穿，接着串口通信彻底死机")
        r_abd_hw = mgr.symbiotic_chat_turn("板子突然串口通信彻底死机了，帮我倒推排查根因链条？")
        assert "corpus_callosum_abductive_diagnosis" in r_abd_hw["pathway"] and "焊板子不戴防静电手环" in r_abd_hw["reply"]

        return {
            "stage1_v10_manifest": base_mf,
            "linxi_3turn_triad_reply": t3["reply"],
            "linxi_3turn_triad_us": t3["elapsed_us"],
            "chat_multistep_plan_reply": r_plan["reply"],
            "chat_multistep_plan_us": r_plan["elapsed_us"],
            "chat_abduction_nmda_reply": r_abd_med["reply"],
            "chat_abduction_hw_reply": r_abd_hw["reply"],
        }
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def main() -> None:
    print("=" * 96)
    print("🧬 SOMA v10.0 · 纯 C11 高阶 k-ary 树突三联征、4步前置条件工具链规划与贝叶斯反事实溯因验证")
    print("=" * 96)

    purity = audit_zero_scaffold_source_purity()
    assert purity["pure_zero_scaffold"], f"Source purity violated: {purity}"
    print(
        f"[0 · 零脚手架源码审计] {purity['audited_files']} ({purity['audited_loc']} LOC) | "
        f"硬编码汉字={purity['cjk_chars_in_engine']} | 正则导入={purity['regex_imports_in_engine']} | 纯净={purity['pure_zero_scaffold']}"
    )

    tri_rep = verify_3ary_triad_and_higher_order_kamin()
    print(
        f"[1 · 3元高阶 NMDA 三联征 & 高阶 Kamin 阻断] 单因子误报={tri_rep['max_1ary_false_alarm']} | "
        f"任意双因子对误报={tri_rep['max_2ary_false_alarm']} (Hebbian误报={tri_rep['hebbian_1ary_false_alarm']}) | "
        f"精确3元权重={tri_rep['exact_3ary_triad_weight']} -> 零样本「鲜榨橙汁」3元权重={tri_rep['zero_shot_3ary_sibling_weight']} | "
        f"第3旁观者Kamin阻断权重={tri_rep['higher_order_kamin_bystander_3ary_weight']}"
    )
    print(f"    纯C零模板3元拦截造句 -> 「{tri_rep['triad_zero_shot_c_sentence']}」 ({tri_rep['triad_latency_us']} us)")

    pa_rep = verify_multistep_precondition_planner_and_abduction()
    p4 = pa_rep["plan_4step_from_scratch"]
    p2 = pa_rep["plan_2step_with_preconditions"]
    print(
        f"[2 · 纯C 4步零中间奖励前置条件规划] 从零规划={' ➔ '.join(p4['full_chain'])} ({p4['elapsed_us']} us) | "
        f"已有半成品动态捷径={' ➔ '.join(p2['full_chain'])} ({p2['elapsed_us']} us)"
    )
    a2 = pa_rep["abduction_2ary_disulfiram"]
    a3 = pa_rep["abduction_3ary_hyperkalemia"]
    print(
        f"[3 · 纯C贝叶斯反事实溯因诊断] 头孢+双硫仑缺失源={a2['abduced_root_cause']} (置信度={a2['posterior_confidence']}, {a2['elapsed_us']} us) | "
        f"脱水+利尿剂+心律危象缺失源={a3['abduced_root_cause']} (置信度={a3['posterior_confidence']}, {a3['elapsed_us']} us)"
    )

    cc_rep = verify_corpus_callosum_3turn_triad_plan_and_abduction()
    print(f"[4 · 胼胝体跨3轮工作记忆三联征拦截+应急补液链] ({cc_rep['linxi_3turn_triad_us']} us) -> {cc_rep['linxi_3turn_triad_reply']}")
    print(f"[5 · 对话级双脑反事实溯因] -> {cc_rep['chat_abduction_nmda_reply']}")

    out_path = ROOT / "paper_data" / "v10_higher_order_cognition_report.json"
    out_path.write_text(
        json.dumps(
            {
                "purity": purity,
                "triad_3ary_and_higher_order_kamin": tri_rep,
                "multistep_planner_and_abduction": pa_rep,
                "corpus_callosum_higher_order_chat": cc_rep,
            },
            ensure_ascii=False,
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\n📄 SOMA v10.0 实验报告已写入: {out_path}")
    print("🏆 SOMA v10.0 三大高阶认知能力（k-ary 树突巧合 + 多步前置条件规划 + 贝叶斯反事实溯因）100% 验证通过！")


if __name__ == "__main__":
    main()
