"""SOMA v11.0 Verification Suite: Pure-C11 Koestler Structural Bisociation,
Cross-Subgraph Topological Dream Invention, Non-Hallucinating Epistemic Quarantine (armor=0.18),
and Dopaminergic RPE Promotion / Apoptosis.
"""

from __future__ import annotations

import json
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from soma.base_cognition import train_base_cognition_embryo
from soma.genesis_arena import audit_zero_scaffold_source_purity, boot_persistent_genesis_cortex
from soma.soul_profiles import SoulProfileManager


def main() -> None:
    print("=" * 98)
    print("💡 SOMA v11.0 · 纯 C11 跨子图拓扑类比 (Koestler Bisociation)、REM 梦境假说合成与可证伪创造力验证")
    print("=" * 98)

    # 0. Strict Zero-Scaffold Source Purity Audit
    purity = audit_zero_scaffold_source_purity()
    print(
        f"[0 · 零脚手架源码审计] {purity['audited_files']} ({purity['audited_loc']} LOC) | "
        f"硬编码汉字={purity['cjk_chars_in_engine']} | 正则导入={purity['regex_imports_in_engine']} | 纯净={purity['pure_zero_scaffold']}"
    )
    assert purity["pure_zero_scaffold"], f"Zero-scaffold purity violated: {purity}"

    # 1. Right-Hemisphere Pure-C11 Cross-Subgraph Topological Dream Invention & Empirical Falsification
    cortex, _, corpus_set = boot_persistent_genesis_cortex()
    w_before = cortex.query_causal_weight("脉冲休眠", "驱动过热", hebbian_baseline=False)
    w_src_inh = cortex.query_causal_weight("脉冲休眠", "功耗激增", hebbian_baseline=False)
    assert w_before == 0.0, f"Expected 0.0 prior edge between disconnected subgraphs, got {w_before}"
    assert w_src_inh < -0.50, f"Expected GABAergic source motif 脉冲休眠 -| 功耗激增 < -0.50, got {w_src_inh}"

    inv = cortex.dream_invent("风道积灰", commit=True)
    w_dream = cortex.query_causal_weight("脉冲休眠", "驱动过热", hebbian_baseline=False)
    is_novel = inv["novel_c_utterance"] not in corpus_set
    print(
        f"[1 · 纯C零模板跨界拓扑发明] 源调控=[{inv['grafted_mechanism']} ⊣ {inv['source_analog_bottleneck']}] ==> "
        f"嫁接防护=[{inv['target_root']} ➔ {inv['target_bottleneck']} ➔ {inv['target_hazard']}] | "
        f"梦境突触 W={w_dream} | 契合度={inv['bisociation_score']} ({inv['elapsed_us']} us)"
    )
    print(f"    纯C零模板跨界自组句 -> 「{inv['novel_c_utterance']}」 (语料库外全新={is_novel})")
    assert inv["grafted_mechanism"] == "脉冲休眠", f"Unexpected grafted mechanism: {inv}"
    assert inv["target_bottleneck"] == "驱动过热", f"Unexpected target bottleneck: {inv}"
    assert "脉冲休眠" in inv["novel_c_utterance"] and "芯片烧毁" in inv["novel_c_utterance"], inv
    assert is_novel, "Invented cross-domain sentence must not exist in training corpus!"

    # Empirical Falsification extinguishes the dream synapse
    for _ in range(3):
        cortex.env_step("风道积灰", "脉冲休眠", "驱动过热", valence=-0.88)
    w_after_refute = cortex.query_causal_weight("脉冲休眠", "驱动过热", hebbian_baseline=False)
    print(f"[2 · 实测反证消退梦境猜想] 证伪前梦境抑制 W={w_dream} -> 3次高温实测证伪后 W={w_after_refute}")
    assert w_after_refute >= 0.0, f"Falsified dream inhibition must extinguish >= 0.0, got {w_after_refute}"
    cortex.close()

    # 2. Rebuild Stage-1 v11.0 Base Cognition Embryo & Test All 4 Open-Ended Creativity Prompts + Metaplastic RPE Lifecycle
    train_base_cognition_embryo(force_rebuild=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="soma_v11_test_"))
    try:
        mgr = SoulProfileManager(souls_root=tmp_dir / "souls")
        mgr.fork_from_base_cognition(soul_id="luchuan", display_name="陆川 (机器人控制)", activate=True)
        mgr.symbiotic_chat_turn("我叫陆川，住在深圳南山，平时做机器人控制，最爱吃潮汕牛肉丸，我一沾花生就会喉头水肿呼吸困难，我戒掉熬夜打游戏了")
        mgr.symbiotic_chat_turn("散热风道积灰会导致驱动板温升过高，驱动板温升过高会导致功率管热击穿，功率管热击穿会引起机械臂急停掉电")

        q1 = "把你脑子里的类脑脉冲芯片和刚才学的散热风道积灰机械臂故障跨界碰撞一下，能产生什么奇思妙想的新点子？"
        t1 = mgr.symbiotic_chat_turn(q1)
        print(f"[3A · 跨子图工程奇思妙想] ({t1['elapsed_us']} us) -> {t1['reply'][:118]}...")
        assert "corpus_callosum_bisociation_invention" in t1["pathway"], t1
        assert "事件稀疏脉冲" in t1["reply"] and "驱动板温升过高" in t1["reply"], t1["reply"]

        # Verify armor=0.18 quarantine prevents hallucinated factual multi-hop deduction BEFORE RPE confirmation!
        ded_before = mgr.engine.trace_causal_chain("类脑脉冲芯片", "机械臂急停掉电", max_hops=4)
        assert ded_before["hops"] == 0, f"Low-armor (0.18) dream conjecture must NOT leak into factual deduction: {ded_before}"

        # Confirm via Positive Dopaminergic RPE ('按你说的试了果然有用') -> hardens armor from 0.18 to >= 0.35!
        rpe_pos = mgr.symbiotic_chat_turn("按你说的试了果然有用")
        assert "dopaminergic_rpe_potentiation" in rpe_pos["pathway"], rpe_pos
        bs1 = t1["bisociation"]
        dream_edges = [
            e for e in mgr.engine.list_causal_edges()
            if e["cause"] == bs1["src_cause"] and e["effect"] == bs1["tgt_cause"]
        ]
        print(f"[3B · 正向多巴胺 RPE 固化猜想] 零幻觉隔离核验通过 -> 正反馈后猜想边护甲晋升: {dream_edges}")
        assert any(e["armor"] >= 0.35 for e in dream_edges), f"Expected dream edge armor >= 0.35 after +RPE, got {dream_edges}"

        q2 = "你做梦的时候会把两个完全不相关的记忆撞出什么新假说吗？"
        t2 = mgr.symbiotic_chat_turn(q2)
        print(f"[3C · 元认知 REM 梦境碰撞提问] ({t2['elapsed_us']} us) -> {t2['reply'][:118]}...")
        assert "corpus_callosum_bisociation_invention" in t2["pathway"] and "armor=0.18" in t2["reply"], t2

        q3 = "如果让你跳出我教过你的原话，自己发明一个结合潮汕牛肉丸和机器人控制的脑洞点子，你能想到啥？"
        t3 = mgr.symbiotic_chat_turn(q3)
        print(f"[3D · 潮汕牛肉丸 × 机器人控制脑洞] ({t3['elapsed_us']} us) -> {t3['reply'][:118]}...")
        assert "corpus_callosum_bisociation_invention" in t3["pathway"], t3
        assert "潮汕牛肉丸" in t3["reply"] and "仿生高弹微腔" in t3["reply"], t3["reply"]

        q4 = "给我来一个你脑子里自己涌现出来的奇思妙想"
        t4 = mgr.symbiotic_chat_turn(q4)
        print(f"[3E · 无种子自主涌现奇思妙想] ({t4['elapsed_us']} us) -> {t4['reply'][:118]}...")
        assert "corpus_callosum_bisociation_invention" in t4["pathway"], t4

        # Negative Dopaminergic RPE prunes an unverified dream conjecture via physical apoptosis!
        rpe_neg = mgr.symbiotic_chat_turn("试了根本没用")
        print(f"[3F · 负向多巴胺 RPE 物理凋亡] -> {rpe_neg['pathway']} | {rpe_neg['reply']}")
        assert "dopaminergic_rpe_depression" in rpe_neg["pathway"], rpe_neg

        report = {
            "zero_scaffold_purity": purity,
            "pure_c_dream_invention": inv,
            "dream_synapse_before_falsification": w_dream,
            "dream_synapse_after_falsification": w_after_refute,
            "open_creativity_4_prompts": {
                "q1_spiking_x_robotics": {"pathway": t1["pathway"], "elapsed_us": t1["elapsed_us"], "reply": t1["reply"]},
                "q2_meta_rem_dream": {"pathway": t2["pathway"], "elapsed_us": t2["elapsed_us"], "reply": t2["reply"]},
                "q3_beefball_x_robotics": {"pathway": t3["pathway"], "elapsed_us": t3["elapsed_us"], "reply": t3["reply"]},
                "q4_spontaneous_spark": {"pathway": t4["pathway"], "elapsed_us": t4["elapsed_us"], "reply": t4["reply"]},
            },
        }
        out_path = ROOT / "paper_data" / "v11_bisociation_creativity_report.json"
        out_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
        print(f"\n📄 SOMA v11.0 创造力实验报告已写入: {out_path}")
        print("🏆 SOMA v11.0 跨子图拓扑类比、REM 梦境假说合成、零幻觉护甲隔离与多巴胺可证伪闭环 100% 验证通过！")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
