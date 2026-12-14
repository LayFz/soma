"""Rigorous 8-Stage Verification of SOMA-Symbiosis v2 (Nursery + L2A/B/C + Pure-C Subconscious Pulse)."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from soma.engine import SomaEngine
from soma.nursery import nurture_brain


def run_symbiosis_benchmarks() -> None:
    print("=" * 78)
    print("🧬 SOMA-Symbiosis v2 完全体纯 CPU 原生共生大脑 · 八大闭环基准测试")
    print("=" * 78)

    engine = SomaEngine()
    nursery_report = nurture_brain(engine)
    print(
        f"[母语皮层哺育] 喂入 {nursery_report['utterances_fed']} 条母语种子 -> "
        f"单核耗时仅 {nursery_report['elapsed_ms']} ms | "
        f"生长突触 {nursery_report['live_synapses']} 根 | "
        f"无监督涌现 {nursery_report['concepts_emerged']} 个概念簇 & {nursery_report['schemas_emerged']} 个句法图式"
    )
    assert nursery_report["concepts_emerged"] >= 5
    assert nursery_report["schemas_emerged"] >= 5

    # 1. 口语变体习惯化稀疏共振 (L2C): 种子是「今天有点累」，用户随口说「今天真有点累啊」
    r_casual = engine.chat_turn("今天真有点累啊")
    print(f"\n[测试 1 · L2C 口语变体共振] 「今天真有点累啊」 -> 「{r_casual['reply']}」 [{r_casual['pathway']}]")
    assert "歇会儿" in r_casual["reply"]

    # 2. 跨城市、跨饮品、跨编程语言零样本举一反三 (L2A)
    r_city = engine.chat_turn("去深圳出差要注意什么")
    r_drink = engine.chat_turn("晚上能喝乌龙茶吗")
    r_lang = engine.chat_turn("Zig有什么核心优势")
    print(f"[测试 2 · L2A 跨城市类比] 「去深圳出差要注意什么」 -> 「{r_city['reply']}」")
    print(f"[测试 2 · L2A 跨饮品类比] 「晚上能喝乌龙茶吗」 -> 「{r_drink['reply']}」")
    print(f"[测试 2 · L2A 跨语言类比] 「Zig有什么核心优势」 -> 「{r_lang['reply']}」")
    assert "深圳" in r_city["reply"] and "天气" in r_city["reply"]
    assert "乌龙茶" in r_drink["reply"] and "咖啡因" in r_drink["reply"]
    assert "Zig" in r_lang["reply"] and "CPU" in r_lang["reply"]

    # 3. 诚实边界防护（绝不胡乱泛化到非同类词！）
    r_guard = engine.chat_turn("石头怎么保鲜")
    print(f"[测试 3 · 认知边界防护] 「石头怎么保鲜」 -> 「{r_guard['reply']}」")
    assert "不瞎编" in r_guard["reply"]

    # 4. L2B 开放新词句法重组 + 同步写入 C 潜意识牵挂池！
    r_intent = engine.chat_turn("我最近在琢磨光电混合超导芯片")
    print(f"[测试 4 · L2B 新词回应+潜意识留弦] 「我最近在琢磨光电混合超导芯片」 -> 「{r_intent['reply']}」")
    assert "光电混合超导芯片" in r_intent["reply"]

    # 5. 纯 C 潜意识突触点火 + 物理脉搏抑制门控（敲键盘忙时憋在嘴边，停手空档自然搭话！）
    p_busy = engine.subconscious_pulse("刚看到超导芯片新论文", inhibitory_current=0.75)
    print(f"[测试 5A · 敲键盘心流抑制] 投喂关联线索 + 高抑制电流 0.75 -> 状态: {p_busy['status']} (电位 V={p_busy['voltage']})")
    assert p_busy["status"] == "inhibited_pending_mouth"

    p_free = engine.subconscious_pulse("超导芯片", inhibitory_current=0.0)
    print(f"[测试 5B · 停手歇气窗口释放] 抑制归零 -> 状态: {p_free['status']} | C自生成主动搭话: 「{p_free['message']}」")
    assert p_free["status"] == "spiked" and "光电混合超导芯片" in p_free["message"]

    # 6. 放电后张力释放（不重复唠叨） + 随口琐事 +48h 物理遗忘不提醒
    p_repeat = engine.subconscious_pulse("超导芯片", inhibitory_current=0.0)
    assert p_repeat["status"] == "silent", "Must not nag repeatedly after firing once!"

    engine.chat_turn("刚顺手倒了一杯温水")
    assert "倒了一杯温水" in engine.complete("刚顺手")["completion"]
    decay = engine.metabolic_decay(hours=48.0)
    print(f"[测试 6 · +48h 物理权重真遗忘] 物理释放 {decay['pruned_synapses']} 根弱突触 -> 再查「刚顺手」: 「{engine.complete('刚顺手')['completion']}」")
    assert engine.complete("刚顺手")["completion"] == ""
    assert "本地CPU" in engine.chat_turn("你是谁")["reply"]

    print("\n🎉 SOMA-Symbiosis v2 完全体八大共生闭环测试 100% 通过！")


if __name__ == "__main__":
    run_symbiosis_benchmarks()
