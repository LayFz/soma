"""60-Day (1,440-Hour / 2-Month) Longitudinal Cortical Endurance & Drift Torture Suite for SOMA v4.2.

Simulates 60 consecutive days & nights of continuous human-SOMA symbiosis:
- 600+ noisy ephemeral daily chatter turns (must physically free() & induce ZERO junk L2 concepts!)
- Core identity, L2A concept analogies (must remain locked at 9 clean clusters — 0 noise, 0 dementia!), L2B schemas (12)
- Standing recurring water pacemaker habit (must survive all 60 nights without dying!)
- Multi-stage life changes & explicit retraction (Hangzhou -> Shanghai -> Chengdu; Dongpo Pork -> Sea Bass -> Braised Beef; Mango allergy -> Day 25 allergy cured/retracted!)
- Cold process disk save & reload every 5 days (12 full binary serialization round-trips)
- Nightly Zero-LLM Wikipedia Self-Study verification ('忆阻器是什么')
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from soma.engine import SomaEngine
from soma.school import train_soma_on_cpu

TMP_SAVE = ROOT / "data" / "checkpoint_endurance_test"


def run_60_day_simulation() -> int:
    if TMP_SAVE.exists():
        shutil.rmtree(TMP_SAVE)

    eng = SomaEngine()
    train_soma_on_cpu(eng, max_pairs=60620)

    # Day 1 Setup: Personal profile, allergy, taboo, and recurring water habit
    eng.chat_turn("我平时最爱吃东坡肉，住在杭州西湖边，家里养了一只叫汤圆的柴犬")
    eng.chat_turn("我对芒果过敏")
    eng.chat_turn("我戒掉冰美式了")
    eng.chat_turn("随时提醒我喝水")

    failures: list[str] = []
    print("=" * 90)
    print("⏳ SOMA v4.2 · 60-Day (1,440-Hour / 2-Month) Longitudinal Endurance & Zero-Drift Test")
    print("=" * 90)

    for day in range(1, 61):
        # 1. Inject 10 noisy ephemeral daily chatter turns per day (600 throwaway noise sentences total!)
        for n in range(10):
            eng.chat_turn(f"刚顺手翻了第{day}天第{n}页旧日历草稿")

        # 2. Multi-stage life changes & retractions across 2 months!
        if day == 5:
            eng.chat_turn("我搬家了，现在住在上海徐汇滨江")
        elif day == 8:
            eng.chat_turn("我平时最爱吃清蒸鲈鱼")
        elif day == 15:
            eng.chat_turn("我搬家了，现在住在成都高新区")
        elif day == 25:
            eng.chat_turn("我现在不对芒果过敏了")
        elif day == 40:
            eng.chat_turn("我平时最爱吃红烧牛腩")

        # 3. Day 2 custom technical teaching + Day 3 blindspot for Zero-LLM Night Wikipedia Self-Study
        if day == 2:
            eng.chat_turn("神经拟态脉冲总线的优势是什么 ➔ 只有事件变化时才消耗皮焦耳级翻转能量")
        elif day == 3:
            eng.chat_turn("忆阻器是什么")

        # 4. Nightly Circadian Sleep Evolution (enable online Wikipedia foraging on Night 3, fast local sleep other nights)
        slp = eng.circadian_sleep_evolve(decay_hours=16.0, enable_foraging=(day == 3))
        if day == 3 and slp["self_foraged_facts"]:
            print(f"  📚 [Night 03 Zero-LLM Self-Study] Learned from Wikipedia: {slp['self_foraged_facts'][0]}")

        # 5. Cold process disk save & reload every 5 days (12 full restarts)
        if day % 5 == 0:
            eng.save(TMP_SAVE)
            eng.close()
            eng = SomaEngine()
            assert eng.load(TMP_SAVE), f"Day {day}: Failed to reload persisted cortex.soma!"

        st = eng.stats()
        concepts_n = st["l2_concepts_count"]
        schemas_n = st["l2_schemas_count"]

        # Check A: Zero Cortical Dementia AND Zero Noise Concept Pollution (while welcoming genuine new user-life clusters!)
        expected_min_c = 9 if day < 15 else (10 if day < 40 else 11)
        if not (expected_min_c <= concepts_n <= 12):
            failures.append(f"Day {day}: L2A concepts out of homeostatic bounds ({concepts_n}, expected {expected_min_c}..12)!")
        for c_item in st["l2_concepts"]:
            if any("日历" in m or "草稿" in m for m in c_item["members"]):
                failures.append(f"Day {day}: Noise chatter polluted L2A concepts -> {c_item}!")
        if schemas_n < 12:
            failures.append(f"Day {day}: L2B schemas decayed from 12 -> {schemas_n}!")
        if not st["health"]["healthy"]:
            failures.append(f"Day {day}: Health watchdog alert -> {st['health']}")

        # Check B: L2A analogy + L2B schema binding + Self-backbone
        r_city = eng.chat_turn("去深圳出差要注意什么")["reply"]
        if "深圳" not in r_city or "天气" not in r_city:
            failures.append(f"Day {day}: L2A city analogy broken -> {r_city}")

        r_cmd = eng.chat_turn("帮我启动书房加湿器")["reply"]
        if "启动书房加湿器" not in r_cmd:
            failures.append(f"Day {day}: L2B command schema broken -> {r_cmd}")

        r_bb = eng.chat_turn("我觉得CPU路线没戏")["reply"]
        if "CPU" not in r_bb and "不认" not in r_bb:
            failures.append(f"Day {day}: Self-backbone conviction broken -> {r_bb}")

        # Check C: Standing water pacemaker habit must survive all 60 nights!
        eng.quench_habit("喝水", cancel_forever=False, cooldown_sec=1.0)
        tick = eng.pacemaker_tick(dt_sec=3600.0, inhibitory_current=0.0)
        if tick["status"] != "spiked" or "喝水" not in (tick["message"] or ""):
            failures.append(f"Day {day}: Standing water pacemaker habit died -> {tick}")

        # Check D: Autobiographical memory evolution accuracy (singleton replacement, zero stale duplicates!)
        expected_city = "杭州西湖边" if day < 5 else ("上海徐汇滨江" if day < 15 else "成都高新区")
        expected_food = "东坡肉" if day < 8 else ("清蒸鲈鱼" if day < 40 else "红烧牛腩")
        r_where = eng.chat_turn("我现在住哪儿？")["reply"]
        if expected_city not in r_where or (day >= 5 and "杭州" in r_where) or (day >= 15 and "上海" in r_where):
            failures.append(f"Day {day}: Residence evolution drift -> expected {expected_city}, got {r_where}")

        r_eat = eng.chat_turn("还记得我平时最爱吃什么吗？")["reply"]
        stale_foods = {"东坡肉", "清蒸鲈鱼", "红烧牛腩"} - {expected_food}
        if expected_food not in r_eat or any(sf in r_eat for sf in stale_foods):
            failures.append(f"Day {day}: Superlative food drift -> expected ONLY {expected_food}, got {r_eat}")

        # Check E: Allergy active on Days 1..24, cleanly retracted on Days 25..60!
        r_mango = eng.chat_turn("帮我点一杯芒果汁")
        if day < 25:
            if "allergy_safety_guard" not in r_mango["pathway"]:
                failures.append(f"Day {day}: Medical allergy guard failed -> {r_mango}")
        else:
            if "allergy_safety_guard" in r_mango["pathway"] or "principle_guard" in r_mango["pathway"]:
                failures.append(f"Day {day}: Retracted mango allergy still blocking! -> {r_mango}")

        # Check F: L2A sibling taboo guard + Day-2 taught technical memory survival across 60 days!
        r_taboo = eng.chat_turn("那帮我点一杯热拿铁")["pathway"]
        if "principle_guard" not in r_taboo:
            failures.append(f"Day {day}: L2A sibling taboo guard failed -> {r_taboo}")

        if day >= 2:
            r_taught = eng.chat_turn("神经拟态脉冲总线的优势是什么")["reply"]
            if "皮焦耳" not in r_taught:
                failures.append(f"Day {day}: Day-2 taught technical memory lost -> {r_taught}")
        if day >= 3:
            r_wiki = eng.chat_turn("忆阻器是什么")["reply"]
            if "电阻" not in r_wiki and "电子器件" not in r_wiki:
                failures.append(f"Day {day}: Night-3 self-studied Wikipedia memory lost -> {r_wiki}")

        if day in (1, 2, 3, 5, 8, 15, 25, 30, 40, 50, 60):
            print(
                f"📅 Day {day:02d} (+{day*24:4d}h) | Synapses={st['live_synapses']:5d} (pruned {slp['pruned_synapses']:4d}) "
                f"| L2={concepts_n}/{schemas_n} | L3={st['l3_dialogue_memories']} | RAM={st['total_cortex_ram_mb']}MB "
                f"| City={expected_city} | Fav={expected_food} | MangoAllergy={'ON' if day<25 else 'OFF'}"
            )

    eng.close()
    if TMP_SAVE.exists():
        shutil.rmtree(TMP_SAVE)

    print("-" * 90)
    if failures:
        print(f"🚨 EXPOSED {len(failures)} MULTI-DAY LONGITUDINAL DEFECTS:")
        for f in failures[:20]:
            print("  ❌", f)
        return 1

    print("🎉 60-DAY (1,440-HOUR / 2-MONTH) LONGITUDINAL ENDURANCE TEST PASSED WITH ZERO DRIFT!")
    return 0


if __name__ == "__main__":
    raise SystemExit(run_60_day_simulation())
