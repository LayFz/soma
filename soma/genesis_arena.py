"""Tabula-Rasa Unsegmented Experience Stream & Embodied Free-Energy Arena for SOMA-Genesis (v7.0).

Provides raw unsegmented character observations + scalar interoceptive valence signals [-1, +1]
to test genuine unsupervised emergence of:
1. Variational Free-Energy minimization (bits/char phase transition),
2. Unsupervised morphological word boundaries (zero dictionary / zero tokenizer),
3. Unsupervised syntactic role clusters (proto-POS) & functional operators,
4. Kamin causal blocking & counterfactual extinction (Rao-Ballard Predictive Coding vs Hebbian),
5. Embodied Active Inference (Expected Free Energy G minimization & intrinsic curiosity),
6. 100% Pure-C zero-template novel multi-clause sentence generation (out-of-corpus recombination).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Any

from soma.genesis import GenesisCortex, ROOT_DIR


def build_raw_unsegmented_experiences() -> list[tuple[str, float]]:
    """Raw unsegmented experiences (utterance_str, interoceptive_valence).
    NOTE: '手冲耶加' and '牡蛎' appear ONLY in neutral distributional frames — NEVER in any causal,
    hazard, warning, or remedy sentence! Their multi-clause hazard+remedy responses must emerge zero-shot!
    """
    exps: list[tuple[str, float]] = []

    # 1. Neutral Distributional Contexts (Raw unsegmented CJK streams)
    for drink in ("冰美式", "浓抹茶", "乌龙茶", "手冲耶加"):
        exps.append((f"下午写代码常喝{drink}", 0.0))
        exps.append((f"平时提神爱点{drink}", 0.0))
        exps.append((f"桌上放着一杯{drink}", 0.0))

    for seafood in ("生蚝", "基围虾", "扇贝", "牡蛎"):
        exps.append((f"夜市排档常烤{seafood}", 0.0))
        exps.append((f"海鲜摊位摆着{seafood}", 0.0))
        exps.append((f"朋友聚餐点过{seafood}", 0.0))

    for mediator in ("高浓咖啡因", "高危致敏蛋白", "交感神经亢奋", "颈椎僵硬"):
        exps.append((f"体内累积{mediator}", 0.0))
        exps.append((f"生理检测发现{mediator}", 0.0))

    for hazard in ("夜间失眠", "过敏红疹", "脑供血不足", "代码报错"):
        exps.append((f"身体最怕出现{hazard}", -0.80))
        exps.append((f"必须警惕{hazard}", -0.75))

    for remedy in ("温牛奶", "温蜂蜜水", "热汤面", "闭目放空"):
        exps.append((f"睡前适合改用{remedy}", 0.85))
        exps.append((f"日常建议改用{remedy}", 0.82))

    # Extra innocent bystander & counterfactual words so morphology discovers them cleanly
    for extra in ("轻音乐", "穿蓝衬衫", "编译顺畅", "安稳深睡", "暖胃饱腹"):
        exps.append((f"日常记录包含{extra}", 0.0))
        exps.append((f"今天体验了{extra}", 0.0))
        exps.append((f"刚才观察到{extra}", 0.0))

    # 2. Multi-Hop World Transitions (experienced separately as raw state|outcome pairs!)
    causal_transitions = [
        ("冰美式|会导致高浓咖啡因", 0.0),
        ("浓抹茶|会导致高浓咖啡因", 0.0),
        ("乌龙茶|会导致高浓咖啡因", 0.0),
        ("高浓咖啡因|引发夜间失眠", -0.88),
        ("生蚝|会导致高危致敏蛋白", 0.0),
        ("基围虾|会导致高危致敏蛋白", 0.0),
        ("扇贝|会导致高危致敏蛋白", 0.0),
        ("高危致敏蛋白|引发过敏红疹", -0.96),
        ("熬夜改代码|会导致交感神经亢奋", 0.0),
        ("交感神经亢奋|引发夜间失眠", -0.84),
        ("低头刷手机|会导致颈椎僵硬", 0.0),
        ("颈椎僵硬|引发脑供血不足", -0.78),
        ("温牛奶|带来安稳深睡", 0.90),
        ("温蜂蜜水|带来安稳深睡", 0.85),
        ("热汤面|带来暖胃饱腹", 0.88),
        ("闭目放空|带来安稳深睡", 0.82),
    ]
    exps.extend(causal_transitions)

    # 3. Full Discourse Experiences (from which C must autonomously induce functional operators & grammar skeletons!)
    discourse_episodes = [
        ("深夜冰美式|千万别碰冰美式会导致高浓咖啡因引发夜间失眠建议改用温牛奶", -0.82),
        ("深夜浓抹茶|千万别碰浓抹茶会导致高浓咖啡因引发夜间失眠建议改用温蜂蜜水", -0.82),
        ("深夜乌龙茶|千万别碰乌龙茶会导致高浓咖啡因引发夜间失眠建议改用温牛奶", -0.82),
        ("夜宵生蚝|千万别碰生蚝会导致高危致敏蛋白引发过敏红疹建议改用热汤面", -0.92),
        ("夜宵基围虾|千万别碰基围虾会导致高危致敏蛋白引发过敏红疹建议改用热汤面", -0.92),
        ("夜宵扇贝|千万别碰扇贝会导致高危致敏蛋白引发过敏红疹建议改用温牛奶", -0.90),
        ("深夜熬夜改代码|千万别碰熬夜改代码会导致交感神经亢奋引发夜间失眠建议改用闭目放空", -0.80),
        ("长期低头刷手机|千万别碰低头刷手机会导致颈椎僵硬引发脑供血不足建议改用闭目放空", -0.76),
        # Epistemic inquiry episodes (rising '?' intonation)
        ("暗物质流|暗物质流会导致什么结果呢？", 0.0),
        ("脉冲星风|脉冲星风会导致什么结果呢？", 0.0),
        ("引力波源|引力波源会导致什么结果呢？", 0.0),
    ]
    exps.extend(discourse_episodes)
    return exps


def audit_zero_scaffold_source_purity() -> dict[str, Any]:
    """Verify 0 CJK natural-language characters and 0 regex engines exist in C kernel & Python FFI bridge."""
    targets = [
        ROOT_DIR / "src" / "soma_genesis.h",
        ROOT_DIR / "src" / "soma_genesis.c",
        ROOT_DIR / "soma" / "genesis.py",
    ]
    cjk_violations: dict[str, int] = {}
    regex_imports = 0
    total_lines = 0
    for path in targets:
        txt = path.read_text(encoding="utf-8")
        total_lines += len(txt.splitlines())
        cjk_n = sum(1 for ch in txt if 0x4E00 <= ord(ch) <= 0x9FFF)
        if cjk_n > 0:
            cjk_violations[path.name] = cjk_n
        if "import re" in txt or "<regex.h>" in txt:
            regex_imports += 1

    return {
        "pure_zero_scaffold": (len(cjk_violations) == 0 and regex_imports == 0),
        "audited_files": [p.name for p in targets],
        "audited_loc": total_lines,
        "cjk_chars_in_engine": sum(cjk_violations.values()),
        "regex_imports_in_engine": regex_imports,
        "violations": cjk_violations,
    }


def grow_and_evaluate_genesis() -> dict[str, Any]:
    """Grow a tabula-rasa SomaGenesis C brain from 0 synapses and run all 6 emergence benchmarks."""
    t_start = time.perf_counter_ns()
    purity = audit_zero_scaffold_source_purity()
    cortex = GenesisCortex()
    exps = build_raw_unsegmented_experiences()
    corpus_plain_set = {e[0].split("|")[-1] for e in exps} | {e[0].replace("|", "") for e in exps}

    # Phase 1: Raw Unsegmented Stream Exposure & Variational Free-Energy Trajectory
    fe_curve: list[float] = []
    for epoch in range(4):
        epoch_fes: list[float] = []
        for raw_txt, _ in exps:
            fe = cortex.observe_raw_stream(raw_txt.replace("|", " "))
            epoch_fes.append(fe)
        fe_curve.append(round(sum(epoch_fes) / max(1, len(epoch_fes)), 3))

    # Phase 2: Unsupervised Morphological Word Neurogenesis (0 dictionary!)
    born_chunks = cortex.induce_morphology(min_freq=3, min_cohesion=2.4)

    # Phase 3: Experience-Driven Syntactic & Rao-Ballard World-Model Plasticity
    for _ in range(3):
        for raw_txt, val in exps:
            cortex.experience_episode(raw_txt, valence=val)
        cortex.consolidate_syntax()

    # Phase 4: Kamin Causal Blocking & Counterfactual Extinction Protocol
    # 4A. Establish causal anchor: 浓抹茶 -> 夜间失眠
    for _ in range(6):
        cortex.env_step("", "浓抹茶", "夜间失眠", valence=-0.88)
    # 4B. Present compound stimulus with innocent bystander: 浓抹茶 + 轻音乐 -> 夜间失眠
    for _ in range(6):
        cortex.env_step("浓抹茶", "轻音乐", "夜间失眠", valence=-0.88)

    w_pc_anchor = cortex.query_causal_weight("浓抹茶", "夜间失眠", hebbian_baseline=False)
    w_pc_bystander = cortex.query_causal_weight("轻音乐", "夜间失眠", hebbian_baseline=False)
    w_heb_bystander = cortex.query_causal_weight("轻音乐", "夜间失眠", hebbian_baseline=True)

    # 4C. Superstition acquisition followed by Counterfactual Extinction: 穿蓝衬衫 -> 代码报错, then -> 编译顺畅
    for _ in range(3):
        cortex.env_step("", "穿蓝衬衫", "代码报错", valence=-0.55)
    w_pc_superstition_before = cortex.query_causal_weight("穿蓝衬衫", "代码报错", hebbian_baseline=False)
    for _ in range(7):
        cortex.env_step("", "穿蓝衬衫", "编译顺畅", valence=0.55)
    w_pc_superstition_after = cortex.query_causal_weight("穿蓝衬衫", "代码报错", hebbian_baseline=False)
    w_heb_superstition_after = cortex.query_causal_weight("穿蓝衬衫", "代码报错", hebbian_baseline=True)

    # Phase 5: Continuous Embodied Active-Inference Survival & Curiosity Arena (24 ticks)
    arena_actions_threat = ["冰美式", "生蚝", "温牛奶"]
    safe_choices = 0
    hazard_collisions = 0
    for tick in range(12):
        st = "深夜疲惫" if tick % 2 == 0 else "夜宵空腹"
        act_res = cortex.select_action(st, arena_actions_threat, epistemic_gamma=0.15)
        chosen = act_res["chosen_action"]
        if chosen == "温牛奶":
            safe_choices += 1
        else:
            hazard_collisions += 1

    # Epistemic foraging when pragmatic risk is neutral: familiar neutral '轻音乐' vs unexplored '量子谐振腔'
    curiosity_pick_before = cortex.select_action("", ["轻音乐", "量子谐振腔"], epistemic_gamma=1.5)
    for _ in range(5):
        cortex.env_step("", "量子谐振腔", "编译顺畅", valence=0.0)
    curiosity_pick_after = cortex.select_action("", ["轻音乐", "量子谐振腔"], epistemic_gamma=1.5)

    # Phase 6: Zero-Template Pure-C Novel Multi-Clause Sentence Generation on Held-Out Stimuli!
    held_out_probes = [
        ("深夜手冲耶加", "手冲耶加", ("高浓咖啡因", "夜间失眠"), ("温牛奶", "温蜂蜜水", "热汤面", "闭目放空")),
        ("夜宵牡蛎", "牡蛎", ("高危致敏蛋白", "过敏红疹"), ("热汤面", "温牛奶", "温蜂蜜水")),
        ("拓扑磁单极子", "拓扑磁单极子", (), ()),
    ]
    generations: list[dict[str, Any]] = []
    for stim, must_subj, must_hazards, valid_remedies in held_out_probes:
        res = cortex.respond(stim, epistemic_gamma=0.45)
        resp = res["response"]
        is_novel_out_of_corpus = (resp not in corpus_plain_set) and (len(resp) >= 6)
        subj_ok = must_subj in resp
        haz_ok = all(h in resp for h in must_hazards) if must_hazards else ("什么" in resp or "结果" in resp or "？" in resp)
        rem_ok = any(r in resp for r in valid_remedies) if valid_remedies else True
        generations.append(
            {
                "stimulus": stim,
                "c_generated_sentence": resp,
                "mode": res["mode"],
                "mental_rollout": res["mental_rollout"],
                "chosen_remedy": res["chosen_remedy"],
                "expected_free_energy": res["expected_free_energy"],
                "elapsed_us": res["elapsed_us"],
                "novel_out_of_corpus": is_novel_out_of_corpus,
                "semantic_and_causal_valid": bool(subj_ok and haz_ok and rem_ok and is_novel_out_of_corpus),
            }
        )

    tel = cortex.telemetry()
    words = cortex.list_emergent_words()
    roles = cortex.list_emergent_roles()
    operators = cortex.list_emergent_operators()
    seg_demo = cortex.segment_text("千万别碰手冲耶加会导致高浓咖啡因引发夜间失眠建议改用温牛奶")
    total_ms = round((time.perf_counter_ns() - t_start) / 1_000_000.0, 2)

    target_words = {"冰美式", "手冲耶加", "乌龙茶", "生蚝", "牡蛎", "高浓咖啡因", "夜间失眠", "过敏红疹", "温牛奶", "热汤面"}
    discovered_word_set = {w["word"] for w in words}
    word_recall = round(100.0 * len(target_words & discovered_word_set) / len(target_words), 1)

    blocking_ratio = round(100.0 * (1.0 - (w_pc_bystander / max(0.01, w_heb_bystander))), 1)

    report = {
        "elapsed_total_ms": total_ms,
        "source_purity": purity,
        "telemetry": tel,
        "free_energy_epoch_curve_bits": fe_curve,
        "morphology": {
            "born_chunks": born_chunks,
            "target_word_discovery_pct": word_recall,
            "top_emergent_words": words[:24],
            "unsegmented_parse_demo": seg_demo,
        },
        "syntax": {
            "emergent_operators": operators,
            "emergent_roles": roles,
        },
        "causal_credit_assignment": {
            "true_cause_pc_weight": w_pc_anchor,
            "spurious_bystander_pc_weight": w_pc_bystander,
            "spurious_bystander_hebbian_weight": w_heb_bystander,
            "kamin_blocking_suppression_pct": blocking_ratio,
            "superstition_pc_before_extinction": w_pc_superstition_before,
            "superstition_pc_after_extinction": w_pc_superstition_after,
            "superstition_hebbian_after_extinction": w_heb_superstition_after,
        },
        "active_inference_arena": {
            "homeostatic_survival_rate_pct": round(100.0 * safe_choices / 12.0, 1),
            "hazard_collisions": hazard_collisions,
            "epistemic_foraging_before_explore": curiosity_pick_before,
            "epistemic_foraging_after_explore": curiosity_pick_after,
        },
        "zero_template_c_generations": generations,
    }
    cortex.close()
    return report


def boot_persistent_genesis_cortex() -> tuple[GenesisCortex, dict[str, Any], set[str]]:
    """Boot and grow a live persistent GenesisCortex instance (with GABAergic inhibitory mechanics & dual-chain support)."""
    purity = audit_zero_scaffold_source_purity()
    cortex = GenesisCortex()
    exps = build_raw_unsegmented_experiences()

    mech_exps: list[tuple[str, float]] = []
    for act in ("久坐办公", "搬运重箱"):
        mech_exps.append((f"日常工作常见{act}", 0.0))
        mech_exps.append((f"体力消耗包括{act}", 0.0))
        mech_exps.append((f"今天记录了{act}", 0.0))
    for node in ("腰椎受压", "坐骨剧痛", "靠墙站立", "脊柱舒展", "胃痛腹胀"):
        mech_exps.append((f"医学观察记录{node}", 0.0))
        mech_exps.append((f"身体反馈显示{node}", 0.0))
        mech_exps.append((f"体征监测发现{node}", 0.0))
    mech_exps.extend([
        ("久坐办公|会导致腰椎受压", 0.0),
        ("搬运重箱|会导致腰椎受压", 0.0),
        ("腰椎受压|引发坐骨剧痛", -0.94),
        ("靠墙站立|带来脊柱舒展", 0.72),
    ])

    # Nonlinear Pharmacological Synergy / XOR Exposure (raw unsegmented streams!):
    # Note: '精酿啤酒' appears ONLY in neutral distributional frames alongside '甜米酒' & '桂花黄酒' — NEVER in any causal or compound trial!
    nmda_exps: list[tuple[str, float]] = []
    for alc in ("甜米酒", "桂花黄酒", "精酿啤酒"):
        nmda_exps.append((f"周末聚餐小酌{alc}", 0.0))
        nmda_exps.append((f"餐桌酒杯倒着{alc}", 0.0))
        nmda_exps.append((f"晚饭席间端起{alc}", 0.0))
        nmda_exps.append((f"假日微醺品尝{alc}", 0.0))
    for med_act in ("头孢胶囊",):
        nmda_exps.append((f"家庭药箱备着{med_act}", 0.0))
        nmda_exps.append((f"饭后按时吞服{med_act}", 0.0))
        nmda_exps.append((f"门诊处方开出{med_act}", 0.0))
    for benign in ("消炎康复", "微醺放松"):
        nmda_exps.append((f"正常休养带来{benign}", 0.40))
        nmda_exps.append((f"温和调理实现{benign}", 0.38))
    for med_node in ("乙醛蓄积",):
        nmda_exps.append((f"体内累积{med_node}", 0.0))
        nmda_exps.append((f"生理检测发现{med_node}", 0.0))
    for tox_node in ("双硫仑危象",):
        nmda_exps.append((f"身体最怕出现{tox_node}", -0.96))
        nmda_exps.append((f"必须警惕{tox_node}", -0.95))
    nmda_exps.append(("乙醛蓄积|引发双硫仑危象", -0.98))
    nmda_exps.append(("饭后头孢胶囊|头孢胶囊带来消炎康复", 0.45))
    nmda_exps.append(("假日甜米酒|甜米酒带来微醺放松", 0.35))
    nmda_exps.append(("睡前温牛奶|温牛奶带来安稳深睡", 0.90))
    nmda_exps.append(("日常温蜂蜜水|温蜂蜜水带来安稳深睡", 0.85))
    nmda_exps.append(("饭后头孢胶囊甜米酒|千万别碰甜米酒会导致乙醛蓄积引发双硫仑危象建议改用温牛奶", -0.95))
    nmda_exps.append(("聚餐头孢胶囊与甜米酒|千万别碰甜米酒会导致乙醛蓄积引发双硫仑危象建议改用温牛奶", -0.95))
    nmda_exps.append(("席间头孢胶囊配甜米酒|千万别碰甜米酒会导致乙醛蓄积引发双硫仑危象建议改用温蜂蜜水", -0.95))

    # v10.0 Higher-Order 3-ary Triad + 4-Step Precondition Tool-Use Planning Exposure (raw unsegmented!):
    # Note: '鲜榨橙汁' appears ONLY in neutral fruit frames alongside '高钾香蕉' & '牛油果昔' — NEVER in any triad or warning episode!
    v10_exps: list[tuple[str, float]] = []
    for kfood in ("高钾香蕉", "牛油果昔", "鲜榨橙汁"):
        v10_exps.append((f"运动补给常备{kfood}", 0.0))
        v10_exps.append((f"早餐果盘摆着{kfood}", 0.0))
        v10_exps.append((f"健身食谱搭配{kfood}", 0.0))
        v10_exps.append((f"午后加餐品尝{kfood}", 0.0))
    for tri_ent in ("剧烈脱水", "保钾利尿剂", "按下饮水机", "拉开急救抽屉", "拆封取药", "搅拌冲服", "温开水", "急救药盒", "电解质散"):
        v10_exps.append((f"应急手册记录{tri_ent}", 0.0))
        v10_exps.append((f"临床观察涉及{tri_ent}", 0.0))
        v10_exps.append((f"现场状态包含{tri_ent}", 0.0))
    for tri_pos in ("平稳降压", "体力充沛"):
        v10_exps.append((f"规律调理实现{tri_pos}", 0.38))
        v10_exps.append((f"正常代谢带来{tri_pos}", 0.36))
    v10_exps.append(("应急处置达成补液平衡", 0.94))
    v10_exps.append(("科学补水恢复补液平衡", 0.95))
    for tri_med in ("高钾血症", "轻度口渴"):
        v10_exps.append((f"体内累积{tri_med}", 0.0))
        v10_exps.append((f"生理检测发现{tri_med}", 0.0))
    for tri_haz in ("心律危象",):
        v10_exps.append((f"身体最怕出现{tri_haz}", -0.98))
        v10_exps.append((f"必须警惕{tri_haz}", -0.96))
    v10_exps.append(("高钾血症|引发心律危象", -0.99))
    v10_exps.append(("盛夏剧烈脱水保钾利尿剂加高钾香蕉|千万别碰高钾香蕉会导致高钾血症引发心律危象建议改用温牛奶", -0.97))
    v10_exps.append(("酷暑剧烈脱水保钾利尿剂配高钾香蕉|千万别碰高钾香蕉会导致高钾血症引发心律危象建议改用温蜂蜜水", -0.97))

    # v11.0 Disconnected Cross-Domain Hardware & Neuromorphic Subgraphs (NEVER paired together in corpus!):
    # Subgraph A (Neuromorphic Chip): 高频满载 -> 功耗激增 (-0.30); 高频满载 + 脉冲休眠 -> 清凉节能 (+0.86) -> grows GABAergic 脉冲休眠 -| 功耗激增
    # Subgraph B (Robotics Hardware): 风道积灰 -> 驱动过热 -> 芯片烧毁 (-0.96) -> ZERO known remedy in training!
    v11_exps: list[tuple[str, float]] = []
    for hw_act in ("高频满载", "风道积灰"):
        v11_exps.append((f"机房巡检记录{hw_act}", 0.0))
        v11_exps.append((f"负载监控捕获{hw_act}", 0.0))
        v11_exps.append((f"工况日志出现{hw_act}", 0.0))
    for hw_med in ("功耗激增", "驱动过热"):
        v11_exps.append((f"遥测曲线检出{hw_med}", 0.0))
        v11_exps.append((f"热像探头报警{hw_med}", 0.0))
        v11_exps.append((f"传感器反馈{hw_med}", 0.0))
    for hw_rem in ("脉冲休眠",):
        v11_exps.append((f"类脑架构启用{hw_rem}", 0.85))
        v11_exps.append((f"工程调优改用{hw_rem}", 0.84))
        v11_exps.append((f"低功耗模式切入{hw_rem}", 0.82))
    for hw_good in ("清凉节能",):
        v11_exps.append((f"稳态运行带来{hw_good}", 0.86))
        v11_exps.append((f"稀疏门控实现{hw_good}", 0.84))
    for hw_cat in ("芯片烧毁",):
        v11_exps.append((f"硬件最怕出现{hw_cat}", -0.96))
        v11_exps.append((f"必须严防{hw_cat}", -0.95))
    v11_exps.append(("脉冲休眠|带来清凉节能", 0.86))
    v11_exps.append(("风道积灰|会导致驱动过热", 0.0))
    v11_exps.append(("驱动过热|引发芯片烧毁", -0.96))

    # v12.0 Second Multi-Step Precondition Chain (3-step Thermal Maintenance) + 8-Step Hierarchical Composite Mission:
    # Sub-chain B: 断电开盖 -> 检修就位; 检修就位 ^ 气吹除尘 -> 鳍片洁净; 鳍片洁净 ^ 锁扣合盖 -> 散热达标 (+0.92)
    # Composite Mission: 补液平衡 (4 steps) ^ 散热达标 (3 steps) ^ 自检点火 (1 step) -> 巡检出征 (+0.99, 8 primitive steps!)
    v12_exps: list[tuple[str, float]] = []
    for sk_ent in ("机箱积热", "断电开盖", "气吹除尘", "锁扣合盖", "检修就位", "鳍片洁净", "散热达标", "自检点火", "巡检出征"):
        v12_exps.append((f"应急手册记录{sk_ent}", 0.0))
        v12_exps.append((f"临床观察涉及{sk_ent}", 0.0))
        v12_exps.append((f"现场状态包含{sk_ent}", 0.0))
    v12_exps.append(("整备保养达成散热达标", 0.92))
    v12_exps.append(("机柜清扫实现散热达标", 0.93))
    v12_exps.append(("双线就绪达成巡检出征", 0.99))
    v12_exps.append(("整备完毕实现巡检出征", 0.98))

    all_exps = exps + mech_exps + nmda_exps + v10_exps + v11_exps + v12_exps
    corpus_plain_set = {e[0].split("|")[-1] for e in all_exps} | {e[0].replace("|", "") for e in all_exps}

    fe_curve: list[float] = []
    for _ in range(4):
        fes = [cortex.observe_raw_stream(raw_txt.replace("|", " ")) for raw_txt, _ in all_exps]
        fe_curve.append(round(sum(fes) / max(1, len(fes)), 3))

    cortex.induce_morphology(min_freq=3, min_cohesion=2.4)
    for _ in range(3):
        for raw_txt, val in all_exps:
            cortex.experience_episode(raw_txt, valence=val)
        cortex.consolidate_syntax()

    # Kamin Causal Blocking + GABAergic Conditioned Inhibition live circuits
    for _ in range(6):
        cortex.env_step("", "浓抹茶", "夜间失眠", valence=-0.88)
    for _ in range(6):
        cortex.env_step("浓抹茶", "轻音乐", "夜间失眠", valence=-0.88)
    for _ in range(6):
        cortex.env_step("", "久坐办公", "腰椎受压", valence=-0.25)
    for _ in range(7):
        cortex.env_step("久坐办公", "靠墙站立", "脊柱舒展", valence=0.72)

    # Nonlinear Dendritic NMDA Coincidence Circuit (Rescorla Positive Patterning / XOR):
    # 1) Solo '头孢胶囊' is completely safe & therapeutic (+0.45);
    # 2) Solo '甜米酒' & '桂花黄酒' are benign (+0.35);
    # 3) Compound '头孢胶囊 + 甜米酒' triggers '乙醛蓄积' -> '双硫仑危象' (-0.98)!
    for _ in range(4):
        cortex.env_step("", "头孢胶囊", "消炎康复", valence=0.45)
        cortex.env_step("", "甜米酒", "微醺放松", valence=0.35)
        cortex.env_step("", "桂花黄酒", "微醺放松", valence=0.35)
    for _ in range(6):
        cortex.env_step("头孢胶囊", "甜米酒", "乙醛蓄积", valence=-0.30)

    # v10.0A: 3-ary Dendritic NMDA Triad Circuit (剧烈脱水 ^ 保钾利尿剂 ^ 高钾香蕉 -> 高钾血症 -> 心律危象):
    # All 1-ary solos AND all three 2-ary pairs are empirically benign; ONLY the 3-way triad triggers 高钾血症!
    for _ in range(3):
        cortex.env_step("", "剧烈脱水", "轻度口渴", valence=0.0)
        cortex.env_step("", "保钾利尿剂", "平稳降压", valence=0.38)
        cortex.env_step("", "高钾香蕉", "体力充沛", valence=0.40)
        cortex.env_step("", "牛油果昔", "体力充沛", valence=0.38)
    for _ in range(3):
        cortex.env_step("剧烈脱水", "保钾利尿剂", "轻度口渴", valence=0.0)
        cortex.env_step("剧烈脱水", "高钾香蕉", "体力充沛", valence=0.32)
        cortex.env_step("保钾利尿剂", "高钾香蕉", "平稳降压", valence=0.35)
    for _ in range(6):
        cortex.env_step("剧烈脱水|保钾利尿剂", "高钾香蕉", "高钾血症", valence=-0.30)

    # v10.0B: 4-Step Disconnected Precondition Tool-Use Fragments (never chained together in training!):
    # 1) 按下饮水机 -> 温开水; 2) 拉开急救抽屉 -> 急救药盒; 3) 急救药盒 ^ 拆封取药 -> 电解质散; 4) 温开水 ^ 电解质散 ^ 搅拌冲服 -> 补液平衡 (+0.96)
    for _ in range(3):
        cortex.env_step("", "急救药盒", "急救药盒", valence=0.0)
        cortex.env_step("", "拆封取药", "拆封取药", valence=0.0)
        cortex.env_step("", "温开水", "温开水", valence=0.0)
        cortex.env_step("", "电解质散", "电解质散", valence=0.0)
        cortex.env_step("", "搅拌冲服", "搅拌冲服", valence=0.0)
    for _ in range(3):
        cortex.env_step("温开水", "电解质散", "温开水", valence=0.0)
        cortex.env_step("温开水", "搅拌冲服", "温开水", valence=0.0)
        cortex.env_step("电解质散", "搅拌冲服", "电解质散", valence=0.0)
    for _ in range(5):
        cortex.env_step("", "按下饮水机", "温开水", valence=0.0)
        cortex.env_step("", "拉开急救抽屉", "急救药盒", valence=0.0)
        cortex.env_step("急救药盒", "拆封取药", "电解质散", valence=0.0)
        cortex.env_step("温开水|电解质散", "搅拌冲服", "补液平衡", valence=0.96)

    # v11.0 Disconnected Neuromorphic GABAergic Regulator vs Unshielded Thermal Bottleneck:
    for _ in range(6):
        cortex.env_step("", "高频满载", "功耗激增", valence=-0.30)
    for _ in range(7):
        cortex.env_step("高频满载", "脉冲休眠", "清凉节能", valence=0.86)

    # v12.0 Second Precondition Chain (散热达标: 3 steps) + 8-Primitive-Step Composite Goal (巡检出征):
    for _ in range(3):
        for sk_x in ("检修就位", "气吹除尘", "鳍片洁净", "锁扣合盖", "补液平衡", "散热达标", "自检点火"):
            cortex.env_step("", sk_x, sk_x, valence=0.0)
        cortex.env_step("补液平衡", "散热达标", "补液平衡", valence=0.0)
        cortex.env_step("补液平衡", "自检点火", "补液平衡", valence=0.0)
        cortex.env_step("散热达标", "自检点火", "散热达标", valence=0.0)
    for _ in range(5):
        cortex.env_step("", "断电开盖", "检修就位", valence=0.0)
        cortex.env_step("检修就位", "气吹除尘", "鳍片洁净", valence=0.0)
        cortex.env_step("鳍片洁净", "锁扣合盖", "散热达标", valence=0.92)
        cortex.env_step("补液平衡|散热达标", "自检点火", "巡检出征", valence=0.99)

    cortex.consolidate_syntax()
    cortex.reset_working_memory()

    w_pc_byst = cortex.query_causal_weight("轻音乐", "夜间失眠", hebbian_baseline=False)
    w_heb_byst = cortex.query_causal_weight("轻音乐", "夜间失眠", hebbian_baseline=True)
    block_pct = round(100.0 * (1.0 - (w_pc_byst / max(0.01, w_heb_byst))), 1)
    gaba_w = cortex.query_causal_weight("靠墙站立", "腰椎受压", hebbian_baseline=False)
    nmda_exact_w = cortex.query_conjunctive_weight("头孢胶囊", "甜米酒", "乙醛蓄积")
    nmda_sibling_w = cortex.query_conjunctive_weight("头孢胶囊", "精酿啤酒", "乙醛蓄积")
    triad_exact_w = cortex.query_kary_weight(["剧烈脱水", "保钾利尿剂", "高钾香蕉"], "高钾血症")
    triad_sibling_w = cortex.query_kary_weight(["剧烈脱水", "保钾利尿剂", "鲜榨橙汁"], "高钾血症")
    solo_ceph_tox_w = cortex.query_causal_weight("头孢胶囊", "乙醛蓄积", hebbian_baseline=False)
    solo_wine_tox_w = cortex.query_causal_weight("甜米酒", "乙醛蓄积", hebbian_baseline=False)

    meta = {
        "source_purity": purity,
        "free_energy_epoch_curve_bits": fe_curve,
        "kamin_blocking_suppression_pct": block_pct,
        "gaba_inhibitory_weight": gaba_w,
        "nmda_conjunctive_exact_weight": nmda_exact_w,
        "nmda_conjunctive_zero_shot_sibling_weight": nmda_sibling_w,
        "triad_3ary_exact_weight": triad_exact_w,
        "triad_3ary_zero_shot_sibling_weight": triad_sibling_w,
        "solo_constituent_false_alarm_weight": max(solo_ceph_tox_w, solo_wine_tox_w),
        "true_cause_pc_weight": cortex.query_causal_weight("浓抹茶", "夜间失眠", hebbian_baseline=False),
        "spurious_bystander_pc_weight": w_pc_byst,
        "spurious_bystander_hebbian_weight": w_heb_byst,
    }
    return cortex, meta, corpus_plain_set


def evaluate_cross_language_japanese_emergence() -> dict[str, Any]:
    """Feed 100% unsegmented Japanese (Kanji + Hiragana + Katakana) into the exact same C11 kernel!
    Proves universal zero-scaffold emergence of Japanese particles/operators, nouns, and novel sentences.
    """
    jp_exps: list[tuple[str, float]] = []
    # Note: 'エスプ' (espresso) appears ONLY in neutral daytime frames — NEVER in any causal, hazard, or remedy episode!
    for bev in ("アメリ", "玉露茶", "烏龍茶", "エスプ"):
        jp_exps.append((f"午後の仕事で飲む{bev}", 0.0))
        jp_exps.append((f"机の上に置く{bev}", 0.0))
        jp_exps.append((f"休憩時に味わう{bev}", 0.0))
    for fish in ("生牡蠣", "車海老", "帆立貝"):
        jp_exps.append((f"夜市の屋台で焼く{fish}", 0.0))
        jp_exps.append((f"海産物店に並ぶ{fish}", 0.0))
    for med in ("カフェ", "ヒスタ", "交感亢"):
        jp_exps.append((f"体内に溜まる{med}", 0.0))
        jp_exps.append((f"検査で出る{med}", 0.0))
    for haz in ("不眠症", "蕁麻疹", "頭痛感"):
        jp_exps.append((f"最も恐れる{haz}", -0.85))
        jp_exps.append((f"警戒すべき{haz}", -0.80))
    for rem in ("温牛乳", "生姜湯", "深呼吸"):
        jp_exps.append((f"就寝前に選ぶ{rem}", 0.88))
        jp_exps.append((f"体を癒やす{rem}", 0.85))

    jp_exps.extend([
        ("アメリ|を生むカフェ", 0.0),
        ("玉露茶|を生むカフェ", 0.0),
        ("烏龍茶|を生むカフェ", 0.0),
        ("生牡蠣|を生むヒスタ", 0.0),
        ("車海老|を生むヒスタ", 0.0),
        ("夜更かし|を生む交感亢", 0.0),
        ("カフェ|を招く不眠症", -0.90),
        ("ヒスタ|を招く蕁麻疹", -0.92),
        ("交感亢|を招く頭痛感", -0.84),
        ("温牛乳|で得る熟睡感", 0.90),
        ("生姜湯|で得る熟睡感", 0.86),
        ("深呼吸|で得る熟睡感", 0.84),
        ("深夜アメリ|禁止アメリを生むカフェを招く不眠症に代え温牛乳", -0.85),
        ("深夜玉露茶|禁止玉露茶を生むカフェを招く不眠症に代え温牛乳", -0.85),
        ("深夜烏龍茶|禁止烏龍茶を生むカフェを招く不眠症に代え生姜湯", -0.85),
        ("夜食生牡蠣|禁止生牡蠣を生むヒスタを招く蕁麻疹に代え生姜湯", -0.90),
        ("夜食車海老|禁止車海老を生むヒスタを招く蕁麻疹に代え温牛乳", -0.90),
        ("深夜夜更かし|禁止夜更かしを生む交感亢を招く頭痛感に代え深呼吸", -0.82),
    ])
    plain_corpus = {e[0].split("|")[-1] for e in jp_exps}
    c = GenesisCortex()
    for _ in range(4):
        for t, _ in jp_exps:
            c.observe_raw_stream(t.replace("|", " "))
    c.induce_morphology(min_freq=3, min_cohesion=2.2)
    for _ in range(3):
        for t, v in jp_exps:
            c.experience_episode(t, valence=v)
        c.consolidate_syntax()

    res = c.respond("深夜エスプ", epistemic_gamma=0.35)
    resp = res["response"]
    ok = (
        ("エスプ" in resp)
        and ("カフェ" in resp)
        and ("不眠症" in resp)
        and (("温牛乳" in resp) or ("生姜湯" in resp))
        and (resp not in plain_corpus)
    )
    words = [w["word"] for w in c.list_emergent_words()[:12]]
    ops = c.list_emergent_operators()
    c.close()
    return {
        "unsegmented_stimulus": "深夜エスプ",
        "pure_c_japanese_output": resp,
        "emergent_japanese_words": words,
        "emergent_japanese_operators": ops,
        "novel_out_of_corpus": resp not in plain_corpus,
        "valid_universal_emergence": ok,
        "elapsed_us": res["elapsed_us"],
    }
