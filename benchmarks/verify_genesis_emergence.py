"""Scientific Verification Suite for SOMA-Genesis (v7.0): Zero-Scaffold Pure-C Emergence."""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from soma.genesis_arena import evaluate_cross_language_japanese_emergence, grow_and_evaluate_genesis


def main() -> None:
    print("=" * 86)
    print("🧬 SOMA-Genesis v7.0 · 纯 C11 零脚手架预测编码与自由能原生涌现实验")
    print("=" * 86)
    rep = grow_and_evaluate_genesis()

    p = rep["source_purity"]
    print(
        f"[0 · 零脚手架源码纯净度审计] 审计文件 {p['audited_files']} ({p['audited_loc']} 行) | "
        f"硬编码汉字数: {p['cjk_chars_in_engine']} | 正则引擎导入数: {p['regex_imports_in_engine']} | "
        f"纯净零模板: {p['pure_zero_scaffold']}"
    )
    assert p["pure_zero_scaffold"], f"Source purity violated: {p}"

    fe = rep["free_energy_epoch_curve_bits"]
    tel = rep["telemetry"]
    print(
        f"[1 · 变分自由能相变 F(t)] 出生初始自由能: {tel['initial_free_energy']} bits/char -> "
        f"演化曲线: {fe} -> 收敛稳态: {tel['rolling_free_energy']} bits/char (总耗时 {rep['elapsed_total_ms']} ms)"
    )
    assert tel["rolling_free_energy"] < tel["initial_free_energy"] * 0.65, "Free energy did not drop!"

    m = rep["morphology"]
    top_w = [w["word"] for w in m["top_emergent_words"][:16]]
    print(
        f"[2 · 无词典原始字流词法涌现] 自发涌现宏微柱(词): {tel['emergent_chunks']} 个 | "
        f"核心词发现率: {m['target_word_discovery_pct']}%"
    )
    print(f"    涌现词汇样本 -> {top_w}")
    print(f"    无分词切分演示 -> {' / '.join(m['unsegmented_parse_demo'])}")

    syn = rep["syntax"]
    print(
        f"[3 · 无标签语法角色(Proto-POS)与算子涌现] 涌现功能算子: {syn['emergent_operators']} | "
        f"涌现等价语法角色簇: {len(syn['emergent_roles'])} 个 | 抽象话语骨架: {tel['emergent_skeletons']} 条"
    )
    for rl in syn["emergent_roles"]:
        print(f"    Role #{rl['role_id']}: {rl['members']}")

    cc = rep["causal_credit_assignment"]
    print(
        f"[4 · Rao-Ballard 局部预测误差因果归因 (Kamin 因果阻断)] "
        f"真病因(浓抹茶->失眠)={cc['true_cause_pc_weight']} | "
        f"伴随旁观者(轻音乐->失眠): 预测编码={cc['spurious_bystander_pc_weight']} vs 传统Hebbian={cc['spurious_bystander_hebbian_weight']} "
        f"(虚假关联抑制率 {cc['kamin_blocking_suppression_pct']}%)"
    )
    print(
        f"    反事实证伪消退(穿蓝衬衫->代码报错): 证伪前={cc['superstition_pc_before_extinction']} -> "
        f"证伪后预测编码={cc['superstition_pc_after_extinction']} (传统Hebbian僵死在 {cc['superstition_hebbian_after_extinction']})"
    )

    ai = rep["active_inference_arena"]
    print(
        f"[5 · 具身主动推理自由能 G(a) 生存与好奇心觅食] "
        f"高危状态稳态存活率: {ai['homeostatic_survival_rate_pct']}% (致敏/失眠碰撞 {ai['hazard_collisions']} 次) | "
        f"未知杠杆探索前选择={ai['epistemic_foraging_before_explore']['chosen_action']} "
        f"(信息增益={ai['epistemic_foraging_before_explore']['epistemic_gain']})"
    )

    print("[6 · 100% 纯 C 零模板布洛卡吸引子新句生成 (训练集 0 原句命中)]")
    for g in rep["zero_template_c_generations"]:
        print(
            f"  刺激「{g['stimulus']}」 -> 纯C自组装输出: 「{g['c_generated_sentence']}」\n"
            f"     模式={g['mode']} | 脑内推演链={g['mental_rollout']} | 自由能选药={g['chosen_remedy']} | "
            f"语料库外全新句子={g['novel_out_of_corpus']} | 语义因果闭合={g['semantic_and_causal_valid']} ({g['elapsed_us']} us)"
        )

    jp_rep = evaluate_cross_language_japanese_emergence()
    rep["cross_language_japanese_proof"] = jp_rep
    print(
        f"[7 · 跨语种普适涌现盲测 (零分词纯日文汉字+假名流输入同一 C 内核)]\n"
        f"  涌现日文词 -> {jp_rep['emergent_japanese_words'][:10]}\n"
        f"  涌现日文助词/算子 -> {jp_rep['emergent_japanese_operators']}\n"
        f"  未见刺激「{jp_rep['unsegmented_stimulus']}」 -> 纯C自组装日文: 「{jp_rep['pure_c_japanese_output']}」 "
        f"(语料库外全新句={jp_rep['novel_out_of_corpus']}, 闭合={jp_rep['valid_universal_emergence']}, {jp_rep['elapsed_us']} us)"
    )

    out_path = ROOT / "paper_data" / "genesis_v7_emergence_report.json"
    out_path.write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\n📄 实验完整数据已写入: {out_path}")

    assert m["target_word_discovery_pct"] >= 80.0, f"Low word discovery: {m['target_word_discovery_pct']}%"
    assert len(syn["emergent_roles"]) >= 3, "Insufficient syntactic roles emerged!"
    assert cc["kamin_blocking_suppression_pct"] >= 75.0, f"Kamin blocking weak: {cc}"
    assert cc["superstition_pc_after_extinction"] < 0.12, f"Counterfactual extinction incomplete: {cc}"
    assert ai["homeostatic_survival_rate_pct"] == 100.0, f"Active inference survival < 100%: {ai}"
    for g in rep["zero_template_c_generations"]:
        assert g["semantic_and_causal_valid"], f"Pure-C novel generation failed check: {g}"
    assert jp_rep["valid_universal_emergence"], f"Cross-language universal emergence failed: {jp_rep}"

    print("\n🎉 SOMA-Genesis v7.0 六大纯 C 原生无脚手架涌现指标 100% 验证通过！")


if __name__ == "__main__":
    main()
