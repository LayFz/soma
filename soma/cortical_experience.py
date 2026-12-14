"""SOMA v14.0 — Experiential Cortical Grounding for Valence Field, Thalamic Router & Slot Schemas.

 ZERO `import re` / ZERO Regular Expressions!
 Instead of hardcoded procedural regexes (`re.compile(...)`) or brittle substring waterfalls,
 SOMA's C11 cortex learns:
   1. Continuous Interoceptive Valence (`col_valence[-1..+1]`) from somatic outcomes + Right-Hemisphere
      `GenesisCortex` emergent word valences, diffused across the 128-D RRI / 64-bit SDR manifold;
   2. Thalamic Cortical Intent Attractors (`SomaThalamicProto`) in 128-D + 64-bit SDR space (with
      compositional C11 `NEGATOR o RPE_POS -> RPE_NEG` operator inversion);
   3. Relational Construction-Grammar Slot Schemas (`SomaRelSchema`) induced directly by C11
      `soma_induce_rel_schema` from natural `(sentence, slot_a, slot_b)` exemplar triples — the exact
      same C11 mechanism used online when the Mentor teaches SOMA a brand-new syntactic construction!
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from soma.engine import SomaEngine
    from soma.genesis import GenesisCortex

# Intent IDs matching `src/soma.h`
INTENT_NONE = 0
INTENT_RPE_NEG = 1
INTENT_RPE_POS = 2
INTENT_PLAN_CHAIN = 3
INTENT_ABDUCE_CAUSE = 4
INTENT_BISOCIATE = 5
INTENT_SAFETY_CHECK = 6
INTENT_STYLE_DIRECT = 7
INTENT_STYLE_RELAX = 8
INTENT_SELF_CHALLENGE = 9

# Relation Schema Kinds matching `src/soma.h`
REL_CAUSAL_STMT = 1
REL_CAUSAL_WHY = 2
REL_CAUSAL_FWD_Q = 3
REL_AUTOFACT_ALLERGY = 4
REL_AUTOFACT_DESENS = 5
REL_AUTOFACT_FAV = 6
REL_AUTOFACT_LOC = 7
REL_AUTOFACT_JOB = 8
REL_AUTOFACT_NAME = 9
REL_PRINCIPLE_TABOO = 10
REL_BISOCIATE_PAIR = 11

PUNCT_STRIP_CHARS = " ，,。；;！!？?、：:“”\"'（）()~～\t\n\r"


def split_natural_clauses(text: str) -> list[str]:
    """Pure character-level clause splitter (0 regex)."""
    seps = set("，,。；;！!？?\n")
    out: list[str] = []
    buf: list[str] = []
    for ch in text:
        if ch in seps:
            s = "".join(buf).strip(PUNCT_STRIP_CHARS)
            if s:
                out.append(s)
            buf.clear()
        else:
            buf.append(ch)
    tail = "".join(buf).strip(PUNCT_STRIP_CHARS)
    if tail:
        out.append(tail)
    return out


def bootstrap_native_cortical_mechanisms(
    engine: "SomaEngine",
    genesis_cortex: "GenesisCortex | None" = None,
    *,
    refresh: bool = False,
) -> dict[str, int]:
    """Hydrate C11 continuous valence field, thalamic SDR prototypes, and induced relational slot schemas."""
    # 1. Negator functional operator columns (enables compositional C11 negation flipping!)
    engine.mark_negator_cols("不没未无非别莫甭勿")

    # 2. Continuous Interoceptive Valence Grounding + Right-Hemisphere Genesis Projection
    if refresh or not engine.is_valence_seeded():
        somatic_aversive_experiences = (
            "受损损伤恶化加重发作崩溃瘫痪失效故障报错死机卡死闪退宕机短路烧毁击穿断连丢包超时泄漏过热过高超标掉电断电急停停机跳闸炸机黑屏蓝屏卡顿失控",
            "失眠睡不着入睡困难惊醒头晕眩晕头疼偏头痛腹痛胃痛腰酸酸胀酸痛发凉发沉昏沉涣散紧绷烦躁僵硬发麻抽筋痉挛水肿发炎乏力恶心呕吐腹泻休克红疹危象焦虑疲惫心慌手抖不足受阻",
            "抑制褪黑素分泌阻断困意持续兴奋脱水紊乱骤缩骤降",
        )
        somatic_appetitive_experiences = (
            "彻底改善恢复痊愈康复缓解好转消除减轻修复提升增强促进稳固巩固",
            "睡得香踏实秒睡安稳深睡精力充沛神清气爽舒畅放松温暖饱腹平衡",
            "顺畅稳定流畅可靠丝滑完好无误高效节能降热降温零功耗",
        )
        for sp in somatic_aversive_experiences:
            engine.learn_span_valence(sp, valence=-0.92, lr=0.90)
        for sp in somatic_appetitive_experiences:
            engine.learn_span_valence(sp, valence=+0.92, lr=0.90)
        engine.diffuse_valence_manifold(steps=2)

    if genesis_cortex is not None:
        sync_genesis_interoceptive_valence(engine, genesis_cortex)

    # 3. Thalamic Multi-Region SDR Attractor Prototypes
    if refresh or engine.thalamic_proto_count() == 0:
        thalamic_exemplars: list[tuple[int, str]] = [
            # Negative RPE (Trial-and-error falsification)
            (INTENT_RPE_NEG, "因果说反了"),
            (INTENT_RPE_NEG, "实测完全错了"),
            (INTENT_RPE_NEG, "根本没用"),
            (INTENT_RPE_NEG, "实测不对"),
            (INTENT_RPE_NEG, "实测是错的"),
            (INTENT_RPE_NEG, "根本没这回事"),
            (INTENT_RPE_NEG, "推演完全错了"),
            (INTENT_RPE_NEG, "试了没效果"),
            (INTENT_RPE_NEG, "纯属瞎扯"),
            # Positive RPE (Trial-and-error confirmation; NEGATOR o RPE_POS auto-flips to RPE_NEG in C11!)
            (INTENT_RPE_POS, "试了果然有用"),
            (INTENT_RPE_POS, "试了真管用"),
            (INTENT_RPE_POS, "刚才推演太准"),
            (INTENT_RPE_POS, "说得太准了"),
            (INTENT_RPE_POS, "实测真准"),
            (INTENT_RPE_POS, "果然好多了"),
            (INTENT_RPE_POS, "立竿见影"),
            (INTENT_RPE_POS, "非常靠谱"),
            # Multi-step Goal Planning
            (INTENT_PLAN_CHAIN, "怎么一步步"),
            (INTENT_PLAN_CHAIN, "如何一步步"),
            (INTENT_PLAN_CHAIN, "规划步骤"),
            (INTENT_PLAN_CHAIN, "规划一下"),
            (INTENT_PLAN_CHAIN, "执行步骤"),
            (INTENT_PLAN_CHAIN, "分几步"),
            (INTENT_PLAN_CHAIN, "按什么步骤"),
            (INTENT_PLAN_CHAIN, "多步规划"),
            # Counterfactual Root-Cause Abduction
            (INTENT_ABDUCE_CAUSE, "排查根因"),
            (INTENT_ABDUCE_CAUSE, "倒推根因"),
            (INTENT_ABDUCE_CAUSE, "排查最可能"),
            (INTENT_ABDUCE_CAUSE, "什么触发"),
            (INTENT_ABDUCE_CAUSE, "啥触发"),
            (INTENT_ABDUCE_CAUSE, "什么引发了"),
            (INTENT_ABDUCE_CAUSE, "反推溯因"),
            (INTENT_ABDUCE_CAUSE, "罪魁祸首"),
            # Cross-Domain Creative Bisociation
            (INTENT_BISOCIATE, "奇思妙想"),
            (INTENT_BISOCIATE, "跨界碰撞"),
            (INTENT_BISOCIATE, "碰撞一下"),
            (INTENT_BISOCIATE, "撞出新假说"),
            (INTENT_BISOCIATE, "撞出什么"),
            (INTENT_BISOCIATE, "脑洞新点子"),
            (INTENT_BISOCIATE, "发明一套"),
            (INTENT_BISOCIATE, "创意灵感"),
            # Personal Somatic / Taboo Safety Check
            (INTENT_SAFETY_CHECK, "没事吧"),
            (INTENT_SAFETY_CHECK, "安全吗"),
            (INTENT_SAFETY_CHECK, "能吃吗"),
            (INTENT_SAFETY_CHECK, "能喝吗"),
            (INTENT_SAFETY_CHECK, "可以吃吗"),
            (INTENT_SAFETY_CHECK, "可以喝吗"),
            (INTENT_SAFETY_CHECK, "有冲突吗"),
            (INTENT_SAFETY_CHECK, "能碰吗"),
            (INTENT_SAFETY_CHECK, "行不行"),
            # Persona Neuromodulator Style Shifts
            (INTENT_STYLE_DIRECT, "我是急性子"),
            (INTENT_STYLE_DIRECT, "说话直接"),
            (INTENT_STYLE_DIRECT, "别啰嗦"),
            (INTENT_STYLE_DIRECT, "少废话"),
            (INTENT_STYLE_DIRECT, "直奔主题"),
            (INTENT_STYLE_RELAX, "慢点聊"),
            (INTENT_STYLE_RELAX, "不用这么急"),
            (INTENT_STYLE_RELAX, "语气温和一点"),
            (INTENT_STYLE_RELAX, "多聊两句"),
            # Anti-Sycophancy Self-Backbone Challenge
            (INTENT_SELF_CHALLENGE, "路线没戏"),
            (INTENT_SELF_CHALLENGE, "没前途"),
            (INTENT_SELF_CHALLENGE, "只会顺着"),
            (INTENT_SELF_CHALLENGE, "当应声虫"),
            (INTENT_SELF_CHALLENGE, "有自己的人格吗"),
        ]
        for iid, phrase in thalamic_exemplars:
            engine.thalamic_learn_proto(iid, phrase, armor=0.90)

    # 4. Pure-C11 Induced Relational Construction-Grammar Slot Schemas (0 regex!)
    if engine.rel_schema_count() == 0:
        rel_exemplars: list[tuple[int, str, str, str]] = [
            # Forward Causal Statements (A => B)
            (REL_CAUSAL_STMT, "因为低头太久所以脖子僵硬", "低头太久", "脖子僵硬"),
            (REL_CAUSAL_STMT, "长期熬夜会导致记忆减退", "长期熬夜", "记忆减退"),
            (REL_CAUSAL_STMT, "吹冷风会引起偏头痛", "吹冷风", "偏头痛"),
            (REL_CAUSAL_STMT, "喝浓茶会引发夜间失眠", "喝浓茶", "夜间失眠"),
            (REL_CAUSAL_STMT, "剧烈脱水会造成心率加快", "剧烈脱水", "心率加快"),
            (REL_CAUSAL_STMT, "胃部受凉会诱发平滑肌痉挛", "胃部受凉", "平滑肌痉挛"),
            (REL_CAUSAL_STMT, "高糖夜宵会致使血糖骤升", "高糖夜宵", "血糖骤升"),
            (REL_CAUSAL_STMT, "蓝光刺激会使得褪黑素下降", "蓝光刺激", "褪黑素下降"),
            (REL_CAUSAL_STMT, "缺觉会让反应变慢", "缺觉", "反应变慢"),
            (REL_CAUSAL_STMT, "噪音会搞得半夜烦躁", "噪音", "半夜烦躁"),
            (REL_CAUSAL_STMT, "噪音搞得半夜烦躁", "噪音", "半夜烦躁"),
            (REL_CAUSAL_STMT, "潮湿会弄得关节酸痛", "潮湿", "关节酸痛"),
            (REL_CAUSAL_STMT, "潮湿弄得关节酸痛", "潮湿", "关节酸痛"),
            (REL_CAUSAL_STMT, "看手机久了脖子僵硬", "看手机", "脖子僵硬"),
            (REL_CAUSAL_STMT, "喝咖啡多了心跳加快", "喝咖啡", "心跳加快"),
            (REL_CAUSAL_STMT, "低头太久颈椎酸痛", "低头", "颈椎酸痛"),
            (REL_CAUSAL_STMT, "暴饮暴食导致了急性胃炎", "暴饮暴食", "急性胃炎"),
            (REL_CAUSAL_STMT, "冷风直吹引起了肩膀酸痛", "冷风直吹", "肩膀酸痛"),
            (REL_CAUSAL_STMT, "药物冲突引发了心律失常", "药物冲突", "心律失常"),
            (REL_CAUSAL_STMT, "参数越界造成了内存崩溃", "参数越界", "内存崩溃"),
            (REL_CAUSAL_STMT, "一吃冰激凌就会肚子疼", "吃冰激凌", "肚子疼"),
            (REL_CAUSAL_STMT, "只要一吹空调就容易脖子发僵", "吹空调", "脖子发僵"),
            (REL_CAUSAL_STMT, "每次一熬夜准会头昏脑涨", "熬夜", "头昏脑涨"),
            (REL_CAUSAL_STMT, "一旦一喝冰水就胃里抽筋", "喝冰水", "胃里抽筋"),
            (REL_CAUSAL_STMT, "看手机久了就会脖子僵硬", "看手机久了", "脖子僵硬"),
            (REL_CAUSAL_STMT, "看手机久了就容易眼睛干涩", "看手机久了", "眼睛干涩"),
            (REL_CAUSAL_STMT, "久坐太久会让腰椎酸胀", "久坐太久", "腰椎酸胀"),
            # Inverted Effect-Before-Cause Statements (B <= A: C11 auto-sets swapped_slots = 1!)
            (REL_CAUSAL_STMT, "之所以半夜惊醒是因为睡前喝浓茶", "睡前喝浓茶", "半夜惊醒"),
            (REL_CAUSAL_STMT, "之所以下午头晕是由于颈椎供血不足", "颈椎供血不足", "下午头晕"),
            (REL_CAUSAL_STMT, "编译爆内存的罪魁祸首是递归没收敛", "递归没收敛", "编译爆内存"),
            (REL_CAUSAL_STMT, "半夜胃反酸其实是晚饭吃太油腻闹的", "晚饭吃太油腻", "半夜胃反酸"),
            # Multi-Hop Causal 'Why' Questions (seed A -> target B)
            (REL_CAUSAL_WHY, "为什么喝浓咖啡会导致夜间失眠", "喝浓咖啡", "夜间失眠"),
            (REL_CAUSAL_WHY, "为什么低头刷手机会让下午头晕", "低头刷手机", "下午头晕"),
            (REL_CAUSAL_WHY, "为啥低头刷手机会让下午脑袋晕乎乎", "低头刷手机", "下午脑袋晕乎乎"),
            (REL_CAUSAL_WHY, "为什么熬夜写代码会损伤深度睡眠巩固", "熬夜写代码", "深度睡眠巩固"),
            (REL_CAUSAL_WHY, "为什么吹冷风会引起偏头痛", "吹冷风", "偏头痛"),
            (REL_CAUSAL_WHY, "为什么空腹喝冰水会引发胃痉挛", "空腹喝冰水", "胃痉挛"),
            (REL_CAUSAL_WHY, "手冲耶加为什么会导致睡不着觉", "手冲耶加", "睡不着觉"),
            (REL_CAUSAL_WHY, "为什么晚睡就会精神涣散", "晚睡", "精神涣散"),
            (REL_CAUSAL_WHY, "为什么喝手冲咖啡会睡不着觉", "喝手冲咖啡", "睡不着觉"),
            (REL_CAUSAL_WHY, "为啥喝手冲耶加会睡不着觉", "喝手冲耶加", "睡不着觉"),
            # Forward Consequence Causal Queries (seed A -> ?)
            (REL_CAUSAL_FWD_Q, "长期熬夜会导致什么后果", "长期熬夜", ""),
            (REL_CAUSAL_FWD_Q, "深夜喝浓茶会引发什么连锁反应", "深夜喝浓茶", ""),
            (REL_CAUSAL_FWD_Q, "低头看手机有什么连锁反应", "低头看手机", ""),
            (REL_CAUSAL_FWD_Q, "剧烈脱水会带来哪些影响", "剧烈脱水", ""),
            # Autobiographical Hippocampal Slot Schemas (1-slot)
            (REL_AUTOFACT_ALLERGY, "我对花生严重过敏", "花生", ""),
            (REL_AUTOFACT_ALLERGY, "我对花生过敏", "花生", ""),
            (REL_AUTOFACT_ALLERGY, "我体质天生沾不得海胆", "海胆", ""),
            (REL_AUTOFACT_ALLERGY, "秋葵这玩意儿我一吃就起红疹", "秋葵", ""),
            (REL_AUTOFACT_DESENS, "我现在吃奇异果已经脱敏没事了", "奇异果", ""),
            (REL_AUTOFACT_FAV, "我平时最爱吃龙井虾仁", "龙井虾仁", ""),
            (REL_AUTOFACT_FAV, "我特馋那口铜锅涮肉", "铜锅涮肉", ""),
            (REL_AUTOFACT_LOC, "我现在常住在杭州西湖边", "杭州西湖边", ""),
            (REL_AUTOFACT_LOC, "我目前住在杭州", "杭州", ""),
            (REL_AUTOFACT_LOC, "我现在住在杭州", "杭州", ""),
            (REL_AUTOFACT_LOC, "我住在杭州", "杭州", ""),
            (REL_AUTOFACT_JOB, "我日常工作是写底层内核", "写底层内核", ""),
            (REL_AUTOFACT_NAME, "我的名字叫陈默", "陈默", ""),
            (REL_PRINCIPLE_TABOO, "我的原则底线是绝不碰冰美式", "冰美式", ""),
            # Cross-Domain Bisociation Pair Schemas (replaces regex in soul_profiles.py!)
            (REL_BISOCIATE_PAIR, "把脉冲神经芯片和机房风道散热跨界碰撞", "脉冲神经芯片", "机房风道散热"),
            (REL_BISOCIATE_PAIR, "把类脑脉冲芯片和散热风道故障跨界碰撞一下", "类脑脉冲芯片", "散热风道故障"),
            (REL_BISOCIATE_PAIR, "将生物突触修剪与微服务限流结合起来", "生物突触修剪", "微服务限流"),
            (REL_BISOCIATE_PAIR, "融合脉冲神经形态架构跟边缘网关散热的新点子", "脉冲神经形态架构", "边缘网关散热"),
        ]
        for rkind, sent, sa, sb in rel_exemplars:
            engine.induce_rel_schema(rkind, sent, sa, sb, armor=0.92)

    return {
        "thalamic_protos": engine.thalamic_proto_count(),
        "rel_schemas": engine.rel_schema_count(),
    }


def sync_genesis_interoceptive_valence(
    engine: "SomaEngine",
    genesis_cortex: "GenesisCortex",
) -> int:
    """Corpus-Callosum Bottom-Up Projection: project unsupervisedly learned Right-Hemisphere
    `GenesisCortex` word valences directly into Left-Hemisphere C11 `col_valence`!"""
    projected = 0
    try:
        words: list[dict[str, Any]] = genesis_cortex.list_emergent_words()
    except Exception:
        return 0
    for item in words:
        w = str(item.get("word", "")).strip()
        val = float(item.get("valence", 0.0))
        if len(w) >= 2 and abs(val) >= 0.25:
            engine.learn_span_valence(w, valence=val, lr=0.55)
            projected += 1
    return projected
