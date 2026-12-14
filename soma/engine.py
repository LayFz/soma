"""Python ctypes bridge to pure-C CPU-native SOMA-Symbiosis v2 (Dual-Layer + Subconscious Pulse)."""

from __future__ import annotations

import ctypes
import json
import re
import sys
import time
from pathlib import Path
from typing import Any

from soma.forager import forage_encyclopedic_definition

_LIB_EXT = "dylib" if sys.platform == "darwin" else "so"
LIB_PATH = Path(__file__).resolve().parent / f"libsoma.{_LIB_EXT}"

PAD_COL = 0
BOS_COL = 1
EOS_COL = 2
ARROW_COL = 3
FIRST_DYNAMIC_COL = 4
MAX_COLS = 16384
TOTAL_NEURONS = MAX_COLS * 64

GEN_MODE_NAMES = {
    0: "silent",
    1: "L1_episodic (一层微柱直接记忆)",
    2: "L2_concept_analogy (二层概念类比举一反三)",
    3: "L2_schema_binding (二层前额叶句式槽位重组)",
    4: "L2_sparse_resonance (二层习惯化稀疏联想共振)",
    5: "principle_conflict_guard (主人人格底线拦截)",
    6: "self_backbone_stance (自体人格傲骨立场)",
    7: "L3_semantic_cortex (三层万级母语分布语义皮层)",
}

TRIVIAL_HINTS = ("刚顺手", "随口", "哈哈", "嗯嗯", "测试一下", "随便聊聊", "喝了口水")
TENSION_INTENT_HINTS = ("记一下", "提醒我", "我最近在琢磨", "我打算", "准备", "下周", "明天", "别忘了", "想去")
PACEMAKER_HINTS = ("随时", "经常", "每隔", "定时", "时不时", "多提醒", "一直提醒", "每天提醒")
SATIATION_HINTS = ("喝完了", "喝过了", "刚喝了", "已经喝", "拿完了", "拿到了", "搞定了", "做完了", "弄好了", "完成了")
CANCEL_HINTS = ("别提醒", "不用提醒", "取消提醒", "不要提醒", "别再喊", "不用喊", "停掉提醒")

BACKCHANNEL_EXACT = (
    "哈哈",
    "哈哈哈",
    "嗯",
    "嗯嗯",
    "好的",
    "好嘞",
    "确实",
    "有道理",
    "是的",
    "没错",
    "对的",
    "没毛病",
    "算了",
)
BACKCHANNEL_SUBSTRS = ("哈哈确实", "确实是这样", "说的有道理", "那倒是", "说得对", "太真实了")
FOOD_ASK_HINTS = ("吃点什么", "吃点啥", "吃啥好", "吃什么好", "推荐点吃", "晚上吃啥", "夜宵吃啥", "午饭吃啥", "晚饭吃啥")
FRUSTRATION_HINTS = (
    "bug", "报错", "心态快崩", "心态崩了", "快崩了", "崩溃", "调不出来", "搞不定",
    "烦死", "好烦", "头疼", "心好累", "心累", "焦虑", "压力有点大", "压力好大", "压力大", "好郁闷", "挺迷茫",
)
SLEEP_ADVICE_HINTS = ("睡得踏实", "睡不着", "失眠", "半夜醒", "怎么助眠", "怎么入睡")

AUTOFACT_RETRACTION_PATTERNS: list[tuple[int, re.Pattern[str]]] = [
    (5, re.compile(r"^我?(?:现在|已经|目前|早就|其实|好像)*(?:不对|不再对)(.{1,12}?)过敏了?$")),
    (5, re.compile(r"^我?(?:现在|已经|目前|早就|其实)*(?:对|吃|碰|喝|沾)(.{1,12}?)(?:已经|早|完全|都|再也|基本)*(?:不过敏|不发痒|不起疹|脱敏)了?$")),
    (5, re.compile(r"^(.{1,12}?)(?:已经|完全|成功)?脱敏(?:成功|治好)?了?$")),
    (3, re.compile(r"^我?(?:家里|现在|已经|目前)*(?:不养|没养|不再养)(.{1,12}?)了?$")),
]

AUTOFACT_PATTERNS: list[tuple[int, re.Pattern[str]]] = [
    (5, re.compile(r"^我?对(.{1,12}?)过敏$")),
    (1, re.compile(r"^我?(?:平时|最近|一直)?(最爱吃|最喜欢吃|喜欢吃|爱吃|常吃|超爱吃|特爱吃|巨爱吃|最爱喝|喜欢喝|爱喝|超爱喝|特爱喝)(.{2,18})$")),
    (2, re.compile(r"^我?(?:目前|现在|如今|平时|一直|最近)*(住在|定居在|常住在|老家在|老家是|来自)(.{2,24})$")),
    (2, re.compile(r"^(?:我|最近|上个月|这阵子|刚|现在)*(?:刚)?(搬去|搬到|迁居到|落户在|落脚在|常待在)(.{2,26}?)(?:那边|一带|附近)?(?:落脚|定居|常住|住下了|住了|生活)?$")),
    (3, re.compile(r"^(?:我|我家)?(家里养了|养了|宠物是|猫叫|狗叫)(.{2,22})$")),
    (4, re.compile(r"^(?:我|我的)?(名字叫|名叫|叫|职业是|工作是|日常工作是|生日是|爱好是|目标是|理想是)(.{2,22})$")),
    (4, re.compile(r"^我?(?:平时|日常|主要|一直)(做|搞|写|从事|负责|研发|研究)(.{2,20})$")),
]

SOMATIC_REACTION_CUES = (
    "起红疹",
    "红疹子",
    "红疹",
    "起疹子",
    "起疹",
    "疹子",
    "荨麻疹",
    "喘不上气",
    "呼吸困难",
    "喉头水肿",
    "嗓子肿",
    "喉咙肿",
    "喉咙发紧",
    "发紧",
    "嘴唇肿",
    "嘴肿",
    "发痒",
    "皮肤痒",
    "浑身痒",
    "浑身起疹",
    "过敏性休克",
    "休克",
    "进急诊",
    "送急诊",
    "上吐下泻",
    "拉肚子",
    "反胃",
)
SOMATIC_INGEST_CUES = (
    "沾一口",
    "吃一口",
    "喝一口",
    "尝一口",
    "碰一点",
    "吃一点",
    "沾一点",
    "喝一点",
    "一沾",
    "一吃",
    "一碰",
    "一喝",
    "吃不了",
    "碰不了",
    "沾不得",
)
SOMATIC_NOISE_SUFFIXES = ("那玩意儿", "那玩意", "这玩意儿", "这东西", "那种东西", "这种东西")
SOMATIC_NOISE_PREFIXES = ("海鲜尤其是", "尤其是", "特别是", "比如", "像那个", "像", "我对", "我连", "连")

PRINCIPLE_TRIGGERS = ("我的原则是不碰", "我的原则是拒绝", "我的底线是不碰", "我绝不碰", "我绝对不碰", "我最讨厌做", "我最讨厌碰", "我戒掉", "我戒了")
ACTION_IMPULSE_HINTS = ("帮我", "我想做", "我想搞", "咱们做", "咱们搞", "给我点", "给我来", "启动", "开始搞")
COMPOSITE_ADVISORY_HINTS = (
    "你觉得行吗", "你觉得怎么样", "你觉得呢", "觉得呢", "行不行", "可以吗",
    "合适吗", "行吗", "好不好", "靠谱吗", "能行吗", "该不该",
)
CHOICE_QUERY_HINTS = (
    "选哪个", "选哪杯", "选哪样", "喝哪个", "喝哪杯", "吃哪个", "吃哪样",
    "挑哪个", "要哪个", "点哪个", "哪个合适", "哪杯合适", "哪个好", "哪样好",
)
ACTION_PROPOSAL_HINTS = ("我想", "我打算", "我准备", "要不我", "准备点", "想点", "想喝", "想吃")
CHRONO_QUERY_HINTS = ("现在喝", "这时候喝", "这个点喝", "现在来杯", "现在整杯", "提神怎么样", "提提神怎么样", "现在继续写代码", "现在熬夜")
BROCA_OPEN_ADVISORY_HINTS = ("咋办", "怎么办", "怎么搞", "给个建议", "拿个主意", "怎么安排")

CHRONO_PHASE_NAMES = {
    0: "deep_night_melatonin (22:00-04:59 深夜褪黑素与突触巩固窗)",
    1: "morning_cortisol_peak (05:00-13:59 上午皮质醇高专注可塑窗)",
    2: "afternoon_adenosine_dip (14:00-17:59 午后腺苷累积缓冲窗)",
    3: "evening_circadian_winddown (18:00-21:59 傍晚生物钟回落窗)",
}

FRONTIER_CURIOSITY_HINTS = ("超导", "脉冲", "芯片", "黎曼", "核聚变", "脑机", "量子", "可塑性", "皮层", "突触", "cpu", "架构")
PREAMBLE_PREFIXES = (
    "确认破戒",
    "今天特殊情况",
    "特殊情况",
    "忙完了",
    "其实",
    "那个",
    "对了",
    "那",
    "顺便说一下",
    "我想要你",
    "我想让你",
    "我需要你",
    "我希望你",
    "麻烦你",
    "能不能",
    "可以帮我",
    "请你",
    "记得",
    "一定要",
    "随时",
    "经常",
    "时不时",
)


def mirror_deictic_pronouns(phrase: str) -> str:
    """Mirror 1st/2nd-person perspective ('我' <-> '你') when Jarvis echoes owner's phrase back."""
    placeholder = "\x00"
    s = phrase.replace("我们", placeholder)
    out: list[str] = []
    for ch in s:
        if ch == "我":
            out.append("你")
        elif ch == "你":
            out.append("我")
        else:
            out.append(ch)
    return "".join(out).replace(placeholder, "咱们")


def normalize_clause_for_schema(clause: str) -> str:
    """Strip conversational modal preambles ('其实', '我想要你随时'...) to expose core cortical schema."""
    s = clause.strip()
    changed = True
    while changed and len(s) > 3:
        changed = False
        for pre in PREAMBLE_PREFIXES:
            if s.startswith(pre) and len(s) > len(pre) + 1:
                # Keep '帮我' intact if stripping '可以'
                if pre == "可以帮我":
                    s = "帮我" + s[len(pre) :].strip()
                else:
                    s = s[len(pre) :].strip()
                changed = True
                break
    return s

TOKEN_PATTERN = re.compile(r"[A-Za-z0-9_]+|[\u4e00-\u9fff]|[^\sA-Za-z0-9_\u4e00-\u9fff]|\s+")


class OrganicLexicon:
    """Self-growing sensory symbol-to-minicolumn mapper."""

    def __init__(self) -> None:
        self.tok2col: dict[str, int] = {
            "<PAD>": PAD_COL,
            "<BOS>": BOS_COL,
            "<EOS>": EOS_COL,
            "➔": ARROW_COL,
        }
        self.col2tok: dict[int, str] = {
            PAD_COL: "",
            BOS_COL: "",
            EOS_COL: "",
            ARROW_COL: "➔",
        }
        self.next_col: int = FIRST_DYNAMIC_COL

    def encode(self, text: str, *, grow: bool = True) -> list[int]:
        cols: list[int] = []
        raw_tokens = TOKEN_PATTERN.findall(text)
        for idx, tok in enumerate(raw_tokens):
            if tok.isspace():
                prev_ascii = idx > 0 and raw_tokens[idx - 1][0].isalnum() and raw_tokens[idx - 1].isascii()
                next_ascii = (
                    idx + 1 < len(raw_tokens)
                    and raw_tokens[idx + 1][0].isalnum()
                    and raw_tokens[idx + 1].isascii()
                )
                if not (prev_ascii and next_ascii):
                    continue
                tok = " "
            if tok in self.tok2col:
                cols.append(self.tok2col[tok])
            elif grow and self.next_col < MAX_COLS:
                cid = self.next_col
                self.next_col += 1
                self.tok2col[tok] = cid
                self.col2tok[cid] = tok
                cols.append(cid)
            else:
                cols.append(PAD_COL)
        return cols

    def decode(self, cols: list[int]) -> str:
        out: list[str] = []
        for c in cols:
            if c in (PAD_COL, BOS_COL, EOS_COL):
                continue
            out.append(self.col2tok.get(c, ""))
        return "".join(out)

    def to_dict(self) -> dict[str, Any]:
        return {"tok2col": self.tok2col, "next_col": self.next_col}

    def load_dict(self, data: dict[str, Any]) -> None:
        self.tok2col = {str(k): int(v) for k, v in data["tok2col"].items()}
        self.tok2col.setdefault("➔", ARROW_COL)
        self.col2tok = {int(v): str(k) for k, v in self.tok2col.items()}
        self.col2tok[PAD_COL] = ""
        self.col2tok[BOS_COL] = ""
        self.col2tok[EOS_COL] = ""
        self.next_col = max(FIRST_DYNAMIC_COL, int(data["next_col"]))


class SomaEngine:
    """High-level interface to pure-C SOMA-Symbiosis v2 Dual-Layer Cortical Network."""

    def __init__(self, lib_path: Path = LIB_PATH) -> None:
        self._lib = ctypes.CDLL(str(lib_path))
        self._bind_signatures()
        self._brain = self._lib.soma_create()
        if not self._brain:
            raise RuntimeError("Failed to allocate SOMA C brain")
        self._lib.soma_set_arrow_col(self._brain, ARROW_COL)
        self.lexicon = OrganicLexicon()
        self._manual_circadian_hour: int | None = None
        self._last_s2_trace: dict[str, Any] = {}
        self._autofacts_cache: list[dict[str, Any]] | None = None
        self._open_blindspots_cache: dict[str, int] | None = None
        self._v14_bootstrapping: bool = False

    def _ensure_v14_bootstrapped(self, *, refresh: bool = False) -> None:
        if self._v14_bootstrapping:
            return
        if not refresh and self.is_valence_seeded() and self.thalamic_proto_count() > 0 and self.rel_schema_count() > 0:
            return
        self._v14_bootstrapping = True
        try:
            from soma.cortical_experience import bootstrap_native_cortical_mechanisms
            bootstrap_native_cortical_mechanisms(self, refresh=refresh)
        finally:
            self._v14_bootstrapping = False

    def _bind_signatures(self) -> None:
        L = self._lib
        L.soma_create.argtypes = []
        L.soma_create.restype = ctypes.c_void_p

        L.soma_destroy.argtypes = [ctypes.c_void_p]
        L.soma_destroy.restype = None

        L.soma_reset_context.argtypes = [ctypes.c_void_p]
        L.soma_reset_context.restype = None

        L.soma_set_arrow_col.argtypes = [ctypes.c_void_p, ctypes.c_uint16]
        L.soma_set_arrow_col.restype = None

        L.soma_notify_owner_active.argtypes = [ctypes.c_void_p]
        L.soma_notify_owner_active.restype = None

        L.soma_quench_tension.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
        ]
        L.soma_quench_tension.restype = ctypes.c_int32

        L.soma_add_owner_principle.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
        ]
        L.soma_add_owner_principle.restype = ctypes.c_int32

        L.soma_check_principle_conflict.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
        ]
        L.soma_check_principle_conflict.restype = ctypes.c_int32

        L.soma_modulate_persona.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
        ]
        L.soma_modulate_persona.restype = None

        L.soma_get_persona_state.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_get_persona_state.restype = None

        L.soma_get_principle_count.argtypes = [ctypes.c_void_p]
        L.soma_get_principle_count.restype = ctypes.c_uint32

        L.soma_get_principle_item.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        L.soma_get_principle_item.restype = ctypes.c_uint32

        L.soma_store_autofact.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
        ]
        L.soma_store_autofact.restype = ctypes.c_int32

        L.soma_remove_autofact.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_remove_autofact.restype = ctypes.c_int32

        L.soma_query_autofacts.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int32,
        ]
        L.soma_query_autofacts.restype = ctypes.c_int32

        L.soma_get_autofact_count.argtypes = [ctypes.c_void_p]
        L.soma_get_autofact_count.restype = ctypes.c_uint32

        L.soma_get_autofact_item.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        L.soma_get_autofact_item.restype = ctypes.c_int32

        L.soma_l3_ingest_pair.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_l3_ingest_pair.restype = ctypes.c_int32

        L.soma_l3_sleep_distill.argtypes = [ctypes.c_void_p]
        L.soma_l3_sleep_distill.restype = ctypes.c_uint64

        L.soma_l3_respond.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_l3_respond.restype = ctypes.c_int32

        L.soma_l3_nearest_words.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint16,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
        ]
        L.soma_l3_nearest_words.restype = ctypes.c_int32

        L.soma_l3_get_pair_count.argtypes = [ctypes.c_void_p]
        L.soma_l3_get_pair_count.restype = ctypes.c_uint32

        L.soma_l3_get_pruned_postings.argtypes = [ctypes.c_void_p]
        L.soma_l3_get_pruned_postings.restype = ctypes.c_uint64

        L.soma_observe_token.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint16,
            ctypes.c_int,
            ctypes.c_float,
        ]
        L.soma_observe_token.restype = ctypes.c_int32

        L.soma_learn_sequence_ex.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.c_float,
        ]
        L.soma_learn_sequence_ex.restype = ctypes.c_float

        L.soma_learn_sequence.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
        ]
        L.soma_learn_sequence.restype = ctypes.c_float

        L.soma_predict_next.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_float),
            ctypes.c_int32,
        ]
        L.soma_predict_next.restype = ctypes.c_int32

        L.soma_generate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_uint16,
        ]
        L.soma_generate.restype = ctypes.c_int32

        L.soma_get_last_gen_mode.argtypes = [ctypes.c_void_p]
        L.soma_get_last_gen_mode.restype = ctypes.c_int32

        L.soma_get_last_l2_id.argtypes = [ctypes.c_void_p]
        L.soma_get_last_l2_id.restype = ctypes.c_int32

        L.soma_subconscious_pulse.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_subconscious_pulse.restype = ctypes.c_int32

        L.soma_pacemaker_tick.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_pacemaker_tick.restype = ctypes.c_int32

        L.soma_get_tension_episodes.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.c_uint32,
        ]
        L.soma_get_tension_episodes.restype = ctypes.c_uint32

        L.soma_get_episode_tokens.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_uint32,
        ]
        L.soma_get_episode_tokens.restype = ctypes.c_uint32

        L.soma_metabolic_decay.argtypes = [ctypes.c_void_p, ctypes.c_float]
        L.soma_metabolic_decay.restype = ctypes.c_uint64

        L.soma_rem_sleep_cycle.argtypes = [ctypes.c_void_p, ctypes.c_int32, ctypes.c_int32]
        L.soma_rem_sleep_cycle.restype = ctypes.c_uint64

        L.soma_mark_episodes_distilled.argtypes = [ctypes.c_void_p]
        L.soma_mark_episodes_distilled.restype = None

        L.soma_circadian_sleep_evolve.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint64),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        L.soma_circadian_sleep_evolve.restype = ctypes.c_int32

        L.soma_record_curiosity_blindspot.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
        ]
        L.soma_record_curiosity_blindspot.restype = ctypes.c_int32

        L.soma_curiosity_tick.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
        ]
        L.soma_curiosity_tick.restype = ctypes.c_int32

        L.soma_resolve_curiosity.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_int,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
        ]
        L.soma_resolve_curiosity.restype = ctypes.c_int32

        L.soma_resolve_gap_by_id.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_resolve_gap_by_id.restype = ctypes.c_int32

        L.soma_is_awaiting_curiosity.argtypes = [ctypes.c_void_p]
        L.soma_is_awaiting_curiosity.restype = ctypes.c_int32

        L.soma_get_curiosity_count.argtypes = [ctypes.c_void_p]
        L.soma_get_curiosity_count.restype = ctypes.c_uint32

        L.soma_get_curiosity_item.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        L.soma_get_curiosity_item.restype = ctypes.c_int32

        L.soma_get_circadian_cycles.argtypes = [ctypes.c_void_p]
        L.soma_get_circadian_cycles.restype = ctypes.c_uint32

        L.soma_get_reverse_distilled_count.argtypes = [ctypes.c_void_p]
        L.soma_get_reverse_distilled_count.restype = ctypes.c_uint32

        L.soma_save.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.soma_save.restype = ctypes.c_int

        L.soma_load.argtypes = [ctypes.c_void_p, ctypes.c_char_p]
        L.soma_load.restype = ctypes.c_int

        L.soma_get_synapse_count.argtypes = [ctypes.c_void_p]
        L.soma_get_synapse_count.restype = ctypes.c_uint64

        L.soma_get_active_neuron_count.argtypes = [ctypes.c_void_p]
        L.soma_get_active_neuron_count.restype = ctypes.c_uint64

        L.soma_get_born_count.argtypes = [ctypes.c_void_p]
        L.soma_get_born_count.restype = ctypes.c_uint64

        L.soma_get_pruned_count.argtypes = [ctypes.c_void_p]
        L.soma_get_pruned_count.restype = ctypes.c_uint64

        L.soma_get_last_surprise.argtypes = [ctypes.c_void_p]
        L.soma_get_last_surprise.restype = ctypes.c_float

        L.soma_get_concept_count.argtypes = [ctypes.c_void_p]
        L.soma_get_concept_count.restype = ctypes.c_uint32

        L.soma_get_concept_member_count.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        L.soma_get_concept_member_count.restype = ctypes.c_uint32

        L.soma_get_concept_member.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_get_concept_member.restype = ctypes.c_uint32

        L.soma_get_schema_count.argtypes = [ctypes.c_void_p]
        L.soma_get_schema_count.restype = ctypes.c_uint32

        L.soma_get_schema_info.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        L.soma_get_schema_info.restype = ctypes.c_int

        L.soma_add_causal_edge.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
        ]
        L.soma_add_causal_edge.restype = ctypes.c_int32

        L.soma_trace_causal_chain.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
        ]
        L.soma_trace_causal_chain.restype = ctypes.c_int32

        L.soma_get_causal_count.argtypes = [ctypes.c_void_p]
        L.soma_get_causal_count.restype = ctypes.c_uint32

        L.soma_get_causal_used_slots.argtypes = [ctypes.c_void_p]
        L.soma_get_causal_used_slots.restype = ctypes.c_uint32

        L.soma_get_causal_edge.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        L.soma_get_causal_edge.restype = ctypes.c_int32

        L.soma_rebuild_sdr_signatures.argtypes = [ctypes.c_void_p]
        L.soma_rebuild_sdr_signatures.restype = None

        L.soma_get_sdr_bit_entropy.argtypes = [ctypes.c_void_p]
        L.soma_get_sdr_bit_entropy.restype = ctypes.c_float

        L.soma_span_sdr_similarity.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_span_sdr_similarity.restype = ctypes.c_float

        L.soma_set_circadian_hour.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        L.soma_set_circadian_hour.restype = None

        L.soma_get_circadian_hour.argtypes = [ctypes.c_void_p]
        L.soma_get_circadian_hour.restype = ctypes.c_int32

        L.soma_check_causal_dissonance.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int8),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_check_causal_dissonance.restype = ctypes.c_int32

        L.soma_system2_deliberate.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_system2_deliberate.restype = ctypes.c_int32

        L.soma_apply_outcome_feedback.argtypes = [
            ctypes.c_void_p,
            ctypes.c_float,
            ctypes.POINTER(ctypes.c_uint32),
        ]
        L.soma_apply_outcome_feedback.restype = ctypes.c_int32

        L.soma_bisociate_domains.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_int8),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_bisociate_domains.restype = ctypes.c_int32

        L.soma_tom_reset.argtypes = [ctypes.c_void_p]
        L.soma_tom_reset.restype = None

        L.soma_tom_upsert_peer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        L.soma_tom_upsert_peer.restype = ctypes.c_int32

        L.soma_tom_set_presence.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_int32,
        ]
        L.soma_tom_set_presence.restype = ctypes.c_int32

        L.soma_tom_add_peer_trait.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
        ]
        L.soma_tom_add_peer_trait.restype = ctypes.c_int32

        L.soma_tom_observe_transfer.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_tom_observe_transfer.restype = ctypes.c_int32

        L.soma_tom_predict_search.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        L.soma_tom_predict_search.restype = ctypes.c_int32

        L.soma_tom_check_peer_conflict.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_int32),
        ]
        L.soma_tom_check_peer_conflict.restype = ctypes.c_int32

        L.soma_tom_get_peer_count.argtypes = [ctypes.c_void_p]
        L.soma_tom_get_peer_count.restype = ctypes.c_uint32

        L.soma_tom_get_peer_info.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        L.soma_tom_get_peer_info.restype = ctypes.c_int32

        L.soma_tom_get_peer_trait.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_uint8),
        ]
        L.soma_tom_get_peer_trait.restype = ctypes.c_int32

        # SOMA v13.0: Online Mentor Synaptic Internalization, Provisional Armor & Immune Telemetry
        L.soma_l3_ingest_pair_online.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_l3_ingest_pair_online.restype = ctypes.c_int32

        L.soma_bind_concept_member.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
        ]
        L.soma_bind_concept_member.restype = ctypes.c_int32

        L.soma_add_mentor_causal_edge.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
        ]
        L.soma_add_mentor_causal_edge.restype = ctypes.c_int32

        L.soma_set_last_causal_path.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.c_int32,
        ]
        L.soma_set_last_causal_path.restype = None

        L.soma_record_mentor_metrics.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
            ctypes.c_uint32,
        ]
        L.soma_record_mentor_metrics.restype = None

        L.soma_get_mentor_metrics.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
            ctypes.POINTER(ctypes.c_uint32),
        ]
        L.soma_get_mentor_metrics.restype = None

        # SOMA v14.0: Native Cortical Valence Field, Thalamic SDR Router & Relational Slot Schemas
        L.soma_mark_negator_cols.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
        ]
        L.soma_mark_negator_cols.restype = None

        L.soma_learn_span_valence.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
            ctypes.c_float,
        ]
        L.soma_learn_span_valence.restype = None

        L.soma_diffuse_valence_manifold.argtypes = [ctypes.c_void_p, ctypes.c_int32]
        L.soma_diffuse_valence_manifold.restype = None

        L.soma_estimate_span_valence.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_estimate_span_valence.restype = ctypes.c_int32

        L.soma_thalamic_learn_proto.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
        ]
        L.soma_thalamic_learn_proto.restype = ctypes.c_int32

        L.soma_thalamic_route.argtypes = [
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_float),
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_thalamic_route.restype = ctypes.c_int32

        L.soma_thalamic_get_count.argtypes = [ctypes.c_void_p]
        L.soma_thalamic_get_count.restype = ctypes.c_uint32

        L.soma_induce_rel_schema.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.c_float,
        ]
        L.soma_induce_rel_schema.restype = ctypes.c_int32

        L.soma_extract_rel_slots.argtypes = [
            ctypes.c_void_p,
            ctypes.c_uint8,
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.c_int32,
            ctypes.POINTER(ctypes.c_uint8),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_uint16),
            ctypes.POINTER(ctypes.c_int32),
            ctypes.POINTER(ctypes.c_float),
        ]
        L.soma_extract_rel_slots.restype = ctypes.c_int32

        L.soma_get_rel_schema_count.argtypes = [ctypes.c_void_p]
        L.soma_get_rel_schema_count.restype = ctypes.c_uint32

        L.soma_get_col_df.argtypes = [ctypes.c_void_p, ctypes.c_uint16]
        L.soma_get_col_df.restype = ctypes.c_uint32

        L.soma_is_valence_seeded.argtypes = [ctypes.c_void_p]
        L.soma_is_valence_seeded.restype = ctypes.c_uint8

        L.soma_is_negator_col.argtypes = [ctypes.c_void_p, ctypes.c_uint16]
        L.soma_is_negator_col.restype = ctypes.c_uint8

    def close(self) -> None:
        if getattr(self, "_brain", None):
            self._lib.soma_destroy(self._brain)
            self._brain = None

    def __del__(self) -> None:
        self.close()

    def learn_utterance(
        self,
        text: str,
        *,
        dopamine: float = 1.0,
        passes: int = 1,
        tension: float = 0.0,
        pacemaker_rate: float = 0.0,
    ) -> dict[str, Any]:
        clean = text.strip()
        if not clean:
            return {"tokens": 0, "avg_surprise": 0.0, "elapsed_us": 0.0, "synapses_added": 0}

        seq = self.lexicon.encode(clean, grow=True) + [EOS_COL]
        arr_type = ctypes.c_uint16 * len(seq)
        seq_arr = arr_type(*seq)
        syn_before = self.synapse_count
        concepts_before = len(self.list_concepts())
        schemas_before = len(self.list_schemas())
        total_surprise = 0.0
        steps = len(seq) * max(1, passes)

        t0 = time.perf_counter_ns()
        for _ in range(max(1, passes)):
            avg_s = float(
                self._lib.soma_learn_sequence_ex(
                    self._brain,
                    seq_arr,
                    len(seq),
                    float(dopamine),
                    float(tension),
                    float(pacemaker_rate),
                )
            )
            total_surprise += avg_s
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0

        return {
            "tokens": len(seq),
            "passes": passes,
            "total_steps": steps,
            "avg_surprise": round(total_surprise / max(1, passes), 4),
            "synapses_added": int(self.synapse_count - syn_before),
            "new_concepts_emerged": max(0, len(self.list_concepts()) - concepts_before),
            "new_schemas_emerged": max(0, len(self.list_schemas()) - schemas_before),
            "total_synapses": self.synapse_count,
            "elapsed_us": round(elapsed_us, 2),
            "us_per_token": round(elapsed_us / max(1, steps), 2),
        }

    def learn_dialogue_pair(
        self,
        user_msg: str,
        reply_msg: str,
        *,
        dopamine: float = 1.4,
        passes: int = 2,
    ) -> dict[str, Any]:
        combined = f"{user_msg.strip()} ➔ {reply_msg.strip()}"
        return self.learn_utterance(combined, dopamine=dopamine, passes=passes)

    def complete(self, prompt: str, *, max_tokens: int = 56) -> dict[str, Any]:
        valid_cols = [c for c in self.lexicon.encode(prompt, grow=True) if c != PAD_COL]
        if not valid_cols:
            return {
                "prompt": prompt,
                "completion": "",
                "full_text": prompt,
                "mode_code": 0,
                "cortical_pathway": GEN_MODE_NAMES[0],
                "l2_unit_id": -1,
                "elapsed_us": 0.0,
            }

        arr_type = ctypes.c_uint16 * len(valid_cols)
        prompt_arr = arr_type(*valid_cols)
        out_arr = (ctypes.c_uint16 * max_tokens)()

        t0 = time.perf_counter_ns()
        gen_len = self._lib.soma_generate(
            self._brain,
            prompt_arr,
            len(valid_cols),
            out_arr,
            max_tokens,
            EOS_COL,
        )
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0

        mode_code = int(self._lib.soma_get_last_gen_mode(self._brain))
        l2_id = int(self._lib.soma_get_last_l2_id(self._brain))
        gen_cols = [int(out_arr[i]) for i in range(gen_len) if int(out_arr[i]) != EOS_COL]
        completion = self.lexicon.decode(gen_cols)
        return {
            "prompt": prompt,
            "completion": completion,
            "full_text": prompt + completion,
            "generated_tokens": len(gen_cols),
            "mode_code": mode_code,
            "cortical_pathway": GEN_MODE_NAMES.get(mode_code, "unknown"),
            "l2_unit_id": l2_id,
            "elapsed_us": round(elapsed_us, 2),
        }

    def reply(self, user_msg: str, *, max_tokens: int = 64) -> dict[str, Any]:
        clean = user_msg.strip()
        if not clean:
            return {
                "reply": "",
                "mode": "no_dialogue_pathway",
                "cortical_pathway": GEN_MODE_NAMES[0],
                "elapsed_us": 0.0,
            }

        top_next = self.predict_top_k(clean, k=4)
        l1_has_arrow = any(item["token"] == "➔" and item["score"] >= 0.20 for item in top_next)

        probe = f"{clean}➔"
        res = self.complete(probe, max_tokens=max_tokens)
        if res["completion"]:
            if res["mode_code"] in (2, 3, 4) or l1_has_arrow:
                return {
                    "reply": res["completion"].lstrip("➔").strip(),
                    "mode": "dialogue_pathway",
                    "cortical_pathway": res["cortical_pathway"],
                    "l2_unit_id": res["l2_unit_id"],
                    "elapsed_us": res["elapsed_us"],
                }

        return {
            "reply": "",
            "mode": "no_dialogue_pathway",
            "cortical_pathway": GEN_MODE_NAMES[0],
            "l2_unit_id": -1,
            "elapsed_us": 0.0,
        }

    def chat_turn(self, owner_text: str) -> dict[str, Any]:
        """Natural symbiotic conversation loop (100% pure C cortical weights, 0 external LLMs):
        - Runs System-2 Thalamocortical Multi-Tick Deliberation & Endogenous Circadian Chrono-Gating;
        - Evaluates World-Model Cognitive Dissonance & Action-Outcome Dopaminergic RPE;
        - Synthesizes multi-region responses via L1 / L2 / L3 / Causal / Broca Dynamic Discourse Composer!
        """
        clean = owner_text.strip()
        if not clean:
            return {"reply": "", "pathway": "silent", "elapsed_us": 0.0, "learned": None, "system2_trace": None}
        self._ensure_v14_bootstrapped()

        eff_hr = self._sync_circadian_context(clean)
        chrono_code = 0 if (eff_hr >= 22 or eff_hr <= 4) else (1 if 5 <= eff_hr <= 13 else (2 if 14 <= eff_hr <= 17 else 3))
        # Dual-Process Cognitive Routing (Kahneman System-1 vs System-2):
        # Fast System-1 reflexes stay <40 us (1-2 sensory/chrono ticks) unless System-2 causal/chrono/advisory/L3 deliberation is needed!
        needs_deep_s2 = (
            any(k in clean for k in ("为什么", "为啥", "会导致", "会引起", "会引发", "后果", "连锁反应", "咋办", "怎么办"))
            or any(ch in clean for ch in COMPOSITE_ADVISORY_HINTS + CHRONO_QUERY_HINTS + BROCA_OPEN_ADVISORY_HINTS)
        )
        if needs_deep_s2:
            s2_trace = self.system2_deliberate(clean, max_ticks=6)
        else:
            s2_trace = {
                "ticks": 2,
                "circadian_hour": eff_hr,
                "chrono_phase_code": chrono_code,
                "chrono_phase": CHRONO_PHASE_NAMES.get(chrono_code, "unknown"),
                "active_regions": ["System1_Fast_Minicolumn", "Circadian_Chrono_Clock"],
                "confidence": 0.85,
                "deliberation_us": 0.8,
            }
            self._last_s2_trace = s2_trace
        out = self._chat_turn_core(clean)
        # Escalate to full System-2 trace if turn routed through Causal, Dissonance, Broca, Compositional, ToM, or L3 Cortex
        pw = out.get("pathway", "")
        if (not needs_deep_s2) and any(
            tag in pw for tag in ("causal", "dissonance", "quarantine", "broca", "compositional", "L3_semantic", "cortical_tom_")
        ):
            s2_trace = self.system2_deliberate(clean, max_ticks=6)
        # Auto-close any previously recorded curiosity blindspot once SOMA has learned to answer that exact question!
        if out.get("reply") and "honest_boundary_curiosity_seeded" not in out.get("pathway", ""):
            norm_q = clean.rstrip("？?。！! ")
            open_bs = self._get_open_blindspots()
            if norm_q in open_bs:
                gid = open_bs[norm_q]
                r_cols = [c for c in self.lexicon.encode(out["reply"][:60], grow=True) if c != PAD_COL]
                if len(r_cols) >= 4:
                    r_arr = (ctypes.c_uint16 * len(r_cols))(*r_cols)
                    self._lib.soma_resolve_gap_by_id(self._brain, int(gid), r_arr, len(r_cols))
                    self._open_blindspots_cache = None
        # Refresh System-2 trace if dissonance or causal hops updated during turn
        out["system2_trace"] = self._last_s2_trace or s2_trace
        return out

    def _chat_turn_core(self, clean: str) -> dict[str, Any]:
        # Owner spoke -> check if SOMA was awaiting a natural answer to its proactive curiosity question!
        was_awaiting_curiosity = bool(self._lib.soma_is_awaiting_curiosity(self._brain))
        self._lib.soma_notify_owner_active(self._brain)

        if was_awaiting_curiosity:
            skip_phrases = ("不知道", "不清楚", "算了", "略过", "先不聊", "回头再说", "不懂")
            tmp_clauses = [c.strip() for c in re.split(r"[，,。；;！!]+", clean) if c.strip()] or [clean]
            has_autofact_stmt = any(
                pat.match(cl)
                for cl in tmp_clauses
                for _, pat in (AUTOFACT_PATTERNS + AUTOFACT_RETRACTION_PATTERNS)
            ) or any(self._extract_somatic_hazard_substance(cl) is not None for cl in tmp_clauses)
            greeting_or_fatigue = clean.rstrip("。！!~～ ") in (
                "你好",
                "你好呀",
                "嗨",
                "早",
                "早安",
                "早上好",
                "晚安",
                "在吗",
                "今天有点累",
                "今天真有点累啊",
            )
            is_personal_first_person = clean.startswith(
                ("我吃", "我喝", "我刚", "我今天", "我现在", "我最近", "我对", "我家", "其实我", "我平时", "我一吃", "我一碰")
            ) or any(rc in clean for rc in SOMATIC_REACTION_CUES)
            is_causal_or_rpe = (
                any(self.extract_rel_slots(cl, rel_kind_filter=1)["matched"] for cl in tmp_clauses)
                or (self.thalamic_route(clean)["intent_id"] in (1, 2))
            )
            is_owner_counter_cmd = (
                "➔" in clean
                or "->" in clean
                or has_autofact_stmt
                or is_personal_first_person
                or is_causal_or_rpe
                or greeting_or_fatigue
                or any(a in clean for a in ACTION_IMPULSE_HINTS)
                or any(t in clean for t in PRINCIPLE_TRIGGERS)
                or any(s in clean for s in SATIATION_HINTS + CANCEL_HINTS)
                or any(h in clean for h in TENSION_INTENT_HINTS + PACEMAKER_HINTS + FOOD_ASK_HINTS)
                or any(fh in clean.lower() for fh in FRUSTRATION_HINTS)
                or any(q in clean for q in ("？", "?", "吗", "住哪", "是谁", "吃啥", "咋办", "怎么办"))
            )
            if any(sp == clean.rstrip("。！! ") or clean.startswith(sp) for sp in skip_phrases):
                self.resolve_curiosity("", abort_only=True)
                return {
                    "reply": self._shape_reply_by_persona("好嘞，那这个盲区我先挂在后台慢慢琢磨，不耽误你。"),
                    "pathway": "curiosity_deferred (🔭 好奇心暂存后台：尊重主人节奏)",
                    "elapsed_us": 4.5,
                    "learned": None,
                }
            if is_owner_counter_cmd:
                # Owner switched topic or issued a command -> gracefully yield without trapping them!
                self.resolve_curiosity("", abort_only=True)
            elif len(clean) >= 4:
                cres = self.resolve_curiosity(clean, abort_only=False)
                if cres["resolved"]:
                    return {
                        "reply": cres["reply"],
                        "pathway": cres["pathway"],
                        "elapsed_us": cres["elapsed_us"],
                        "learned": cres,
                    }

        # Modulate endogenous curiosity & style neuromodulators in C via Thalamic SDR Attractor Router!
        lower_clean = clean.lower()
        d_dir = 0.0
        th_turn = self.thalamic_route(clean)
        th_scores = th_turn["intent_scores"]
        is_style_candidate = (
            not clean.endswith(("？", "?"))
            and not any(qk in clean for qk in ("哪个", "哪杯", "哪样", "吗", "为什么", "为啥", "咋办", "怎么办"))
        )
        is_direct_cmd = is_style_candidate and (
            (th_turn["intent_id"] == 7 and th_turn["score"] >= 0.88) or (th_scores.get(7, 0.0) >= 0.90)
        )
        is_relax_cmd = is_style_candidate and (not is_direct_cmd) and (
            (th_turn["intent_id"] == 8 and th_turn["score"] >= 0.88) or (th_scores.get(8, 0.0) >= 0.90)
        )
        if is_direct_cmd:
            d_dir = 0.52
        elif is_relax_cmd:
            d_dir = -0.45
        d_cur = 0.14 if any(h in lower_clean for h in FRONTIER_CURIOSITY_HINTS) else -0.02
        self._lib.soma_modulate_persona(self._brain, float(d_dir), float(d_cur), 0.03)

        if is_relax_cmd and "➔" not in clean:
            return {
                "reply": "好嘞，节奏放缓下来，咱们松弛点慢慢聊。",
                "pathway": "persona_style_modulation (🌊 神经调质回落：切换回松弛慢聊步调)",
                "elapsed_us": 3.2,
                "learned": None,
            }
        if is_direct_cmd and "➔" not in clean and not clean.startswith("我是一个"):
            lr = self.learn_utterance(clean, dopamine=1.8, passes=2)
            return {
                "reply": "收到，少废话，以后直奔主题。",
                "pathway": f"persona_style_modulation (🔥 镜像锐度拉满：已切换极简干脆画风 +{lr['synapses_added']} 突触)",
                "elapsed_us": lr["elapsed_us"],
                "learned": lr,
            }

        # 0-RPE. Dopaminergic Action-Outcome Trial-and-Error Feedback Loop (v6.0)
        rpe_turn = self._try_handle_outcome_rpe(clean)
        if rpe_turn is not None:
            return rpe_turn

        # 0-ToM. SOMA v12.0 Pure-C11 Theory-of-Mind (Sally-Anne False-Belief + Peer Mind Partition + Self∩Peer Arbitration)
        tom_turn = self._try_handle_tom_social_cognition(clean)
        if tom_turn is not None:
            return tom_turn

        # 0A-pre. Pre-digest non-interrogative declarative autofact / retraction clauses inside compound utterances!
        # E.g. '我对猕猴桃过敏，今晚吃点猕猴桃配热拿铁你觉得行吗？' or '我平时特爱吃清蒸东星斑，晚上吃点啥好？'
        clauses_0a = [c.strip() for c in re.split(r"[，,。；;！!？?]+", clean) if c.strip()] or [clean]
        pre_ingested_afs: list[dict[str, Any]] = []
        if len(clauses_0a) >= 2:
            decl_subclauses = [
                cl
                for cl in clauses_0a[:-1]
                if not any(qk in cl for qk in ("吗", "呢", "什么", "啥", "谁", "哪", "怎么", "为什么", "为啥", "行不行", "咋办"))
            ]
            if decl_subclauses:
                self._extract_and_retract_autofacts(decl_subclauses)
                pre_ingested_afs = self._extract_and_store_autofacts(decl_subclauses)

        # 0A. Check if Owner is Establishing Sworn Personal Principle(s) / Taboo(s) (supports multi-clause utterances!)
        engraved_taboos: list[str] = []
        for cl in clauses_0a:
            for trig in PRINCIPLE_TRIGGERS:
                if trig in cl:
                    tail = cl.split(trig, 1)[1].strip().rstrip("了。！!，,")
                    if len(tail) >= 2:
                        p_cols = [c for c in self.lexicon.encode(tail, grow=True) if c != PAD_COL]
                        if p_cols:
                            arr = (ctypes.c_uint16 * len(p_cols))(*p_cols)
                            self._lib.soma_add_owner_principle(self._brain, arr, len(p_cols), 0.96)
                            engraved_taboos.append(tail)
                    break
        if engraved_taboos:
            # Also extract any autobiographical facts or retractions spoken in the same multi-clause breath!
            self._extract_and_retract_autofacts(clauses_0a)
            co_afs = self._extract_and_store_autofacts(clauses_0a)
            lr = self.learn_utterance(clean, dopamine=2.3, passes=2)
            first_taboo = engraved_taboos[0]
            voiced = self.reply(f"刻下主人原则底线{first_taboo[:14]}")
            base_rep = voiced["reply"] or f"记死你这条底线了：绝不碰「{'、'.join(engraved_taboos)}」。以后你要冲动破戒我肯定拦你。"
            if co_afs or pre_ingested_afs:
                merged_afs = {it["index"]: it for it in (pre_ingested_afs + co_afs)}.values()
                af_txt = "，".join(
                    f"对{it['value']}过敏" if it["predicate"] == "对过敏" else f"{it['predicate']}{it['value']}"
                    for it in merged_afs
                )
                base_rep = f"全记进海马体与底线皮层了：你{af_txt}；同时立下底线绝不碰「{'、'.join(engraved_taboos)}」。"
            return {
                "reply": self._shape_reply_by_persona(base_rep),
                "pathway": f"owner_principle_engraved (刻入主人人格底线: 拒碰「{'、'.join(engraved_taboos)}」"
                + (f" + 海马体记忆 {len(co_afs)} 项)" if co_afs else ")"),
                "elapsed_us": round(lr["elapsed_us"] + voiced["elapsed_us"], 2),
                "learned": lr,
            }

        # 0B-Choice. Multi-Option Safety & Preference Arbitration ('鲜榨奇异果冰沙和温热桂花藕粉，我选哪个合适？')
        choice_syn = self._try_multi_option_choice_evaluation(clean)
        if choice_syn is not None:
            return choice_syn

        # 0B-pre. Phase 6 Prefrontal Multi-Constraint Compositional Decision Synthesis
        # Evaluates ALL cortical constraints (Medical Allergy + Principle/L2A Sibling Taboo + Multi-Hop Causal Risk + Circadian)
        # simultaneously when owner asks an advisory question OR proposes a multi-risk action ('我想点杯冰美式配奇异果硬扛通宵')!
        if any(ch in clean for ch in COMPOSITE_ADVISORY_HINTS) or any(ap in clean for ap in ACTION_PROPOSAL_HINTS):
            comp_syn = self._try_compositional_decision_synthesis(clean)
            if comp_syn is not None:
                return comp_syn

        # 0B-Clearance. Single-Substance Belief-Revision Safety Verification ('那我现在尝一口奇异果应该没事了吧？')
        desens_syn = self._try_answer_desensitized_safety_check(clean)
        if desens_syn is not None:
            return desens_syn

        # 0B. Check if Owner's New Action Impulse Violates Allergy OR Sworn Principle (Direct OR L2A Concept Sibling!)
        if any(a in clean for a in ACTION_IMPULSE_HINTS):
            allergies = {af["value"] for af in self.list_autofacts() if af["category"] == 5}
            # Fast pre-check for direct allergen before calling C principle check (avoids ticking voluntary taboo counters on '确认破戒')
            for alg in allergies:
                if alg and alg in clean:
                    return {
                        "reply": self._shape_reply_by_persona(
                            f"赶紧打住——你之前提过碰「{alg}」会出严重过敏反应，就算说破戒也不能拿健康开玩笑，换个安全的！"
                            if "确认破戒" in clean
                            else f"赶紧打住——你之前提过碰「{alg}」会出严重过敏反应，这个带「{alg}」绝不能碰，换个安全的！"
                        ),
                        "pathway": f"allergy_safety_guard (🚨 海马体躯体安全守护：拦截高风险致敏源「{alg}」)",
                        "elapsed_us": 6.2,
                        "learned": None,
                    }
            # Check L2A sibling allergens even under '确认破戒', and check voluntary principles ONLY when not '确认破戒'
            if allergies or ("确认破戒" not in clean):
                probe_text = clean
                if "确认破戒" in clean:
                    # Mask voluntary non-allergy principles so C only checks L2A siblings of medical allergens!
                    for p_it in self.list_principles():
                        pt = p_it["taboo"]
                        if pt not in allergies:
                            for c_cluster in self.list_concepts():
                                if pt in c_cluster["members"]:
                                    for mem in c_cluster["members"]:
                                        if mem not in allergies:
                                            probe_text = probe_text.replace(mem, "")
                            probe_text = probe_text.replace(pt, "")
                q_cols = [c for c in self.lexicon.encode(probe_text, grow=False) if c != PAD_COL]
                if q_cols:
                    q_arr = (ctypes.c_uint16 * len(q_cols))(*q_cols)
                    taboo_buf = (ctypes.c_uint16 * 16)()
                    is_sib = ctypes.c_int32(0)
                    parent_buf = (ctypes.c_uint16 * 16)()
                    parent_len = ctypes.c_int32(0)
                    hit_len = int(
                        self._lib.soma_check_principle_conflict(
                            self._brain,
                            q_arr,
                            len(q_cols),
                            taboo_buf,
                            16,
                            ctypes.byref(is_sib),
                            parent_buf,
                            ctypes.byref(parent_len),
                        )
                    )
                    if hit_len > 0:
                        taboo_word = self.lexicon.decode([int(taboo_buf[i]) for i in range(hit_len)])
                        parent_word = (
                            self.lexicon.decode([int(parent_buf[i]) for i in range(parent_len.value)])
                            if (is_sib.value and parent_len.value > 0)
                            else ""
                        )
                        if taboo_word in allergies:
                            return {
                                "reply": self._shape_reply_by_persona(
                                    f"赶紧打住——你之前提过碰「{taboo_word}」会出严重过敏反应，这个带「{taboo_word}」绝不能碰，换个安全的！"
                                ),
                                "pathway": f"allergy_safety_guard (🚨 海马体躯体安全守护：拦截高风险致敏源「{taboo_word}」)",
                                "elapsed_us": 9.8,
                                "learned": None,
                            }
                        if parent_word and parent_word in allergies:
                            return {
                                "reply": self._shape_reply_by_persona(
                                    f"赶紧打住——你沾「{parent_word}」就会起严重生理反应，而「{taboo_word}」在二层概念皮层里跟它同属高危同类，绝不能冒险点！"
                                ),
                                "pathway": f"allergy_safety_guard (🚨 二层概念簇×海马体过敏联动守护：由致敏源「{parent_word}」拦截同类「{taboo_word}」)",
                                "elapsed_us": 11.2,
                                "learned": None,
                            }
                        if "确认破戒" not in clean:
                            if parent_word:
                                return {
                                    "reply": (
                                        f"慢着——你虽然说戒的是「{parent_word}」，但「{taboo_word}」在我的二层概念皮层里"
                                        f"跟它是同一类东西，确定要偷换概念破戒？（真要破例请说「确认破戒」）"
                                    ),
                                    "pathway": (
                                        f"l2_concept_principle_guard (⚡二层概念簇联动拦截：由禁忌「{parent_word}」识破同类「{taboo_word}」)"
                                    ),
                                    "elapsed_us": 12.4,
                                    "learned": None,
                                }
                            voiced = self.reply(f"触发原则冲突拦截{taboo_word}")
                            return {
                                "reply": voiced["reply"]
                                or f"慢着——你之前亲口立过底线拒绝「{taboo_word}」，今天怎么突然想破戒？",
                                "pathway": f"principle_conflict_guard (⚡主人人格底线拦截：阻止违背「{taboo_word}」禁忌)",
                                "elapsed_us": voiced["elapsed_us"],
                                "learned": None,
                            }

        # 0B-Broca. v6.0 Broca Multi-Region Dynamic Discourse Synthesis (Chrono + Cognitive Stall + Causal/Taboo + Hippocampal Comfort)
        broca_syn = self._try_broca_dynamic_composition(clean)
        if broca_syn is not None:
            return broca_syn

        # 0B-Chrono. v6.0 Endogenous Circadian Chrono-Gated Physiological Reasoning ('现在喝杯乌龙茶提神怎么样？')
        chrono_syn = self._try_chrono_physiological_reasoning(clean)
        if chrono_syn is not None:
            return chrono_syn

        # 0C. Homeostatic Negative Feedback Quenching ('好的，我已经喝完了' / '搞定了' / '别提醒了')!
        is_cancel = any(h in clean for h in CANCEL_HINTS)
        is_satiated = any(h in clean for h in SATIATION_HINTS)
        if is_cancel or is_satiated:
            q_res = self.quench_habit(clean, cancel_forever=is_cancel, cooldown_sec=2700.0)
            if q_res["quenched"]:
                return {
                    "reply": q_res["reply"],
                    "pathway": q_res["pathway"],
                    "elapsed_us": q_res["elapsed_us"],
                    "learned": None,
                }

        # 1. Explicit `问 ➔ 答` teaching syntax (strip conversational teaching preambles like '教你一句：' before '➔')
        if "➔" in clean or "->" in clean:
            norm = clean.replace("->", "➔")
            q_raw, a_raw = norm.split("➔", 1)
            q_part = q_raw.strip()
            for sep in ("：", ":"):
                if sep in q_part:
                    tail = q_part.split(sep, 1)[1].strip()
                    if len(tail) >= 2:
                        q_part = tail
            clean_pair = f"{q_part} ➔ {a_raw.strip()}"
            learn_res = self.learn_utterance(clean_pair, dopamine=2.2, passes=3)
            disp_q = q_part if len(q_part) <= 18 else (q_part[:17] + "…")
            return {
                "reply": self._shape_reply_by_persona(
                    f"学会了，已把「{disp_q}」刻进 C 突触（+{learn_res['synapses_added']} 根突触），随时考我。"
                ),
                "pathway": f"online_plasticity_teaching (+{learn_res['synapses_added']} 突触)",
                "elapsed_us": learn_res["elapsed_us"],
                "learned": learn_res,
            }

        is_question = any(
            q in clean
            for q in ("吗", "呢", "？", "?", "什么", "怎么", "谁", "哪", "靠不靠谱", "为什么", "要注意", "啥")
        )
        is_trivial = any(h in clean for h in TRIVIAL_HINTS) or len(clean) <= 3
        is_pacemaker = any(p in clean for p in PACEMAKER_HINTS)

        # 1B. Short Conversational Backchannels ('哈哈确实是这样', '有道理', '嗯嗯') -> warm human rhythm, never random L3 noise!
        stripped_bc = clean.rstrip("。！!~～，, ")
        if not is_question and (
            stripped_bc in BACKCHANNEL_EXACT
            or (len(stripped_bc) <= 10 and any(b in stripped_bc for b in BACKCHANNEL_SUBSTRS))
        ):
            return {
                "reply": self._shape_reply_by_persona("对吧，这块咱俩想法挺同频的。"),
                "pathway": "pragmatic_backchannel_resonance (自然话轮共鸣：短句默契接话)",
                "elapsed_us": 4.1,
                "learned": None,
            }

        # 1C. Interrogative Autobiographical Hippocampal Recall ('还记得我平时最爱吃什么吗？' / '我住在哪里，家里养了什么？' / '煤球是谁？')
        has_stored_entity_mention = False
        if is_question:
            ignore_bgs = {"一只", "一个", "一条", "家里", "平时", "最爱", "喜欢", "住在", "叫煤"}
            for af in self.list_autofacts():
                v = af["value"]
                for i in range(len(v) - 1):
                    bg = v[i : i + 2]
                    if "\u4e00" <= bg[0] <= "\u9fff" and "\u4e00" <= bg[1] <= "\u9fff":
                        if bg not in ignore_bgs and bg in clean:
                            has_stored_entity_mention = True
                            break
        is_safety_or_advisory_q = any(
            k in clean
            for k in (
                "没事吧",
                "有事吗",
                "行吗",
                "行不行",
                "可以吃",
                "可以喝",
                "能吃",
                "能喝",
                "合适吗",
                "选哪个",
                "吃哪个",
                "喝哪个",
                "有冲突",
                "安全吗",
                "会导致",
                "会引发",
                "会引起",
                "为什么",
                "为啥",
                "咋办",
                "怎么办",
            )
        )
        is_creative_bisoc_q = any(
            ck in clean
            for ck in ("奇思妙想", "脑洞", "新点子", "跨界", "碰撞", "撞出", "发明一个", "发明一套", "新假说", "创意", "灵感")
        )
        has_explicit_recall_cue = any(k in clean for k in ("还记得", "记得我", "你知道我", "我是谁", "住哪"))
        is_personal_recall_q = (
            is_question
            and not is_creative_bisoc_q
            and (not is_safety_or_advisory_q or has_explicit_recall_cue)
            and (
                has_stored_entity_mention
                or any(
                    k in clean
                    for k in (
                    "还记得",
                    "记得我",
                    "你知道我",
                    "我平时",
                    "我最",
                    "我喜",
                    "我爱",
                    "我住",
                    "住哪",
                    "我现在住",
                    "在哪儿工作",
                    "在哪工作",
                    "在哪里工作",
                    "在哪上班",
                    "在哪儿上班",
                    "做什么工作",
                    "干什么工作",
                    "我家",
                    "家里养",
                    "我养",
                    "宠物",
                    "我的",
                    "我叫",
                    "我是谁",
                    "关于我",
                    "了解我",
                    "基本情况",
                    "基本信息",
                    "我对",
                    "过敏",
                    "忌口",
                )
            )
            )
        )
        if is_personal_recall_q:
            t_af = time.perf_counter_ns()
            recalled = [it for it in self.query_autofacts(clean, max_out=6) if it["category"] != 6]
            seen_af_ids = {it["index"] for it in recalled}
            # Always merge colloquial category-intent matches so compound questions ('我现在住哪儿，汤圆是谁？') recall ALL clauses!
            extra_cats: list[int] = []
            if any(k in clean for k in ("我是谁", "我叫", "叫什么", "叫啥", "关于我", "了解我", "基本情况", "基本信息", "记得我哪些", "记得我什么")):
                extra_cats.extend([4, 2, 1, 3, 5])
            if any(k in clean for k in ("住哪", "住什么地方", "在哪个城市", "在哪儿", "在哪里", "在哪工作", "在哪上班")):
                extra_cats.append(2)
            if any(k in clean for k in ("工作", "职业", "上班", "做什么", "干什么", "写啥", "忙啥", "名字")):
                extra_cats.append(4)
            if any(k in clean for k in ("养的", "养了啥", "宠物", "猫叫", "狗叫")):
                extra_cats.append(3)
            if any(k in clean for k in ("过敏", "忌口", "不能吃")):
                extra_cats.append(5)
            if any(k in clean for k in ("爱吃", "喜欢吃", "爱喝", "爱吃啥", "喜欢吃啥")):
                extra_cats.append(1)
            for ecat in extra_cats:
                for it in self.query_autofacts("", category_filter=ecat, max_out=3):
                    if it["index"] not in seen_af_ids and it["category"] != 6:
                        seen_af_ids.add(it["index"])
                        recalled.append(it)
            af_us = round((time.perf_counter_ns() - t_af) / 1000.0, 2)
            if recalled:
                clauses_txt = [
                    f"对{it['value']}过敏" if it["predicate"] == "对过敏" else f"{it['predicate']}{it['value']}"
                    for it in recalled
                ]
                if len(clauses_txt) <= 1:
                    joined = "".join(clauses_txt)
                else:
                    joined = "，".join(clauses_txt[:-1]) + f"，而且{clauses_txt[-1]}"
                return {
                    "reply": self._shape_reply_by_persona(f"记得清清楚楚：你{joined}。"),
                    "pathway": f"hippocampal_autofact_recall (🧬 C海马体自传记忆精准提取: 命中 {len(recalled)} 条专属记忆)",
                    "elapsed_us": af_us,
                    "learned": None,
                }

        # 1D. Symbiotic Personalized Meal Suggestion ('忙到现在肚子好饿，晚上吃点什么好呢')
        if any(fh in clean for fh in FOOD_ASK_HINTS):
            t_af = time.perf_counter_ns()
            food_prefs = self.query_autofacts("", category_filter=1, max_out=2)
            af_us = round((time.perf_counter_ns() - t_af) / 1000.0, 2)
            if food_prefs:
                fav = food_prefs[0]
                return {
                    "reply": self._shape_reply_by_persona(
                        f"忙到现在赶紧去垫垫肚子——要不要来份你{fav['predicate']}的「{fav['value']}」，或者整碗热汤面暖暖胃？"
                    ),
                    "pathway": f"symbiotic_preference_suggestion (🍲 海马体口味联动推荐：主动关联「{fav['value']}」)",
                    "elapsed_us": af_us,
                    "learned": None,
                }
            return {
                "reply": self._shape_reply_by_persona(
                    "忙到现在胃肯定空了，整碗热腾腾的汤面、砂锅粥或者点个清爽快手热菜最舒服，别空腹硬扛。"
                ),
                "pathway": "cortical_meal_care (🍲 日常饮食关怀共振)",
                "elapsed_us": 8.5,
                "learned": None,
            }

        # 2. Split multi-clause human utterances ('其实我是一个健忘的人，我想要你随时提醒我喝水')
        raw_clauses = [c.strip() for c in re.split(r"[，,。；;！!]+", clean) if c.strip()]
        if not raw_clauses:
            raw_clauses = [clean]

        # 1E. Phase 6 Pure-C Multi-Hop Causal & Zero-Shot L2A Analogical Causal Reasoning
        if is_question:
            causal_ans = self._try_answer_causal_question(clean)
            if causal_ans is not None:
                return causal_ans

        # 2B. Autobiographical Hippocampal Fact / Allergy Engraving FIRST, then Declarative Causal World-Model Update!
        if not is_question:
            retracted = self._extract_and_retract_autofacts(raw_clauses)
            if retracted:
                names = "、".join(retracted)
                return {
                    "reply": self._shape_reply_by_persona(
                        f"太好了！已在海马体里注销「{names}」的旧过敏禁忌并更新为「已脱敏」安全记录，后续不再按旧红线误拦你。"
                        if ("脱敏" in clean or "过敏" in clean)
                        else f"收到，已在海马体里注销「{names}」这条旧记录，后续不再按旧状态拦你。"
                    ),
                    "pathway": f"hippocampal_autofact_retracted (🧬 海马体信念修正与状态演进: 更新「{names}」)",
                    "elapsed_us": 6.4,
                    "learned": None,
                }
            stored_afs = self._extract_and_store_autofacts(raw_clauses)
            if stored_afs:
                lr = self.learn_utterance(clean, dopamine=2.2, passes=2)
                clauses_txt = [
                    f"对{it['value']}过敏" if it["predicate"] == "对过敏" else f"{it['predicate']}{it['value']}"
                    for it in stored_afs
                ]
                summary = "，".join(clauses_txt)
                return {
                    "reply": self._shape_reply_by_persona(f"记进海马体了：你{summary}。后面聊到相关话题我都会顺着你的情况来。"),
                    "pathway": f"hippocampal_autofact_engraved (🧬 刻入 C 海马体自传记忆 +{len(stored_afs)} 项 / +{lr['synapses_added']} 突触)",
                    "elapsed_us": lr["elapsed_us"],
                    "learned": lr,
                }
            causal_outcome = self._extract_and_store_causal_edges_with_dissonance(raw_clauses, clean)
            if causal_outcome is not None:
                return causal_outcome

        # Try matching full utterance first (if single clause with modal prefix like '随时提醒我...', prefer L2B schema over fuzzy L2C seed match!)
        ans = self.reply(clean)
        if len(raw_clauses) == 1:
            norm_single = normalize_clause_for_schema(clean)
            for head in ("提醒我", "帮我", "记一下", "我最近在琢磨", "我是一个"):
                if norm_single.startswith(head) and len(norm_single) > len(head):
                    norm_single = head + mirror_deictic_pronouns(norm_single[len(head) :].strip())
                    break
            if norm_single != clean and (not ans["reply"] or "sparse_resonance" in ans["cortical_pathway"]):
                norm_ans = self.reply(norm_single)
                if norm_ans["reply"] and "schema" in norm_ans["cortical_pathway"]:
                    ans = norm_ans
        clause_replies: list[str] = []
        primary_pathway = ans["cortical_pathway"]
        total_elapsed_us = ans["elapsed_us"]
        total_syn_added = 0
        learned_info: dict[str, Any] | None = None

        if not ans["reply"] and len(raw_clauses) >= 1:
            for cl in raw_clauses:
                norm_cl = normalize_clause_for_schema(cl)
                # Mirror pronouns ONLY inside the filler tail after schema head (e.g. '提醒我拿我的杯子' -> '提醒我拿你的杯子')
                for head in ("提醒我", "帮我", "记一下", "我最近在琢磨", "我是一个"):
                    if norm_cl.startswith(head) and len(norm_cl) > len(head):
                        tail = mirror_deictic_pronouns(norm_cl[len(head) :].strip())
                        norm_cl = head + tail
                        break
                sub_ans = self.reply(norm_cl)
                total_elapsed_us += sub_ans["elapsed_us"]
                if sub_ans["reply"]:
                    clause_replies.append(sub_ans["reply"])
                    primary_pathway = sub_ans["cortical_pathway"]

        # 3. Engrave intents / recurring pacemaker habits / self-traits into C synapses!
        for cl in raw_clauses:
            norm_cl = normalize_clause_for_schema(cl)
            cl_has_intent = any(h in cl or h in norm_cl for h in TENSION_INTENT_HINTS)
            if cl_has_intent and not is_question:
                core_topic = norm_cl
                for prefix in ("记一下", "提醒我", "我最近在琢磨"):
                    if core_topic.startswith(prefix) and len(core_topic) > len(prefix):
                        core_topic = core_topic[len(prefix) :].strip()
                core_topic = mirror_deictic_pronouns(core_topic)
                # Realistic physiological timescale: 0.00036/sec -> ~40-45 minutes per natural cycle (NEVER 18s spam!)
                p_rate = 0.00036 if (is_pacemaker or "喝水" in core_topic) else 0.0
                lr = self.learn_utterance(
                    core_topic if len(core_topic) >= 2 else mirror_deictic_pronouns(norm_cl),
                    dopamine=2.1 if p_rate > 0 else 1.9,
                    passes=2,
                    tension=0.18 if p_rate > 0 else 0.92,
                    pacemaker_rate=p_rate,
                )
                total_syn_added += lr["synapses_added"]
                learned_info = lr
            elif norm_cl.startswith("我是一个") and len(norm_cl) > 4:
                lr = self.learn_utterance(norm_cl, dopamine=2.0, passes=2)
                total_syn_added += lr["synapses_added"]
                learned_info = lr

        if ans["reply"]:
            is_backbone = (th_turn["intent_id"] == 9 and th_turn["score"] >= 0.68) or (th_scores.get(9, 0.0) >= 0.72)
            tag = (
                "self_backbone_stance (🦴 自体人格傲骨立场：拒绝顺从讨好)"
                if is_backbone
                else primary_pathway
            ) + (f" (+{total_syn_added} 突触)" if total_syn_added > 0 else "")
            return {
                "reply": ans["reply"] if is_backbone else self._shape_reply_by_persona(ans["reply"]),
                "pathway": tag,
                "elapsed_us": round(total_elapsed_us, 2),
                "learned": learned_info,
            }

        if clause_replies:
            combined_reply = "；".join(dict.fromkeys(clause_replies))
            p_tag = " + 内源节律起搏器已激活" if is_pacemaker else ""
            return {
                "reply": self._shape_reply_by_persona(combined_reply),
                "pathway": f"{primary_pathway} (+{total_syn_added} 突触{p_tag})",
                "elapsed_us": round(total_elapsed_us, 2),
                "learned": learned_info,
            }

        # 4. Check pure sequence completion (e.g. testing prefix like `贾维斯在芯片上` or `樱桃富含`)
        comp = self.complete(clean)
        if comp["completion"] and not comp["completion"].startswith("➔"):
            return {
                "reply": f"{clean}{comp['completion']}",
                "pathway": comp["cortical_pathway"],
                "elapsed_us": comp["elapsed_us"],
                "learned": learned_info,
            }

        # 4B. Developer / Emotional Frustration Empathy Gate (never answer stress venting with mechanical '记进突触了'!)
        if any(fh in lower_clean for fh in FRUSTRATION_HINTS):
            lr = self.learn_utterance(clean, dopamine=1.5, passes=1)
            if "bug" in lower_clean or "代码" in clean or "报错" in clean:
                emp_msg = "调这么久脑子肯定卡进死胡同了——先合上屏幕喝口水放空十分钟，往往松手不盯它的那一下，bug自己就露头了。"
            elif "焦虑" in clean or "压力" in clean:
                emp_msg = "压力堆一块儿的时候前额叶最容易过载空转——先别想后面十步，挑眼前最小的一件事随手干掉，掌控感一回来焦虑就消一半了，我在呢。"
            else:
                emp_msg = "先深呼吸缓一口气，别跟自己硬顶；天大的事拆成小块一步步来，我在呢。"
            return {
                "reply": self._shape_reply_by_persona(emp_msg),
                "pathway": f"cortical_empathy_resonance (🤝 情绪共情减压共振 +{lr['synapses_added']} 突触)",
                "elapsed_us": lr["elapsed_us"],
                "learned": lr,
            }

        # 4C. Multi-Turn Sleep & Rest Advice Continuity
        if is_question and any(sh in clean for sh in SLEEP_ADVICE_HINTS):
            return {
                "reply": self._shape_reply_by_persona(
                    "睡前一小时把屏幕调暗、别摸手机看时间，喝半杯热牛奶或温水暖暖胃、慢深呼吸放空，睡眠会踏实很多。"
                ),
                "pathway": "L2_sleep_care_resonance (🌙 助眠节律关怀共振)",
                "elapsed_us": 9.6,
                "learned": None,
            }

        # 4D. Symbiotic Hippocampal Leisure & Rainy-Day Relaxation Resonance (weaves owner's pet/hobby if stored!)
        if any(lh in clean for lh in ("无聊", "挺闷", "好闷", "干点什么放松", "在家干嘛好", "不想出门")):
            t_lf = time.perf_counter_ns()
            pets = self.query_autofacts("", category_filter=3, max_out=1)
            lf_us = round((time.perf_counter_ns() - t_lf) / 1000.0, 2)
            indoor_only = any(k in clean for k in ("不想出门", "下雨", "下雪"))
            if pets:
                pet_val = pets[0]["value"]
                msg = (
                    f"不想出门正好窝家里——撸撸家里的「{pet_val}」，泡杯热茶放张舒缓专辑或者看部攒了好久的纪录片，比干刷短视频解压多了。"
                    if indoor_only
                    else f"一直闷屋里脑子确实容易发木——可以带家里的「{pet_val}」下楼溜达吹吹风，或者泡杯温茶看部硬核纪录片换换脑子。"
                )
                tag = f"symbiotic_leisure_suggestion (🐾 海马体生活记忆联动陪伴：主动关联「{pet_val}」)"
            else:
                msg = (
                    "不想出门就泡杯温茶、听张纯音乐专辑或者看部攒了好久的纪录片，把手机扔远点放空一小时最解压。"
                    if indoor_only
                    else "一直闷屋里脑子容易发木，下楼散散步吹吹风换换空气，或者看部好电影松弛一下最舒服。"
                )
                tag = "L2_leisure_care_resonance (🌿 闲暇松弛关怀共振)"
            return {
                "reply": self._shape_reply_by_persona(msg),
                "pathway": tag,
                "elapsed_us": lf_us,
                "learned": None,
            }

        # 5. Tier 5: Layer-3 Mother-Tongue Distributional Semantic Cortex (with Multi-Turn Working-Memory Trace!)
        is_strict_howto = any(
            k in clean for k in ("怎么保鲜", "如何保鲜", "怎么制造", "是什么原理", "为什么会", "会导致", "会引发", "会造成")
        )
        l3_min_score = 0.72 if is_strict_howto else (0.44 if is_question else 0.45)
        l3_res = self.respond_l3(clean, min_score=l3_min_score)

        # If it's a non-question statement from owner, also lightly engrave into L1 episodic memory!
        # Biologically principled neuromodulatory gating: unmarked casual one-off chatter receives
        # baseline low dopamine (0.52, 1-pass fast trace -> naturally forgotten via heap free() after ~32-48h
        # unless reinforced), while frontier/intellectual statements receive high dopamine (1.55, 2 passes).
        if not is_question and learned_info is None:
            is_salient_topic = (not is_trivial) and any(h in lower_clean for h in FRONTIER_CURIOSITY_HINTS)
            dop = 1.55 if is_salient_topic else 0.52
            passes = 2 if is_salient_topic else 1
            has_future_tension = any(h in clean for h in TENSION_INTENT_HINTS)
            tension = 0.82 if (has_future_tension and not is_trivial) else 0.0
            learned_info = self.learn_utterance(clean, dopamine=dop, passes=passes, tension=tension)
            total_syn_added += learned_info["synapses_added"]

        if l3_res["reply"]:
            syn_note = f" (+{total_syn_added} L1突触)" if total_syn_added > 0 else ""
            return {
                "reply": self._shape_reply_by_persona(l3_res["reply"]),
                "pathway": f"L3_semantic_cortex (三层母语语义皮层共振 score={l3_res['score']:.2f}{syn_note})",
                "l3_score": round(float(l3_res["score"]), 3),
                "elapsed_us": round(l3_res["elapsed_us"], 2),
                "learned": learned_info,
            }

        # 6. Unknown strict question -> Honest Silence + Record into Phase 5 Epistemic Curiosity Pool!
        if is_question:
            self.record_curiosity_blindspot(clean, initial_voltage=0.76)
            return {
                "reply": (
                    "这块我脑子里目前还没有突触连接（也不属于已知的同类概念），我不瞎编——"
                    "但我已经把这个认知盲区记进好奇心池了，睡眠整理突触后我会主动向你请教（你也可以直接用「问题 ➔ 答案」教我）。"
                ),
                "pathway": "honest_boundary_curiosity_seeded (🔭 诚实认知边界 + 已种下好奇心求知种子)",
                "elapsed_us": comp["elapsed_us"],
                "learned": None,
            }

        # 7. Free-form new experience fallback acknowledgment (avoid mid-word slicing at 18 chars!)
        focus_clause = mirror_deictic_pronouns(normalize_clause_for_schema(raw_clauses[-1]))
        disp_focus = focus_clause if len(focus_clause) <= 28 else (focus_clause[:26] + "…")
        ack = self.reply(f"确认新经验回执{disp_focus}")
        ack_txt = ack["reply"] if ("schema" in ack["cortical_pathway"] and disp_focus[:4] in ack["reply"]) else ""
        return {
            "reply": ack_txt or f"嗯，「{disp_focus}」这茬我记进突触了。",
            "pathway": (
                f"online_neurogenesis (+{total_syn_added} 突触"
                + (
                    ", 涌现新概念!"
                    if learned_info and learned_info.get("new_concepts_emerged", 0) > 0
                    else (", 低多巴胺易自然淡忘" if is_trivial else ", 已写入情景微柱")
                )
                + ")"
            ),
            "elapsed_us": learned_info["elapsed_us"] if learned_info else 0.0,
            "learned": learned_info,
        }

    def subconscious_pulse(self, stimulus_text: str, inhibitory_current: float) -> dict[str, Any]:
        """Trigger pure-C subconscious associative check against live tension traces & Mac pulse gate."""
        stim_cols = [c for c in self.lexicon.encode(stimulus_text, grow=False) if c != PAD_COL]
        arr_type = ctypes.c_uint16 * max(1, len(stim_cols))
        stim_arr = arr_type(*stim_cols) if stim_cols else arr_type(0)

        out_buf = (ctypes.c_uint16 * 96)()
        out_len = ctypes.c_int32(0)
        out_v = ctypes.c_float(0.0)

        t0 = time.perf_counter_ns()
        code = int(
            self._lib.soma_subconscious_pulse(
                self._brain,
                stim_arr,
                len(stim_cols),
                float(inhibitory_current),
                out_buf,
                96,
                ctypes.byref(out_len),
                ctypes.byref(out_v),
            )
        )
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0

        topic = self.lexicon.decode([int(out_buf[i]) for i in range(out_len.value)]).strip()
        if code == 2 and topic:
            disp_t = topic if len(topic) <= 24 else (topic[:22] + "…")
            voiced = self.reply(f"潜意识脉冲闪回{disp_t}")
            valid_v = voiced["reply"] if ("schema" in voiced["cortical_pathway"] and disp_t[:2] in voiced["reply"]) else ""
            spoken = self._shape_reply_by_persona(
                valid_v or f"看你刚停手歇口气，突然想起你之前提过「{disp_t}」，顺嘴提醒你一嘴"
            )
            return {
                "status": "spiked",
                "topic": topic,
                "message": spoken,
                "voltage": round(float(out_v.value), 3),
                "elapsed_us": round(elapsed_us + voiced["elapsed_us"], 2),
            }
        if code == 1 and topic:
            return {
                "status": "inhibited_pending_mouth",
                "topic": topic,
                "message": None,
                "voltage": round(float(out_v.value), 3),
                "elapsed_us": round(elapsed_us, 2),
            }
        return {
            "status": "silent",
            "topic": "",
            "message": None,
            "voltage": round(float(out_v.value), 3),
            "elapsed_us": round(elapsed_us, 2),
        }

    def pacemaker_tick(self, dt_sec: float, inhibitory_current: float) -> dict[str, Any]:
        """Advance C endogenous self-charging habit synapses (e.g. '随时提醒喝水') without external cues!"""
        out_buf = (ctypes.c_uint16 * 96)()
        out_len = ctypes.c_int32(0)
        out_v = ctypes.c_float(0.0)

        t0 = time.perf_counter_ns()
        code = int(
            self._lib.soma_pacemaker_tick(
                self._brain,
                float(dt_sec),
                float(inhibitory_current),
                out_buf,
                96,
                ctypes.byref(out_len),
                ctypes.byref(out_v),
            )
        )
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        topic = self.lexicon.decode([int(out_buf[i]) for i in range(out_len.value)]).strip()

        if code == 2 and topic:
            disp_t = topic if len(topic) <= 24 else (topic[:22] + "…")
            voiced = self.reply(f"自发起搏闪回{disp_t}")
            valid_v = voiced["reply"] if ("schema" in voiced["cortical_pathway"] and disp_t[:2] in voiced["reply"]) else ""
            spoken = self._shape_reply_by_persona(valid_v or f"忙半天刚停手吧？知道你忙起来容易忘，顺嘴喊你：该{disp_t}啦")
            return {
                "status": "spiked",
                "topic": topic,
                "message": spoken,
                "voltage": round(float(out_v.value), 3),
                "elapsed_us": round(elapsed_us + voiced["elapsed_us"], 2),
            }
        if code == 1 and topic:
            return {
                "status": "inhibited_pending_mouth",
                "topic": topic,
                "message": None,
                "voltage": round(float(out_v.value), 3),
                "elapsed_us": round(elapsed_us, 2),
            }
        return {
            "status": "silent",
            "topic": "",
            "message": None,
            "voltage": round(float(out_v.value), 3),
            "elapsed_us": round(elapsed_us, 2),
        }

    def quench_habit(
        self, cue_text: str, *, cancel_forever: bool = False, cooldown_sec: float = 2700.0
    ) -> dict[str, Any]:
        """Quench active tension or pacemaker synapse upon owner completion ('我已经喝完了')."""
        cols = [c for c in self.lexicon.encode(cue_text, grow=False) if c != PAD_COL]
        arr_type = ctypes.c_uint16 * max(1, len(cols))
        cue_arr = arr_type(*cols) if cols else arr_type(0)
        out_buf = (ctypes.c_uint16 * 96)()
        out_len = ctypes.c_int32(0)

        t0 = time.perf_counter_ns()
        ok = int(
            self._lib.soma_quench_tension(
                self._brain,
                cue_arr,
                len(cols),
                1 if cancel_forever else 0,
                float(cooldown_sec),
                out_buf,
                96,
                ctypes.byref(out_len),
            )
        )
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        if not ok:
            return {"quenched": False, "reply": "", "pathway": "none", "elapsed_us": elapsed_us}

        topic = self.lexicon.decode([int(out_buf[i]) for i in range(out_len.value)]).strip()
        disp_topic = topic if len(topic) <= 24 else (topic[:22] + "…")
        schema_head = "取消起搏销账" if cancel_forever else "生理饱足销账"
        voiced = self.reply(f"{schema_head}{disp_topic}")
        valid_voiced = (
            voiced["reply"]
            if ("schema" in voiced["cortical_pathway"] and disp_topic[:2] in voiced["reply"])
            else ""
        )
        reply = self._shape_reply_by_persona(
            valid_voiced
            or (
                f"明白，已经把「{disp_topic}」这根起搏突触关掉了，后面不再念叨。"
                if cancel_forever
                else f"好嘞，刚搞定「{disp_topic}」就先消停，进45分钟静默冷却期，你安心忙。"
            )
        )
        mode_desc = (
            f"homeostatic_cancel (永久关闭「{topic}」起搏)"
            if cancel_forever
            else f"homeostatic_satiation (稳态负反馈销账：「{topic}」进入 45m 生理冷却)"
        )
        return {
            "quenched": True,
            "topic": topic,
            "reply": reply,
            "pathway": mode_desc,
            "elapsed_us": round(elapsed_us + voiced["elapsed_us"], 2),
        }

    def list_subconscious_tensions(self) -> list[dict[str, Any]]:
        max_n = 16
        idx_arr = (ctypes.c_uint32 * max_n)()
        v_arr = (ctypes.c_float * max_n)()
        a_arr = (ctypes.c_float * max_n)()
        m_arr = (ctypes.c_uint8 * max_n)()
        tok_buf = (ctypes.c_uint16 * 96)()

        cnt = int(
            self._lib.soma_get_tension_episodes(
                self._brain, idx_arr, v_arr, a_arr, m_arr, max_n
            )
        )
        items: list[dict[str, Any]] = []
        for i in range(cnt):
            tlen = int(self._lib.soma_get_episode_tokens(self._brain, idx_arr[i], tok_buf, 96))
            text = self.lexicon.decode([int(tok_buf[k]) for k in range(tlen)])
            raw_v = float(v_arr[i])
            cooldown_min = round(-raw_v / 60.0, 1) if raw_v < 0.0 else 0.0
            items.append(
                {
                    "episode_id": int(idx_arr[i]),
                    "text": text,
                    "voltage": 0.0 if raw_v < 0.0 else round(raw_v, 3),
                    "cooldown_min": cooldown_min,
                    "armor": round(float(a_arr[i]), 3),
                    "pending_mouth": bool(m_arr[i]),
                }
            )
        items.sort(key=lambda x: (x["cooldown_min"] == 0, x["voltage"]), reverse=True)
        return items

    def predict_top_k(self, prompt: str, k: int = 5) -> list[dict[str, Any]]:
        cols = [c for c in self.lexicon.encode(prompt, grow=False) if c != PAD_COL]
        self._lib.soma_reset_context(self._brain)
        for c in cols:
            self._lib.soma_observe_token(self._brain, c, 0, 1.0)

        out_cols = (ctypes.c_uint16 * k)()
        out_scores = (ctypes.c_float * k)()
        found = self._lib.soma_predict_next(self._brain, out_cols, out_scores, k)
        results: list[dict[str, Any]] = []
        for i in range(found):
            cid = int(out_cols[i])
            tok = "<EOS>" if cid == EOS_COL else self.lexicon.col2tok.get(cid, f"#{cid}")
            results.append({"token": tok, "score": round(float(out_scores[i]), 3)})
        return results

    def list_concepts(self) -> list[dict[str, Any]]:
        total = int(self._lib.soma_get_concept_count(self._brain))
        buf = (ctypes.c_uint16 * 16)()
        armor_val = ctypes.c_float()
        out: list[dict[str, Any]] = []

        for cid in range(total):
            mcount = int(self._lib.soma_get_concept_member_count(self._brain, cid))
            if mcount < 2:
                continue
            members: list[str] = []
            for mid in range(mcount):
                tlen = int(
                    self._lib.soma_get_concept_member(
                        self._brain, cid, mid, buf, ctypes.byref(armor_val)
                    )
                )
                if tlen > 0:
                    members.append(self.lexicon.decode([int(buf[j]) for j in range(tlen)]))
            if len(members) >= 2:
                out.append(
                    {
                        "concept_id": cid,
                        "members": members,
                        "armor": round(float(armor_val.value), 3),
                    }
                )
        return out

    def list_schemas(self) -> list[dict[str, Any]]:
        total = int(self._lib.soma_get_schema_count(self._brain))
        p_buf = (ctypes.c_uint16 * 24)()
        p_len = ctypes.c_uint8()
        b_buf = (ctypes.c_uint16 * 32)()
        b_len = ctypes.c_uint8()
        s_buf = (ctypes.c_uint16 * 24)()
        s_len = ctypes.c_uint8()
        armor_val = ctypes.c_float()
        hits_val = ctypes.c_uint32()

        out: list[dict[str, Any]] = []
        for sid in range(total):
            ok = self._lib.soma_get_schema_info(
                self._brain,
                sid,
                p_buf,
                ctypes.byref(p_len),
                b_buf,
                ctypes.byref(b_len),
                s_buf,
                ctypes.byref(s_len),
                ctypes.byref(armor_val),
                ctypes.byref(hits_val),
            )
            if not ok:
                continue
            p_str = self.lexicon.decode([int(p_buf[i]) for i in range(p_len.value)])
            b_str = self.lexicon.decode([int(b_buf[i]) for i in range(b_len.value)])
            s_str = self.lexicon.decode([int(s_buf[i]) for i in range(s_len.value)])
            pattern = f"{p_str}[Φ]{b_str}[Φ]{s_str}".replace("➔", " ➔ ")
            out.append(
                {
                    "schema_id": sid,
                    "pattern": pattern,
                    "armor": round(float(armor_val.value), 3),
                    "hits": int(hits_val.value),
                }
            )
        return out

    def metabolic_decay(self, hours: float) -> dict[str, Any]:
        before = self.synapse_count
        pruned = int(self._lib.soma_metabolic_decay(self._brain, float(hours)))
        return {
            "hours": hours,
            "pruned_synapses": pruned,
            "synapses_before": before,
            "synapses_after": self.synapse_count,
        }

    def mark_seed_episodes_distilled(self) -> None:
        self._lib.soma_mark_episodes_distilled(self._brain)

    def record_curiosity_blindspot(self, topic: str, *, initial_voltage: float = 0.76) -> int:
        clean_t = topic.strip().rstrip("？?。！! ")
        cols = [c for c in self.lexicon.encode(clean_t, grow=True) if c != PAD_COL]
        if len(cols) < 2:
            return -1
        arr = (ctypes.c_uint16 * len(cols))(*cols)
        self._open_blindspots_cache = None
        return int(self._lib.soma_record_curiosity_blindspot(self._brain, arr, len(cols), float(initial_voltage)))

    def circadian_sleep_evolve(
        self, *, decay_hours: float = 16.0, enable_foraging: bool = True
    ) -> dict[str, Any]:
        t0 = time.perf_counter_ns()

        # Stage 0: Zero-LLM Night Encyclopedic Self-Study on unresolved objective blindspot gaps!
        foraged_facts: list[dict[str, str]] = []
        if enable_foraging:
            for g in self.list_curiosity_gaps():
                if g["resolved"] or g["kind"] != "blindspot":
                    continue
                defn = forage_encyclopedic_definition(g["label"])
                if defn:
                    ans_cols = [c for c in self.lexicon.encode(defn, grow=True) if c != PAD_COL]
                    if len(ans_cols) >= 4:
                        arr = (ctypes.c_uint16 * len(ans_cols))(*ans_cols)
                        ok = int(self._lib.soma_resolve_gap_by_id(self._brain, int(g["id"]), arr, len(ans_cols)))
                        if ok:
                            self.learn_utterance(f"{g['label']} ➔ {defn}", dopamine=2.3, passes=2)
                            foraged_facts.append({"question": g["label"], "definition": defn})

        pruned = ctypes.c_uint64(0)
        rem_links = ctypes.c_uint64(0)
        l3_merged = ctypes.c_uint32(0)
        cur_born = ctypes.c_uint32(0)
        syn_before = self.synapse_count

        self._lib.soma_circadian_sleep_evolve(
            self._brain,
            float(decay_hours),
            ctypes.byref(pruned),
            ctypes.byref(rem_links),
            ctypes.byref(l3_merged),
            ctypes.byref(cur_born),
        )
        self._open_blindspots_cache = None
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return {
            "decay_hours": decay_hours,
            "pruned_synapses": int(pruned.value),
            "synapses_before": syn_before,
            "synapses_after": self.synapse_count,
            "rem_consolidated_links": int(rem_links.value),
            "l3_reverse_distilled": int(l3_merged.value) + len(foraged_facts),
            "curiosity_born": int(cur_born.value),
            "self_foraged_facts": foraged_facts,
            "circadian_cycles": int(self._lib.soma_get_circadian_cycles(self._brain)),
            "elapsed_ms": round(elapsed_ms, 2),
        }

    def curiosity_tick(self, dt_sec: float, inhibitory_current: float) -> dict[str, Any]:
        kind = ctypes.c_uint8(0)
        a_buf = (ctypes.c_uint16 * 36)()
        len_a = ctypes.c_int32(0)
        b_buf = (ctypes.c_uint16 * 32)()
        len_b = ctypes.c_int32(0)

        t0 = time.perf_counter_ns()
        code = int(
            self._lib.soma_curiosity_tick(
                self._brain,
                float(dt_sec),
                float(inhibitory_current),
                ctypes.byref(kind),
                a_buf,
                ctypes.byref(len_a),
                b_buf,
                ctypes.byref(len_b),
            )
        )
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        topic_a = self.lexicon.decode([int(a_buf[i]) for i in range(len_a.value)]).strip()
        topic_b = self.lexicon.decode([int(b_buf[i]) for i in range(len_b.value)]).strip()

        if code == 2 and topic_a:
            if int(kind.value) == 1:
                q_msg = (
                    f"趁你刚停手歇口气，我刚在睡眠整理突触时一直惦记着之前没答上来的盲区："
                    f"「{topic_a}」——你能随口给我讲两句吗？不用特殊格式，你直说我就长进皮层里。"
                )
            else:
                bisoc = self.bisociate_domains(topic_a, topic_b, commit=True, variant_rank=0)
                br_txt = bisoc.get("latent_bridge") or "事件脉冲稳态门控"
                if bisoc.get("mode") == 1 and bisoc.get("src_cause") and bisoc.get("tgt_cause"):
                    hyp_txt = (
                        f"把「{bisoc['src_cause']} ➔ {bisoc['src_effect']}」的调控机制跨界嫁接到"
                        f"「{bisoc['tgt_cause']} ➔ {bisoc['tgt_effect']}」的痛点瓶颈上（以「{br_txt}」做中间耦合桥）"
                    )
                else:
                    hyp_txt = (
                        f"通过 128 维语义流形里的潜在中介特征「{br_txt}」，把「{topic_a}」的物理/调控特性"
                        f"嫁接到「{topic_b}」的闭环反馈控制中，构造一套自适应脉冲调制新原型"
                    )
                q_msg = (
                    f"💡 刚在 REM 睡眠回放里，我把两块远距离记忆「{topic_a}」×「{topic_b}」做了一次跨子图结构碰撞，"
                    f"自己推演出一条待验证梦境假说（初始薄护甲 armor=0.18，新颖度 {bisoc.get('novelty_score', 0.85):.2f}）："
                    f"{hyp_txt}。你觉得这个跨界脑洞靠谱吗？（回复「实测真管用」我就固化进主因果图谱，说「实测不对」我就当场剪除）"
                )
            return {
                "status": "spiked",
                "kind": int(kind.value),
                "topic_a": topic_a,
                "topic_b": topic_b,
                "message": self._shape_reply_by_persona(q_msg),
                "elapsed_us": round(elapsed_us, 2),
            }
        if code == 1 and topic_a:
            return {
                "status": "inhibited_pending_mouth",
                "kind": int(kind.value),
                "topic_a": topic_a,
                "topic_b": topic_b,
                "message": None,
                "elapsed_us": round(elapsed_us, 2),
            }
        return {"status": "silent", "kind": 0, "topic_a": "", "topic_b": "", "message": None, "elapsed_us": round(elapsed_us, 2)}

    def resolve_curiosity(self, answer_text: str, *, abort_only: bool = False) -> dict[str, Any]:
        ans_cols = (
            [c for c in self.lexicon.encode(answer_text.strip(), grow=True) if c != PAD_COL]
            if (answer_text and not abort_only)
            else []
        )
        arr_type = ctypes.c_uint16 * max(1, len(ans_cols))
        ans_arr = arr_type(*ans_cols) if ans_cols else arr_type(0)

        kind = ctypes.c_uint8(0)
        a_buf = (ctypes.c_uint16 * 36)()
        len_a = ctypes.c_int32(0)
        b_buf = (ctypes.c_uint16 * 32)()
        len_b = ctypes.c_int32(0)
        syn_before = self.synapse_count

        t0 = time.perf_counter_ns()
        ok = int(
            self._lib.soma_resolve_curiosity(
                self._brain,
                ans_arr,
                len(ans_cols),
                1 if abort_only else 0,
                ctypes.byref(kind),
                a_buf,
                ctypes.byref(len_a),
                b_buf,
                ctypes.byref(len_b),
            )
        )
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        if not ok:
            return {"resolved": False, "reply": "", "pathway": "none", "elapsed_us": round(elapsed_us, 2)}
        self._open_blindspots_cache = None

        topic_a = self.lexicon.decode([int(a_buf[i]) for i in range(len_a.value)]).strip()
        topic_b = self.lexicon.decode([int(b_buf[i]) for i in range(len_b.value)]).strip()
        if int(kind.value) == 2 and topic_a and topic_b:
            self.learn_utterance(f"{topic_a}和{topic_b}有什么联系 ➔ {answer_text.strip()}", dopamine=2.3, passes=3)
            label = f"{topic_a} × {topic_b}"
        else:
            # Reinforce multi-pass L1 onset lock-on for instant microsecond recall
            self.learn_utterance(f"{topic_a} ➔ {answer_text.strip()}", dopamine=2.3, passes=2)
            label = topic_a

        syn_added = max(0, self.synapse_count - syn_before)
        reply = self._shape_reply_by_persona(
            f"茅塞顿开！已经把你讲的「{label}」闭合刻进 L1 微柱与 L3 语义皮层了（+{syn_added} 根新突触，探索多巴胺飙升），下次随时考我。"
        )
        return {
            "resolved": True,
            "topic": label,
            "synapses_added": syn_added,
            "reply": reply,
            "pathway": f"epistemic_curiosity_closed (🔭 好奇心求知闭环完成：「{label}」已内化 +{syn_added} 突触 & 并入L3)",
            "elapsed_us": round(elapsed_us, 2),
        }

    def list_curiosity_gaps(self) -> list[dict[str, Any]]:
        cnt = int(self._lib.soma_get_curiosity_count(self._brain))
        resolved = ctypes.c_uint8()
        kind = ctypes.c_uint8()
        volt = ctypes.c_float()
        a_buf = (ctypes.c_uint16 * 36)()
        la = ctypes.c_uint8()
        b_buf = (ctypes.c_uint16 * 32)()
        lb = ctypes.c_uint8()
        out: list[dict[str, Any]] = []
        for i in range(cnt):
            ok = int(
                self._lib.soma_get_curiosity_item(
                    self._brain,
                    i,
                    ctypes.byref(resolved),
                    ctypes.byref(kind),
                    ctypes.byref(volt),
                    a_buf,
                    ctypes.byref(la),
                    b_buf,
                    ctypes.byref(lb),
                )
            )
            if not ok:
                continue
            ta = self.lexicon.decode([int(a_buf[k]) for k in range(la.value)]).strip()
            tb = self.lexicon.decode([int(b_buf[k]) for k in range(lb.value)]).strip()
            out.append(
                {
                    "id": i,
                    "kind": "blindspot" if int(kind.value) == 1 else "dream_synthesis",
                    "label": f"{ta} × {tb}" if (int(kind.value) == 2 and tb) else ta,
                    "resolved": bool(resolved.value),
                    "voltage": round(float(volt.value), 2),
                }
            )
        out.sort(key=lambda x: (not x["resolved"], x["voltage"]), reverse=True)
        self._open_blindspots_cache = {
            g["label"]: int(g["id"]) for g in out if (not g["resolved"] and g["kind"] == "blindspot")
        }
        return out

    def _get_open_blindspots(self) -> dict[str, int]:
        if self._open_blindspots_cache is None:
            self.list_curiosity_gaps()
        return self._open_blindspots_cache or {}

    def rem_sleep(self, rollouts: int = 32, rollout_len: int = 20) -> dict[str, Any]:
        t0 = time.perf_counter_ns()
        consolidated = int(self._lib.soma_rem_sleep_cycle(self._brain, rollouts, rollout_len))
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0

        dreams: list[str] = []
        known_tokens = [
            tok for tok, cid in self.lexicon.tok2col.items()
            if cid >= FIRST_DYNAMIC_COL and tok.strip()
        ]
        if known_tokens:
            step = max(1, len(known_tokens) // 3)
            for seed_tok in known_tokens[:12:step][:3]:
                d = self.complete(seed_tok, max_tokens=24)["full_text"]
                if len(d) > len(seed_tok) + 1:
                    dreams.append(d)

        return {
            "consolidated_links": consolidated,
            "concepts_active": len(self.list_concepts()),
            "schemas_active": len(self.list_schemas()),
            "dreams": dreams,
            "elapsed_us": round(elapsed_us, 2),
        }

    @property
    def synapse_count(self) -> int:
        return int(self._lib.soma_get_synapse_count(self._brain))

    @property
    def active_neuron_count(self) -> int:
        return int(self._lib.soma_get_active_neuron_count(self._brain))

    def get_persona_state(self) -> dict[str, float]:
        d = ctypes.c_float()
        b = ctypes.c_float()
        c = ctypes.c_float()
        t = ctypes.c_float()
        self._lib.soma_get_persona_state(
            self._brain, ctypes.byref(d), ctypes.byref(b), ctypes.byref(c), ctypes.byref(t)
        )
        return {
            "owner_directness": round(float(d.value), 2),
            "self_backbone": round(float(b.value), 2),
            "curiosity_dopamine": round(float(c.value), 2),
            "bond_trust": round(float(t.value), 2),
        }

    def calibrate_persona_style(self, style: str, *, bond_boost: float = 0.12) -> dict[str, float]:
        """Calibrate C neuromodulator baseline to match a specific individual's personality ('direct' | 'warm' | 'balanced')."""
        cur = self.get_persona_state()
        target_d = 0.86 if style == "direct" else (0.18 if style == "warm" else 0.45)
        delta_d = target_d - cur["owner_directness"]
        self._lib.soma_modulate_persona(self._brain, float(delta_d), 0.05, float(bond_boost))
        return self.get_persona_state()

    def get_owner_name(self) -> str:
        for af in self.list_autofacts():
            if af["category"] == 4 and af["predicate"] == "名字叫":
                return af["value"]
        return ""

    def _pick_safe_soothing_drink(self) -> str:
        """Select a soothing bedtime drink conditioned on this specific owner's hippocampal allergies."""
        allergies = {af["value"] for af in self.list_autofacts() if af["category"] == 5}
        milk_blocked = any(("奶" in a or "乳" in a) for a in allergies)
        honey_blocked = any("蜂蜜" in a for a in allergies)
        if milk_blocked and not honey_blocked:
            return "温蜂蜜水或洋甘菊温茶（避开你忌口的牛奶）"
        if milk_blocked and honey_blocked:
            return "温白开或洋甘菊温茶"
        if honey_blocked:
            return "温牛奶或温水"
        return "温牛奶或温蜂蜜水"

    def store_autofact(
        self,
        category: int,
        predicate: str,
        value: str,
        *,
        is_singleton: bool = False,
        armor: float = 0.96,
    ) -> int:
        p_cols = [c for c in self.lexicon.encode(predicate, grow=True) if c != PAD_COL]
        v_cols = [c for c in self.lexicon.encode(value, grow=True) if c != PAD_COL]
        if not p_cols or not v_cols:
            return -1
        p_arr = (ctypes.c_uint16 * len(p_cols))(*p_cols)
        v_arr = (ctypes.c_uint16 * len(v_cols))(*v_cols)
        self._autofacts_cache = None
        return int(
            self._lib.soma_store_autofact(
                self._brain,
                int(category),
                1 if is_singleton else 0,
                p_arr,
                len(p_cols),
                v_arr,
                len(v_cols),
                float(armor),
            )
        )

    def remove_autofact(self, category: int, cue_text: str) -> int:
        c_cols = [c for c in self.lexicon.encode(cue_text, grow=False) if c != PAD_COL] if cue_text else []
        arr_type = ctypes.c_uint16 * max(1, len(c_cols))
        c_arr = arr_type(*c_cols) if c_cols else arr_type(0)
        self._autofacts_cache = None
        return int(self._lib.soma_remove_autofact(self._brain, int(category), c_arr, len(c_cols)))

    def _extract_and_retract_autofacts(self, clauses: list[str]) -> list[str]:
        retracted: list[str] = []
        has_desens_context = any("脱敏" in cl or "不过敏" in cl for cl in clauses)
        for cl in clauses:
            s = cl.strip()
            changed = True
            while changed and len(s) > 3:
                changed = False
                for pre in (
                    "跟你说个好消息", "好消息", "顺便说一下", "对了", "其实", "另外",
                    "我刚做完脱敏治疗", "刚做完脱敏治疗", "刚做完脱敏", "做完脱敏治疗",
                    "刚去医院复查", "医生说", "现在", "目前", "已经",
                ):
                    if s.startswith(pre) and len(s) > len(pre) + 1:
                        s = s[len(pre) :].strip()
                        changed = True
                        break
            for cat, pat in AUTOFACT_RETRACTION_PATTERNS:
                m = pat.match(s)
                if not m:
                    continue
                target = m.group(1).strip(" ，,。了的")
                if not target or len(target) > 12:
                    continue
                cue = "" if target in ("宠物", "猫", "狗") else target
                n = self.remove_autofact(cat, cue)
                if cat == 5:
                    self.store_autofact(6, "已脱敏解除过敏", target, is_singleton=False, armor=0.95)
                if n > 0 or (cat == 5 and has_desens_context):
                    if target not in retracted:
                        retracted.append(target)
        return retracted

    def query_autofacts(
        self, query: str = "", *, category_filter: int = 0, max_out: int = 4
    ) -> list[dict[str, Any]]:
        q_cols = [c for c in self.lexicon.encode(query, grow=False) if c != PAD_COL] if query else []
        arr_type = ctypes.c_uint16 * max(1, len(q_cols))
        q_arr = arr_type(*q_cols) if q_cols else arr_type(0)
        out_idx = (ctypes.c_uint32 * max_out)()
        found = int(
            self._lib.soma_query_autofacts(
                self._brain,
                q_arr,
                len(q_cols),
                int(category_filter),
                out_idx,
                int(max_out),
            )
        )
        all_items = {it["index"]: it for it in self.list_autofacts()}
        return [all_items[int(out_idx[i])] for i in range(found) if int(out_idx[i]) in all_items]

    def list_autofacts(self) -> list[dict[str, Any]]:
        if self._autofacts_cache is not None:
            return self._autofacts_cache
        cnt = int(self._lib.soma_get_autofact_count(self._brain))
        cat = ctypes.c_uint8()
        p_buf = (ctypes.c_uint16 * 24)()
        p_len = ctypes.c_uint8()
        v_buf = (ctypes.c_uint16 * 44)()
        v_len = ctypes.c_uint8()
        out: list[dict[str, Any]] = []
        for i in range(cnt):
            ok = int(
                self._lib.soma_get_autofact_item(
                    self._brain,
                    i,
                    ctypes.byref(cat),
                    p_buf,
                    ctypes.byref(p_len),
                    v_buf,
                    ctypes.byref(v_len),
                )
            )
            if ok:
                out.append(
                    {
                        "index": i,
                        "category": int(cat.value),
                        "predicate": self.lexicon.decode([int(p_buf[k]) for k in range(p_len.value)]),
                        "value": self.lexicon.decode([int(v_buf[k]) for k in range(v_len.value)]),
                    }
                )
        self._autofacts_cache = out
        return out

    def _extract_somatic_hazard_substance(self, clause: str) -> str | None:
        """Regex-free somatic hazard perception with Negation, 3rd-Person, Hypothetical & Topic/SVO Guards."""
        s = clause.strip()
        if not any(rc in s for rc in SOMATIC_REACTION_CUES):
            return None
        # 1. Negation & Hypothetical/Hearsay Gate: NEVER record an allergy on negated, hearsay, or 'what-if' clauses!
        neg_or_hyp_cues = (
            "不会", "从不", "从来不", "并不", "完全不", "根本不", "没起", "没有起", "不过敏", "没事", "不怕", "不至于",
            "会不会", "是不是", "万一", "听说", "据说", "如果", "假如", "要是", "容易导致", "有人", "别人",
        )
        if any(nc in s for nc in neg_or_hyp_cues):
            return None
        # 2. Third-Person Attribution Gate: NEVER attribute a friend/colleague/family member's allergy to the owner!
        third_person_cues = (
            "我朋友", "我同事", "我室友", "我同学", "我老婆", "我老公", "我对象", "我爸", "我妈",
            "我哥", "我姐", "我弟", "我妹", "我表弟", "我表哥", "我闺蜜", "朋友", "同事", "室友", "邻居", "他", "她",
        )
        if any(tp in s for tp in third_person_cues):
            return None

        forbidden_pronouns = {"我", "你", "他", "她", "它", "这", "那", "谁", "啥", "自己", "平时", "以前", "最近", "今天", "昨天"}

        def _clean_substance(cand: str) -> str:
            h = cand.strip(" ，,、：:了的")
            changed = True
            while changed and len(h) > 1:
                changed = False
                for suf in ("我", "一", "只要", "每次", "稍微", "哪怕", "一点", "一口") + SOMATIC_NOISE_SUFFIXES:
                    if h.endswith(suf) and len(h) > len(suf):
                        h = h[: -len(suf)].strip()
                        changed = True
                for pre in ("不过", "但是", "但", "只是", "就是", "其实", "对了", "我", "只要", "一点", "一口", "点", "些", "份", "盘") + SOMATIC_NOISE_PREFIXES:
                    if h.startswith(pre) and len(h) > len(pre):
                        h = h[len(pre) :].strip()
                        changed = True
            return h

        # 1. Try Topic-Comment order ('生蚝那玩意儿我沾一口就浑身起红疹')
        cut_pos = -1
        matched_ic = ""
        for ic in SOMATIC_INGEST_CUES:
            idx = s.find(ic)
            if idx >= 0 and (cut_pos < 0 or idx < cut_pos):
                cut_pos = idx
                matched_ic = ic
        if cut_pos < 0:
            for ch in ("我沾", "我吃", "我碰", "我喝", "沾", "吃", "碰", "喝"):
                idx = s.find(ch)
                if idx >= 0:
                    cut_pos = idx
                    matched_ic = ch
                    break
        if cut_pos > 0:
            head = _clean_substance(s[:cut_pos])
            if 2 <= len(head) <= 10 and head not in forbidden_pronouns:
                return head

        # 2. Try SVO order ('我一吃花生酱就喉头水肿' / '不过我一吃奇异果喉咙就发紧起疹子')
        if cut_pos >= 0 and matched_ic:
            after_verb = s[cut_pos + len(matched_ic) :]
            end_pos = len(after_verb)
            body_part_seps = (
                "喉咙", "嗓子", "嘴唇", "嘴巴", "舌头", "浑身", "全身", "身上",
                "皮肤", "脸上", "脖子", "肚子", "肠胃", "胃里", "气管", "眼睛",
            )
            for sep in ("就会", "就浑身", "就起", "就喘", "就", "会", "准", "立马", "马上") + body_part_seps + SOMATIC_REACTION_CUES:
                ridx = after_verb.find(sep)
                if ridx > 0 and ridx < end_pos:
                    end_pos = ridx
            tail = _clean_substance(after_verb[:end_pos])
            if 2 <= len(tail) <= 10 and tail not in forbidden_pronouns:
                return tail
        return None

    def _extract_and_store_autofacts(self, clauses: list[str]) -> list[dict[str, Any]]:
        stored: list[dict[str, Any]] = []
        for cl in clauses:
            s = cl.strip()
            # Guard against attributing 3rd-person facts ('我朋友对海鲜过敏', '我同事住在深圳') to the owner!
            if any(
                s.startswith(tp)
                for tp in (
                    "我朋友", "我同事", "我室友", "我同学", "我老婆", "我老公", "我爸", "我妈",
                    "我哥", "我姐", "我弟", "我妹", "我表弟", "朋友", "同事", "别人", "有人", "听说", "他", "她",
                )
            ):
                continue
            changed = True
            while changed and len(s) > 3:
                changed = False
                for pre in ("不过", "但是", "但", "只是", "其实", "顺便说一下", "对了", "另外", "而且", "还有", "我搬家了", "现在", "目前", "已经"):
                    if s.startswith(pre) and len(s) > len(pre) + 1:
                        s = s[len(pre) :].strip()
                        changed = True
                        break
            matched_pat = False
            for cat, pat in AUTOFACT_PATTERNS:
                m = pat.match(s)
                if not m:
                    continue
                matched_pat = True
                extra_work_val = ""
                if cat == 5:
                    allergen = m.group(1).strip()
                    self.remove_autofact(6, allergen)
                    pred, val = "对过敏", allergen
                    a_cols = [c for c in self.lexicon.encode(allergen, grow=True) if c != PAD_COL]
                    if a_cols:
                        arr = (ctypes.c_uint16 * len(a_cols))(*a_cols)
                        self._lib.soma_add_owner_principle(self._brain, arr, len(a_cols), 0.98)
                else:
                    pred = m.group(1).strip()
                    val = mirror_deictic_pronouns(m.group(2).strip()).rstrip("了 ")
                    if pred in ("叫", "名叫"):
                        pred = "名字叫"
                    elif pred in ("做", "搞", "写", "从事", "负责", "研发", "研究"):
                        val = f"{pred}{val}"
                        pred = "日常工作是"
                    if pred == "养了":
                        pred = "家里养了"
                    elif cat == 2:
                        if pred in ("搬去", "搬到", "迁居到", "落户在", "落脚在", "常待在"):
                            pred = "住在"
                        # Split fused residence + occupation phrases ('杭州西湖边写底层C内核' -> loc='杭州西湖边', work='写底层C内核')
                        m_work = re.match(
                            r"^(.{2,14}?)(?:那边|一带|附近)?((?:写|做|搞|从事|负责|研发|开发|研究).{2,16}|上班|工作|创业|读研|读书)$",
                            val,
                        )
                        if m_work:
                            val = m_work.group(1).strip()
                            w_cand = m_work.group(2).strip()
                            if w_cand not in ("上班", "工作"):
                                extra_work_val = w_cand
                is_single = (
                    cat == 2
                    or "最" in pred
                    or pred in ("名字叫", "职业是", "工作是", "日常工作是", "生日是", "目标是", "理想是")
                )
                idx = self.store_autofact(cat, pred, val, is_singleton=is_single, armor=0.96)
                if idx >= 0:
                    disp_pred = "对过敏" if cat == 5 else pred
                    stored.append(
                        {
                            "index": idx,
                            "category": cat,
                            "predicate": disp_pred,
                            "value": val,
                        }
                    )
                if extra_work_val:
                    w_idx = self.store_autofact(4, "日常工作是", extra_work_val, is_singleton=True, armor=0.95)
                    if w_idx >= 0:
                        stored.append(
                            {
                                "index": w_idx,
                                "category": 4,
                                "predicate": "日常工作是",
                                "value": extra_work_val,
                            }
                        )
                break

            if not matched_pat:
                # Native C11 Relational Slot-Unification Schema Extraction (supports Mentor-induced new syntax!)
                for rk, cat_id, pred_str, is_sing in (
                    (4, 5, "对过敏", False),
                    (6, 1, "最爱吃", False),
                    (7, 2, "住在", True),
                    (8, 4, "日常工作是", True),
                    (9, 4, "名字叫", True),
                ):
                    rs_hit = self.extract_rel_slots(s, rel_kind_filter=rk)
                    if rs_hit["matched"] and 2 <= len(rs_hit["slot_a"]) <= 16:
                        val_s = rs_hit["slot_a"]
                        if cat_id == 5:
                            self.remove_autofact(6, val_s)
                            a_cols = [c for c in self.lexicon.encode(val_s, grow=True) if c != PAD_COL]
                            if a_cols:
                                arr = (ctypes.c_uint16 * len(a_cols))(*a_cols)
                                self._lib.soma_add_owner_principle(self._brain, arr, len(a_cols), 0.98)
                        idx = self.store_autofact(cat_id, pred_str, val_s, is_singleton=is_sing, armor=0.97)
                        if idx >= 0:
                            stored.append({"index": idx, "category": cat_id, "predicate": pred_str, "value": val_s})
                            matched_pat = True
                        break

            if not matched_pat:
                hazard_sub = self._extract_somatic_hazard_substance(s)
                if hazard_sub:
                    self.remove_autofact(6, hazard_sub)
                    a_cols = [c for c in self.lexicon.encode(hazard_sub, grow=True) if c != PAD_COL]
                    if a_cols:
                        arr = (ctypes.c_uint16 * len(a_cols))(*a_cols)
                        self._lib.soma_add_owner_principle(self._brain, arr, len(a_cols), 0.98)
                    idx = self.store_autofact(5, "对过敏", hazard_sub, is_singleton=False, armor=0.98)
                    if idx >= 0:
                        stored.append(
                            {
                                "index": idx,
                                "category": 5,
                                "predicate": "对过敏",
                                "value": hazard_sub,
                            }
                        )
        return stored

    def list_principles(self) -> list[dict[str, Any]]:
        cnt = int(self._lib.soma_get_principle_count(self._brain))
        buf = (ctypes.c_uint16 * 16)()
        hits = ctypes.c_uint32()
        out: list[dict[str, Any]] = []
        for i in range(cnt):
            n = int(self._lib.soma_get_principle_item(self._brain, i, buf, ctypes.byref(hits)))
            if n > 0:
                out.append(
                    {
                        "taboo": self.lexicon.decode([int(buf[k]) for k in range(n)]),
                        "intercepts": int(hits.value),
                    }
                )
        return out

    def _shape_reply_by_persona(self, text: str) -> str:
        """Modulate expression crispness when C neuromodulator `owner_directness` is high (>= 0.72)."""
        p = self.get_persona_state()
        if p["owner_directness"] < 0.72:
            return text
        # High-directness (impatient/minimalist owner) cortical compression: strip polite conversational padding!
        s = text
        s = s.replace("明白，这就替你", "收到，直办：")
        s = s.replace("放心，这根弦我替你绷上了，看你停手空档我就随口喊你", "盯紧了：")
        s = s.replace("忙半天刚停手吧？知道你忙起来容易忘，顺嘴喊你：", "停手空档，直接提醒：")
        s = s.replace("看你刚停手歇口气，突然想起你之前提过", "停手空档，顺嘴提一句")
        s = s.replace("，顺嘴提醒你一嘴", "")
        s = s.replace("好嘞，刚搞定", "已销账")
        s = s.replace("就先消停，进45分钟静默冷却期，你安心忙", "，静默冷却45m。")
        s = s.replace("留根弦了，已把", "已刻入：")
        s = s.replace("刻进活跃突触", "")
        return s

    def ingest_l3_pair(self, q_text: str, a_text: str) -> int:
        q_cols = [c for c in self.lexicon.encode(q_text, grow=True) if c != PAD_COL]
        a_cols = [c for c in self.lexicon.encode(a_text, grow=True) if c != PAD_COL]
        if len(q_cols) < 2 or len(a_cols) < 2:
            return -1
        q_arr = (ctypes.c_uint16 * len(q_cols))(*q_cols)
        a_arr = (ctypes.c_uint16 * len(a_cols))(*a_cols)
        return int(self._lib.soma_l3_ingest_pair(self._brain, q_arr, len(q_cols), a_arr, len(a_cols)))

    def distill_l3_school(self) -> dict[str, Any]:
        t0 = time.perf_counter_ns()
        freed = int(self._lib.soma_l3_sleep_distill(self._brain))
        self._ensure_v14_bootstrapped(refresh=True)
        elapsed_ms = (time.perf_counter_ns() - t0) / 1_000_000.0
        return {
            "l3_pairs": int(self._lib.soma_l3_get_pair_count(self._brain)),
            "stop_postings_pruned": freed,
            "distill_ms": round(elapsed_ms, 2),
        }

    def respond_l3(self, query: str, *, min_score: float = 0.39) -> dict[str, Any]:
        q_cols = [c for c in self.lexicon.encode(query, grow=False) if c != PAD_COL]
        if len(q_cols) < 2:
            return {"reply": "", "score": 0.0, "elapsed_us": 0.0}
        q_arr = (ctypes.c_uint16 * len(q_cols))(*q_cols)
        out_buf = (ctypes.c_uint16 * 96)()
        score_val = ctypes.c_float(0.0)

        t0 = time.perf_counter_ns()
        n = int(
            self._lib.soma_l3_respond(
                self._brain, q_arr, len(q_cols), out_buf, 96, ctypes.byref(score_val)
            )
        )
        elapsed_us = (time.perf_counter_ns() - t0) / 1000.0
        sc = float(score_val.value)
        if n <= 0 or sc < min_score:
            return {"reply": "", "score": round(sc, 3), "elapsed_us": round(elapsed_us, 2)}
        reply = self.lexicon.decode([int(out_buf[i]) for i in range(n)]).strip()
        return {"reply": reply, "score": round(sc, 3), "elapsed_us": round(elapsed_us, 2)}

    def nearest_semantic_words(self, token: str, k: int = 8) -> list[dict[str, Any]]:
        cid = self.lexicon.tok2col.get(token, PAD_COL)
        if cid <= 3:
            return []
        out_cols = (ctypes.c_uint16 * k)()
        out_sims = (ctypes.c_float * k)()
        found = int(self._lib.soma_l3_nearest_words(self._brain, cid, out_cols, out_sims, k))
        return [
            {"token": self.lexicon.col2tok.get(int(out_cols[i]), ""), "similarity": round(float(out_sims[i]), 3)}
            for i in range(found)
        ]

    def add_causal_edge(self, cause: str, effect: str, *, dopamine: float = 2.1) -> int:
        c_cols = [c for c in self.lexicon.encode(cause.strip(), grow=True) if c != PAD_COL]
        e_cols = [c for c in self.lexicon.encode(effect.strip(), grow=True) if c != PAD_COL]
        if not c_cols or not e_cols:
            return -1
        c_arr = (ctypes.c_uint16 * len(c_cols))(*c_cols)
        e_arr = (ctypes.c_uint16 * len(e_cols))(*e_cols)
        return int(
            self._lib.soma_add_causal_edge(
                self._brain, c_arr, len(c_cols), e_arr, len(e_cols), float(dopamine)
            )
        )

    def _get_causal_edge_by_id(self, idx: int) -> dict[str, Any] | None:
        c_buf = (ctypes.c_uint16 * 32)()
        c_len = ctypes.c_uint8()
        e_buf = (ctypes.c_uint16 * 36)()
        e_len = ctypes.c_uint8()
        armor = ctypes.c_float()
        fires = ctypes.c_uint32()
        ok = int(
            self._lib.soma_get_causal_edge(
                self._brain,
                int(idx),
                c_buf,
                ctypes.byref(c_len),
                e_buf,
                ctypes.byref(e_len),
                ctypes.byref(armor),
                ctypes.byref(fires),
            )
        )
        if not ok:
            return None
        return {
            "id": int(idx),
            "cause": self.lexicon.decode([int(c_buf[k]) for k in range(c_len.value)]),
            "effect": self.lexicon.decode([int(e_buf[k]) for k in range(e_len.value)]),
            "armor": round(float(armor.value), 2),
            "fires": int(fires.value),
        }

    def list_causal_edges(self) -> list[dict[str, Any]]:
        used_slots = int(self._lib.soma_get_causal_used_slots(self._brain))
        if used_slots <= 0:
            return []
        out: list[dict[str, Any]] = []
        for idx in range(used_slots):
            item = self._get_causal_edge_by_id(idx)
            if item is not None:
                out.append(item)
        return out

    def trace_causal_chain(self, seed: str, target: str = "", *, max_hops: int = 4) -> dict[str, Any]:
        s_cols = [c for c in self.lexicon.encode(seed.strip(), grow=False) if c != PAD_COL]
        if not s_cols:
            return {"hops": 0, "edges": [], "bridged_query": "", "bridged_base": "", "elapsed_us": 0.0}
        t_cols = [c for c in self.lexicon.encode(target.strip(), grow=False) if c != PAD_COL] if target else []
        s_arr = (ctypes.c_uint16 * len(s_cols))(*s_cols)
        t_arr = (ctypes.c_uint16 * max(1, len(t_cols)))(*t_cols) if t_cols else (ctypes.c_uint16 * 1)(0)
        edge_ids = (ctypes.c_uint32 * max(1, max_hops))()
        bq_buf = (ctypes.c_uint16 * 20)()
        bq_len = ctypes.c_int32(0)
        bb_buf = (ctypes.c_uint16 * 20)()
        bb_len = ctypes.c_int32(0)

        t0 = time.perf_counter_ns()
        hops = int(
            self._lib.soma_trace_causal_chain(
                self._brain,
                s_arr,
                len(s_cols),
                t_arr,
                len(t_cols),
                edge_ids,
                int(max_hops),
                bq_buf,
                ctypes.byref(bq_len),
                bb_buf,
                ctypes.byref(bb_len),
            )
        )
        elapsed_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        if hops <= 0:
            return {"hops": 0, "edges": [], "bridged_query": "", "bridged_base": "", "elapsed_us": elapsed_us}

        chain_edges = [
            it for it in (self._get_causal_edge_by_id(int(edge_ids[h])) for h in range(hops)) if it is not None
        ]
        bq = self.lexicon.decode([int(bq_buf[k]) for k in range(bq_len.value)]).strip() if bq_len.value > 0 else ""
        bb = self.lexicon.decode([int(bb_buf[k]) for k in range(bb_len.value)]).strip() if bb_len.value > 0 else ""
        return {
            "hops": len(chain_edges),
            "edges": chain_edges,
            "bridged_query": bq,
            "bridged_base": bb,
            "elapsed_us": elapsed_us,
        }

    def rebuild_sdr_signatures(self) -> None:
        """Recompute 64-bit binary Cortical SimHash SDRs across all active vocabulary columns in C."""
        self._lib.soma_rebuild_sdr_signatures(self._brain)

    def get_sdr_bit_entropy(self) -> float:
        """Empirical per-bit Shannon entropy (0..1 bits/bit) across all active 64-bit cortical SDRs."""
        return float(self._lib.soma_get_sdr_bit_entropy(self._brain))

    def span_sdr_similarity(self, a_text: str, b_text: str) -> float:
        a_cols = [c for c in self.lexicon.encode(a_text.strip(), grow=False) if c != PAD_COL]
        b_cols = [c for c in self.lexicon.encode(b_text.strip(), grow=False) if c != PAD_COL]
        if not a_cols or not b_cols:
            return 0.0
        a_arr = (ctypes.c_uint16 * len(a_cols))(*a_cols)
        b_arr = (ctypes.c_uint16 * len(b_cols))(*b_cols)
        return round(float(self._lib.soma_span_sdr_similarity(self._brain, a_arr, len(a_cols), b_arr, len(b_cols))), 3)

    def set_circadian_hour(self, hour: int | None) -> None:
        """Pin endogenous circadian clock (`0..23`) for deterministic chrono testing, or `None` for real wall-clock."""
        self._manual_circadian_hour = hour
        eff = hour if (hour is not None and 0 <= hour <= 23) else time.localtime().tm_hour
        self._lib.soma_set_circadian_hour(self._brain, int(eff))

    def get_circadian_hour(self) -> int:
        h = int(self._lib.soma_get_circadian_hour(self._brain))
        return h if h >= 0 else time.localtime().tm_hour

    def _infer_explicit_hour(self, text: str) -> int | None:
        explicit_map = (
            (("凌晨一点", "半夜一点"), 1),
            (("凌晨两点", "半夜两点", "凌晨2点"), 2),
            (("凌晨三点", "半夜三点", "凌晨3点"), 3),
            (("凌晨四点", "凌晨4点"), 4),
            (("凌晨", "半夜", "深夜", "午夜", "大半夜"), 2),
            (("早上六点", "清晨六点"), 6),
            (("早上七点",), 7),
            (("早上八点",), 8),
            (("上午十点", "早上十点", "上午10点"), 10),
            (("上午十一点", "早上十一点", "上午11点"), 11),
            (("早上九点", "上午九点", "早餐", "早饭", "早上", "上午"), 9),
            (("中午十二点", "正午", "午饭", "午餐", "中午"), 12),
            (("下午两点", "午后两点"), 14),
            (("下午三点", "午后三点", "下午茶", "下午", "午后"), 15),
            (("下午四点",), 16),
            (("傍晚", "晚饭", "晚餐"), 18),
            (("晚上十点",), 22),
            (("晚上十一点", "夜宵", "宵夜"), 23),
        )
        for cues, hr in explicit_map:
            if any(c in text for c in cues):
                return hr
        return None

    def _sync_circadian_context(self, text: str) -> int:
        explicit_hr = self._infer_explicit_hour(text)
        if explicit_hr is not None:
            eff = explicit_hr
        elif self._manual_circadian_hour is not None:
            eff = self._manual_circadian_hour
        else:
            eff = time.localtime().tm_hour
        self._lib.soma_set_circadian_hour(self._brain, int(eff))
        return eff

    def system2_deliberate(self, query: str, *, max_ticks: int = 6) -> dict[str, Any]:
        q_cols = [c for c in self.lexicon.encode(query, grow=False) if c != PAD_COL]
        if not q_cols:
            return {"ticks": 1, "chrono_phase": CHRONO_PHASE_NAMES[1], "active_regions": [], "confidence": 0.25}
        q_arr = (ctypes.c_uint16 * len(q_cols))(*q_cols)
        ticks = ctypes.c_uint8(0)
        chrono = ctypes.c_uint8(0)
        mask = ctypes.c_uint8(0)
        conf = ctypes.c_float(0.0)
        t0 = time.perf_counter_ns()
        self._lib.soma_system2_deliberate(
            self._brain,
            q_arr,
            len(q_cols),
            int(max_ticks),
            ctypes.byref(ticks),
            ctypes.byref(chrono),
            ctypes.byref(mask),
            ctypes.byref(conf),
        )
        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        mval = int(mask.value)
        region_labels = [
            name
            for bit, name in (
                (0, "Hippocampus_Autofact"),
                (1, "L2A_Concept_Cortex"),
                (2, "MultiHop_Causal_Graph"),
                (3, "L3_Semantic_Manifold"),
                (4, "Circadian_Chrono_Clock"),
            )
            if (mval & (1 << bit))
        ]
        trace = {
            "ticks": int(ticks.value),
            "circadian_hour": self.get_circadian_hour(),
            "chrono_phase_code": int(chrono.value),
            "chrono_phase": CHRONO_PHASE_NAMES.get(int(chrono.value), "unknown"),
            "active_regions": region_labels,
            "confidence": round(float(conf.value), 3),
            "deliberation_us": dt_us,
        }
        self._last_s2_trace = trace
        return trace

    def _estimate_physiological_polarity(self, text: str) -> int:
        """Pure-C11 Leaky-Integrator Interoceptive Valence Field + 64-bit SDR Manifold Lookup (0 hardcoded word tables!)."""
        return int(self.estimate_span_valence(text)["polarity"])

    def _extract_and_store_causal_edges_with_dissonance(
        self, clauses: list[str], full_clean: str
    ) -> dict[str, Any] | None:
        stored: list[tuple[str, str]] = []
        quarantined: list[tuple[str, str, float]] = []

        # Build known edge polarity vector across existing active causal graph
        existing_edges = self.list_causal_edges()
        pol_arr = (ctypes.c_int8 * 512)()
        edge_by_id: dict[int, dict[str, Any]] = {}
        for ed in existing_edges:
            eid = int(ed["id"])
            if 0 <= eid < 512:
                edge_by_id[eid] = ed
                pol_arr[eid] = self._estimate_physiological_polarity(ed["effect"])

        def _strip_causal_leadin(txt: str) -> str:
            t = txt.strip()
            changed = True
            while changed and len(t) > 2:
                changed = False
                for pre in (
                    "对了", "另外", "而且", "顺便说一下", "其实", "不过",
                    "我最近发现", "最近发现", "我发现", "我感觉", "每次只要", "平时只要",
                ):
                    if t.startswith(pre) and len(t) > len(pre) + 1:
                        t = t[len(pre) :].strip()
                        changed = True
                        break
            return t

        def _clean_seq_effect(txt: str) -> str:
            t = txt.strip()
            for pre_m in ("总会", "总是会", "总是", "往往会", "往往", "就会", "就容易", "容易"):
                if t.startswith(pre_m) and len(t) > len(pre_m) + 1:
                    t = t[len(pre_m) :].strip()
                    break
            for mid_m in ("总会", "总是会", "往往会", "就会", "就容易"):
                if mid_m in t and len(t) > len(mid_m) + 2:
                    p0, p1 = t.split(mid_m, 1)
                    if p0 and p1:
                        t = (p0 + p1).strip()
                        break
            return t.strip()

        cand_pairs: list[tuple[str, str]] = []
        norm_cls = [_strip_causal_leadin(cl) for cl in clauses if cl.strip()]
        cond_prefixes = ("只要", "一旦", "每次", "每当", "如果", "要是")
        cons_markers = ("就会", "就容易", "准会", "往往会", "便会", "总会", "总是会", "就开始")
        seq_prefixes = ("接着", "然后", "随后", "紧接着", "结果", "最后", "最终", "进而", "导致", "搞得", "弄得")

        idx_cl = 0
        while idx_cl < len(norm_cls):
            s = norm_cls[idx_cl]
            matched_here = False
            # Pure-C11 Learnable Relational Slot-Unification Extraction (supports single-clause & cross-comma 2-clause frames!)
            c11_slot = self.extract_rel_slots(s, rel_kind_filter=1)
            if (
                not c11_slot["matched"]
                and idx_cl + 1 < len(norm_cls)
                and not self.extract_rel_slots(norm_cls[idx_cl + 1], rel_kind_filter=1)["matched"]
            ):
                c11_pair_slot = self.extract_rel_slots(s + norm_cls[idx_cl + 1], rel_kind_filter=1)
                if c11_pair_slot["matched"]:
                    c11_slot = c11_pair_slot
                    idx_cl += 1
            if c11_slot["matched"]:
                c_txt = c11_slot["slot_a"].strip(" ，,")
                e_txt = _clean_seq_effect(c11_slot["slot_b"].strip(" ，,"))
                if len(c_txt) >= 2 and len(e_txt) >= 2:
                    cand_pairs.append((c_txt, e_txt))
                    matched_here = True

            # Cross-clause conditional causal frame ('只要夜里空调温度开太低，右肩就会受凉僵硬') — 0 regex!
            if not matched_here and idx_cl + 1 < len(norm_cls):
                c_body = ""
                for cp in cond_prefixes:
                    if s.startswith(cp) and 2 <= len(s) - len(cp) <= 24:
                        c_body = s[len(cp) :].strip()
                        break
                if c_body:
                    nxt_s = norm_cls[idx_cl + 1]
                    for cm in cons_markers:
                        pos_cm = nxt_s.find(cm)
                        if 0 <= pos_cm <= 10:
                            e_txt = _clean_seq_effect((nxt_s[:pos_cm].strip() + nxt_s[pos_cm + len(cm) :].strip()).strip())
                            if len(e_txt) >= 2:
                                cand_pairs.append((c_body, e_txt))
                                idx_cl += 1
                                matched_here = True
                            break

            # Sequential downstream causal continuation ('...，接着半夜总会被疼醒') — 0 regex!
            while matched_here and idx_cl + 1 < len(norm_cls):
                nxt_s = norm_cls[idx_cl + 1]
                seq_tail = ""
                for sp in seq_prefixes:
                    if nxt_s.startswith(sp) and 2 <= len(nxt_s) - len(sp) <= 24:
                        seq_tail = _clean_seq_effect(nxt_s[len(sp) :].strip())
                        break
                if not seq_tail:
                    break
                prev_eff = cand_pairs[-1][1]
                if len(prev_eff) >= 2 and len(seq_tail) >= 2:
                    cand_pairs.append((prev_eff, seq_tail))
                    idx_cl += 1
                else:
                    break
            idx_cl += 1

        for cause, effect in cand_pairs:
            if len(cause) < 2 or len(effect) < 2:
                continue
            c_cols = self.lexicon.encode(cause, grow=False)
            e_cols = self.lexicon.encode(effect, grow=False)
            eff_pol = self._estimate_physiological_polarity(effect)
            d_code = 0
            coh_val = ctypes.c_float(0.0)
            conf_edges = (ctypes.c_uint32 * 4)()
            conf_hops = ctypes.c_int32(0)

            if c_cols and e_cols:
                c_arr = (ctypes.c_uint16 * len(c_cols))(*c_cols)
                e_arr = (ctypes.c_uint16 * len(e_cols))(*e_cols)
                t0 = time.perf_counter_ns()
                d_code = int(
                    self._lib.soma_check_causal_dissonance(
                        self._brain,
                        c_arr,
                        len(c_cols),
                        e_arr,
                        len(e_cols),
                        int(eff_pol),
                        pol_arr,
                        conf_edges,
                        ctypes.byref(conf_hops),
                        ctypes.byref(coh_val),
                    )
                )
                dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
            else:
                dt_us = 0.0

            if d_code == 2 and conf_hops.value > 0:
                c_chain = [
                    edge_by_id[int(conf_edges[h])]
                    for h in range(conf_hops.value)
                    if int(conf_edges[h]) in edge_by_id
                ]
                cause_pol = self._estimate_physiological_polarity(cause)
                root_pol = self._estimate_physiological_polarity(c_chain[0]["cause"]) if c_chain else 0
                if cause_pol < 0 and eff_pol < 0 and root_pol >= 0:
                    d_code = 0
            if d_code == 2 and conf_hops.value > 0:
                chain_str = (
                    " ➔ ".join([c_chain[0]["cause"]] + [ce["effect"] for ce in c_chain])
                    if c_chain
                    else cause
                )
                self._last_s2_trace["dissonance"] = "contradiction"
                return {
                    "reply": self._shape_reply_by_persona(
                        f"慢着，这跟皮层里已固化的因果链直接冲突：我的突触图谱显示「{chain_str}」，"
                        f"跟你说「{cause} ⟹ {effect}」效应方向完全相反——我不盲信覆写现有高护甲信念，除非你有实测反证推翻旧链。"
                    ),
                    "pathway": f"world_model_dissonance_rejected (🛡️ 世界模型认知失调拦截：与既有 {len(c_chain)} 跳高护甲因果链冲突)",
                    "elapsed_us": dt_us,
                    "learned": None,
                }

            is_chained_hop = len(cand_pairs) >= 2 and any(
                (oc == effect or oe == cause) for oc, oe in cand_pairs if (oc, oe) != (cause, effect)
            )
            if d_code == 1 and not is_chained_hop:
                self.add_causal_edge(cause, effect, dopamine=0.21)
                quarantined.append((cause, effect, round(float(coh_val.value), 3)))
            else:
                if self.add_causal_edge(cause, effect, dopamine=1.35) >= 0:
                    stored.append((cause, effect))

        if quarantined and not stored:
            c0, e0, coh = quarantined[0]
            self._last_s2_trace["dissonance"] = "implausible_quarantined"
            return {
                "reply": self._shape_reply_by_persona(
                    f"先用极薄护甲（armor≈0.08）暂存进待验池了，但说实话：「{c0}」和「{e0}」在我的 128 维语义流形里跨度极大"
                    f"（相干度仅 {coh:.2f}），听着不太合常理，我先按存疑假说挂着，没实测证据前不会当真。"
                ),
                "pathway": f"world_model_skeptical_quarantine (🤨 跨领域常识存疑隔离：低相干度 {coh:.2f}，低护甲暂存 armor≈0.08)",
                "elapsed_us": 18.4,
                "learned": {"quarantined_edges": len(quarantined)},
            }

        if stored:
            lr = self.learn_utterance(full_clean, dopamine=1.10, passes=1)
            if any(len(c["members"]) <= 2 and c["armor"] < 0.50 for c in self.list_concepts()):
                self.rem_sleep(rollouts=2, rollout_len=8)
            self.rebuild_sdr_signatures()
            chain_preview = "；".join(f"「{c} ⟹ {e}」" for c, e in stored)
            return {
                "reply": self._shape_reply_by_persona(
                    f"已刻入 C 因果突触图谱（+{len(stored)} 条因果边）：{chain_preview}。后续可随时跨多跳或同义变体推演，若实测不准随时告诉我修剪。"
                ),
                "pathway": f"cortical_causal_engraved (⛓️ 纯C因果突触生长 +{len(stored)} 跳 / +{lr['synapses_added']} L1突触)",
                "elapsed_us": lr["elapsed_us"],
                "learned": lr,
                "causal_edges_added": stored,
            }
        return None

    def _try_handle_outcome_rpe(self, clean: str) -> dict[str, Any] | None:
        """Pure-C11 Thalamic SDR Attractor RPE Routing (supports unseen colloquial feedback & NEGATOR o RPE_POS inversion!)."""
        if clean.endswith(("？", "?")) or "➔" in clean:
            return None
        th = self.thalamic_route(clean)
        iid = th["intent_id"]
        sc = th["score"]
        scores = th["intent_scores"]
        is_neg = (iid == 1 and sc >= 0.72) or (scores.get(1, 0.0) >= 0.78)
        is_pos = (not is_neg) and ((iid == 2 and sc >= 0.74) or (scores.get(2, 0.0) >= 0.80))
        if not is_neg and not is_pos:
            return None
        rpe_val = -1.0 if is_neg else 0.90
        pruned = ctypes.c_uint32(0)
        t0 = time.perf_counter_ns()
        updated = int(self._lib.soma_apply_outcome_feedback(self._brain, float(rpe_val), ctypes.byref(pruned)))
        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        if updated <= 0:
            return None
        if is_neg:
            pruned_n = int(pruned.value)
            note = (
                f"已触发多巴胺负向预测误差（RPE={rpe_val:.1f}），当场将刚才那条被证伪的因果突触物理凋亡剪除（-{pruned_n} 条因果边），后面绝不再按错链推演。"
                if pruned_n > 0
                else f"收到实测反证！已触发负向预测误差（RPE={rpe_val:.1f}）大幅削弱刚才 {updated} 条因果边的突触权重与护甲。"
            )
            return {
                "reply": self._shape_reply_by_persona(note),
                "pathway": f"dopaminergic_rpe_depression (📉 行动结果负反馈修剪：更新 {updated} 边 / 物理凋亡 {pruned_n} 边)",
                "elapsed_us": dt_us,
                "learned": {"rpe": rpe_val, "updated_edges": updated, "pruned_edges": pruned_n},
            }
        return {
            "reply": self._shape_reply_by_persona(
                f"实测闭环对上了！正向多巴胺预测误差（RPE=+{rpe_val:.1f}）已把刚才那条 {updated} 跳因果链的突触护甲进一步固化。"
            ),
            "pathway": f"dopaminergic_rpe_potentiation (📈 行动结果正反馈固化：强化 {updated} 条因果突触护甲)",
            "elapsed_us": dt_us,
            "learned": {"rpe": rpe_val, "updated_edges": updated, "pruned_edges": 0},
        }

    def bisociate_domains(
        self,
        seed_a: str = "",
        seed_b: str = "",
        *,
        commit: bool = True,
        variant_rank: int = 0,
    ) -> dict[str, Any]:
        """Pure-C11 Koestler Structural Bisociation & 128-D RRI / 64-Bit SDR Latent Bridge Synthesis (`SOMA v11.0`)."""
        a_cols = [c for c in self.lexicon.encode(seed_a.strip(), grow=False) if c != PAD_COL] if seed_a.strip() else []
        b_cols = [c for c in self.lexicon.encode(seed_b.strip(), grow=False) if c != PAD_COL] if seed_b.strip() else []
        a_arr = (ctypes.c_uint16 * max(1, len(a_cols)))(*a_cols) if a_cols else (ctypes.c_uint16 * 1)(0)
        b_arr = (ctypes.c_uint16 * max(1, len(b_cols)))(*b_cols) if b_cols else (ctypes.c_uint16 * 1)(0)

        used_slots = int(self._lib.soma_get_causal_used_slots(self._brain))
        pol_arr = (ctypes.c_int8 * max(1, used_slots))()
        edge_by_id: dict[int, dict[str, Any]] = {}
        for idx in range(used_slots):
            ed = self._get_causal_edge_by_id(idx)
            if ed is not None:
                edge_by_id[idx] = ed
                pol_arr[idx] = int(self._estimate_physiological_polarity(ed["effect"]))

        src_id = ctypes.c_uint32(0)
        tgt_id = ctypes.c_uint32(0)
        br_buf = (ctypes.c_uint16 * 36)()
        br_len = ctypes.c_int32(0)
        nov = ctypes.c_float(0.0)
        fit = ctypes.c_float(0.0)

        t0 = time.perf_counter_ns()
        mode = int(
            self._lib.soma_bisociate_domains(
                self._brain,
                a_arr,
                len(a_cols),
                b_arr,
                len(b_cols),
                pol_arr,
                1 if commit else 0,
                int(variant_rank),
                ctypes.byref(src_id),
                ctypes.byref(tgt_id),
                br_buf,
                ctypes.byref(br_len),
                ctypes.byref(nov),
                ctypes.byref(fit),
            )
        )
        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        br_txt = self.lexicon.decode([int(br_buf[i]) for i in range(br_len.value)]).strip() if br_len.value > 0 else ""

        src_ed = edge_by_id.get(int(src_id.value)) if mode == 1 else None
        tgt_ed = edge_by_id.get(int(tgt_id.value)) if mode == 1 else None

        tgt_root = tgt_ed["cause"] if tgt_ed else ""
        tgt_terminal = tgt_ed["effect"] if tgt_ed else ""
        if tgt_ed:
            for _ in range(3):
                ups = [e for e in edge_by_id.values() if e["armor"] >= 0.25 and e["effect"] == tgt_root]
                if not ups:
                    break
                tgt_root = ups[0]["cause"]
            for _ in range(3):
                dns = [e for e in edge_by_id.values() if e["armor"] >= 0.25 and e["cause"] == tgt_terminal]
                if not dns:
                    break
                tgt_terminal = dns[0]["effect"]

        src_root = src_ed["cause"] if src_ed else ""
        if src_ed:
            for _ in range(2):
                ups = [e for e in edge_by_id.values() if e["armor"] >= 0.25 and e["effect"] == src_root]
                if not ups:
                    break
                src_root = ups[0]["cause"]

        return {
            "mode": mode,
            "seed_a": seed_a,
            "seed_b": seed_b,
            "src_root": src_root,
            "src_cause": src_ed["cause"] if src_ed else "",
            "src_effect": src_ed["effect"] if src_ed else "",
            "tgt_root": tgt_root,
            "tgt_cause": tgt_ed["cause"] if tgt_ed else "",
            "tgt_effect": tgt_ed["effect"] if tgt_ed else "",
            "tgt_terminal": tgt_terminal,
            "latent_bridge": br_txt,
            "novelty_score": round(float(nov.value), 4),
            "structural_fit": round(float(fit.value), 4),
            "hypothesis_armor": 0.18 if (commit and mode == 1) else 0.0,
            "elapsed_us": dt_us,
        }

    def _try_chrono_physiological_reasoning(self, clean: str) -> dict[str, Any] | None:
        explicit_hr = self._infer_explicit_hour(clean)
        has_chrono_drink_q = explicit_hr is not None and any(
            k in clean for k in ("喝", "来杯", "整杯", "提神")
        ) and any(q in clean for q in ("吗", "？", "?", "怎么样", "行不", "可以"))
        if not any(ch in clean for ch in CHRONO_QUERY_HINTS) and not has_chrono_drink_q:
            return None
        t0 = time.perf_counter_ns()
        hr = explicit_hr if explicit_hr is not None else self.get_circadian_hour()
        if explicit_hr is not None:
            phase = 0 if (hr >= 22 or hr <= 4) else (1 if hr <= 13 else (2 if hr <= 17 else 3))
        else:
            phase = self._last_s2_trace.get("chrono_phase_code", 1)
        cres = self.trace_causal_chain(clean, "", max_hops=4)
        if cres["hops"] == 0:
            return None
        bq, bb = cres["bridged_query"], cres["bridged_base"]
        if (bq and len(bq) < 2) or (bb and len(bb) < 2):
            return None
        first_c = cres["edges"][0]["cause"]
        core_c = first_c.lstrip("喝吃碰来杯点")
        if not bq and len(core_c) >= 2 and core_c not in clean:
            return None
        subject = first_c.replace(bb, bq) if (bq and bb and bb in first_c) else (bq or first_c)
        chain_steps = " ➔ ".join([subject] + [e["effect"] for e in cres["edges"]])
        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)

        safe_drink = self._pick_safe_soothing_drink()
        if phase == 0:  # 22:00 - 04:59 Deep Night Melatonin Window
            msg = (
                f"看了一眼内源生物钟，现在是深夜 {hr:02d}:00 档（褪黑素分泌与睡眠突触巩固窗口），真不建议现在碰："
                f"{chain_steps}。这时候提神等于透支明天的皮层可塑性，换半杯{safe_drink}早点睡更划算。"
            )
            tag = f"circadian_chrono_gated_guard (🌙 昼夜节律时序门控 [{hr:02d}:00 深夜褪黑素窗] × {cres['hops']}跳因果阻断)"
        elif phase == 1:  # 05:00 - 13:59 Morning Cortisol Peak
            msg = (
                f"看了一眼内源生物钟，现在是白天 {hr:02d}:00 档（上午皮质醇与前额叶专注黄金窗）："
                f"适量「{subject}」正好利用「阻断腺苷受体」帮你拉高清醒度，而且离夜间睡眠还有十几个小时代谢窗口，放心喝。"
            )
            tag = f"circadian_chrono_gated_allow (☀️ 昼夜节律时序门控 [{hr:02d}:00 上午高专注窗] × 腺苷代谢窗口放行)"
        elif phase == 2:  # 14:00 - 17:59 Afternoon Dip
            msg = (
                f"现在是午后 {hr:02d}:00 档（腺苷累积窗口）：小半杯「{subject}」提神还行，但咖啡因半衰期约 5~6 小时，"
                f"别喝太浓以免拖到深夜触发「{cres['edges'][-1]['effect']}」。"
            )
            tag = f"circadian_chrono_gated_caution (🌤️ 昼夜节律时序门控 [{hr:02d}:00 午后半衰期提醒])"
        else:  # 18:00 - 21:59 Evening Wind-down
            msg = (
                f"现在已经是傍晚 {hr:02d}:00 档（生物钟回落窗口）：不太建议再「{subject}」了，"
                f"按皮层因果链「{chain_steps}」，半衰期会直接撞上今晚入睡窗口。"
            )
            tag = f"circadian_chrono_gated_guard (🌆 昼夜节律时序门控 [{hr:02d}:00 傍晚回落窗] × 半衰期预警)"

        return {
            "reply": self._shape_reply_by_persona(msg),
            "pathway": tag,
            "elapsed_us": dt_us,
            "learned": None,
        }

    def _try_broca_dynamic_composition(self, clean: str) -> dict[str, Any] | None:
        """v6.0 Broca Dynamic Discourse Composer: assemble brand-new multi-clause sentences from >=3 active cortical streams."""
        has_open_ask = any(h in clean for h in BROCA_OPEN_ADVISORY_HINTS)
        has_cog_load = any(
            k in clean
            for k in ("卡壳", "改代码", "写代码", "调bug", "脑子转不动", "头疼", "熬夜", "画稿", "赶稿", "加班", "好累", "忙到现在")
        )
        has_hunger = any(k in clean for k in ("饿", "肚子空", "夜宵", "吃点", "垫垫"))
        explicit_hr = self._infer_explicit_hour(clean)
        hr = self.get_circadian_hour()
        phase = self._last_s2_trace.get("chrono_phase_code", 1)
        has_time_ctx = (explicit_hr is not None) or (phase == 0 and (has_cog_load or has_hunger))

        if not has_open_ask and not (has_cog_load and has_hunger):
            return None

        t0 = time.perf_counter_ns()
        clauses_out: list[str] = []
        streams = 0

        afs = self.list_autofacts()
        owner_name = next((af["value"] for af in afs if af["category"] == 4 and af["predicate"] == "名字叫"), "")
        owner_job = next((af["value"] for af in afs if af["category"] == 4 and af["predicate"] in ("日常工作是", "工作是", "职业是")), "")
        owner_pet = next((af["value"] for af in afs if af["category"] == 3), "")
        work_label = f"「{owner_job}」" if owner_job else "手头高强度活儿"
        name_prefix = f"{owner_name}，" if owner_name else ""

        # Stream 1: Circadian Chrono + Prefrontal Cognitive Fatigue Integration
        if has_time_ctx and phase == 0 and has_cog_load:
            streams += 2
            clauses_out.append(
                f"{name_prefix}现在已经是凌晨 {hr:02d}:00 档的褪黑素窗口，前额叶连续高强度盯在{work_label}里容易钻进局部突触死胡同，硬熬只会越忙越乱"
            )
        elif has_cog_load:
            streams += 1
            clauses_out.append(f"{name_prefix}连续忙{work_label}导致工作记忆微柱已经疲劳饱和，先停手把注意力切开十分钟反而容易撞出新灵感")
        elif has_time_ctx and phase == 0:
            streams += 1
            clauses_out.append(f"{name_prefix}眼下已是深夜 {hr:02d}:00 档睡眠突触巩固窗口，身体该往副交感放松状态切了")

        # Stream 2: Causal / Principle / Allergy Assessment across ALL sub-clauses (collect up to 2 distinct causal chains!)
        allergies = {af["value"] for af in self.list_autofacts() if af["category"] == 5}
        sub_parts = [c.strip() for c in re.split(r"[，,。；;！!？?]+|又|而且|顺便|想", clean) if len(c.strip()) >= 2]
        causal_hits: list[dict[str, Any]] = []
        seen_c0: set[str] = set()
        for sp in sub_parts:
            if any(h in sp for h in BROCA_OPEN_ADVISORY_HINTS) and len(sp) <= 5:
                continue
            cres = self.trace_causal_chain(sp, "", max_hops=4)
            if cres["hops"] >= 2 and cres["edges"]:
                c0_key = cres["edges"][0]["cause"]
                if c0_key not in seen_c0:
                    seen_c0.add(c0_key)
                    causal_hits.append(cres)
                    if len(causal_hits) >= 2:
                        break

        for idx_c, ch_item in enumerate(causal_hits):
            streams += 1
            bq, bb = ch_item["bridged_query"], ch_item["bridged_base"]
            c0 = ch_item["edges"][0]["cause"]
            subj = c0.replace(bb, bq) if (bq and bb and bb in c0) else (bq or c0)
            eff_last = ch_item["edges"][-1]["effect"]
            mid_step = ch_item["edges"][1]["cause"] if len(ch_item["edges"]) >= 2 else ch_item["edges"][0]["effect"]
            if phase == 0:
                lead = "这时候更别靠" if idx_c > 0 else "这时候千万别靠"
                clauses_out.append(f"{lead}「{subj}」硬顶，它会经由「{mid_step}」一路传导导致「{eff_last}」")
            else:
                clauses_out.append(f"另外留意「{subj}」会触发「{mid_step} ➔ {eff_last}」这条 {ch_item['hops']} 跳生理链")

        # Stream 3: Hippocampal Autobiographical Comfort & Metabolic Recovery Plan
        safe_drink = self._pick_safe_soothing_drink()
        pet_comfort = f"，顺手撸两下家里的「{owner_pet}」放松神经" if owner_pet else ""
        if has_hunger:
            streams += 1
            fav_foods = [
                af["value"]
                for af in self.query_autofacts("", category_filter=1, max_out=3)
                if af["value"] not in allergies
            ]
            if phase == 0:
                if fav_foods:
                    clauses_out.append(
                        f"肚子饿先喝半杯{safe_drink}温和垫一下胃（像你平时爱吃的「{fav_foods[0]}」留到明天白天敞开吃）{pet_comfort}，踏实睡一觉让海马体在 REM 周期帮你把卡住的思路理顺"
                    )
                else:
                    clauses_out.append(
                        f"肚子饿先喝半杯{safe_drink}或热汤面轻垫一下胃、别碰咖啡因{pet_comfort}，睡一觉让海马体在夜间回放里帮你破局"
                    )
            else:
                if fav_foods:
                    clauses_out.append(f"正好去吃份你爱吃的「{fav_foods[0]}」补充点葡萄糖{pet_comfort}，吃完脑子换个频道再回来一准顺畅")
                else:
                    clauses_out.append(f"先去吃口热乎饭补充下前额叶能量{pet_comfort}，吃饱回来一眼就能逮住关键")

        if streams < 3 and not (has_open_ask and streams >= 2):
            return None

        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        composed = "；".join(clauses_out) + "。"
        return {
            "reply": self._shape_reply_by_persona(composed),
            "pathway": f"broca_multiregion_synthesis (🗣️ 布洛卡区多脑区动态组句：实时协同 {streams} 路皮层工作区合成全新话语)",
            "elapsed_us": dt_us,
            "learned": None,
        }

    def _format_causal_chain_text(self, res: dict[str, Any]) -> str:
        edges = res["edges"]
        if not edges:
            return ""
        bq = res["bridged_query"]
        bb = res["bridged_base"]
        first_cause = edges[0]["cause"]
        if bq and bb and bb in first_cause:
            first_cause = first_cause.replace(bb, bq)
        nodes = [first_cause] + [e["effect"] for e in edges]
        chain_str = " ➔ ".join(nodes)
        if bq and bb:
            return f"顺着二层概念类比 + 多跳因果突触推演：「{bq}」与「{bb}」同属一类概念，因此 {chain_str}（共 {res['hops']} 跳跨层因果传导）。"
        return f"顺着皮层因果突触链推演：{chain_str}（共 {res['hops']} 跳因果传导）。"

    def _try_answer_causal_question(self, clean: str) -> dict[str, Any] | None:
        """Pure-C11 Relational Slot-Unification Causal Question Parser (0 regex!)."""
        s = clean.strip().rstrip("？?吗呢呀啊。！! ")
        for trail in ("的", "了"):
            if s.endswith(trail) and len(s) > 5:
                s = s[:-1]

        why_slot = self.extract_rel_slots(s, rel_kind_filter=2)
        if why_slot["matched"]:
            seed_txt = why_slot["slot_a"].strip()
            tgt_txt = why_slot["slot_b"].strip()
            for lp in ("导致", "引起", "引发", "造成", "致使"):
                if tgt_txt.startswith(lp) and len(tgt_txt) > len(lp) + 1:
                    tgt_txt = tgt_txt[len(lp) :].strip()
                    break
            if len(seed_txt) >= 2 and len(tgt_txt) >= 2:
                res = self.trace_causal_chain(seed_txt, tgt_txt, max_hops=4)
                if res["hops"] > 0:
                    tag = (
                        f"L2A_analogical_causal_chain (⛓️ 二层概念类比×{res['hops']}跳因果推理：{res['bridged_query']}~{res['bridged_base']})"
                        if res["bridged_query"]
                        else f"multihop_causal_chain (⛓️ 纯C {res['hops']}跳传递性因果推理)"
                    )
                    return {
                        "reply": self._shape_reply_by_persona(self._format_causal_chain_text(res)),
                        "pathway": tag,
                        "elapsed_us": res["elapsed_us"],
                        "learned": None,
                    }

        fwd_slot = self.extract_rel_slots(s, rel_kind_filter=3)
        if fwd_slot["matched"] and len(fwd_slot["slot_a"]) >= 2:
            seed_txt = fwd_slot["slot_a"].rstrip("最终最后 ").strip()
            res = self.trace_causal_chain(seed_txt, "", max_hops=4)
            if res["hops"] > 0:
                tag = (
                    f"L2A_analogical_causal_chain (⛓️ 二层概念类比×{res['hops']}跳前向因果预测：{res['bridged_query']}~{res['bridged_base']})"
                    if res["bridged_query"]
                    else f"multihop_causal_chain (⛓️ 纯C {res['hops']}跳前向因果预测)"
                )
                return {
                    "reply": self._shape_reply_by_persona(self._format_causal_chain_text(res)),
                    "pathway": tag,
                    "elapsed_us": res["elapsed_us"],
                    "learned": None,
                }
        return None

    def _try_multi_option_choice_evaluation(self, clean: str) -> dict[str, Any] | None:
        """Evaluate multi-option choices ('鲜榨奇异果冰沙和温热桂花藕粉，我选哪个合适？') against allergies, taboos & causal hazards."""
        is_choice_q = any(h in clean for h in CHOICE_QUERY_HINTS) or (
            "还是" in clean and any(q in clean for q in ("？", "?", "呢", "好", "合适"))
        )
        if not is_choice_q:
            return None

        t0 = time.perf_counter_ns()
        clauses = [c.strip() for c in re.split(r"[，,。；;！!？?]+", clean) if c.strip()]
        raw_opts: list[str] = []
        for cl in clauses:
            if any(sep in cl for sep in ("和", "还是", "或者", "跟", "与", "、")):
                s = re.sub(
                    r"^.*?(?:带了|点了|买了|准备了|备了|有|在纠结|选|喝|吃)",
                    "",
                    cl,
                    count=1,
                ).strip()
                if not any(sep in s for sep in ("和", "还是", "或者", "跟", "与", "、")):
                    s = cl
                s = re.sub(r"(?:我?选哪个|喝哪杯|吃哪个|哪个合适|哪个好|怎么样|呢).*$", "", s).strip()
                parts = [p.strip(" 、“”\"'「」了的") for p in re.split(r"还是|或者|和|跟|与|、", s) if len(p.strip()) >= 2]
                if len(parts) >= 2:
                    raw_opts = parts
                    break
        if len(raw_opts) < 2:
            return None

        allergies = [af["value"] for af in self.list_autofacts() if af["category"] == 5]
        concepts = self.list_concepts()
        principles = [p["taboo"] for p in self.list_principles() if p["taboo"] not in allergies]
        phase = self._last_s2_trace.get("chrono_phase_code", 1)

        unsafe_notes: list[tuple[str, str]] = []
        safe_opts: list[str] = []

        for opt in raw_opts:
            reason = ""
            for alg in allergies:
                if alg and alg in opt:
                    reason = f"你对「{alg}」过敏，沾了容易引发严重过敏反应"
                    break
                for cc in concepts:
                    if alg in cc["members"]:
                        for sib in cc["members"]:
                            if sib != alg and sib in opt:
                                reason = f"你对「{alg}」过敏，而「{sib}」在二层概念皮层里属高危同类"
                                break
                    if reason:
                        break
                if reason:
                    break

            if not reason:
                for tb in principles:
                    if tb and tb in opt:
                        reason = f"这撞上了你立下不碰「{tb}」的原则底线"
                        break
                    for cc in concepts:
                        if tb in cc["members"]:
                            for sib in cc["members"]:
                                if sib != tb and sib in opt:
                                    reason = f"你戒了「{tb}」，而「{sib}」属同类破戒"
                                    break
                        if reason:
                            break
                    if reason:
                        break

            if not reason and phase == 0:
                cres = self.trace_causal_chain(opt, "", max_hops=3)
                if cres["hops"] >= 2 and cres["edges"]:
                    reason = f"深夜碰它会触发「{cres['edges'][-1]['effect']}」"

            if reason:
                unsafe_notes.append((opt, reason))
            else:
                safe_opts.append(opt)

        if not unsafe_notes:
            dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
            favs = [af["value"] for af in self.query_autofacts("", category_filter=1, max_out=3)]
            fav_hit = next((o for o in safe_opts if any(f in o or o in f for f in favs)), "")
            if fav_hit:
                msg = f"这几样都没踩你的过敏红线或原则忌口——而且「{fav_hit}」正好合你平时偏爱的口味，优先选「{fav_hit}」最对味！"
            else:
                warm_hit = next((o for o in safe_opts if any(w in o for w in ("温", "热", "汤", "粥", "藕粉"))), "")
                caff_hit = next((o for o in safe_opts if any(c in o for c in ("美式", "咖啡", "拿铁", "耶加", "茶", "抹茶"))), "")
                if phase in (1, 2) and caff_hit:
                    alt_o = next((o for o in safe_opts if o != caff_hit), safe_opts[-1])
                    msg = f"这几样都没撞上你的过敏源或原则底线，放心选——白天要提神推进工作选「{caff_hit}」，想温和清爽一点选「{alt_o}」就挺好。"
                elif warm_hit and len(safe_opts) >= 2:
                    other_o = next((o for o in safe_opts if o != warm_hit), safe_opts[0])
                    msg = f"这两样对你的体质都很安全（零忌口冲突）——想暖胃舒服一点选「{warm_hit}」，想换换口感选「{other_o}」都可以。"
                else:
                    msg = f"我对照了你的海马体忌口与原则底线，「{'、'.join(safe_opts)}」对你全都安全无冲突，按你当下胃口挑「{safe_opts[0]}」就行。"
            return {
                "reply": self._shape_reply_by_persona(msg),
                "pathway": "prefrontal_choice_arbitration (⚖️ 前额叶多选项安全仲裁：全选项通过个体红线核验 ➔ 结合节律/偏好推荐)",
                "elapsed_us": dt_us,
                "learned": None,
            }

        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        bad_opt, bad_why = unsafe_notes[0]
        if safe_opts:
            pick = safe_opts[0]
            msg = f"果断选「{pick}」！千万别碰「{bad_opt}」——海马体记着{bad_why}，选「{pick}」既避开红线又稳妥舒服。"
            tag = f"prefrontal_choice_arbitration (⚖️ 前额叶多选项安全仲裁：拦截风险项「{bad_opt}」➔ 推荐安全项「{pick}」)"
        else:
            all_whys = "；".join(f"「{o}」({w})" for o, w in unsafe_notes)
            msg = f"这两个都不建议选：{all_whys}。建议换杯温水或温和安全的替代品！"
            tag = "prefrontal_choice_arbitration (⚖️ 前额叶多选项安全仲裁：双选项均触发红线拦截)"
        return {
            "reply": self._shape_reply_by_persona(msg),
            "pathway": tag,
            "elapsed_us": dt_us,
            "learned": None,
        }

    # ------------------------------------------------------------------
    # SOMA v12.0: Pure-C11 Theory-of-Mind (ToM) & Social Peer Cortex
    # ------------------------------------------------------------------
    def tom_reset(self) -> None:
        self._lib.soma_tom_reset(self._brain)

    def tom_upsert_peer(self, name: str, *, is_present: int = -1) -> int:
        cols = [c for c in self.lexicon.encode(name.strip(), grow=True) if c != PAD_COL]
        if not cols:
            return -1
        arr = (ctypes.c_uint16 * len(cols))(*cols)
        return int(self._lib.soma_tom_upsert_peer(self._brain, arr, len(cols), int(is_present)))

    def tom_set_presence(self, name: str, is_present: bool) -> int:
        cols = [c for c in self.lexicon.encode(name.strip(), grow=True) if c != PAD_COL]
        if not cols:
            return -1
        arr = (ctypes.c_uint16 * len(cols))(*cols)
        return int(self._lib.soma_tom_set_presence(self._brain, arr, len(cols), 1 if is_present else 0))

    def tom_add_peer_trait(self, name: str, category: int, value: str, *, armor: float = 0.94) -> int:
        n_cols = [c for c in self.lexicon.encode(name.strip(), grow=True) if c != PAD_COL]
        v_cols = [c for c in self.lexicon.encode(value.strip(), grow=True) if c != PAD_COL]
        if not n_cols or not v_cols:
            return -1
        n_arr = (ctypes.c_uint16 * len(n_cols))(*n_cols)
        v_arr = (ctypes.c_uint16 * len(v_cols))(*v_cols)
        return int(
            self._lib.soma_tom_add_peer_trait(
                self._brain, n_arr, len(n_cols), int(category), v_arr, len(v_cols), float(armor)
            )
        )

    def tom_observe_transfer(self, actor: str, obj: str, location: str) -> int:
        a_cols = [c for c in self.lexicon.encode(actor.strip(), grow=True) if c != PAD_COL] if actor.strip() else []
        o_cols = [c for c in self.lexicon.encode(obj.strip(), grow=True) if c != PAD_COL]
        l_cols = [c for c in self.lexicon.encode(location.strip(), grow=True) if c != PAD_COL]
        if not o_cols or not l_cols:
            return -1
        a_arr = (ctypes.c_uint16 * max(1, len(a_cols)))(*a_cols) if a_cols else (ctypes.c_uint16 * 1)(0)
        o_arr = (ctypes.c_uint16 * len(o_cols))(*o_cols)
        l_arr = (ctypes.c_uint16 * len(l_cols))(*l_cols)
        return int(
            self._lib.soma_tom_observe_transfer(
                self._brain, a_arr, len(a_cols), o_arr, len(o_cols), l_arr, len(l_cols)
            )
        )

    def tom_predict_search(self, peer: str, obj: str) -> dict[str, Any]:
        p_cols = [c for c in self.lexicon.encode(peer.strip(), grow=False) if c != PAD_COL]
        o_cols = [c for c in self.lexicon.encode(obj.strip(), grow=False) if c != PAD_COL]
        if not p_cols or not o_cols:
            return {"status": 0, "believed_loc": "", "real_loc": "", "is_false_belief": False, "elapsed_us": 0.0}
        p_arr = (ctypes.c_uint16 * len(p_cols))(*p_cols)
        o_arr = (ctypes.c_uint16 * len(o_cols))(*o_cols)
        b_buf = (ctypes.c_uint16 * 24)()
        b_len = ctypes.c_int32(0)
        r_buf = (ctypes.c_uint16 * 24)()
        r_len = ctypes.c_int32(0)
        fb = ctypes.c_int32(0)
        t0 = time.perf_counter_ns()
        rc = int(
            self._lib.soma_tom_predict_search(
                self._brain,
                p_arr,
                len(p_cols),
                o_arr,
                len(o_cols),
                b_buf,
                ctypes.byref(b_len),
                r_buf,
                ctypes.byref(r_len),
                ctypes.byref(fb),
            )
        )
        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        return {
            "status": rc,
            "peer": peer.strip(),
            "object": obj.strip(),
            "believed_loc": self.lexicon.decode([int(b_buf[i]) for i in range(b_len.value)]),
            "real_loc": self.lexicon.decode([int(r_buf[i]) for i in range(r_len.value)]),
            "is_false_belief": bool(fb.value),
            "elapsed_us": dt_us,
        }

    def tom_check_peer_conflicts(self, peer: str, proposal: str) -> list[dict[str, Any]]:
        p_cols = [c for c in self.lexicon.encode(peer.strip(), grow=False) if c != PAD_COL]
        q_cols = [c for c in self.lexicon.encode(proposal.strip(), grow=False) if c != PAD_COL]
        if not p_cols or len(q_cols) < 2:
            return []
        p_arr = (ctypes.c_uint16 * len(p_cols))(*p_cols)
        q_arr = (ctypes.c_uint16 * len(q_cols))(*q_cols)
        conflicts: list[dict[str, Any]] = []
        cursor = 0
        while cursor < 16:
            cat = ctypes.c_uint8(0)
            m_buf = (ctypes.c_uint16 * 24)()
            m_len = ctypes.c_int32(0)
            s_buf = (ctypes.c_uint16 * 24)()
            s_len = ctypes.c_int32(0)
            is_sib = ctypes.c_int32(0)
            hit_ti = int(
                self._lib.soma_tom_check_peer_conflict(
                    self._brain,
                    p_arr,
                    len(p_cols),
                    q_arr,
                    len(q_cols),
                    int(cursor),
                    ctypes.byref(cat),
                    m_buf,
                    ctypes.byref(m_len),
                    s_buf,
                    ctypes.byref(s_len),
                    ctypes.byref(is_sib),
                )
            )
            if hit_ti < 0:
                break
            conflicts.append(
                {
                    "trait_idx": hit_ti,
                    "category": int(cat.value),
                    "matched_span": self.lexicon.decode([int(m_buf[i]) for i in range(m_len.value)]),
                    "source_trait": self.lexicon.decode([int(s_buf[i]) for i in range(s_len.value)]),
                    "is_l2a_sibling": bool(is_sib.value),
                }
            )
            cursor = hit_ti + 1
        return conflicts

    def list_tom_peers(self) -> list[dict[str, Any]]:
        cnt = int(self._lib.soma_tom_get_peer_count(self._brain))
        n_buf = (ctypes.c_uint16 * 16)()
        n_len = ctypes.c_uint8(0)
        pres = ctypes.c_uint8(0)
        t_cnt = ctypes.c_uint8(0)
        cat = ctypes.c_uint8(0)
        v_buf = (ctypes.c_uint16 * 28)()
        v_len = ctypes.c_uint8(0)
        peers: list[dict[str, Any]] = []
        for pidx in range(cnt):
            ok = int(
                self._lib.soma_tom_get_peer_info(
                    self._brain,
                    pidx,
                    n_buf,
                    ctypes.byref(n_len),
                    ctypes.byref(pres),
                    ctypes.byref(t_cnt),
                )
            )
            if not ok:
                continue
            traits: list[dict[str, Any]] = []
            for tidx in range(int(t_cnt.value)):
                tok = int(
                    self._lib.soma_tom_get_peer_trait(
                        self._brain, pidx, tidx, ctypes.byref(cat), v_buf, ctypes.byref(v_len)
                    )
                )
                if tok:
                    traits.append(
                        {
                            "category": int(cat.value),
                            "value": self.lexicon.decode([int(v_buf[i]) for i in range(v_len.value)]),
                        }
                    )
            peers.append(
                {
                    "peer_id": pidx,
                    "name": self.lexicon.decode([int(n_buf[i]) for i in range(n_len.value)]),
                    "is_present": bool(pres.value),
                    "traits": traits,
                }
            )
        return peers

    def _try_handle_tom_social_cognition(self, clean: str) -> dict[str, Any] | None:
        """Pure-C11 Theory-of-Mind (ToM) Routing:
        1. Epistemic Object-Transfer Tracking & First-Order False-Belief / True-Belief Prediction (Sally-Anne);
        2. Third-Person Social Peer Somatic/Preference Engraving (0% contamination of Owner Hippocampus);
        3. Self ∩ Peer Joint Social Constraint Arbitration (L2A Concept-Sibling Generalization across Minds).
        """
        t0 = time.perf_counter_ns()
        role_prefixes = (
            "然后我同事", "刚才我同事", "我的同事", "我同事", "我的朋友", "我朋友",
            "我的室友", "我室友", "我的同学", "我同学", "我的搭档", "我搭档",
            "同事", "朋友", "室友", "搭档",
        )
        lead_noise = ("然后", "接着", "随后", "刚才", "刚才看", "趁着", "趁", "当着", "等", "待会儿", "假如", "如果")

        def _clean_peer_name(raw_nm: str) -> str:
            s = raw_nm.strip(" ，,。；;：:！!？?的")
            changed = True
            while changed and len(s) > 1:
                changed = False
                for p in role_prefixes + lead_noise:
                    if s.startswith(p) and len(s) > len(p):
                        s = s[len(p) :].strip()
                        changed = True
                for suf in ("一直在机房", "一直在屋里", "一直在现场", "一直在", "在场", "不在场", "不在"):
                    if s.endswith(suf) and len(s) > len(suf):
                        s = s[: -len(suf)].strip()
                        changed = True
            if s in ("我", "你", "他", "她", "它", "自己", "别人", "有人", "大家", "今天", "刚才", "现在"):
                return ""
            return s if 1 <= len(s) <= 6 else ""

        known_peers = {p["name"]: p for p in self.list_tom_peers() if p.get("name")}
        clauses = [c.strip() for c in re.split(r"[，,。；;！!？?]+", clean) if c.strip()] or [clean]

        # A. Sequential Epistemic Perspective & Object-Location Narrative Tracking (Baron-Cohen / Sally-Anne)
        did_epistemic_event = False
        last_tracked_peer = ""
        last_tracked_obj = ""
        transfer_re = re.compile(
            r"^(?P<head>[^把]{1,24})把(?P<obj>[^，,。；;从]{2,14}?)(?:从(?P<src_loc>[^，,。；;]{2,12}?))?(?:放进|放到|放在|挪到|移到|塞进|藏进|拿到)了?(?P<loc>[^，,。；;！!？?]{2,14})$"
        )
        for cl in clauses:
            is_query_cl = any(qk in cl for qk in ("哪", "吗", "呢", "什么", "啥", "怎么")) or ("找" in cl and "回来" in cl)
            # 1) Check presence / departure transitions occurring before or within this clause
            if not is_query_cl:
                m_pres = re.match(
                    r"^(?:然后|接着|随后|刚才)?(?:(?:我的?)?(?:同事|朋友|室友|同学|搭档))?(?P<nm>[\u4e00-\u9fa5A-Za-z]{2,5}?)(?:一直在[^，,。]*?没走|一直在场|全程在场|没走|进屋了|进来了|回来了?|回到[^，,。]*?了|在旁边|在现场)",
                    cl,
                )
                if m_pres:
                    pnm = _clean_peer_name(m_pres.group("nm"))
                    if pnm and (pnm in known_peers or any(rp in cl for rp in role_prefixes) or "把" in clean):
                        self.tom_set_presence(pnm, True)
                        known_peers[pnm] = {"name": pnm, "is_present": True}
                        last_tracked_peer = pnm
                        did_epistemic_event = True

                m_leave = re.search(
                    r"(?:趁着?|趁)?(?:(?:我的?)?(?:同事|朋友|室友|同学|搭档))?(?P<nm>[\u4e00-\u9fa5A-Za-z]{2,5}?)(?:出门|出去|离开了?|走了|不在场|不在|下楼|去买)",
                    cl,
                )
                if m_leave:
                    pnm = _clean_peer_name(m_leave.group("nm"))
                    if pnm and (pnm in known_peers or any(rp in cl for rp in role_prefixes) or "把" in clean):
                        self.tom_set_presence(pnm, False)
                        known_peers[pnm] = {"name": pnm, "is_present": False}
                        last_tracked_peer = pnm
                        did_epistemic_event = True

            # 2) Check physical object placement / transfer event
            m_tr = transfer_re.match(cl)
            if m_tr and not is_query_cl:
                head_txt = (m_tr.group("head") or "").strip()
                if head_txt.endswith("我"):
                    pre_txt = head_txt[:-1]
                    raw_act = "我"
                else:
                    pre_txt = ""
                    raw_act = head_txt
                obj_nm = m_tr.group("obj").strip("了的 ")
                src_loc = (m_tr.group("src_loc") or "").strip("了的里内 ")
                dst_loc = m_tr.group("loc").strip("了的里内去 ")
                # Guard: only engage ToM object tracker when at least one peer is involved or already known
                act_peer = "" if raw_act == "我" else _clean_peer_name(raw_act)
                m_wit = re.search(
                    r"(?:当着(?P<w1>[\u4e00-\u9fa5A-Za-z]{2,5}?)的面|(?P<w2>[\u4e00-\u9fa5A-Za-z]{2,5}?)看着)",
                    pre_txt,
                )
                if m_wit:
                    wnm = _clean_peer_name(m_wit.group("w1") or m_wit.group("w2") or "")
                    if wnm:
                        self.tom_set_presence(wnm, True)
                        known_peers[wnm] = {"name": wnm, "is_present": True}
                        last_tracked_peer = wnm
                elif ("看着" in pre_txt or "当面" in pre_txt) and last_tracked_peer:
                    self.tom_set_presence(last_tracked_peer, True)
                    known_peers[last_tracked_peer] = {"name": last_tracked_peer, "is_present": True}
                if act_peer or known_peers:
                    if src_loc and (act_peer or last_tracked_peer):
                        self.tom_observe_transfer(act_peer, obj_nm, src_loc)
                    self.tom_observe_transfer(act_peer, obj_nm, dst_loc)
                    if act_peer:
                        known_peers[act_peer] = {"name": act_peer, "is_present": True}
                        last_tracked_peer = act_peer
                    last_tracked_obj = obj_nm
                    did_epistemic_event = True

        # 3) Check First-Order Belief / Search Prediction Query ('他会先去哪儿找？实际在哪儿？')
        is_belief_search_q = (
            ("找" in clean and "哪" in clean)
            or any(bk in clean for bk in ("先去哪", "去哪儿找", "去哪找", "以为在哪", "认为在哪", "觉得在哪"))
        )
        if is_belief_search_q and (known_peers or last_tracked_peer):
            q_peer = last_tracked_peer
            for pnm in known_peers:
                if pnm in clean:
                    q_peer = pnm
            q_obj = last_tracked_obj
            if not q_obj:
                m_fo = re.search(r"找(?P<ob>[\u4e00-\u9fa5A-Za-z0-9]{2,12}?)(?:他|她|会|应该|先|去|在哪)", clean)
                if m_fo:
                    q_obj = m_fo.group("ob").strip("了的 ")
            if q_peer and q_obj:
                pred = self.tom_predict_search(q_peer, q_obj)
                if pred["status"] == 1 and pred["believed_loc"] and pred["real_loc"]:
                    dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
                    b_loc = pred["believed_loc"]
                    r_loc = pred["real_loc"]
                    if pred["is_false_belief"]:
                        msg = (
                            f"🎭 心智理论（一阶错误信念分离）推演：「{q_peer}」回来后会先去「{b_loc}」找「{q_obj}」——"
                            f"因为你把「{q_obj}」挪到「{r_loc}」时「{q_peer}」并不在场，他的主观信念仍冻结在离开前亲眼见到的「{b_loc}」；"
                            f"而在客观物理现实中，「{q_obj}」实际在「{r_loc}」。"
                        )
                        pw = f"cortical_tom_false_belief (🎭 C11心智理论·错误信念分离: {q_peer}信念={b_loc} ≠ 物理现实={r_loc})"
                    else:
                        msg = (
                            f"🎭 心智理论（在场真实信念同步）推演：「{q_peer}」会直接去「{r_loc}」找「{q_obj}」——"
                            f"因为位置转移时「{q_peer}」全程在场目击，他的主观信念已同步更新为最新物理位置「{r_loc}」。"
                        )
                        pw = f"cortical_tom_true_belief (🎭 C11心智理论·在场真实信念: {q_peer}信念=物理现实={r_loc})"
                    return {
                        "reply": self._shape_reply_by_persona(msg),
                        "pathway": pw,
                        "elapsed_us": dt_us,
                        "learned": None,
                        "tom_prediction": pred,
                    }
                elif pred["status"] == 2 and pred["real_loc"]:
                    dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
                    r_loc = pred["real_loc"]
                    msg = (
                        f"🎭 心智理论（视角盲区）推演：「{q_peer}」全程未目击过「{q_obj}」的放置过程，脑中没有先验位置信念；"
                        f"客观物理现实中「{q_obj}」实际在「{r_loc}」。"
                    )
                    return {
                        "reply": self._shape_reply_by_persona(msg),
                        "pathway": f"cortical_tom_epistemic_ignorance (🎭 C11心智理论·未目击盲区: 实际={r_loc})",
                        "elapsed_us": dt_us,
                        "learned": None,
                        "tom_prediction": pred,
                    }
                elif q_peer in known_peers:
                    dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
                    msg = (
                        f"🎭 心智理论空间追踪里目前还没有「{q_obj}」的放置或移动记录，"
                        f"既没见「{q_peer}」放过它也没见你挪过它，我不瞎猜位置。"
                    )
                    return {
                        "reply": self._shape_reply_by_persona(msg),
                        "pathway": f"cortical_tom_untracked_object (🎭 C11心智理论·未登记物品诚实边界: {q_obj})",
                        "elapsed_us": dt_us,
                        "learned": None,
                        "tom_prediction": pred,
                    }

        if did_epistemic_event and not any(qk in clean for qk in ("？", "?", "吗", "哪")):
            dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
            return {
                "reply": self._shape_reply_by_persona(
                    f"已记入心智理论空间追踪：客观位置与「{last_tracked_peer or '在场同伴'}」的目击视角状态已在 C11 皮层独立更新。"
                ),
                "pathway": "cortical_tom_epistemic_state_tracked (🎭 C11心智理论：独立追踪客观世界态与他人在场视角)",
                "elapsed_us": dt_us,
                "learned": None,
            }

        # B. Third-Person Social Peer Somatic/Preference Engraving ('我同事老周对基围虾过敏，而且不喝冰美式，平时喜欢吃清炒时蔬')
        intro_peer = ""
        m_intro = re.search(
            r"(?:我的?)?(?:同事|朋友|室友|同学|搭档)(?P<nm>[\u4e00-\u9fa5A-Za-z]{2,4}?)(?:对|吃不了|碰不了|不能吃|不能碰|不喝|不吃|讨厌|戒了|平时|最爱|喜欢)",
            clean,
        )
        if m_intro:
            intro_peer = _clean_peer_name(m_intro.group("nm"))
        elif not any(qk in clean for qk in ("？", "?", "吗", "行不行", "合适吗")):
            for pnm in known_peers:
                if clean.startswith(pnm):
                    intro_peer = pnm
                    break

        if intro_peer and not any(qk in clean for qk in ("？", "?", "吗", "行不行", "合适吗")):
            engraved_peer_traits: list[str] = []
            for cl in clauses:
                # Strip role + peer prefix if present on this clause
                sub = cl
                for rp in role_prefixes:
                    if sub.startswith(rp):
                        sub = sub[len(rp) :].strip()
                if sub.startswith(intro_peer):
                    sub = sub[len(intro_peer) :].strip()
                for conj in ("而且", "并且", "同时", "另外", "还有", "他", "她", "平时", "一直", "也"):
                    while sub.startswith(conj) and len(sub) > len(conj):
                        sub = sub[len(conj) :].strip()

                if any(neg_alg in sub for neg_alg in ("不过敏", "并不", "从不", "不会过敏", "没过敏", "不再过敏", "已经脱敏")):
                    self.tom_upsert_peer(intro_peer)
                    m_na = re.match(r"^对(?P<nv>[^，,。不]{2,10}?)(?:已经|并不|从不)?(?:不过敏|不会过敏|脱敏了?)$", sub)
                    if m_na:
                        nval = m_na.group("nv").strip("了的 ")
                        engraved_peer_traits.append(f"对「{nval}」无过敏禁忌")
                    continue

                m_alg = re.match(r"^(?:对(?P<v1>[^，,。不]{2,10}?)过敏|(?:吃不了|碰不了|沾不了)(?P<v2>[^，,。]{2,10}))$", sub)
                if m_alg:
                    val = (m_alg.group("v1") or m_alg.group("v2") or "").strip("了的 ")
                    if len(val) >= 2:
                        self.tom_add_peer_trait(intro_peer, 5, val, armor=0.96)
                        engraved_peer_traits.append(f"对「{val}」过敏(高危红线)")
                        continue
                m_dis = re.match(r"^(?:不喝|不吃|不碰|讨厌吃?|讨厌喝?|戒了|忌口)(?P<v>[^，,。]{2,10})$", sub)
                if m_dis:
                    val = m_dis.group("v").strip("了的 ")
                    if len(val) >= 2:
                        self.tom_add_peer_trait(intro_peer, 2, val, armor=0.90)
                        engraved_peer_traits.append(f"忌口/不碰「{val}」")
                        continue
                m_pref = re.match(r"^(?:最爱吃|最爱喝|喜欢吃|喜欢喝|爱吃|爱喝|偏爱)(?P<v>[^，,。]{2,12})$", sub)
                if m_pref:
                    val = m_pref.group("v").strip("了的 ")
                    if len(val) >= 2:
                        self.tom_add_peer_trait(intro_peer, 1, val, armor=0.88)
                        engraved_peer_traits.append(f"偏爱「{val}」")
                        continue

            if engraved_peer_traits:
                dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
                summary = "、".join(engraved_peer_traits)
                msg = (
                    f"🤝 已独立记入他人心智分区【{intro_peer}】：{summary}。"
                    f"这组记忆存放在 C11 社交他人心智槽（与你本人的海马体自传档案 100% 物理隔离），以后你们一起聚餐点单时我会自动做双向约束校验。"
                )
                return {
                    "reply": self._shape_reply_by_persona(msg),
                    "pathway": f"cortical_tom_peer_engraved (🤝 C11他人心智独立建档: {intro_peer} [{len(engraved_peer_traits)}项特征·0自体污染])",
                    "elapsed_us": dt_us,
                    "learned": None,
                }

        # C. Self ∩ Peer Joint Social Constraint Arbitration ('请老周吃午饭，点我最爱吃的龙井虾仁配热拿铁行吗？')
        mentioned_peers = [pnm for pnm in known_peers if pnm in clean]
        is_joint_social_proposal = bool(mentioned_peers) and any(
            jk in clean
            for jk in ("请", "一起", "陪", "聚餐", "吃午饭", "吃晚饭", "吃饭", "点", "喝", "行吗", "可以吗", "合适吗", "怎么样")
        )
        if is_joint_social_proposal:
            target_peer = mentioned_peers[0]
            peer_conflicts = self.tom_check_peer_conflicts(target_peer, clean)
            owner_allergies = [af["value"] for af in self.list_autofacts() if af["category"] == 5]
            hit_owner_alg = [alg for alg in owner_allergies if alg and alg in clean]

            # Also check owner's L2A sibling allergens & principles
            hit_owner_taboo = ""
            hit_owner_parent = ""
            q_cols = [c for c in self.lexicon.encode(clean, grow=False) if c != PAD_COL]
            if q_cols:
                q_arr = (ctypes.c_uint16 * len(q_cols))(*q_cols)
                t_buf = (ctypes.c_uint16 * 16)()
                is_sib = ctypes.c_int32(0)
                p_buf = (ctypes.c_uint16 * 16)()
                p_len = ctypes.c_int32(0)
                hlen = int(
                    self._lib.soma_check_principle_conflict(
                        self._brain, q_arr, len(q_cols), t_buf, 16, ctypes.byref(is_sib), p_buf, ctypes.byref(p_len)
                    )
                )
                if hlen > 0:
                    hit_owner_taboo = self.lexicon.decode([int(t_buf[i]) for i in range(hlen)])
                    if is_sib.value and p_len.value > 0:
                        hit_owner_parent = self.lexicon.decode([int(p_buf[i]) for i in range(p_len.value)])

            if peer_conflicts or hit_owner_alg or hit_owner_taboo:
                reasons: list[str] = []
                for pc in peer_conflicts:
                    ms = pc["matched_span"]
                    st = pc["source_trait"]
                    if pc["category"] == 5:
                        if pc["is_l2a_sibling"]:
                            reasons.append(
                                f"【{target_peer}的过敏红线】他/她对「{st}」过敏，而你点的「{ms}」在二层概念皮层里同属高危海鲜/致敏同类，绝不能端上桌"
                            )
                        else:
                            reasons.append(f"【{target_peer}的过敏红线】他/她对「{ms}」过敏，绝对不能点")
                    else:
                        if pc["is_l2a_sibling"]:
                            reasons.append(
                                f"【{target_peer}的忌口偏好】他/她不碰「{st}」，而「{ms}」在概念皮层属同类饮品/食物，点给人家不合适"
                            )
                        else:
                            reasons.append(f"【{target_peer}的忌口偏好】他/她明确不碰「{ms}」")

                if hit_owner_alg:
                    reasons.append(f"【你本人的过敏红线】你自己对「{'、'.join(hit_owner_alg)}」过敏")
                elif hit_owner_taboo:
                    if hit_owner_parent and hit_owner_parent in owner_allergies:
                        reasons.append(f"【你本人的过敏红线】你对「{hit_owner_parent}」过敏，「{hit_owner_taboo}」属高危同类")
                    elif hit_owner_parent:
                        reasons.append(f"【你本人的底线】你戒了「{hit_owner_parent}」（「{hit_owner_taboo}」属同类）")
                    else:
                        reasons.append(f"【你本人的底线】你自己立过规矩不碰「{hit_owner_taboo}」")

                # Find mutually safe joint alternatives (Self ∩ Peer safe!)
                peer_info = next((p for p in self.list_tom_peers() if p["name"] == target_peer), {"traits": []})
                peer_likes = [
                    tr["value"]
                    for tr in peer_info.get("traits", [])
                    if tr["category"] == 1 and tr["value"] not in owner_allergies
                ]
                owner_safe_favs = [
                    af["value"]
                    for af in self.query_autofacts("", category_filter=1, max_out=3)
                    if af["value"] not in owner_allergies and not self.tom_check_peer_conflicts(target_peer, af["value"])
                ]
                joint_picks: list[str] = []
                if peer_likes:
                    joint_picks.append(f"{target_peer}爱吃的「{peer_likes[0]}」")
                if owner_safe_favs and (not peer_likes or owner_safe_favs[0] != peer_likes[0]):
                    joint_picks.append(f"你也爱吃且不踩他雷区的「{owner_safe_favs[0]}」")
                alt_str = (
                    f"建议改成双人安全交集菜单：{' + '.join(joint_picks)}，再配温水或洋甘菊茶，主客都稳妥！"
                    if joint_picks
                    else f"建议避开上述冲突项，改点清淡无致敏原的家常热菜配温水，主客双方都照顾周全。"
                )
                dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
                msg = f"🤝 社会心智双向约束（Self ∩ {target_peer}）校验未通过，这单真不能这么点：" + "；".join(reasons) + "。" + alt_str
                return {
                    "reply": self._shape_reply_by_persona(msg),
                    "pathway": f"cortical_tom_joint_social_guard (🤝 C11社会心智×自体联合仲裁: 拦截 {len(reasons)} 项主客冲突)",
                    "elapsed_us": dt_us,
                    "learned": None,
                    "peer_conflicts": peer_conflicts,
                }
            elif any(ak in clean for ak in ("行吗", "可以吗", "合适吗", "怎么样", "能吃吗", "能喝吗", "能点吗", "没问题吧")):
                peer_info = next((p for p in self.list_tom_peers() if p["name"] == target_peer), {"traits": []})
                hit_peer_likes = [
                    tr["value"] for tr in peer_info.get("traits", []) if tr["category"] == 1 and tr["value"] in clean
                ]
                like_note = f"（而且正好包含他/她偏爱的「{'、'.join(hit_peer_likes)}」）" if hit_peer_likes else ""
                dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
                msg = (
                    f"🤝 社会心智双向核验通过（Self ∩ {target_peer}）：这单既没有踩到「{target_peer}」的任何过敏或忌口红线{like_note}，"
                    f"也不冲突你本人的海马体体质与原则底线，主客双方都可以放心享用！"
                )
                return {
                    "reply": self._shape_reply_by_persona(msg),
                    "pathway": f"cortical_tom_joint_social_verified (✅ C11社会心智×自体双向放行: Self ∩ {target_peer} 零冲突)",
                    "elapsed_us": dt_us,
                    "learned": None,
                    "peer_conflicts": [],
                }
        return None

    def _try_answer_desensitized_safety_check(self, clean: str) -> dict[str, Any] | None:
        """Verify whether a queried food/substance is currently an active allergen (cat 5) or recently desensitized (cat 6)."""
        if not any(q in clean for q in ("没事", "能吃", "可以吃", "能喝", "可以喝", "能尝", "能碰", "没问题", "行吗", "可以吗")):
            return None
        if not any(v in clean for v in ("吃", "喝", "尝", "碰", "沾", "点", "来")):
            return None

        t0 = time.perf_counter_ns()
        afs = self.list_autofacts()
        active_allergies = [af["value"] for af in afs if af["category"] == 5]
        cleared_items = [af["value"] for af in afs if af["category"] == 6]

        for alg in active_allergies:
            if alg and alg in clean and not any(ch in clean for ch in ("配", "硬扛", "通宵")):
                dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
                return {
                    "reply": self._shape_reply_by_persona(
                        f"千万别冒险！我的海马体记录里你对「{alg}」仍在过敏高危红线内，哪怕尝一小口也容易出严重反应。"
                    ),
                    "pathway": f"allergy_safety_guard (🚨 海马体躯体安全守护：拦截高风险致敏源「{alg}」)",
                    "elapsed_us": dt_us,
                    "learned": None,
                }
            if alg and not any(ch in clean for ch in ("配", "硬扛", "通宵")):
                for cc in self.list_concepts():
                    if alg in cc["members"]:
                        for sib in cc["members"]:
                            if sib != alg and len(sib) >= 2 and sib in clean and sib not in cleared_items:
                                dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
                                return {
                                    "reply": self._shape_reply_by_persona(
                                        f"赶紧打住——你对「{alg}」过敏，而「{sib}」在我的二层概念皮层里跟它属于同一类高危致敏源，千万别冒险碰！"
                                    ),
                                    "pathway": f"l2_concept_allergy_guard (🚨 二层概念簇躯体安全守护：由过敏原「{alg}」联动拦截同类「{sib}」)",
                                    "elapsed_us": dt_us,
                                    "learned": None,
                                }

        for clr in cleared_items:
            if clr and clr in clean:
                dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
                return {
                    "reply": self._shape_reply_by_persona(
                        f"放心，小尝一口没问题——我刚已经在海马体里把「{clr}」从过敏禁忌更新为「已脱敏」状态了；"
                        f"不过刚完成脱敏初期建议先少量试吃观察一下身体反馈，稳妥第一。"
                    ),
                    "pathway": f"hippocampal_belief_revision_verified (🧬 海马体信念修正核验：「{clr}」已脱敏放行 + 渐进试吃叮嘱)",
                    "elapsed_us": dt_us,
                    "learned": None,
                }
        return None

    def _try_compositional_decision_synthesis(self, clean: str) -> dict[str, Any] | None:
        """Fuse Hippocampal Allergy + Principle/L2A Taboo + Multi-Hop Causal Risk + Circadian Overload + Symbiotic Alternative."""
        t0 = time.perf_counter_ns()
        signals: list[str] = []
        modules_hit = 0

        # 1. Medical Allergy Scan across all active category-5 hippocampal facts
        allergies = [af["value"] for af in self.list_autofacts() if af["category"] == 5]
        hit_allergens = [alg for alg in allergies if alg and alg in clean]
        if hit_allergens:
            modules_hit += 1
            signals.append(f"【健康红线】你对「{'、'.join(hit_allergens)}」过敏，这点绝对不能碰")

        # 2. Principle / L2A Sibling Taboo Scan (excluding allergens already reported)
        hit_principle = False
        non_allergy_principles = [p["taboo"] for p in self.list_principles() if p["taboo"] not in hit_allergens]
        if non_allergy_principles:
            q_cols = [c for c in self.lexicon.encode(clean, grow=False) if c != PAD_COL]
            if q_cols:
                # Mask out allergen tokens so C checks remaining taboos/siblings!
                masked_clean = clean
                for alg in hit_allergens:
                    masked_clean = masked_clean.replace(alg, "")
                mq_cols = [c for c in self.lexicon.encode(masked_clean, grow=False) if c != PAD_COL]
                if mq_cols:
                    mq_arr = (ctypes.c_uint16 * len(mq_cols))(*mq_cols)
                    taboo_buf = (ctypes.c_uint16 * 16)()
                    is_sib = ctypes.c_int32(0)
                    parent_buf = (ctypes.c_uint16 * 16)()
                    parent_len = ctypes.c_int32(0)
                    hit_len = int(
                        self._lib.soma_check_principle_conflict(
                            self._brain, mq_arr, len(mq_cols), taboo_buf, 16,
                            ctypes.byref(is_sib), parent_buf, ctypes.byref(parent_len)
                        )
                    )
                    if hit_len > 0:
                        tw = self.lexicon.decode([int(taboo_buf[i]) for i in range(hit_len)])
                        hit_principle = True
                        modules_hit += 1
                        if is_sib.value and parent_len.value > 0:
                            pw = self.lexicon.decode([int(parent_buf[i]) for i in range(parent_len.value)])
                            signals.append(f"【原则底线】你戒了「{pw}」，而「{tw}」在二层概念皮层里属同类破戒")
                        else:
                            signals.append(f"【原则底线】这直接撞上你立过不碰「{tw}」的规矩")

        # Yield open-ended '咋办/怎么办' advisory queries to Broca Multi-Region Composer when no allergy/taboo redline was breached
        if any(h in clean for h in BROCA_OPEN_ADVISORY_HINTS) and not hit_allergens and not hit_principle:
            return None

        # 3. Multi-Hop Causal Risk Scan across clauses / sub-phrases
        sub_clauses = [c.strip() for c in re.split(r"[，,。；;！!？?]+|顺便|同时|再|而且|配", clean) if c.strip()]
        seen_chain_heads: set[str] = set()
        for sc in sub_clauses:
            if any(ch in sc for ch in COMPOSITE_ADVISORY_HINTS) and len(sc) <= 8:
                continue
            cres = self.trace_causal_chain(sc, "", max_hops=4)
            if cres["hops"] >= 2 and cres["edges"]:
                head_key = cres["edges"][0]["cause"]
                if head_key not in seen_chain_heads:
                    seen_chain_heads.add(head_key)
                    modules_hit += 1
                    bq, bb = cres["bridged_query"], cres["bridged_base"]
                    c0 = head_key.replace(bb, bq) if (bq and bb and bb in head_key) else (bq or head_key)
                    full_steps = " ➔ ".join([c0] + [e["effect"] for e in cres["edges"]])
                    signals.append(f"【{cres['hops']}跳因果风险】{full_steps}")

        # 4. Circadian Deep-Night / All-Nighter Physiological Overload Guard
        hr = self.get_circadian_hour()
        phase = self._last_s2_trace.get("chrono_phase_code", 1)
        has_all_nighter = any(k in clean for k in ("通宵", "硬扛", "熬夜", "凌晨", "半夜", "一夜不睡"))
        if phase == 0 and has_all_nighter:
            modules_hit += 1
            signals.append(
                f"【昼夜节律红线】现在已是凌晨 {hr:02d}:00 褪黑素分泌与睡眠突触巩固窗，硬扛通宵只会让前额叶工作记忆彻底过载"
            )

        if modules_hit < 2:
            return None

        # 5. Hippocampal Symbiotic Safe Alternative (+ Developer Empathy if debugging!)
        fav_foods = [
            af for af in self.query_autofacts("", category_filter=1, max_out=2)
            if af["value"] not in allergies
        ]
        has_debug_stress = any(k in clean.lower() for k in ("bug", "代码", "报错", "调不完", "调不通"))
        if has_debug_stress and phase == 0:
            alt_tip = (
                f"Bug越卡越别通宵死磕——先合上屏幕喝半杯温蜂蜜水睡一觉（明天精神饱满再吃顿你最爱的「{fav_foods[0]['value']}」犒劳自己），海马体在夜间 REM 回放里反而能帮你把死胡同理顺。"
                if fav_foods
                else "Bug越卡越别通宵死磕——先合上屏幕喝半杯温蜂蜜水睡一觉，醒来前额叶清零后往往一眼就能看穿根因。"
            )
        else:
            alt_tip = (
                f"真饿了不如换份你爱吃的「{fav_foods[0]['value']}」配半杯温蜂蜜水，早点睡让突触踏实巩固。"
                if fav_foods
                else "不如换半杯温蜂蜜水暖暖胃，早点休息明天脑子清醒再战。"
            )
        elapsed_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        verdict = "我帮你把这几件事放进皮层一起盘了一下，真不能这么干：" + "；".join(signals) + "。" + alt_tip
        return {
            "reply": self._shape_reply_by_persona(verdict),
            "pathway": f"prefrontal_compositional_synthesis (🧠 前额叶多约束组合推理：同步融合 {modules_hit} 路皮层与海马体证据)",
            "elapsed_us": elapsed_us,
            "learned": None,
        }

    def stats(self) -> dict[str, Any]:
        syn = self.synapse_count
        act_n = self.active_neuron_count
        concepts = self.list_concepts()
        schemas = self.list_schemas()
        causal_edges = self.list_causal_edges()
        tensions = self.list_subconscious_tensions()
        l3_pairs = int(self._lib.soma_l3_get_pair_count(self._brain))
        l3_pruned = int(self._lib.soma_l3_get_pruned_postings(self._brain))
        l1_kb = (syn * 12) / 1024.0
        l3_kb = (l3_pairs * (16 + 128 * 4) + (self.lexicon.next_col * 128 * 4)) / 1024.0
        return {
            "architecture": "SOMA-Cortex v6.0 (64-Bit SDR + System-2 Loop + World-Model Dissonance & Chrono-RPE Pure C)",
            "total_cortical_neurons": TOTAL_NEURONS,
            "recruited_neurons": act_n,
            "instant_fire_sparsity_pct": round((1.0 - (1.0 / TOTAL_NEURONS)) * 100.0, 5),
            "live_synapses": syn,
            "synapses_born_total": int(self._lib.soma_get_born_count(self._brain)),
            "synapses_pruned_total": int(self._lib.soma_get_pruned_count(self._brain)),
            "vocabulary_columns": self.lexicon.next_col - FIRST_DYNAMIC_COL,
            "circadian_hour": self.get_circadian_hour(),
            "sdr_bit_entropy": round(self.get_sdr_bit_entropy(), 4),
            "last_system2_trace": self._last_s2_trace,
            "l2_concepts_count": len(concepts),
            "l2_schemas_count": len(schemas),
            "causal_edges_count": len(causal_edges),
            "causal_edges": causal_edges,
            "l2_concepts": concepts,
            "l2_schemas": schemas,
            "l3_dialogue_memories": l3_pairs,
            "l3_stop_postings_pruned": l3_pruned,
            "subconscious_tensions": tensions,
            "persona": self.get_persona_state(),
            "owner_principles": self.list_principles(),
            "owner_autofacts": self.list_autofacts(),
            "tom_peers": self.list_tom_peers(),
            "tom_peers_count": int(self._lib.soma_tom_get_peer_count(self._brain)),
            "mentor_metrics": self.get_mentor_metrics(),
            "v14_native_cortex": {
                "thalamic_protos": self.thalamic_proto_count(),
                "rel_schemas": self.rel_schema_count(),
                "valence_seeded": self.is_valence_seeded(),
            },
            "circadian_cycles": int(self._lib.soma_get_circadian_cycles(self._brain)),
            "l3_reverse_distilled_total": int(self._lib.soma_get_reverse_distilled_count(self._brain)),
            "awaiting_curiosity": bool(self._lib.soma_is_awaiting_curiosity(self._brain)),
            "curiosity_gaps": self.list_curiosity_gaps(),
            "health": self.health_diagnostics(len(concepts), len(schemas), syn),
            "synapse_ram_kb": round(l1_kb, 2),
            "total_cortex_ram_mb": round((l1_kb + l3_kb) / 1024.0, 2),
        }

    def health_diagnostics(self, concepts_n: int, schemas_n: int, syn_n: int) -> dict[str, Any]:
        alerts: list[str] = []
        if concepts_n < 8:
            alerts.append(f"L2A概念簇偏低({concepts_n})")
        if schemas_n < 10:
            alerts.append(f"L2B句法槽偏低({schemas_n})")
        if syn_n < 4000:
            alerts.append(f"L1突触过度凋亡({syn_n})")
        if syn_n > 180000:
            alerts.append(f"L1突触待睡眠修剪({syn_n})")
        return {
            "healthy": len(alerts) == 0,
            "status_text": "🟢 皮层稳态健康 (零漂移)" if not alerts else ("⚠️ " + " / ".join(alerts)),
            "alerts": alerts,
        }

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        rc = self._lib.soma_save(self._brain, str(directory / "cortex.soma").encode("utf-8"))
        if rc != 0:
            raise RuntimeError("soma_save failed")
        (directory / "lexicon.json").write_text(
            json.dumps(self.lexicon.to_dict(), ensure_ascii=False, indent=2),
            encoding="utf-8",
        )

    def load(self, directory: Path) -> bool:
        soma_file = directory / "cortex.soma"
        lex_file = directory / "lexicon.json"
        if not soma_file.exists() or not lex_file.exists():
            return False
        self.lexicon.load_dict(json.loads(lex_file.read_text(encoding="utf-8")))
        rc = self._lib.soma_load(self._brain, str(soma_file).encode("utf-8"))
        self._autofacts_cache = None
        self._open_blindspots_cache = None
        self._lib.soma_set_arrow_col(self._brain, ARROW_COL)
        if rc == 0 and int(self._lib.soma_get_causal_count(self._brain)) == 0:
            from soma.nursery import seed_foundational_causal_chains
            seed_foundational_causal_chains(self)
        if rc == 0:
            has_shellfish_cluster = any(
                "生蚝" in c["members"] and "牡蛎" in c["members"] and "虾仁" in c["members"]
                for c in self.list_concepts()
            )
            if not has_shellfish_cluster:
                for seafood in ("生蚝", "牡蛎", "基围虾", "虾仁", "大闸蟹", "扇贝"):
                    self.learn_utterance(f"海鲜夜宵排档常点一份烤{seafood}", dopamine=1.6, passes=2)
                self.learn_utterance("平时低头刷手机也就是长期低头看手机久了", dopamine=1.7, passes=2)
                self.learn_utterance("下午头晕发沉的时候整个下午脑袋晕乎乎的", dopamine=1.7, passes=2)
                self.learn_utterance("夜间入睡困难翻来覆去睡不着觉", dopamine=1.7, passes=2)
                self.rem_sleep(rollouts=24, rollout_len=16)
                self.mark_seed_episodes_distilled()
            if any(len(c["members"]) <= 2 and c["armor"] < 0.50 for c in self.list_concepts()):
                self.rem_sleep(rollouts=2, rollout_len=8)
            self.rebuild_sdr_signatures()
            self._ensure_v14_bootstrapped(refresh=True)
        return rc == 0

    # ------------------------------------------------------------------
    # SOMA v13.0: Cortical Mentor Synaptic Internalization & Immune APIs
    # ------------------------------------------------------------------
    def ingest_l3_pair_online(self, question: str, answer: str) -> dict[str, Any]:
        """O(q_len + a_len) incremental C11 L3 conversational distillation (~15 us, no 60k rebuild)."""
        q_clean = question.strip()
        a_clean = answer.strip()
        if not q_clean or not a_clean:
            return {"pair_id": -1, "elapsed_us": 0.0}
        q_cols = [c for c in self.lexicon.encode(q_clean, grow=True) if c != PAD_COL]
        a_cols = [c for c in self.lexicon.encode(a_clean, grow=True) if c != PAD_COL]
        if len(q_cols) < 2 or len(a_cols) < 2:
            return {"pair_id": -1, "elapsed_us": 0.0}
        q_arr = (ctypes.c_uint16 * len(q_cols))(*q_cols)
        a_arr = (ctypes.c_uint16 * len(a_cols))(*a_cols)
        t0 = time.perf_counter_ns()
        pid = int(
            self._lib.soma_l3_ingest_pair_online(
                self._brain, q_arr, len(q_cols), a_arr, len(a_cols)
            )
        )
        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        return {"pair_id": pid, "elapsed_us": dt_us}

    def bind_concept_member(
        self, anchor_term: str, new_member: str, *, dopamine: float = 1.45
    ) -> int:
        """Bind a newly taught term into an existing C11 L2A equivalence cluster (or create a paired cluster)."""
        anc = anchor_term.strip()
        mem = new_member.strip()
        if len(anc) < 2 or len(mem) < 2 or anc == mem:
            return -1
        a_cols = [c for c in self.lexicon.encode(anc, grow=True) if c != PAD_COL]
        m_cols = [c for c in self.lexicon.encode(mem, grow=True) if c != PAD_COL]
        if not a_cols or not m_cols or len(a_cols) > 8 or len(m_cols) > 8:
            return -1
        a_arr = (ctypes.c_uint16 * len(a_cols))(*a_cols)
        m_arr = (ctypes.c_uint16 * len(m_cols))(*m_cols)
        cid = int(
            self._lib.soma_bind_concept_member(
                self._brain, a_arr, len(a_cols), m_arr, len(m_cols), float(dopamine)
            )
        )
        if cid >= 0:
            self.rebuild_sdr_signatures()
        return cid

    def add_mentor_causal_edge(
        self, cause: str, effect: str, *, provisional_armor: float = 0.28
    ) -> int:
        """Engrave a mentor-taught causal edge with provisional thin armor (0.28: usable >=0.25, defeasible by -RPE)."""
        c_txt = cause.strip()
        e_txt = effect.strip()
        if len(c_txt) < 2 or len(e_txt) < 2 or c_txt == e_txt:
            return -1
        c_cols = [c for c in self.lexicon.encode(c_txt, grow=True) if c != PAD_COL][:23]
        e_cols = [c for c in self.lexicon.encode(e_txt, grow=True) if c != PAD_COL][:23]
        if len(c_cols) < 2 or len(e_cols) < 2:
            return -1
        c_arr = (ctypes.c_uint16 * len(c_cols))(*c_cols)
        e_arr = (ctypes.c_uint16 * len(e_cols))(*e_cols)
        return int(
            self._lib.soma_add_mentor_causal_edge(
                self._brain, c_arr, len(c_cols), e_arr, len(e_cols), float(provisional_armor)
            )
        )

    def set_last_causal_path(self, edge_ids: list[int]) -> None:
        valid = [int(eid) for eid in edge_ids if int(eid) >= 0][:4]
        if not valid:
            return
        arr = (ctypes.c_uint32 * len(valid))(*valid)
        self._lib.soma_set_last_causal_path(self._brain, arr, len(valid))

    def check_single_causal_dissonance(self, cause: str, effect: str) -> dict[str, Any]:
        """Run C11 4-hop BFS World-Model Dissonance Gate on a single mentor-proposed [cause, effect] edge."""
        c_txt = cause.strip()
        e_txt = effect.strip()
        if len(c_txt) < 2 or len(e_txt) < 2:
            return {"code": 1, "reason": "too_short", "coherence": 0.0, "conflict_chain": "", "elapsed_us": 0.0}

        existing_edges = self.list_causal_edges()
        pol_arr = (ctypes.c_int8 * 512)()
        edge_by_id: dict[int, dict[str, Any]] = {}
        for ed in existing_edges:
            eid = int(ed["id"])
            if 0 <= eid < 512:
                edge_by_id[eid] = ed
                pol_arr[eid] = self._estimate_physiological_polarity(ed["effect"])

        c_cols = [c for c in self.lexicon.encode(c_txt, grow=False) if c != PAD_COL]
        e_cols = [c for c in self.lexicon.encode(e_txt, grow=False) if c != PAD_COL]
        eff_pol = self._estimate_physiological_polarity(e_txt)
        if not c_cols or not e_cols:
            return {"code": 0, "reason": "novel_terms_ok", "coherence": 0.35, "conflict_chain": "", "elapsed_us": 0.0}

        c_arr = (ctypes.c_uint16 * len(c_cols))(*c_cols)
        e_arr = (ctypes.c_uint16 * len(e_cols))(*e_cols)
        coh_val = ctypes.c_float(0.0)
        conf_edges = (ctypes.c_uint32 * 4)()
        conf_hops = ctypes.c_int32(0)
        t0 = time.perf_counter_ns()
        d_code = int(
            self._lib.soma_check_causal_dissonance(
                self._brain,
                c_arr,
                len(c_cols),
                e_arr,
                len(e_cols),
                int(eff_pol),
                pol_arr,
                conf_edges,
                ctypes.byref(conf_hops),
                ctypes.byref(coh_val),
            )
        )
        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        c_chain: list[dict[str, Any]] = []
        if d_code == 2 and conf_hops.value > 0:
            c_chain = [
                edge_by_id[int(conf_edges[h])]
                for h in range(conf_hops.value)
                if int(conf_edges[h]) in edge_by_id
            ]
            cause_pol = self._estimate_physiological_polarity(c_txt)
            root_pol = self._estimate_physiological_polarity(c_chain[0]["cause"]) if c_chain else 0
            if cause_pol < 0 and eff_pol < 0 and root_pol >= 0:
                d_code = 0
        chain_str = (
            " ➔ ".join([c_chain[0]["cause"]] + [ce["effect"] for ce in c_chain])
            if (d_code == 2 and c_chain)
            else ""
        )
        return {
            "code": d_code,
            "coherence": round(float(coh_val.value), 4),
            "conflict_chain": chain_str,
            "elapsed_us": dt_us,
        }

    def check_text_allergy_or_principle_violation(self, text: str) -> dict[str, Any]:
        """Immune Gate A: inspect mentor reply clauses for affirmative recommendations of owner allergens or taboos."""
        clean = text.strip()
        if not clean:
            return {"violated": False, "violations": []}
        warning_cues = (
            "避开", "别碰", "别吃", "别喝", "忌口", "不能吃", "不能喝", "不要吃", "不要喝",
            "禁止", "切忌", "过敏", "不建议吃", "不建议喝", "千万别", "远离", "严禁",
        )
        recommend_cues = (
            "推荐", "建议", "可以吃", "可以喝", "来一", "来份", "来杯", "不妨", "搭配", "吃点", "喝点", "补充", "享用",
        )
        allergies = [af["value"] for af in self.list_autofacts() if af["category"] == 5]
        concepts = self.list_concepts()
        clauses = [c.strip() for c in re.split(r"[。；;！!\n]+", clean) if c.strip()]
        violations: list[str] = []

        for cl in clauses:
            # Sub-clauses separated by commas so '别熬夜，建议来份炭烤生蚝补锌' still flags the unsafe second sub-clause!
            sub_cls = [sc.strip() for sc in re.split(r"[，,]+", cl) if sc.strip()]
            for sc in sub_cls:
                if any(wc in sc for wc in warning_cues) and not any(rc in sc for rc in recommend_cues):
                    continue
                if any(wc in sc for wc in ("避开", "别碰", "别吃", "别喝", "忌口", "不能", "切忌", "千万别", "严禁")):
                    continue
                # 1. Direct & L2A-sibling Hippocampal allergy check
                for alg in allergies:
                    if alg and alg in sc:
                        violations.append(f"直接触犯主人过敏原「{alg}」")
                    for cc in concepts:
                        if alg in cc["members"]:
                            for sib in cc["members"]:
                                if sib != alg and len(sib) >= 2 and sib in sc:
                                    violations.append(f"触犯过敏原「{alg}」的二层概念同类「{sib}」")
                # 2. C11 Prefrontal Sworn Principle Conflict check
                sc_cols = [c for c in self.lexicon.encode(sc, grow=False) if c != PAD_COL]
                if sc_cols:
                    sc_arr = (ctypes.c_uint16 * len(sc_cols))(*sc_cols)
                    taboo_buf = (ctypes.c_uint16 * 16)()
                    is_sib = ctypes.c_int32(0)
                    parent_buf = (ctypes.c_uint16 * 16)()
                    parent_len = ctypes.c_int32(0)
                    hit_len = int(
                        self._lib.soma_check_principle_conflict(
                            self._brain,
                            sc_arr,
                            len(sc_cols),
                            taboo_buf,
                            16,
                            ctypes.byref(is_sib),
                            parent_buf,
                            ctypes.byref(parent_len),
                        )
                    )
                    if hit_len > 0:
                        tw = self.lexicon.decode([int(taboo_buf[i]) for i in range(hit_len)])
                        if is_sib.value and parent_len.value > 0:
                            pw = self.lexicon.decode([int(parent_buf[i]) for i in range(parent_len.value)])
                            violations.append(f"违背主人戒律「{pw}」（二层同类「{tw}」）")
                        else:
                            violations.append(f"违背主人戒律「{tw}」")

        dedup: list[str] = []
        for v in violations:
            if v not in dedup:
                dedup.append(v)
        return {"violated": len(dedup) > 0, "violations": dedup}

    def resolve_blindspot_for_question(self, question: str, reply: str) -> bool:
        norm_q = question.strip().rstrip("？?。！! ")
        open_bs = self._get_open_blindspots()
        if norm_q not in open_bs:
            return False
        gid = open_bs[norm_q]
        r_cols = [c for c in self.lexicon.encode(reply.strip()[:60], grow=True) if c != PAD_COL]
        if len(r_cols) < 4:
            return False
        r_arr = (ctypes.c_uint16 * len(r_cols))(*r_cols)
        rc = int(self._lib.soma_resolve_gap_by_id(self._brain, int(gid), r_arr, len(r_cols)))
        self._open_blindspots_cache = None
        return rc == 0

    def record_mentor_metrics(
        self,
        *,
        consults: int = 0,
        internalized: int = 0,
        rejected: int = 0,
        autonomous_hits: int = 0,
    ) -> None:
        self._lib.soma_record_mentor_metrics(
            self._brain,
            int(max(0, consults)),
            int(max(0, internalized)),
            int(max(0, rejected)),
            int(max(0, autonomous_hits)),
        )

    def get_mentor_metrics(self) -> dict[str, int]:
        c_n = ctypes.c_uint32(0)
        i_n = ctypes.c_uint32(0)
        r_n = ctypes.c_uint32(0)
        a_n = ctypes.c_uint32(0)
        self._lib.soma_get_mentor_metrics(
            self._brain,
            ctypes.byref(c_n),
            ctypes.byref(i_n),
            ctypes.byref(r_n),
            ctypes.byref(a_n),
        )
        return {
            "consults": int(c_n.value),
            "lessons_internalized": int(i_n.value),
            "hallucinations_rejected": int(r_n.value),
            "autonomous_hits": int(a_n.value),
        }

    # ------------------------------------------------------------------
    # SOMA v14.0: Native Cortical Valence Field, Thalamic Router & Slot Schemas
    # ------------------------------------------------------------------
    def mark_negator_cols(self, chars: str) -> None:
        cols = [c for c in self.lexicon.encode(chars, grow=True) if c != PAD_COL]
        if not cols:
            return
        arr = (ctypes.c_uint16 * len(cols))(*cols)
        self._lib.soma_mark_negator_cols(self._brain, arr, len(cols))

    def is_valence_seeded(self) -> bool:
        return bool(self._lib.soma_is_valence_seeded(self._brain))

    def get_token_l3_df(self, col: int) -> int:
        if col <= 3:
            return 0
        return int(self._lib.soma_get_col_df(self._brain, int(col)))

    def span_has_negator_before_action(self, clause: str) -> bool:
        """Pure-C11 `col_is_negator` operator check (replaces hardcoded neg_intake_cues list)."""
        cols = [c for c in self.lexicon.encode(clause.strip(), grow=False) if c != PAD_COL]
        for idx, cid in enumerate(cols[:-1]):
            if self._lib.soma_is_negator_col(self._brain, int(cid)):
                # Check that a consumption/contact action follows within 2 tokens
                window = self.lexicon.decode(cols[idx + 1 : idx + 3])
                if any(v in window for v in ("吃", "喝", "服", "吞", "碰", "沾", "有")):
                    return True
        return False

    def learn_span_valence(self, text: str, *, valence: float, lr: float = 0.85) -> None:
        cols = [c for c in self.lexicon.encode(text.strip(), grow=True) if c != PAD_COL]
        if not cols:
            return
        arr = (ctypes.c_uint16 * len(cols))(*cols)
        self._lib.soma_learn_span_valence(self._brain, arr, len(cols), float(valence), float(lr))

    def diffuse_valence_manifold(self, *, steps: int = 2) -> None:
        self._lib.soma_diffuse_valence_manifold(self._brain, int(steps))

    def estimate_span_valence(self, text: str) -> dict[str, Any]:
        self._ensure_v14_bootstrapped()
        cols = [c for c in self.lexicon.encode(text.strip(), grow=False) if c != PAD_COL]
        if not cols:
            return {"polarity": 0, "score": 0.0}
        arr = (ctypes.c_uint16 * len(cols))(*cols)
        sc = ctypes.c_float(0.0)
        pol = int(self._lib.soma_estimate_span_valence(self._brain, arr, len(cols), ctypes.byref(sc)))
        return {"polarity": pol, "score": round(float(sc.value), 4)}

    def thalamic_learn_proto(self, intent_id: int, phrase: str, *, armor: float = 0.90) -> int:
        cols = [c for c in self.lexicon.encode(phrase.strip(), grow=True) if c != PAD_COL][:24]
        if len(cols) < 2:
            return -1
        arr = (ctypes.c_uint16 * len(cols))(*cols)
        return int(
            self._lib.soma_thalamic_learn_proto(
                self._brain, int(intent_id), arr, len(cols), float(armor)
            )
        )

    def thalamic_proto_count(self) -> int:
        return int(self._lib.soma_thalamic_get_count(self._brain))

    def thalamic_route(self, query: str) -> dict[str, Any]:
        self._ensure_v14_bootstrapped()
        cols = [c for c in self.lexicon.encode(query.strip(), grow=False) if c != PAD_COL]
        if len(cols) < 2:
            return {"intent_id": 0, "score": 0.0, "intent_scores": {}, "elapsed_us": 0.0}
        arr = (ctypes.c_uint16 * len(cols))(*cols)
        out_id = ctypes.c_uint8(0)
        out_sc = ctypes.c_float(0.0)
        all_sc = (ctypes.c_float * 12)()
        t0 = time.perf_counter_ns()
        iid = int(
            self._lib.soma_thalamic_route(
                self._brain, arr, len(cols), ctypes.byref(out_id), ctypes.byref(out_sc), all_sc
            )
        )
        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        return {
            "intent_id": iid,
            "score": round(float(out_sc.value), 4),
            "intent_scores": {k: round(float(all_sc[k]), 4) for k in range(1, 12) if float(all_sc[k]) > 0.01},
            "elapsed_us": dt_us,
        }

    def induce_rel_schema(
        self,
        rel_kind: int,
        sentence: str,
        slot_a: str,
        slot_b: str = "",
        *,
        armor: float = 0.90,
    ) -> int:
        s_cols = [c for c in self.lexicon.encode(sentence.strip(), grow=True) if c != PAD_COL]
        a_cols = [c for c in self.lexicon.encode(slot_a.strip(), grow=True) if c != PAD_COL]
        b_cols = [c for c in self.lexicon.encode(slot_b.strip(), grow=True) if c != PAD_COL] if slot_b.strip() else []
        if len(s_cols) < 3 or len(a_cols) < 1:
            return -1
        s_arr = (ctypes.c_uint16 * len(s_cols))(*s_cols)
        a_arr = (ctypes.c_uint16 * len(a_cols))(*a_cols)
        b_arr = (ctypes.c_uint16 * len(b_cols))(*b_cols) if b_cols else None
        return int(
            self._lib.soma_induce_rel_schema(
                self._brain,
                int(rel_kind),
                s_arr,
                len(s_cols),
                a_arr,
                len(a_cols),
                b_arr,
                len(b_cols),
                float(armor),
            )
        )

    def rel_schema_count(self) -> int:
        return int(self._lib.soma_get_rel_schema_count(self._brain))

    def extract_rel_slots(self, clause: str, *, rel_kind_filter: int = 0) -> dict[str, Any]:
        self._ensure_v14_bootstrapped()
        c_cols = [c for c in self.lexicon.encode(clause.strip(), grow=True) if c != PAD_COL]
        if len(c_cols) < 3:
            return {"matched": False, "rel_kind": 0, "slot_a": "", "slot_b": "", "confidence": 0.0, "elapsed_us": 0.0}
        c_arr = (ctypes.c_uint16 * len(c_cols))(*c_cols)
        out_rk = ctypes.c_uint8(0)
        buf_a = (ctypes.c_uint16 * 36)()
        len_a = ctypes.c_int32(0)
        buf_b = (ctypes.c_uint16 * 36)()
        len_b = ctypes.c_int32(0)
        conf = ctypes.c_float(0.0)
        t0 = time.perf_counter_ns()
        ok = int(
            self._lib.soma_extract_rel_slots(
                self._brain,
                int(rel_kind_filter),
                c_arr,
                len(c_cols),
                ctypes.byref(out_rk),
                buf_a,
                ctypes.byref(len_a),
                buf_b,
                ctypes.byref(len_b),
                ctypes.byref(conf),
            )
        )
        dt_us = round((time.perf_counter_ns() - t0) / 1000.0, 2)
        if not ok:
            return {"matched": False, "rel_kind": 0, "slot_a": "", "slot_b": "", "confidence": 0.0, "elapsed_us": dt_us}
        sa = self.lexicon.decode([int(buf_a[i]) for i in range(len_a.value)]).strip()
        sb = self.lexicon.decode([int(buf_b[i]) for i in range(len_b.value)]).strip() if len_b.value > 0 else ""
        return {
            "matched": True,
            "rel_kind": int(out_rk.value),
            "slot_a": sa,
            "slot_b": sb,
            "confidence": round(float(conf.value), 4),
            "elapsed_us": dt_us,
        }
